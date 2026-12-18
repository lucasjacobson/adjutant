"""δR on an r-z mesh, from OpenSn's curvilinear solves (see adjutant.dr for the Cartesian case).

The first-order change in R = <ψ⁺, q> for a change of cross sections in some cells is

    δR = -<ψ⁺, δΣt ψ> + <ψ⁺, M2D δΣs D2M ψ>

with <a, b> = W Σ_n w_n ∫ a_n b_n dV (W = Σ_n w_n) and D2M, M2D the quadrature's discrete-to-moment
and moment-to-discrete operators. Per cell (PWLD, 4 nodes, physical mass matrix
M_ij = 2π ∫ b_i b_j r dr dz) and group:

    dR/dΣt,g = -W Σ_n w_n Σ_ij M_ij ψ⁺_{i,n,g} ψ_{j,n,g}
    δR_s     = Σ_m Σ_ij M_ij φ̂⁺_{i,m,g} (δΣs,ℓ(m) φ_m)_{j,g},   φ̂⁺_m = W Σ_n w_n M2D[n, m] ψ⁺_n

Writing the scattering term with M2D rather than a (2ℓ + 1) factor makes it hold for whatever
normalisation the quadrature uses; for a Cartesian quadrature it reduces to adjutant.dr's.

OpenSn has no curvilinear adjoint mode, so the adjoint is solved as a forward problem with the
scattering matrices transposed and the groups reversed (problems/caribu/sn_rz.py). Its angular flux
is the adjoint's with directions reversed: ψ⁺_g(Ω) = ψ~_{G-1-g}(-Ω). In r-z the quadrature covers
η = Ω_z >= 0 only, and ψ is even in η, so -Ω is matched by (-Ω_r, -Ω_axial, η).

This module needs numpy and h5py, not OpenSn.
"""

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np


def _triangle_rule(order: int = 5):
    """Points (s, t) and weights on the unit square for a collapsed (Duffy) triangle rule: a
    point maps to A + s (B - A) + s t (C - B), with Jacobian s |det(B - A, C - B)|."""
    g, w = np.polynomial.legendre.leggauss(order)
    g, w = 0.5 * (g + 1), 0.5 * w
    s, t = np.meshgrid(g, g, indexing="ij")
    ws = np.outer(w, w)
    return s.ravel(), t.ravel(), (ws * s).ravel()


def pwld_rz_mass(nodes: np.ndarray) -> np.ndarray:
    """Physical PWLD mass matrices 2π ∫ b_i b_j r dA of quadrilateral r-z cells.

    ``nodes`` is [cell, 4, 2] (r, z) in cyclic order. PWLD splits a cell into 4 triangles (two
    consecutive vertices and the centroid); on each, node j's basis is its barycentric coordinate
    plus 1/4 of the centroid's.
    """
    s, t, w = _triangle_rule()
    cells = nodes.shape[0]
    centre = nodes.mean(axis=1)
    mass = np.zeros((cells, 4, 4))
    for e in range(4):
        a, b = nodes[:, e], nodes[:, (e + 1) % 4]
        c = centre
        jac = np.abs(
            (b[:, 0] - a[:, 0]) * (c[:, 1] - b[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - b[:, 0])
        )
        # Barycentric coordinates of the mapped points: (1 - s, s (1 - t), s t) for (a, b, c).
        la, lb, lc = 1 - s, s * (1 - t), s * t
        r = la[None] * a[:, None, 0] + lb[None] * b[:, None, 0] + lc[None] * c[:, None, 0]
        basis = np.zeros((cells, 4, s.size))
        basis += 0.25 * lc[None, None, :]
        basis[:, e, :] += la
        basis[:, (e + 1) % 4, :] += lb
        weight = 2 * np.pi * w[None, :] * jac[:, None] * r  # [cell, point]
        mass += np.einsum("cip,cjp,cp->cij", basis, basis, weight)
    return mass


def _read_rank(prefix: str, rank: int):
    """Cell nodes [cell, 4, 2], angular flux [cell, 4, dir, G] (groupsets joined), and the
    quadrature and moments saved by sn_rz.py."""
    import h5py

    with h5py.File(f"{prefix}{rank}.h5", "r") as f:
        if np.any(f["mesh/num_cell_nodes"][()] != 4):
            raise ValueError("only quadrilateral cells are supported")
        nodes = np.stack([f["mesh/nodes_x"][()], f["mesh/nodes_y"][()]], axis=-1).reshape(-1, 4, 2)
        psi = []
        for k in range(int(f.attrs["num_groupsets"])):
            n_dir = int(f.attrs[f"groupset_{k}/num_directions"])
            n_grp = int(f.attrs[f"groupset_{k}/num_groups"])
            psi.append(f[f"groupset_{k}/values"][()].reshape(-1, 4, n_dir, n_grp))
    extra = dict(np.load(f"{prefix}phi{rank}.npz"))
    return nodes, np.concatenate(psi, axis=-1), extra


def opposite_directions(omega: np.ndarray) -> np.ndarray:
    """Index of the direction (-Ω_r, -Ω_axial, η) for each direction (omega [dir, 3])."""
    target = omega * np.array([-1.0, -1.0, 1.0])
    d = np.linalg.norm(omega[None, :, :] - target[:, None, :], axis=-1)
    opp = d.argmin(axis=1)
    if d[np.arange(len(opp)), opp].max() > 1e-8:
        raise ValueError("the quadrature is not symmetric under Ω -> -Ω")
    return opp


def sensitivities(
    forward_prefix: str | Path,
    adjoint_prefix: str | Path,
    ranks: int,
    r: np.ndarray,
    x: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-cell sensitivities on the [ir, ix] mesh with nodes ``r`` and ``x`` (axial).

    Returns ``total`` dR/dΣt [ir, ix, g], ``phi`` forward moments and ``phi_hat`` the adjoint
    moments φ̂⁺ [ir, ix, node, moment, g], ``ell`` and ``mass`` [ir, ix, 4, 4].
    """
    cr, cx = 0.5 * (r[1:] + r[:-1]), 0.5 * (x[1:] + x[:-1])
    shape = (cr.size, cx.size)
    out = None
    seen = np.zeros(shape, dtype=bool)
    for rank in range(ranks):
        nodes, psi_f, ef = _read_rank(str(forward_prefix), rank)
        nodes_a, psi_t, ea = _read_rank(str(adjoint_prefix), rank)
        if not np.allclose(nodes, nodes_a):
            raise ValueError(f"rank {rank}: forward and adjoint meshes differ")
        if not bool(ea["reversed"]) or bool(ef["reversed"]):
            raise ValueError("expected a forward solve and a reversed (transposed) adjoint solve")
        w, ell, m2d = ef["weight"], ef["ell"], ef["m2d"]
        cells, groups, n_mom = psi_f.shape[0], psi_f.shape[-1], ell.size
        opp = opposite_directions(ef["omega"])
        psi_a = psi_t[:, :, opp, ::-1]  # physical adjoint ψ⁺[cell, node, dir, g]
        mass = pwld_rz_mass(nodes)
        big_w = w.sum()
        mf = np.einsum("cij,cjng->cing", mass, psi_f, optimize=True)
        total = -big_w * np.einsum("n,cing,cing->cg", w, psi_a, mf, optimize=True)
        phi_hat = big_w * np.einsum("n,nm,cing->cimg", w, m2d, psi_a, optimize=True)
        phi = ef["phi"].reshape(cells, 4, n_mom, groups)
        centroid = nodes.mean(axis=1)
        idx = (
            np.abs(cr[None, :] - centroid[:, 0, None]).argmin(axis=1),
            np.abs(cx[None, :] - centroid[:, 1, None]).argmin(axis=1),
        )
        if out is None:
            out = {
                "total": np.zeros(shape + (groups,)),
                "phi": np.zeros(shape + (4, n_mom, groups)),
                "phi_hat": np.zeros(shape + (4, n_mom, groups)),
                "mass": np.zeros(shape + (4, 4)),
                "ell": ell,
            }
        if np.any(seen[idx]):
            raise ValueError(f"rank {rank}: cells already read from another rank")
        seen[idx] = True
        out["total"][idx] = total
        out["phi"][idx] = phi
        out["phi_hat"][idx] = phi_hat
        out["mass"][idx] = mass
    if not seen.all():
        raise ValueError(f"{(~seen).sum()} mesh cells missing from the flux files")
    return out


def scatter_sensitivity(sens: Mapping[str, np.ndarray], mask: np.ndarray, d_scatter: np.ndarray):
    """Σ over moments and groups of the scattering term for each cell in ``mask``;
    ``d_scatter`` is δΣs [ℓ][to, from]."""
    ell = sens["ell"]
    phf, pha, mass = sens["phi"][mask], sens["phi_hat"][mask], sens["mass"][mask]
    out = np.zeros(phf.shape[0])
    for m, l_m in enumerate(ell):
        if l_m >= d_scatter.shape[0]:
            continue
        y = phf[:, :, m, :] @ d_scatter[l_m].T  # [cell, node j, to-group]
        my = np.einsum("cij,cjg->cig", mass, y)
        out += np.einsum("cig,cig->c", pha[:, :, m, :], my)
    return out


def change(sens, mask, d_total, d_scatter) -> float:
    """First-order δR for changing the cross sections of the cells in ``mask`` by ``d_total``
    [G] and ``d_scatter`` [ℓ][to, from]."""
    return float(
        (sens["total"][mask] @ d_total).sum() + scatter_sensitivity(sens, mask, d_scatter).sum()
    )


def substitution_map(
    sens: Mapping[str, np.ndarray],
    ids: np.ndarray,
    xs: Mapping[int, tuple[np.ndarray, np.ndarray]],
    candidates: Iterable[int],
) -> np.ndarray:
    """δR [candidate, ir, ix] for filling each cell with each candidate (see adjutant.dr)."""
    candidates = list(candidates)
    out = np.zeros((len(candidates),) + ids.shape)
    for k, cand in enumerate(candidates):
        t_c, s_c = xs[cand]
        for base in np.unique(ids):
            if base == cand:
                continue
            mask = ids == base
            t_b, s_b = xs[int(base)]
            order = max(s_c.shape[0], s_b.shape[0])
            d_s = np.zeros((order,) + s_c.shape[1:])
            d_s[: s_c.shape[0]] += s_c
            d_s[: s_b.shape[0]] -= s_b
            out[k][mask] = sens["total"][mask] @ (t_c - t_b) + scatter_sensitivity(sens, mask, d_s)
    return out
