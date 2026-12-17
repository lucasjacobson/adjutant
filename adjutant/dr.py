"""First-order change in a response when the material of one mesh cell is replaced (δR).

For a fixed-source problem with response R = <ψ⁺, q>, perturbing the cross sections of one cell
changes R, to first order, by

    δR = -<ψ⁺, δΣt ψ> + <ψ⁺, δΣs ψ>

integrated over that cell. In OpenSn's discretisation (PWLD, flux moments φ_m with Legendre order
ℓ(m), quadrature weights w_n summing to W) the two terms are, per cell and group,

    dR/dΣt,g          = -W Σ_n w_n Σ_ij M_ij ψ⁺_{i,n,g} ψ_{j,n,g}
    dR/dΣs,ℓ(g' -> g) = (2ℓ + 1) Σ_{m: ℓ(m) = ℓ} Σ_ij M_ij φ⁺_{i,m,g} φ_{j,m,g'}

with M the cell's PWLD mass matrix. These are the quantities OpenSn's
CrossSectionSensitivityPostprocessor computes over a region; here they are computed for every
cell at once, from the files ``adjutant.sn.write_fluxes`` writes after the forward and adjoint
solves (same mesh and number of ranks). The adjoint files hold the physically oriented adjoint.

This module needs numpy and h5py, not OpenSn.
"""

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np


def pwld_hex_mass() -> np.ndarray:
    """PWLD mass matrix of the unit cube, nodes in corner order (bit 0 = x, 1 = y, 2 = z).

    PWLD splits a hexahedron into 24 tetrahedra (cell centre, face centre, two vertices of a face
    edge). On each, node j's basis function is its own barycentric coordinate plus 1/4 of the
    face centre's (if j is on that face) plus 1/8 of the cell centre's. A box scales this by its
    volume.
    """
    faces = []
    for axis in range(3):
        for side in (0, 1):
            corners = [c for c in range(8) if (c >> axis) & 1 == side]
            # Order the four corners cyclically around the face.
            a, b = [ax for ax in range(3) if ax != axis]
            key = {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}
            corners.sort(key=lambda c, a=a, b=b: key[((c >> a) & 1, (c >> b) & 1)])
            faces.append(corners)
    # Barycentric products over a tetrahedron of volume V: V (1 + δpq) / 20.
    tet = (np.ones((4, 4)) + np.eye(4)) / 20.0
    mass = np.zeros((8, 8))
    for face in faces:
        for e in range(4):
            va, vb = face[e], face[(e + 1) % 4]
            coef = np.zeros((8, 4))  # node j's weight on (va, vb, face centre, cell centre)
            coef[va, 0] = coef[vb, 1] = 1.0
            coef[face, 2] = 0.25
            coef[:, 3] = 0.125
            mass += coef @ tet @ coef.T / 24.0
    return mass


def read_openmc_xs(path: str | Path, name: str, temperature: str = "294K"):
    """Total cross section [G] and scatter matrices [ℓ][to, from] as OpenSn loads them."""
    import h5py

    with h5py.File(path, "r") as f:
        d = f[name]
        if d.attrs["scatter_shape"].decode() != "[G][G'][Order]":
            raise ValueError(f"{name}: unsupported scatter shape")
        moments = int(d.attrs["order"]) + 1
        t = d[temperature]
        total = t["total"][()]
        sd = t["scatter_data"]
        g_min, g_max, flat = sd["g_min"][()], sd["g_max"][()], sd["scatter_matrix"][()]
    groups = total.size
    scatter = np.zeros((moments, groups, groups))
    pos = 0
    for gp in range(groups):  # incoming group
        for g in range(int(g_min[gp]) - 1, int(g_max[gp])):
            scatter[:, g, gp] = flat[pos : pos + moments]
            pos += moments
    if pos != flat.size:
        raise ValueError(f"{name}: unexpected scatter_matrix layout")
    return total, scatter


def _read_rank(prefix: str, rank: int):
    """Cell centroids, nodes in corner order, and angular fluxes of one rank's files."""
    import h5py

    with h5py.File(f"{prefix}{rank}.h5", "r") as f:
        num_nodes = f["mesh/num_cell_nodes"][()]
        if np.any(num_nodes != 8):
            raise ValueError("only hexahedral cells are supported")
        nodes = np.stack([f[f"mesh/nodes_{a}"][()] for a in "xyz"], axis=-1).reshape(-1, 8, 3)
        sets = []
        for k in range(int(f.attrs["num_groupsets"])):
            g = f[f"groupset_{k}"]
            # OpenSn puts these attributes on the root, named by path.
            n_dir = int(f.attrs[f"groupset_{k}/num_directions"])
            n_grp = int(f.attrs[f"groupset_{k}/num_groups"])
            psi = g["values"][()].reshape(-1, 8, n_dir, n_grp)
            sets.append((g["weights"][()], psi))
    centroid = nodes.mean(axis=1)
    corner = ((nodes > centroid[:, None, :]) * np.array([1, 2, 4])).sum(axis=-1)
    order = np.argsort(corner, axis=1)  # node position of each corner
    if not np.all(np.sort(corner, axis=1) == np.arange(8)):
        raise ValueError("cells are not axis-aligned boxes")
    sizes = np.ptp(nodes, axis=1)
    phi_file = np.load(f"{prefix}phi{rank}.npz")
    return centroid, order, sizes.prod(axis=1), sets, phi_file["phi"], phi_file["ell"]


def _take_corners(a: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Reorder axis 1 (nodes) of a [cell, node, ...] array to corner order."""
    idx = order.reshape(order.shape + (1,) * (a.ndim - 2))
    return np.take_along_axis(a, idx, axis=1)


def sensitivities(
    forward_prefix: str | Path,
    adjoint_prefix: str | Path,
    ranks: int,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-cell sensitivities from the forward and adjoint flux files.

    Returns, on the [ix, iy, iz] mesh given by node coordinates ``x``, ``y``, ``z``:
      ``total``    dR/dΣt [ix, iy, iz, g] (negative)
      ``phi``      forward flux moments [ix, iy, iz, corner, moment, g]
      ``phi_adj``  adjoint flux moments, same layout
      ``ell``      Legendre order of each moment
      ``volume``   cell volumes [ix, iy, iz]
      ``mass``     the mass matrix of the unit cell, in corner order

    adjutant.advantg.sensitivities returns the same for a Denovo solution (one node per cell).
    """
    mass = pwld_hex_mass()
    centres = [0.5 * (n[1:] + n[:-1]) for n in (x, y, z)]
    shape = tuple(c.size for c in centres)
    total = phi = phi_adj = ell = None
    volume = np.zeros(shape)
    seen = np.zeros(shape, dtype=bool)
    for rank in range(ranks):
        c_f, order, vol, sets_f, ph_f, ell = _read_rank(str(forward_prefix), rank)
        c_a, order_a, _, sets_a, ph_a, ell_a = _read_rank(str(adjoint_prefix), rank)
        if not (np.array_equal(c_f, c_a) and np.array_equal(order, order_a)):
            raise ValueError(f"rank {rank}: forward and adjoint meshes differ")
        if not np.array_equal(ell, ell_a):
            raise ValueError("forward and adjoint moments differ")
        idx = tuple(
            np.abs(cent[None, :] - c_f[:, d, None]).argmin(axis=1) for d, cent in enumerate(centres)
        )
        n_cells = c_f.shape[0]
        n_mom = ell.size
        groups = sum(psi.shape[-1] for _, psi in sets_f)
        if total is None:
            total = np.zeros(shape + (groups,))
            phi = np.zeros(shape + (8, n_mom, groups))
            phi_adj = np.zeros_like(phi)
        if np.any(seen[idx]):
            raise ValueError(f"rank {rank}: cells already read from another rank")
        seen[idx] = True
        volume[idx] = vol
        g0 = 0
        for (w, psi_f), (w_a, psi_a) in zip(sets_f, sets_a, strict=True):
            if not np.allclose(w, w_a):
                raise ValueError("forward and adjoint quadratures differ")
            pf = _take_corners(psi_f, order)
            pa = _take_corners(psi_a, order)
            # Σ_ij M_ij a_i f_j for each direction and group, then Σ_n w_n, times -W V.
            mf = np.einsum("ij,cjng->cing", mass, pf, optimize=True)
            per = np.einsum("n,cing,cing->cg", w, pa, mf, optimize=True)
            n_grp = psi_f.shape[-1]
            total[idx + (slice(g0, g0 + n_grp),)] = -w.sum() * vol[:, None] * per
            g0 += n_grp
        phi[idx] = _take_corners(ph_f.reshape(n_cells, 8, n_mom, groups), order)
        phi_adj[idx] = _take_corners(ph_a.reshape(n_cells, 8, n_mom, groups), order)
    if not seen.all():
        raise ValueError(f"{(~seen).sum()} mesh cells missing from the flux files")
    return {
        "total": total,
        "phi": phi,
        "phi_adj": phi_adj,
        "ell": ell,
        "volume": volume,
        "mass": mass,
    }


def scatter_sensitivity(sens: Mapping[str, np.ndarray], mask: np.ndarray, d_scatter: np.ndarray):
    """Σ over moments, groups of dR/dΣs,ℓ(g' -> g) δΣs,ℓ(g' -> g) for each cell in ``mask``.

    ``d_scatter`` is [ℓ][to, from]; moments above its order contribute nothing.
    """
    ell = sens["ell"]
    phf, pha = sens["phi"][mask], sens["phi_adj"][mask]
    mass = sens["mass"]
    out = np.zeros(phf.shape[0])
    for m, l_m in enumerate(ell):
        if l_m >= d_scatter.shape[0]:
            continue
        y = phf[:, :, m, :] @ d_scatter[l_m].T  # [cell, node j, to-group]
        my = np.einsum("ij,cjg->cig", mass, y)
        out += (2 * l_m + 1) * np.einsum("cig,cig->c", pha[:, :, m, :], my)
    return out * sens["volume"][mask]


def substitution_map(
    sens: Mapping[str, np.ndarray],
    ids: np.ndarray,
    xs: Mapping[int, tuple[np.ndarray, np.ndarray]],
    candidates: Iterable[int],
) -> np.ndarray:
    """δR [candidate, ix, iy, iz] for filling each cell with each candidate material.

    ``ids`` gives each cell's material; ``xs`` maps material id -> (total [G], scatter
    [ℓ][to, from]), and must hold every id in ``ids`` and every candidate.
    """
    candidates = list(candidates)
    out = np.zeros((len(candidates),) + ids.shape)
    for k, cand in enumerate(candidates):
        t_c, s_c = xs[cand]
        for base in np.unique(ids):
            mask = ids == base
            if base == cand:
                continue
            t_b, s_b = xs[int(base)]
            order = max(s_c.shape[0], s_b.shape[0])
            d_s = np.zeros((order,) + s_c.shape[1:])
            d_s[: s_c.shape[0]] += s_c
            d_s[: s_b.shape[0]] -= s_b
            d_total = sens["total"][mask] @ (t_c - t_b)
            out[k][mask] = d_total + scatter_sensitivity(sens, mask, d_s)
    return out
