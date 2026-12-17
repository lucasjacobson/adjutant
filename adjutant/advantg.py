"""ADVANTG (Denovo) forward and adjoint solutions as input to adjutant.dr.

ADVANTG runs Denovo through omnibus. With ``denovo_write_angular_flux true`` each run directory
(``<run>/forward/fwd_solution``, ``<run>/adjoint/adj_solution``) holds what δR needs:

* ``denovo-<mode>.out.h5``: the cell-average angular flux ``denovo/angular_flux`` [g, z, y, x, n]
  (step characteristics: one unknown per cell), the quadrature (weights summing to 4π) and the
  groups solved (``mesh_g``; the forward run skips groups above the source).
* ``denovo-<mode>.inp.h5``: the mesh, each cell's working-library material (``matids``
  [z, y, x]) and the volume source (``volsrc``: strength per cell times a group spectrum).
* ``working_xslib.gip``: the working library Denovo read, one macroscopic table per material
  (every material in the MCNP deck, mixed but unused ones included), and ``omnibus.inp.omn``,
  its table layout, the scattering order and the transport correction Denovo applied.
* ``<run>/<mode>/model/materials.dat``: which MCNP material each library index is (index 0 is
  void).

Denovo's adjoint angular flux is stored physically oriented (importance of a particle moving
along Ω), on a quadrature listed with every direction reversed. Its sources emit isotropically,
q/4π per steradian, and the response is R = Σ V q⁺ φ (= Σ V q φ⁺), so, as in OpenSn's
convention, the first-order change in R is

    δR = -W Σ_n w_n ψ⁺_n ψ_n δΣt V + Σ_ℓ (2ℓ + 1) Σ_m φ⁺_ℓm δΣs,ℓ φ_ℓm V

per cell, with W = Σ w_n = 4π and moments φ_ℓm = Σ_n w_n Y_ℓm(Ω_n) ψ_n in Schmidt
semi-normalized real harmonics (Σ_m Y_ℓm(a) Y_ℓm(b) = P_ℓ(a·b)). ``sensitivities`` returns
the same dict as adjutant.dr.sensitivities, with one node per cell, so dr.substitution_map
works on it unchanged.

This module needs numpy and h5py, not ADVANTG.
"""

import pickle
from collections.abc import Mapping
from math import factorial
from pathlib import Path

import numpy as np

VOID = 0  # as adjutant.sn.VOID


def _solution_dir(run: str | Path, mode: str) -> Path:
    return Path(run) / mode / ("fwd_solution" if mode == "forward" else "adj_solution")


def read_omnibus(path: str | Path) -> dict[str, dict[str, str]]:
    """An omnibus ``.omn`` input as {section: {key: value}}; continuation lines are joined."""
    sections: dict[str, dict[str, str]] = {}
    current = key = None
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        if line.startswith("["):
            current = sections.setdefault(line.strip(), {})
            key = None
        elif line[0].isspace() and key is not None:
            current[key] += " " + line.strip()
        else:
            key, _, value = line.partition(" ")
            current[key] = value.strip()
    return sections


def _physics(omn: Mapping) -> tuple[dict[str, str], dict[str, str]]:
    mg = next(v for k, v in omn.items() if k.startswith("[PHYSICS=mg"))
    return mg, omn["[PHYSICS][GIP]"]


class _Stub:
    """Stands in for ADVANTG's classes when unpickling its (Python 2) model files."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state if isinstance(state, dict) else {"state": state})


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "advantg":
            return _Stub
        return super().find_class(module, name)


def library_materials(run: str | Path, mode: str = "forward") -> list[int]:
    """The MCNP material number of each working-library index (``VOID`` for index 0)."""
    with open(Path(run) / mode / "model" / "materials.dat", "rb") as f:
        model = _Unpickler(f, encoding="latin1").load()
    by_name = {v: k for k, v in model["required_options"]["material_names"].items()}
    out = []
    for i, mat in enumerate(model["data"]):
        if i == 0:
            if mat.name != "void":
                raise ValueError(f"library index 0 is {mat.name!r}, not void")
            out.append(VOID)
        else:
            out.append(int(by_name[mat.name]))
    return out


def read_gip(
    path: str | Path, nmat: int, iht: int, ihs: int, ihm: int, iups: int, isct: int, groups: int
):
    """Macroscopic total [m, g], nu-fission [m, g] and scatter [m, ℓ, to, from] of the first
    ``groups`` groups of a GIP working library.

    GIP is one Fortran record per group g, holding for each material and each Legendre moment an
    ANISN table: position ``iht`` (1-based) the total, ``iht - 1`` nu-fission, and ``ihs + k``
    the scatter *into* g from g - k (k < 0 upscatter), followed by one extra entry (total
    upscatter) when ``iups`` > 0. Moments are stored as (2ℓ + 1) σ_ℓ, as ANISN does; they are
    returned as σ_ℓ, the convention of adjutant.dr.
    """
    raw = Path(path).read_bytes()
    length = ihm + (1 if iups else 0)
    tables = []
    pos = 0
    while pos < len(raw):
        n = int(np.frombuffer(raw, "<i4", 1, pos)[0])
        expected = 4 * length * (isct + 1) * nmat
        if n != expected:
            raise ValueError(f"{path}: record of {n} bytes, expected {expected}")
        tables.append(np.frombuffer(raw, "<f4", n // 4, pos + 4).reshape(nmat, isct + 1, length))
        pos += n + 8
        if len(tables) == groups:
            break
    if len(tables) < groups:
        raise ValueError(f"{path}: {len(tables)} groups, wanted {groups}")
    tab = np.array(tables, dtype=float)  # [g, m, ℓ, position]
    total = tab[:, :, 0, iht - 1].T.copy()
    nu_fission = tab[:, :, 0, iht - 2].T.copy()
    scatter = np.zeros((nmat, isct + 1, groups, groups))
    for g in range(groups):
        for k in range(-iups, ihm - ihs + 1):
            gp = g - k
            if 0 <= gp < groups:
                scatter[:, :, g, gp] = tab[g, :, :, ihs - 1 + k]
    scatter /= (2 * np.arange(isct + 1) + 1)[None, :, None, None]
    return total, nu_fission, scatter


def diagonal_correction(total: np.ndarray, scatter: np.ndarray, order: int):
    """The diagonal transport approximation at P_``order``: σ_s,order+1(g -> g) subtracted from
    the total and from every within-group moment up to ``order``, which is then the highest one
    kept. ``total`` [m, g], ``scatter`` [m, ℓ, to, from] as from read_gip."""
    g = np.arange(total.shape[1])
    corr = scatter[:, order + 1, g, g]  # [m, g]
    total = total - corr
    scatter = scatter[:, : order + 1].copy()
    scatter[:, :, g, g] -= corr[:, None, :]
    return total, scatter


def cross_sections(run: str | Path, correction: str | None = None):
    """The cross sections Denovo used, for δR: {MCNP material number: (total [G], scatter
    [ℓ][to, from])}, neutron groups only, to Denovo's P_N order, with its transport correction
    (or ``correction``: "diagonal" or "none"). Also returns the set of fissile materials (δR has
    no fission term)."""
    sol = _solution_dir(run, "forward")
    mg, gip = _physics(read_omnibus(sol / "omnibus.inp.omn"))
    groups = len(mg["neutron_bounds"].split()) - 1
    order = int(mg["pn_order"])
    correction = correction or mg.get("transport_correction", "none")
    total, nu_fission, scatter = read_gip(
        sol / Path(mg["gip_path"]).name,
        *(int(gip[k]) for k in ("nmat", "iht", "ihs", "ihm", "iups", "isct")),
        groups,
    )
    if correction == "diagonal":
        total, scatter = diagonal_correction(total, scatter, order)
    elif correction == "none":
        scatter = scatter[:, : order + 1]
    else:
        raise ValueError(f"transport correction {correction!r} is not supported")
    ids = library_materials(run)
    xs = {mid: (total[i], scatter[i]) for i, mid in enumerate(ids)}
    fissile = {mid for i, mid in enumerate(ids) if np.any(nu_fission[i] > 0)}
    return xs, fissile


def real_harmonics(order: int, angles: np.ndarray):
    """Schmidt semi-normalized real spherical harmonics [moment, direction] up to ``order``, and
    the Legendre order of each moment. ``angles`` [n, 3] are direction cosines; the polar axis
    is the third (any axis gives the same Σ_m Y_ℓm(a) Y_ℓm(b) = P_ℓ(a·b))."""
    xi = np.clip(angles[:, 2], -1.0, 1.0)
    phi = np.arctan2(angles[:, 1], angles[:, 0])
    s = np.sqrt(1.0 - xi**2)
    # Associated Legendre P_ℓ^m(ξ), without the Condon-Shortley phase.
    p = {}
    for m in range(order + 1):
        p[m, m] = np.prod(np.arange(1, 2 * m, 2)) * s**m
        if m < order:
            p[m + 1, m] = (2 * m + 1) * xi * p[m, m]
        for ell in range(m + 2, order + 1):
            p[ell, m] = ((2 * ell - 1) * xi * p[ell - 1, m] - (ell + m - 1) * p[ell - 2, m]) / (
                ell - m
            )
    rows, ell_of = [], []
    for ell in range(order + 1):
        for m in range(-ell, ell + 1):
            a = abs(m)
            c = np.sqrt((2 - (a == 0)) * factorial(ell - a) / factorial(ell + a))
            trig = np.cos(a * phi) if m >= 0 else np.sin(a * phi)
            rows.append(c * p[ell, a] * trig)
            ell_of.append(ell)
    return np.array(rows), np.array(ell_of)


def read_solution(run: str | Path, mode: str) -> dict:
    """One Denovo solution on the [x, y, z] mesh: ``psi`` [x, y, z, n, g] (zero in groups Denovo
    did not solve), ``weights``, ``angles``, ``source`` q [x, y, z, g], ``ids`` (working-library
    indices), the node coordinates and the group count."""
    import h5py

    sol = _solution_dir(run, mode)
    with h5py.File(sol / f"denovo-{mode}.inp.h5", "r") as f:
        x, y, z = (f[f"mesh_{a}"][()] for a in "xyz")
        matids = f["matids"][()].transpose(2, 1, 0)
        src_ids, strength = f["volsrc/ids"][()], f["volsrc/strength"][()]
        spectra = f["volsrc/spectra"][()]
        groups = f["group_bounds_n"].size - 1
    with h5py.File(sol / f"denovo-{mode}.out.h5", "r") as f:
        d = f["denovo"]
        solved = d["mesh_g"][()]
        weights, angles = d["quadrature_weights"][()], d["quadrature_angles"][()]
        if not bool(d["db/quadrature_db/adjoint"][()]) == (mode == "adjoint"):
            raise ValueError(f"{sol}: not a {mode} solution")
        psi_solved = d["angular_flux"][()]  # [g, z, y, x, n]
    psi = np.zeros((x.size - 1, y.size - 1, z.size - 1, weights.size, groups))
    psi[..., solved] = psi_solved.transpose(3, 2, 1, 4, 0)
    spec = np.where(src_ids[..., None] >= 0, spectra[np.maximum(src_ids, 0), :groups], 0.0)
    source = (strength[..., None] * spec).transpose(2, 1, 0, 3)
    return {
        "psi": psi,
        "weights": weights,
        "angles": angles,
        "source": source,
        "ids": matids,
        "x": x,
        "y": y,
        "z": z,
    }


def sensitivities(run: str | Path, order: int | None = None) -> dict[str, np.ndarray]:
    """Per-cell sensitivities from an ADVANTG run, in adjutant.dr.sensitivities' layout (one
    node per cell, ``mass`` [[1]]), plus the mesh, the cells' MCNP material numbers (``ids``),
    the forward and adjoint sources and the response R = Σ V q⁺ φ, per source particle as
    ADVANTG normalizes the forward source.

    ``order`` is the highest Legendre moment (default: Denovo's P_N order).
    """
    if order is None:
        mg, _ = _physics(read_omnibus(_solution_dir(run, "forward") / "omnibus.inp.omn"))
        order = int(mg["pn_order"])
    fwd, adj = read_solution(run, "forward"), read_solution(run, "adjoint")
    for key in ("x", "y", "z", "ids"):
        if not np.array_equal(fwd[key], adj[key]):
            raise ValueError(f"forward and adjoint runs differ in {key}")
    # Denovo lists the adjoint's directions reversed (its value n is the importance of a particle
    # moving along its own angle n, -Ω_n of the forward run): pair the directions by angle.
    dist = np.linalg.norm(fwd["angles"][:, None, :] - adj["angles"][None, :, :], axis=-1)
    match = dist.argmin(axis=1)
    if dist[np.arange(match.size), match].max() > 1e-9 or np.unique(match).size != match.size:
        raise ValueError("forward and adjoint quadratures have different directions")
    if not np.allclose(fwd["weights"], adj["weights"][match]):
        raise ValueError("forward and adjoint quadratures have different weights")
    adj["psi"] = adj["psi"][..., match, :]
    w = fwd["weights"]
    volume = np.einsum("i,j,k->ijk", *(np.diff(fwd[a]) for a in "xyz"))
    per = np.einsum("n,xyzng,xyzng->xyzg", w, adj["psi"], fwd["psi"], optimize=True)
    total = -w.sum() * volume[..., None] * per
    ylm, ell = real_harmonics(order, fwd["angles"])
    wy = ylm * w[None, :]
    phi = np.einsum("mn,xyzng->xyzmg", wy, fwd["psi"], optimize=True)[:, :, :, None]
    phi_adj = np.einsum("mn,xyzng->xyzmg", wy, adj["psi"], optimize=True)[:, :, :, None]
    lib = np.array(library_materials(run))
    response = float((volume[..., None] * adj["source"] * phi[:, :, :, 0, 0]).sum())
    return {
        "total": total,
        "phi": phi,
        "phi_adj": phi_adj,
        "ell": ell,
        "volume": volume,
        "mass": np.ones((1, 1)),
        "x": fwd["x"],
        "y": fwd["y"],
        "z": fwd["z"],
        "ids": lib[fwd["ids"]],
        "source": fwd["source"],
        "source_adj": adj["source"],
        "response": response,
    }
