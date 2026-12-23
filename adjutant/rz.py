"""r-z problems: the OpenSn solve, and the OpenMC model of an r-z design for checking it.

The mesh is (r, x): x is the symmetry axis. Boxes are (rmin, rmax, xmin, xmax).

``solve`` runs OpenSn's r-z solver (DiscreteOrdinatesCurvilinearProblem) forward or adjoint for a
material map on the mesh, an isotropic volume source in one box and a response in another.
OpenSn rejects adjoint mode in curvilinear geometry, so the adjoint is solved as a forward problem
with each material's scattering matrix transposed and the groups in reverse order
(``adjoint_library``), the response as its source. Its flux is the adjoint flux with directions
reversed (psi+_g(r, W) = psi~_{G-1-g}(r, -W)), which leaves scalar fluxes unchanged:

    forward  R = sum_g response_g x integral over the response box of phi_g
    adjoint  R = sum_g source_density_g x integral over the source box of phi+_g

With ``save_fluxes`` it writes each rank's angular fluxes, flux moments and the quadrature's
operators to DIR/<mode>_<rank>, for adjutant.dr_rz (the adjoint's as solved: reversed).

``ring_model`` builds the OpenMC model of an r-z design: each mesh ring an annulus between two x
planes, filled with its cell's mixture of the real materials (``mixtures``).
"""

import functools
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from adjutant import dr, sn, xslib

SUB = 10_000_000  # block ids of substituted materials start here


def region(b):
    from pyopensn.logvol import RPPLogicalVolume

    return RPPLogicalVolume(xmin=b[0], xmax=b[1], ymin=b[2], ymax=b[3], infz=True)


def volume(b) -> float:
    return math.pi * (b[1] ** 2 - b[0] ** 2) * (b[3] - b[2])


def in_box(r, x, b) -> np.ndarray:
    """Cells [ir, ix] whose centre lies in box ``b``."""
    cr, cx = sn.cell_centres(r), sn.cell_centres(x)
    return ((cr > b[0]) & (cr < b[1]))[:, None] & ((cx > b[2]) & (cx < b[3]))[None, :]


def adjoint_library(source: Path, path: Path, ids) -> None:
    """Write the materials ``ids`` of library ``source`` with scattering transposed and groups
    reversed."""
    import h5py

    out, order = {}, 0
    with h5py.File(source, "r") as f:
        edges = f.attrs["group structure"][()]
        absorption = {i: f[f"m{i}"]["294K"]["absorption"][()] for i in ids if i != sn.VOID}
    for i in ids:
        if i == sn.VOID:
            continue
        total, scatter = dr.read_openmc_xs(source, f"m{i}")  # scatter [ℓ][to][from]
        order = max(order, scatter.shape[0] - 1)
        out[f"m{i}"] = {
            "total": total[::-1].copy(),
            "absorption": absorption[i][::-1].copy(),
            # adjoint [from'][to'] = forward [to'][from']: the [to][from] matrix, groups reversed
            "scatter": scatter[:, ::-1, ::-1].copy(),
        }
    xslib.write_openmc(path, out, edges, order)


def solve(
    mode: str,
    r: np.ndarray,
    x: np.ndarray,
    ids: np.ndarray,
    library: Path,
    source_box: Sequence[float],
    source_density: np.ndarray,
    response_box: Sequence[float],
    response: np.ndarray,
    void_xs: Path,
    polar: int = 16,
    azimuthal: int = 32,
    order: int = 3,
    tol: float = 1e-6,
    tgdsa: bool = True,
    inner: str = "petsc_gmres",
    save_fluxes: Path | None = None,
    substitute: tuple[int, float] | None = None,
    neutron_groups: int | None = None,
) -> dict:
    """Solve forward or adjoint on the mesh (nodes ``r``, ``x``; material ids [ir, ix]).

    ``source_density`` is per cm³ per group in the source box, ``response`` per group, applied to
    the flux integrated over the response box. ``response_box`` may also be a list of boxes, with
    ``response`` one row per box: the estimate is their sum, and a forward solve returns each box's
    part as ``parts``. Cells with id SUB + m are material m scaled by
    ``substitute`` = (m, density factor). Returns the estimate, the group fluxes integrated over
    both boxes, OpenSn's balance table, the number of groupsets and the times. Call under MPI with
    the same arguments on every rank. With coupled neutron-gamma cross sections, ``neutron_groups``
    is the number of neutron groups (the gamma groups follow them): the thermal neutrons' upscatter
    block then stops there, and each gamma group is solved on its own.
    """
    from mpi4py import MPI
    from pyopensn.aquad import GLCProductQuadrature2DRZ
    from pyopensn.mesh import OrthogonalMeshGenerator
    from pyopensn.solver import DiscreteOrdinatesCurvilinearProblem, SteadyStateSourceSolver
    from pyopensn.source import VolumetricSource
    from pyopensn.xs import MultiGroupXS

    t0 = time.time()
    rank = MPI.COMM_WORLD.rank
    groups = len(source_density)
    cr, cx = sn.cell_centres(r), sn.cell_centres(x)
    mesh = OrthogonalMeshGenerator(node_sets=[list(r), list(x)], coord_sys="cylindrical").Execute()
    mesh.SetBlockIDFromFunction(
        lambda c, _old: int(ids[np.abs(cr - c.x).argmin(), np.abs(cx - c.y).argmin()])
    )

    adjoint = mode == "adjoint"
    lib = Path(library)
    used = [int(i) for i in np.unique(ids) if i < SUB]
    if substitute and substitute[0] not in used:
        used.append(substitute[0])
    if adjoint:
        lib = lib.with_name(lib.stem + "-adjoint.h5")
        if rank == 0:
            adjoint_library(Path(library), lib, used)
        MPI.COMM_WORLD.Barrier()

    def load(i):
        xs_ = MultiGroupXS()
        if i == sn.VOID:
            xs_.LoadFromOpenSn(str(void_xs))
        else:
            xs_.LoadFromOpenMC(str(lib), f"m{i}", 294.0)
        return xs_

    xs = {i: load(i) for i in used}
    if substitute:
        b = SUB + substitute[0]
        xs[b] = load(substitute[0])
        if substitute[0] != sn.VOID:
            xs[b].Scale(substitute[1])
    xs = {i: x_ for i, x_ in xs.items() if i in np.unique(ids)}

    up = sn.upscatter_groups(library, [f"m{i}" for i in used if i != sn.VOID])
    n_n = groups if neutron_groups is None else neutron_groups
    first_up = n_n if up is None else up
    quad = GLCProductQuadrature2DRZ(n_polar=polar, n_azimuthal=azimuthal, scattering_order=order)
    common = {
        "angular_quadrature": quad,
        "angle_aggregation_type": "azimuthal",
        "inner_linear_method": inner,
        "l_abs_tol": tol,
        "l_max_its": 500,
        "gmres_restart_interval": 10,
    }
    # Fast neutrons and gammas one group at a time; the thermal neutrons as one block, coupled by
    # upscatter (forward) or downscatter (the reversed adjoint, where the groups run backwards).
    blocks = [(g, g, False) for g in range(first_up)]
    if first_up < n_n:
        blocks.append((first_up, n_n - 1, True))
    blocks += [(g, g, False) for g in range(n_n, groups)]
    if adjoint:
        blocks = [(groups - 1 - b, groups - 1 - a, t) for a, b, t in blocks]
    sets = [
        {"groups_from_to": (a, b), **common, **({"apply_tgdsa": tgdsa} if t else {})}
        for a, b, t in blocks
    ]
    sets.sort(key=lambda s: s["groups_from_to"][0])

    many = np.ndim(response_box) == 2
    boxes = list(response_box) if many else [response_box]
    rows = np.atleast_2d(response)
    if adjoint:
        src = [
            VolumetricSource(logical_volume=region(b), group_strength=list(row[::-1]))
            for b, row in zip(boxes, rows, strict=True)
        ]
    else:
        src = [
            VolumetricSource(logical_volume=region(source_box), group_strength=list(source_density))
        ]
    problem = DiscreteOrdinatesCurvilinearProblem(
        mesh=mesh,
        num_groups=groups,
        groupsets=sets,
        xs_map=[{"block_ids": [i], "xs": x_} for i, x_ in xs.items()],
        volumetric_sources=src,
        options={"save_angular_flux": save_fluxes is not None},
        boundary_conditions=[
            {"name": "rmin", "type": "reflecting"},
            {"name": "rmax", "type": "vacuum"},
            {"name": "zmin", "type": "vacuum"},
            {"name": "zmax", "type": "vacuum"},
        ],
    )
    t_setup = time.time() - t0
    solver = SteadyStateSourceSolver(
        problem=problem, max_ags_iterations=200, ags_tolerance=tol, ags_groupset_order="auto"
    )
    solver.Initialize()
    solver.Execute()
    t_solve = time.time() - t0 - t_setup
    balance = solver.ComputeBalanceTable()
    at_src = sn.volume_integrals(problem, region(source_box))
    # A list of boxes needs its integrals only in the forward solve.
    at_rsp = [
        sn.volume_integrals(problem, region(b)) for b in (boxes if not (many and adjoint) else [])
    ]
    if save_fluxes is not None:
        out_dir = Path(save_fluxes)
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = out_dir / f"{mode}_"
        problem.WriteAngularFluxes(str(prefix))
        np.savez(
            f"{prefix}phi{rank}.npz",
            phi=np.array(problem.GetPhiNewLocal(), dtype=float),
            ell=np.array([h.ell for h in quad.GetMomentToHarmonicsIndexMap()]),
            m2d=np.array(quad.GetMomentToDiscreteOperator(), dtype=float),
            d2m=np.array(quad.GetDiscreteToMomentOperator(), dtype=float),
            omega=np.array([[o.x, o.y, o.z] for o in quad.omegas]),
            weight=np.array(quad.weights),
            reversed=adjoint,
        )
    if adjoint:
        estimate = float(np.dot(source_density, at_src[::-1]))
    else:
        parts = [float(np.dot(row, phi)) for row, phi in zip(rows, at_rsp, strict=True)]
        estimate = sum(parts)
    return {
        "estimate": estimate,
        "at_source": at_src,
        "at_response": np.array(at_rsp) if many else at_rsp[0],
        "parts": None if adjoint else parts,
        "balance": balance,
        "groupsets": len(sets),
        "t_setup": t_setup,
        "t_solve": t_solve,
    }


# --- OpenMC model of an r-z design ---


@functools.cache
def sab_nuclides(table: str) -> frozenset[str]:
    """Nuclides a thermal scattering table applies to, from the data library."""
    import h5py
    import openmc

    for entry in openmc.data.DataLibrary.from_xml().libraries:
        if entry["type"] == "thermal" and table in entry["materials"]:
            with h5py.File(entry["path"]) as f:
                return frozenset(n.decode() for n in f[table].attrs["nuclides"])
    raise KeyError(f"thermal scattering table {table} is not in the data library")


def mixture(components, name: str):
    """Volume-fraction mixture of openmc.Materials [(material, fraction)] (fractions may sum to
    less than 1: the rest is void); None if empty. Where tables share a nuclide, the larger
    component's thermal scattering table is kept."""
    import openmc

    dens = {}
    for m, f in components:
        for nuc, n in m.get_nuclide_atom_densities().items():
            dens[nuc] = dens.get(nuc, 0.0) + f * n
    if not dens:
        return None
    out = openmc.Material(name=name)
    for nuc, n in sorted(dens.items()):
        out.add_nuclide(nuc, n)
    out.set_density("sum")
    tables, bound = [], set()
    for m, _ in sorted(components, key=lambda c: -c[1]):
        for table, _frac in m._sab:
            nucs = sab_nuclides(table)
            if table in tables or nucs & bound:
                continue
            tables.append(table)
            bound |= nucs
    for table in tables:
        out.add_s_alpha_beta(table)
    return out


def mixtures(frac: np.ndarray, candidates: Sequence[int], quantum: float = 0.05):
    """One OpenMC material (None for void) per distinct mixture in ``frac`` [..., candidate], and
    each cell's index into that list."""
    from adjutant import materials as compendium

    pure = {c: compendium.material(c) for c in candidates if c != sn.VOID}
    steps = np.rint(frac / quantum).astype(np.int64)
    keys, inverse = np.unique(steps.reshape(-1, len(candidates)), axis=0, return_inverse=True)
    made = []
    for i, key in enumerate(keys):
        comps = [
            (pure[candidates[j]], key[j] * quantum)
            for j in np.flatnonzero(key)
            if candidates[j] != sn.VOID
        ]
        made.append(mixture(comps, f"mix {i}"))
    return made, inverse.reshape(frac.shape[:-1])


def ring_model(r, x, frac, candidates, tally_mask, quantum: float = 0.05):
    """OpenMC geometry of an r-z design about the x axis: each ring an annulus between two x
    planes, nested by radius, with vacuum outside. ``frac`` [ir, ix, candidate].

    Returns the openmc.Model (geometry and materials only) and the cells where ``tally_mask``
    [ir, ix] is set."""
    import openmc

    made, inverse = mixtures(frac, candidates, quantum)
    r, x = np.asarray(r, float), np.asarray(x, float)
    cyl = [None] + [openmc.XCylinder(r=v) for v in r[1:]]
    cyl[-1].boundary_type = "vacuum"
    xp = [openmc.XPlane(v) for v in x]
    xp[0].boundary_type = xp[-1].boundary_type = "vacuum"
    tally_cells, rings = [], []
    for ir in range(len(r) - 1):
        slabs = []
        for ix in range(len(x) - 1):
            c = openmc.Cell(fill=made[inverse[ir, ix]], region=+xp[ix] & -xp[ix + 1])
            slabs.append(c)
            if tally_mask[ir, ix]:
                tally_cells.append(c)
        reg = -cyl[ir + 1] & +xp[0] & -xp[-1]
        if cyl[ir] is not None:
            reg &= +cyl[ir]
        rings.append(openmc.Cell(fill=openmc.Universe(cells=slabs), region=reg))
    model = openmc.Model(geometry=openmc.Geometry(openmc.Universe(cells=rings)))
    model.materials = openmc.Materials([m for m in made if m is not None])
    return model, tally_cells


def remap(values: np.ndarray, r0, x0, r1, x1) -> np.ndarray:
    """Cell values [ir, ix, ...] on the r-z mesh (r0, x0) moved to the mesh (r1, x1), each new
    cell taking the volume-weighted mean of the old cells it overlaps (for volume fractions,
    the fractions of the new cell). Both meshes must cover the same box."""

    def overlap(a, b, radial):
        lo = np.maximum(a[:-1, None], b[None, :-1])
        hi = np.maximum(np.minimum(a[1:, None], b[None, 1:]), lo)
        return hi**2 - lo**2 if radial else hi - lo

    wr, wx = overlap(np.asarray(r0), np.asarray(r1), True), overlap(np.asarray(x0), x1, False)
    v1 = np.diff(np.asarray(r1) ** 2)[:, None] * np.diff(x1)[None, :]
    out = np.einsum("ia,jb,ij...->ab...", wr, wx, values)
    return out / v1.reshape(v1.shape + (1,) * (values.ndim - 2))
