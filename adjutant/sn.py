"""Discrete-ordinates (OpenSn) forward and adjoint solves on a Cartesian mesh.

Two halves, so that the OpenSn processes don't also need OpenMC:

* Preparation (numpy + OpenMC): ``mesh_nodes`` builds an ADVANTG-style mesh, ``material_ids``
  finds the material at each mesh cell centre, ``group_strengths`` collapses OpenMC sources to a
  group spectrum, ``upscatter_groups`` finds the groups that need an upscatter iteration, and
  ``write_void_xs`` writes a library for void cells.
* Solving (pyopensn, imported when called): ``make_mesh``, ``groupsets``, ``fixed_source_problem``,
  ``solve`` and ``volume_integrals``.

Conventions follow adjutant.mgxs: group 0 is the highest-energy group. A mesh cell takes the
material at its centre, so mesh planes should lie on the model's material boundaries.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

VOID = 0  # block id of void cells; other blocks use the OpenMC material id


def mesh_nodes(bounds: Sequence[float], intervals: Sequence[int]) -> np.ndarray:
    """Node coordinates from coarse bounds and the number of equal intervals between each pair.

    Same convention as ADVANTG's ``mesh_x`` / ``mesh_x_ints``.
    """
    if len(intervals) != len(bounds) - 1:
        raise ValueError("need one interval count per pair of bounds")
    pairs = zip(bounds[:-1], bounds[1:], intervals, strict=True)
    pieces = [np.linspace(a, b, n + 1)[:-1] for a, b, n in pairs]
    return np.concatenate([*pieces, [bounds[-1]]])


def cell_centres(nodes: np.ndarray) -> np.ndarray:
    return 0.5 * (nodes[1:] + nodes[:-1])


def material_ids(geometry, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Material id at each mesh cell centre, as an int array [ix, iy, iz]; ``VOID`` for void.

    ``geometry`` is an openmc.Geometry; ``x``, ``y``, ``z`` are node coordinates.
    """
    cx, cy, cz = cell_centres(x), cell_centres(y), cell_centres(z)
    ids = np.zeros((cx.size, cy.size, cz.size), dtype=np.int32)
    for i, px in enumerate(cx):
        for j, py in enumerate(cy):
            for k, pz in enumerate(cz):
                path = geometry.find((px, py, pz))
                if not path:
                    raise ValueError(f"mesh cell centre {(px, py, pz)} is outside the geometry")
                mat = path[-1].fill
                ids[i, j, k] = VOID if mat is None else mat.id
    return ids


def group_strengths(sources: Iterable, group_edges: Sequence[float]) -> np.ndarray:
    """Emission rate per group (sum of source strengths), highest-energy group first.

    ``sources`` are openmc.IndependentSource objects with Discrete, Uniform or histogram Tabular
    energy distributions; ``group_edges`` ascend, in eV. Emission outside the groups is an error.
    """
    edges = np.asarray(group_edges, dtype=float)
    total = np.zeros(edges.size - 1)
    for src in sources:
        e = src.energy
        name = type(e).__name__
        if name == "Discrete":
            x, p = np.asarray(e.x, float), np.asarray(e.p, float)
            per_group = np.histogram(x, bins=edges, weights=p)[0]
            outside = p.sum() - per_group.sum()
        elif name in ("Tabular", "Uniform"):
            if name == "Uniform":
                x, p = np.array([e.a, e.b]), np.array([1.0, 0.0])
            else:
                if e.interpolation != "histogram":
                    raise TypeError(f"only histogram Tabular energies, not {e.interpolation}")
                x, p = np.asarray(e.x, float), np.asarray(e.p, float)
            # Probability in each bin [x_i, x_i+1) is p_i * width; split bins across group edges.
            cdf = np.concatenate([[0.0], np.cumsum(p[:-1] * np.diff(x))])
            norm = cdf[-1]
            at_edges = np.interp(edges, x, cdf, left=0.0, right=norm)
            per_group = np.diff(at_edges) / norm
            outside = 1.0 - per_group.sum()
        else:
            raise TypeError(f"can't collapse a {name} energy distribution to groups")
        if abs(outside) > 1e-9 * max(1.0, abs(per_group.sum())):
            raise ValueError(f"source emits {outside:.3g} of its neutrons outside the groups")
        total += src.strength * per_group / per_group.sum()
    return total[::-1]


def upscatter_groups(mgxs_file: str | Path, names: Iterable[str], temperature: str = "294K"):
    """First group (highest energy) that any material scatters *up* into, or None.

    Groups from there down need an upscatter iteration; the faster ones can be solved one group
    at a time in order.
    """
    import h5py

    first = None
    with h5py.File(mgxs_file, "r") as f:
        for name in names:
            sd = f[name][temperature]["scatter_data"]
            g_min = sd["g_min"][()]  # lowest outgoing group (1-based) of each incoming group
            for g in range(g_min.size):
                # Upscatter: an outgoing group index below the incoming one.
                lo = int(g_min[g]) - 1
                if lo < g:
                    first = lo if first is None else min(first, lo)
    return first


def drop_upscatter(
    src: str | Path, dst: str | Path, names: Iterable[str], temperature: str = "294K"
) -> None:
    """Copy an OpenMC MGXS library with every upscatter entry of its scatter matrices zeroed.

    Like ADVANTG's ``disable_upscattering`` (with ``subtract_upscattering False``): upscattered
    neutrons are lost, so the total cross section is unchanged and the absorption OpenSn derives
    grows by the upscatter. Every group can then be solved once, from high to low energy.
    """
    import shutil

    import h5py

    shutil.copyfile(src, dst)
    with h5py.File(dst, "r+") as f:
        for name in names:
            sd = f[name][temperature]["scatter_data"]
            g_min, g_max = sd["g_min"][()], sd["g_max"][()]
            # Stored flat: for each incoming g, outgoing g_min..g_max (1-based), each with all
            # Legendre moments.
            data = sd["scatter_matrix"][()]
            n_mom = data.size // int((g_max - g_min + 1).sum())
            pos = 0
            for g in range(g_min.size):
                for gp in range(int(g_min[g]) - 1, int(g_max[g])):
                    if gp < g:
                        data[pos : pos + n_mom] = 0.0
                    pos += n_mom
            if pos != data.size:
                raise ValueError(f"{name}: unexpected scatter_matrix layout")
            sd["scatter_matrix"][...] = data


def write_void_xs(path: str | Path, num_groups: int) -> None:
    """An OpenSn text library with no interactions, for void cells."""
    lines = [f"NUM_GROUPS {num_groups}", "NUM_MOMENTS 1", "SIGMA_T_BEGIN"]
    lines += [f"{g} 0.0" for g in range(num_groups)]
    lines += ["SIGMA_T_END", "TRANSFER_MOMENTS_BEGIN", "M_GFROM_GTO_VAL 0 0 0 0.0"]
    lines += ["TRANSFER_MOMENTS_END"]
    Path(path).write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------
# OpenSn side


def kba_cuts(nodes: np.ndarray, parts: int) -> list[float]:
    """Interior node positions that split ``nodes``' cells into ``parts`` near-equal runs."""
    n = len(nodes) - 1
    return [float(nodes[round(i * n / parts)]) for i in range(1, parts)]


def kba_layout(ranks: int) -> tuple[int, int]:
    """The most nearly square (nx, ny) with nx * ny = ranks, nx >= ny."""
    ny = max(d for d in range(1, int(ranks**0.5) + 1) if ranks % d == 0)
    return ranks // ny, ny


def make_mesh(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    ids: np.ndarray,
    kba: tuple[int, int] | None = None,
):
    """An OpenSn orthogonal mesh with block ids from ``ids`` [ix, iy, iz] (see material_ids).

    ``kba=(nx, ny)`` partitions it in KBA columns, as Denovo does, instead of OpenSn's default
    (ParMETIS); nx * ny must equal the number of MPI ranks.
    """
    from pyopensn.mesh import KBAGraphPartitioner, OrthogonalMeshGenerator

    extra = {}
    if kba:
        nx, ny = kba
        extra["partitioner"] = KBAGraphPartitioner(
            nx=nx, ny=ny, nz=1, xcuts=kba_cuts(x, nx), ycuts=kba_cuts(y, ny)
        )
    mesh = OrthogonalMeshGenerator(node_sets=[list(x), list(y), list(z)], **extra).Execute()
    cx, cy, cz = cell_centres(x), cell_centres(y), cell_centres(z)

    def block(centroid, _old):
        i = int(np.abs(cx - centroid.x).argmin())
        j = int(np.abs(cy - centroid.y).argmin())
        k = int(np.abs(cz - centroid.z).argmin())
        return int(ids[i, j, k])

    mesh.SetBlockIDFromFunction(block)
    return mesh


def groupsets(
    num_groups: int,
    first_upscatter: int | None,
    quadrature,
    tol: float = 1e-8,
    gmres_restart: int = 10,
    block: int = 1,
    aggregation: str = "polar",
    thermal_block: int | None = None,
    thermal_wgdsa: bool = False,
) -> list[dict]:
    """Groupsets of ``block`` groups above ``first_upscatter`` (pure downscatter: solved in
    order), and one for the rest, which iterates on upscatter with within-group and two-grid
    DSA. Fast groups get no DSA: their within-group scattering is weak, and each DSA operator is
    a matrix the size of the mesh.

    Speed and memory pull against each other. A sweep costs about half as much per unknown
    with ``aggregation="polar"`` than with "single", and about half again with many groups per
    groupset (caribu, 12 ranks: 50 ns -> 14 ns per unknown for 1 -> 41 groups, single -> polar).
    But GMRES keeps ``gmres_restart`` + 1 vectors the size of a groupset's flux moments.
    """
    common = {
        "angular_quadrature": quadrature,
        "inner_linear_method": "petsc_gmres",
        "l_abs_tol": tol,
        "l_max_its": 500,
        "gmres_restart_interval": gmres_restart,
        "angle_aggregation_type": aggregation,
    }
    split = num_groups if first_upscatter is None else first_upscatter
    sets = [
        {"groups_from_to": (g, min(g + block, split) - 1), **common} for g in range(0, split, block)
    ]
    if split < num_groups:
        # Upscatter groups: one groupset with two-grid DSA, or (thermal_block) groupsets of that
        # many groups, each with two-grid DSA, coupled by Gauss-Seidel across groupsets. Memory
        # is dominated by groupset-sized copies of the flux moments (GMRES, sources), so it grows
        # with cells x groups in the groupset x moments: caribu's coarse mesh peaks at 12.9 GB at
        # P3 with one upscatter groupset, 9.3 GB with groupsets of 15 and 5.3 GB at P1. Splitting
        # saves less than it costs in outer iterations (groupsets of 8 run ~10x slower).
        step = thermal_block or num_groups - split
        for g in range(split, num_groups, step):
            last = min(g + step, num_groups) - 1
            sets.append(
                {
                    "groups_from_to": (g, last),
                    **common,
                    # Within-group DSA builds one diffusion matrix per group (~1 GB per rank
                    # per group on caribu's fine mesh); two-grid DSA alone is far cheaper.
                    "apply_wgdsa": thermal_wgdsa,
                    "apply_tgdsa": last > g,
                }
            )
    return sets


def fixed_source_problem(
    mesh,
    xs_by_block: dict[int, object],
    num_groups: int,
    sets: list[dict],
    volumetric_sources: list,
    adjoint: bool = False,
    verbose: bool = False,
    sweep_type: str = "AAH",
    save_angular_flux: bool = False,
):
    """A steady fixed-source DiscreteOrdinatesProblem with vacuum boundaries everywhere.

    ``save_angular_flux`` keeps the angular flux (cells x 8 x directions x groups doubles), which
    ``write_fluxes`` needs.
    """
    from pyopensn.solver import DiscreteOrdinatesProblem

    return DiscreteOrdinatesProblem(
        mesh=mesh,
        sweep_type=sweep_type,
        num_groups=num_groups,
        groupsets=sets,
        xs_map=[{"block_ids": [b], "xs": xs} for b, xs in xs_by_block.items()],
        volumetric_sources=volumetric_sources,
        options={
            "adjoint": adjoint,
            "verbose_inner_iterations": verbose,
            "verbose_outer_iterations": verbose,
            "save_angular_flux": save_angular_flux,
        },
    )


def solve(problem, max_ags_iterations: int = 200, tol: float = 1e-8) -> dict:
    """Solve and return OpenSn's balance table."""
    from pyopensn.solver import SteadyStateSourceSolver

    solver = SteadyStateSourceSolver(
        problem=problem,
        max_ags_iterations=max_ags_iterations,
        ags_tolerance=tol,
        ags_groupset_order="auto",  # high to low energy forward, low to high adjoint
    )
    solver.Initialize()
    solver.Execute()
    return solver.ComputeBalanceTable()


def volume_integrals(problem, logical_volume) -> np.ndarray:
    """Integral of each group's scalar flux over ``logical_volume``."""
    from pyopensn.fieldfunc import FieldFunctionInterpolationVolume

    out = []
    for ff in problem.GetScalarFluxFieldFunction():
        interp = FieldFunctionInterpolationVolume()
        interp.SetOperationType("sum")
        interp.SetLogicalVolume(logical_volume)
        interp.AddFieldFunction(ff)
        interp.Execute()
        out.append(interp.GetValue())
    return np.array(out)


def write_fluxes(problem, quadrature, prefix: str | Path) -> None:
    """Write this rank's angular fluxes and flux moments, for adjutant.dr.

    ``<prefix><rank>.h5`` is OpenSn's angular-flux file (needs ``save_angular_flux``): node
    coordinates, then per groupset the directions, weights and values (node > direction > group).
    ``<prefix>phi<rank>.npz`` holds the flux moments, local node > moment > group, and the
    Legendre order of each moment. An adjoint problem writes the physically oriented adjoint.
    """
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.rank
    problem.WriteAngularFluxes(str(prefix))
    phi = np.array(problem.GetPhiNewLocal(), dtype=float)
    ell = [h.ell for h in quadrature.GetMomentToHarmonicsIndexMap()]
    np.savez(f"{prefix}phi{rank}.npz", phi=phi, ell=np.array(ell))
