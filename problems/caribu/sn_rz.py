"""Forward or adjoint OpenSn r-z solve of the cylindrical caribu (model.py --cylindrical).

The mesh is (r, x): x is the beam axis and keeps PADVANTG's axial planes (sn_prep.MESH_X); r has a
plane on every radius of the model. The source is the isotropic beam spot (r < 1 cm, 0.55 < x <
1.05) with beam-target's spectrum, the response the U-235 fission rate density in the target, as
in sn_prep.py. Cross sections: the shielded NJOY library (runs/mgxs/njoy.h5, library.py).

OpenSn rejects adjoint mode in curvilinear geometry, so the adjoint is solved as a forward problem
with each material's scattering matrix transposed and the groups in reverse order, the response as
its source. Its flux is the adjoint flux with directions reversed (psi+_g(r, W) = psi~_{G-1-g}(r,
-W)), which leaves scalar fluxes unchanged.

    forward  R = sum_g response_g x integral over target of phi_g
    adjoint  R = sum_g source_density_g x integral over source of phi+_g

Usage: mpiexec -n N python sn_rz.py forward|adjoint [--polar P] [--azimuthal A] [--order L]
       [--refine K] [--tol T]
"""

import argparse
import math
import time
from pathlib import Path

import design
import model as caribu
import numpy as np
import sn_prep
from mpi4py import MPI
from pyopensn.aquad import GLCProductQuadrature2DRZ
from pyopensn.logvol import RPPLogicalVolume
from pyopensn.mesh import OrthogonalMeshGenerator
from pyopensn.solver import DiscreteOrdinatesCurvilinearProblem, SteadyStateSourceSolver
from pyopensn.source import VolumetricSource
from pyopensn.xs import MultiGroupXS

from adjutant import sn, xslib

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OUT = RUNS / "sn" / "rz"
LIBRARY = RUNS / "mgxs" / "njoy.h5"
RANK = MPI.COMM_WORLD.rank

SPOT_R = 1.0  # beam radius
SOURCE = (0.0, SPOT_R, 0.55, 1.05)  # rmin, rmax, xmin, xmax
TARGET = (0.0, caribu.R_TARGET, 7.4, 7.9)
# Radial planes and intervals between them.
MESH_R = (
    [
        0.0,
        SPOT_R,
        caribu.R_TUBE,
        caribu.R_TUBE_WALL,
        caribu.R_TARGET,
        caribu.R_OPENING,
        caribu.R_MODERATOR,
        caribu.R_WORLD,
    ],
    [2, 3, 1, 3, 4, 6, 8],
)


def region(b):
    return RPPLogicalVolume(xmin=b[0], xmax=b[1], ymin=b[2], ymax=b[3], infz=True)


def volume(b):
    return math.pi * (b[1] ** 2 - b[0] ** 2) * (b[3] - b[2])


def adjoint_library(path, ids, groups):
    """Write the materials ``ids`` with scattering transposed and groups reversed."""
    pure, order = design.read_library(LIBRARY, groups)
    out = {}
    for i in ids:
        if i == sn.VOID:
            continue
        x = pure[i]
        s = x["scatter"]  # [ℓ][from][to]
        out[f"m{i}"] = {
            "total": x["total"][::-1].copy(),
            "absorption": x["absorption"][::-1].copy(),
            # adjoint from g' to g = forward from g to g': transpose, then reverse both
            "scatter": s.transpose(0, 2, 1)[:, ::-1, ::-1].copy(),
        }
    import h5py

    with h5py.File(LIBRARY, "r") as f:
        edges = f.attrs["group structure"][()]
    xslib.write_openmc(path, out, edges, order)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["forward", "adjoint"])
    ap.add_argument("--polar", type=int, default=16)
    ap.add_argument("--azimuthal", type=int, default=32)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--refine", type=int, default=1, help="multiply every mesh interval by K")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--no-tgdsa", action="store_true")
    ap.add_argument("--prep", default="prep-c2", help="runs/sn/<PREP>.npz for spectra and response")
    args = ap.parse_args()
    t0 = time.time()

    p = np.load(RUNS / "sn" / f"{args.prep}.npz")
    groups = len(p["source_rate"])
    first_up = int(p["first_upscatter"])
    k = args.refine
    x = sn.mesh_nodes(sn_prep.MESH_X[0], [n * k for n in sn_prep.MESH_X[1]])
    r = sn.mesh_nodes(MESH_R[0], [n * k for n in MESH_R[1]])
    geom = caribu.geometry_rz()
    ids = sn.material_ids(geom, x, r, np.array([-1e-3, 1e-3]))[:, :, 0].T  # [ir, ix]
    cr, cx = sn.cell_centres(r), sn.cell_centres(x)
    mesh = OrthogonalMeshGenerator(node_sets=[list(r), list(x)], coord_sys="cylindrical").Execute()
    mesh.SetBlockIDFromFunction(
        lambda c, _old: int(ids[np.abs(cr - c.x).argmin(), np.abs(cx - c.y).argmin()])
    )

    adjoint = args.mode == "adjoint"
    library = LIBRARY
    used = [int(i) for i in np.unique(ids)]
    if adjoint:
        OUT.mkdir(parents=True, exist_ok=True)
        library = OUT / "njoy-adjoint.h5"
        if RANK == 0:
            adjoint_library(library, used, groups)
        MPI.COMM_WORLD.Barrier()
    xs = {}
    for i in used:
        xs[i] = MultiGroupXS()
        if i == sn.VOID:
            xs[i].LoadFromOpenSn(str(RUNS / "sn" / "void.xs"))
        else:
            xs[i].LoadFromOpenMC(str(library), f"m{i}", 294.0)

    source_density = p["source_rate"] / volume(SOURCE)
    response = caribu.u235_atom_density() * np.load(RUNS / "mgxs" / "njoy-response.npz")["sigma"]
    response = response / volume(TARGET)
    quad = GLCProductQuadrature2DRZ(
        n_polar=args.polar, n_azimuthal=args.azimuthal, scattering_order=args.order
    )
    common = {
        "angular_quadrature": quad,
        "angle_aggregation_type": "azimuthal",
        "inner_linear_method": "petsc_gmres",
        "l_abs_tol": args.tol,
        "l_max_its": 500,
        "gmres_restart_interval": 10,
    }
    # The thermal block couples by upscatter (forward) or downscatter (reversed adjoint).
    thermal = (first_up, groups - 1) if not adjoint else (0, groups - 1 - first_up)
    fast = range(0, first_up) if not adjoint else range(groups - first_up, groups)
    sets = [{"groups_from_to": (g, g), **common} for g in fast]
    sets.append({"groups_from_to": thermal, **common, "apply_tgdsa": not args.no_tgdsa})
    sets.sort(key=lambda s: s["groups_from_to"][0])

    if adjoint:
        strength = list(response[::-1])
        src = VolumetricSource(logical_volume=region(TARGET), group_strength=strength)
    else:
        src = VolumetricSource(logical_volume=region(SOURCE), group_strength=list(source_density))
    problem = DiscreteOrdinatesCurvilinearProblem(
        mesh=mesh,
        num_groups=groups,
        groupsets=sets,
        xs_map=[{"block_ids": [i], "xs": x_} for i, x_ in xs.items()],
        volumetric_sources=[src],
        boundary_conditions=[
            {"name": "rmin", "type": "reflecting"},
            {"name": "rmax", "type": "vacuum"},
            {"name": "zmin", "type": "vacuum"},
            {"name": "zmax", "type": "vacuum"},
        ],
    )
    t_setup = time.time() - t0
    solver = SteadyStateSourceSolver(
        problem=problem, max_ags_iterations=200, ags_tolerance=args.tol, ags_groupset_order="auto"
    )
    solver.Initialize()
    solver.Execute()
    t_solve = time.time() - t0 - t_setup
    balance = solver.ComputeBalanceTable()
    at_src = sn.volume_integrals(problem, region(SOURCE))
    at_tgt = sn.volume_integrals(problem, region(TARGET))
    if adjoint:
        estimate = float(np.dot(source_density, at_src[::-1]))
    else:
        estimate = float(np.dot(response, at_tgt))
    if RANK == 0:
        OUT.mkdir(parents=True, exist_ok=True)
        tag = f"{args.mode}-p{args.polar}a{args.azimuthal}P{args.order}r{k}"
        np.savez(OUT / f"{tag}.npz", at_source=at_src, at_target=at_tgt, estimate=estimate)
        print(
            f"\n{args.mode}: {ids.size} cells ({len(cr)} r x {len(cx)} x), {groups} groups, "
            f"{args.polar}x{args.azimuthal} quadrature, P{args.order}, {len(sets)} groupsets, "
            f"{MPI.COMM_WORLD.size} ranks: setup {t_setup:.1f} s, solve {t_solve:.1f} s"
        )
        print("balance: " + ", ".join(f"{k_} {v:.5g}" for k_, v in balance.items()))
        print(f"source rate {p['source_rate'].sum():.5g} /s")
        print(f"U-235 fission rate density estimate: {estimate:.5e} /cm3-s")


if __name__ == "__main__":
    main()
