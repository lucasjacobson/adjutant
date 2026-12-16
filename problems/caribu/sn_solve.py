"""Forward or adjoint OpenSn solve of caribu, from runs/sn/prep.npz (see sn_prep.py).

Each mode prints its own estimate of the response (U-235 fission rate density in the target):
  forward  sum_g response_g * integral over target of phi_g
  adjoint  sum_g source_density_g * integral over source region of phi+_g
and writes runs/sn/<mode>.npz with the group flux integrals over both regions, so the two
estimates can be compared (they should agree to the solver tolerance).

Usage: mpiexec -n N python sn_solve.py forward|adjoint [--polar P] [--azimuthal A] [--order L]
"""

import argparse
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI
from pyopensn.aquad import GLCProductQuadrature3DXYZ
from pyopensn.logvol import RPPLogicalVolume
from pyopensn.source import VolumetricSource
from pyopensn.xs import MultiGroupXS

from adjutant import sn

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
RANK = MPI.COMM_WORLD.rank


def box(b):
    return RPPLogicalVolume(xmin=b[0], xmax=b[1], ymin=b[2], ymax=b[3], zmin=b[4], zmax=b[5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["forward", "adjoint"])
    ap.add_argument("--polar", type=int, default=8, help="polar angles over the whole sphere")
    ap.add_argument("--azimuthal", type=int, default=16, help="azimuthal angles")
    ap.add_argument("--order", type=int, default=1, help="scattering (P_N) order")
    ap.add_argument("--tol", type=float, default=1e-7)
    ap.add_argument("--aggregation", default="single", choices=["single", "polar", "azimuthal"])
    ap.add_argument("--one-groupset", action="store_true", help="all groups in one groupset")
    ap.add_argument("--no-dsa", action="store_true", help="no diffusion acceleration")
    ap.add_argument(
        "--no-upscatter",
        action="store_true",
        help="library with upscatter dropped (runs/sn/mgxs_noup.h5), as ADVANTG does",
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    p = np.load(RUNS / "sn" / "prep.npz")
    num_groups = len(p["source_rate"])
    library = RUNS / "sn" / "mgxs_noup.h5" if args.no_upscatter else RUNS / "mgxs" / "mgxs.h5"
    xs = {}
    for name in p["names"]:
        xs[int(name[1:])] = MultiGroupXS()
        xs[int(name[1:])].LoadFromOpenMC(str(library), str(name), 294.0)
    xs[sn.VOID] = MultiGroupXS()
    xs[sn.VOID].LoadFromOpenSn(str(RUNS / "sn" / "void.xs"))

    mesh = sn.make_mesh(p["x"], p["y"], p["z"], p["ids"])
    quad = GLCProductQuadrature3DXYZ(
        n_polar=args.polar, n_azimuthal=args.azimuthal, scattering_order=args.order
    )
    first_up = int(p["first_upscatter"])
    if args.no_upscatter:
        first_up = -1
    first_up = 0 if args.one_groupset else first_up
    sets = sn.groupsets(num_groups, None if first_up < 0 else first_up, quad, tol=args.tol)
    for s in sets:
        s["angle_aggregation_type"] = args.aggregation
        if args.no_dsa:
            s["apply_wgdsa"] = s["apply_tgdsa"] = False

    src_lv, tgt_lv = box(p["source_box"]), box(p["target_box"])
    adjoint = args.mode == "adjoint"
    if adjoint:
        source = VolumetricSource(logical_volume=tgt_lv, group_strength=list(p["response"]))
    else:
        source = VolumetricSource(logical_volume=src_lv, group_strength=list(p["source_density"]))
    problem = sn.fixed_source_problem(
        mesh, xs, num_groups, sets, [source], adjoint=adjoint, verbose=args.verbose
    )
    balance = sn.solve(problem, tol=args.tol)
    at_src = sn.volume_integrals(problem, src_lv)
    at_tgt = sn.volume_integrals(problem, tgt_lv)

    if adjoint:
        estimate = float(np.dot(p["source_density"], at_src))
    else:
        estimate = float(np.dot(p["response"], at_tgt))
    if RANK == 0:
        tag = "-noup" if args.no_upscatter else ""
        out = RUNS / "sn" / f"{args.mode}{tag}.npz"
        np.savez(out, at_source=at_src, at_target=at_tgt, **vars(args))
        n_dir = args.polar * args.azimuthal
        print(
            f"\n{args.mode}: {num_groups} groups, {n_dir} directions, P{args.order}, "
            f"{len(sets)} groupsets, {MPI.COMM_WORLD.size} ranks, {time.time() - t0:.0f} s"
        )
        print("balance: " + ", ".join(f"{k} {v:.5g}" for k, v in balance.items()))
        print(f"U-235 fission rate density estimate: {estimate:.5e} /cm3-s")


if __name__ == "__main__":
    main()
