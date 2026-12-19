"""Forward or adjoint OpenSn r-z solve of the shield problem (adjutant.rz.solve).

The mesh has planes on every boundary of model.py's boxes, and about 2 cm cells in the shield
(15 r x 15 x of the 18 x 23 cells). The quadrature defaults to 48 x 96: the void between the shield
and the detector makes ray effects, and 16 x 32 is 13% low against OpenMC (48 x 96 and 64 x 128
agree to 0.4%). Source: model.py's Cf-252 cylinder. Response: the mean dose
rate in the detector (pSv/s), from runs/mgxs/njoy-response.npz (library.py). Writes
runs/sn/mesh.npz (nodes, the start material map [ir, ix], source and response) and prints the
estimate.

Usage: mpiexec -n N python sn_rz.py forward|adjoint [--polar P] [--azimuthal A] [--order L]
       [--tol T] [--ids FILE] [--library FILE] [--save-fluxes DIR]
"""

import argparse
from pathlib import Path

import model
import numpy as np
from mpi4py import MPI

from adjutant import rz, sn

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
LIBRARY = RUNS / "mgxs" / "njoy.h5"
MESH_R = ([0.0, 1.0, 5.0, 30.0, 35.0], [1, 2, 13, 2])
MESH_X = ([-5.0, -1.0, 1.0, 5.0, 35.0, 40.0, 45.0, 50.0], [1, 1, 2, 15, 2, 1, 1])


def mesh(refine: int = 1):
    """Nodes r, x and the start material map [ir, ix]: water in the shield, void elsewhere.
    ``refine`` multiplies every interval."""
    r = sn.mesh_nodes(MESH_R[0], [n * refine for n in MESH_R[1]])
    x = sn.mesh_nodes(MESH_X[0], [n * refine for n in MESH_X[1]])
    ids = np.where(rz.in_box(r, x, model.SHIELD), model.START, sn.VOID)
    return r, x, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["forward", "adjoint"])
    ap.add_argument("--polar", type=int, default=48)
    ap.add_argument("--azimuthal", type=int, default=96)
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--ids", type=Path, help="material map [ir, ix] (.npy) instead of the start")
    ap.add_argument("--library", type=Path, default=LIBRARY)
    ap.add_argument("--refine", type=int, default=1, help="multiply every mesh interval by K")
    ap.add_argument("--tag", default="", help="library tag (library.py --tag): njoy<T>.h5")
    ap.add_argument("--save-fluxes", type=Path, metavar="DIR")
    args = ap.parse_args()

    r, x, start = mesh(args.refine)
    if args.tag:
        args.library = RUNS / "mgxs" / f"njoy{args.tag}.h5"
    ids = np.load(args.ids).reshape(start.shape) if args.ids else start
    rsp = np.load(RUNS / "mgxs" / f"njoy{args.tag}-response.npz")
    source_density = model.STRENGTH * rsp["spectrum"] / rz.volume(model.SOURCE)
    response = rsp["dose"] / rz.volume(model.DETECTOR)
    res = rz.solve(
        args.mode,
        r,
        x,
        ids,
        args.library,
        model.SOURCE,
        source_density,
        model.DETECTOR,
        response,
        RUNS / "mgxs" / f"void{args.tag}.xs",
        polar=args.polar,
        azimuthal=args.azimuthal,
        order=args.order,
        tol=args.tol,
        save_fluxes=args.save_fluxes,
    )
    if MPI.COMM_WORLD.rank == 0:
        (RUNS / "sn").mkdir(parents=True, exist_ok=True)
        if args.refine == 1 and not args.tag and not args.ids:
            np.savez(
                RUNS / "sn" / "mesh.npz",
                r=r,
                x=x,
                ids=start,
                source=np.array(model.SOURCE),
                detector=np.array(model.DETECTOR),
                source_density=source_density,
                response=response,
            )
        np.savez(
            RUNS / "sn" / f"{args.mode}.npz", **{k: v for k, v in res.items() if k != "balance"}
        )
        print(
            f"\n{args.mode}: {ids.size} cells ({len(r) - 1} r x {len(x) - 1} x), "
            f"{len(response)} groups, {args.polar}x{args.azimuthal} quadrature, P{args.order}, "
            f"{res['groupsets']} groupsets, {MPI.COMM_WORLD.size} ranks: "
            f"setup {res['t_setup']:.1f} s, solve {res['t_solve']:.1f} s"
        )
        print("balance: " + ", ".join(f"{k} {v:.5g}" for k, v in res["balance"].items()))
        print(f"dose rate estimate: {res['estimate']:.5e} pSv/s")


if __name__ == "__main__":
    main()
