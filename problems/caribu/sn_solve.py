"""Forward or adjoint OpenSn solve of caribu, from runs/sn/prep.npz (see sn_prep.py).

Each mode prints its own estimate of the response (U-235 fission rate density in the target):
  forward  sum_g response_g * integral over target of phi_g
  adjoint  sum_g source_density_g * integral over source region of phi+_g
and writes runs/sn/<mode>.npz with the group flux integrals over both regions, so the two
estimates can be compared (they should agree to the solver tolerance).

Usage: mpiexec -n N python sn_solve.py forward|adjoint [--polar P] [--azimuthal A] [--order L]

The defaults are the settings that worked best on caribu (12 ranks, 28 GB): PADVANTG's mesh
coarsened by 2, P3, 128 directions, a KBA partition, fast groups in groupsets of 4 swept with
polar angle aggregation, the upscatter groups in one groupset with two-grid DSA only, and a
tolerance of 1e-4. The forward solve takes about 95 s and 13 GB and is 1.7% below OpenMC; at
1e-3, as ADVANTG runs Denovo, 85 s with the same answer to 0.1%.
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
    ap.add_argument("--order", type=int, default=3, help="scattering (P_N) order")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--aggregation", default="polar", choices=["single", "polar", "azimuthal"])
    ap.add_argument("--block", type=int, default=4, help="groups per downscatter groupset")
    ap.add_argument("--wgdsa", action="store_true", help="upscatter groups: within-group DSA too")
    ap.add_argument(
        "--thermal-block",
        type=int,
        default=None,
        help="split the upscatter groups into groupsets of this many (default: one groupset)",
    )
    ap.add_argument("--one-groupset", action="store_true", help="all groups in one groupset")
    ap.add_argument("--no-dsa", action="store_true", help="no diffusion acceleration")
    ap.add_argument(
        "--no-upscatter",
        action="store_true",
        help="library with upscatter dropped (runs/sn/mgxs_noup.h5), as ADVANTG does",
    )
    ap.add_argument(
        "--ids",
        type=Path,
        help="material map to solve instead of prep's (.npy, the mesh's shape; 0 is void)",
    )
    ap.add_argument(
        "--library",
        type=Path,
        help="OpenMC-format MGXS library to use instead of the one sn_prep.py recorded",
    )
    ap.add_argument(
        "--gmres-restart", type=int, default=10, help="Krylov vectors kept per groupset"
    )
    ap.add_argument(
        "--kba",
        type=int,
        nargs=2,
        metavar=("NX", "NY"),
        help="KBA partition, NX*NY = ranks (default: the most nearly square one)",
    )
    ap.add_argument("--sweep-type", default="AAH", choices=["AAH", "CBC"])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument(
        "--save-fluxes",
        metavar="DIR",
        help="write angular fluxes and flux moments to DIR/<mode>_<rank> files, for dr_map.py",
    )
    ap.add_argument(
        "--substitute",
        nargs=7,
        metavar=("MAT", "XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="fill the cells whose centres lie in the box with material MAT (0 = void)",
    )
    ap.add_argument(
        "--density",
        type=float,
        default=1.0,
        help="scale the substituted material's cross sections by this factor",
    )
    ap.add_argument(
        "--prep", default="prep-c2", help="inputs runs/sn/<PREP>.npz (prep = PADVANTG mesh)"
    )
    ap.add_argument(
        "--bench",
        type=int,
        default=0,
        metavar="K",
        help="timing only: groupsets of K groups, one sweep each, then exit",
    )
    args = ap.parse_args()
    t0 = time.time()

    p = np.load(RUNS / "sn" / f"{args.prep}.npz")
    num_groups = len(p["source_rate"])
    prepared = HERE / str(p["library"]) if "library" in p else RUNS / "mgxs" / "mgxs.h5"
    library = RUNS / "sn" / "mgxs_noup.h5" if args.no_upscatter else prepared
    if args.library:
        library = args.library
    base_ids = np.load(args.ids) if args.ids else p["ids"]
    if base_ids.shape != p["ids"].shape:
        raise SystemExit(f"--ids has shape {base_ids.shape}, the mesh {p['ids'].shape}")
    names = [f"m{i}" for i in np.unique(base_ids) if i != sn.VOID]
    xs = {}
    for name in names:
        xs[int(name[1:])] = MultiGroupXS()
        xs[int(name[1:])].LoadFromOpenMC(str(library), str(name), 294.0)
    xs[sn.VOID] = MultiGroupXS()
    xs[sn.VOID].LoadFromOpenSn(str(RUNS / "sn" / "void.xs"))

    args.kba = args.kba or sn.kba_layout(MPI.COMM_WORLD.size)
    ids = base_ids.copy()
    if args.substitute:
        mat, b = int(args.substitute[0]), [float(v) for v in args.substitute[1:]]
        inside = [
            (c > lo) & (c < hi)
            for c, lo, hi in zip(
                (sn.cell_centres(p[a]) for a in "xyz"), b[0::2], b[1::2], strict=True
            )
        ]
        sel = np.ix_(*inside)
        if RANK == 0:
            print(f"substituting m{mat} in {ids[sel].size} cells (was {np.unique(ids[sel])})")
        if mat != sn.VOID and mat not in xs:
            raise SystemExit(f"m{mat} is not in the library")
        if args.density != 1.0:
            scaled = 1000 + mat  # a block id of its own
            xs[scaled] = MultiGroupXS()
            xs[scaled].LoadFromOpenMC(str(library), f"m{mat}", 294.0)
            xs[scaled].Scale(args.density)
            mat = scaled
        ids[sel] = mat
    mesh = sn.make_mesh(p["x"], p["y"], p["z"], ids, kba=args.kba)
    quad = GLCProductQuadrature3DXYZ(
        n_polar=args.polar, n_azimuthal=args.azimuthal, scattering_order=args.order
    )
    first_up = int(p["first_upscatter"])
    if args.library or args.ids:
        up = sn.upscatter_groups(library, names)
        first_up = -1 if up is None else up
        if RANK == 0:
            print(f"library {library}: upscatter from group {first_up}")
    if args.no_upscatter:
        first_up = -1
    first_up = 0 if args.one_groupset else first_up
    sets = sn.groupsets(
        num_groups,
        None if first_up < 0 else first_up,
        quad,
        tol=args.tol,
        block=args.block,
        thermal_block=args.thermal_block,
        thermal_wgdsa=args.wgdsa,
        gmres_restart=args.gmres_restart,
    )
    if args.bench:
        k = args.bench
        sets = [
            {
                "groups_from_to": (g, min(g + k, num_groups) - 1),
                "angular_quadrature": quad,
                "inner_linear_method": "petsc_richardson",
                "l_max_its": 1,
            }
            for g in range(0, num_groups, k)
        ]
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
        mesh,
        xs,
        num_groups,
        sets,
        [source],
        adjoint=adjoint,
        verbose=args.verbose,
        sweep_type=args.sweep_type,
        save_angular_flux=bool(args.save_fluxes),
    )
    t_setup = time.time() - t0
    if args.bench:
        t1 = time.time()
        sn.solve(problem, max_ags_iterations=1, tol=args.tol)
        if RANK == 0:
            # 8 PWLD nodes per hexahedral cell, per direction, per group
            n_unknowns = p["ids"].size * 8 * args.polar * args.azimuthal
            dt = time.time() - t1
            print(
                f"\nBENCH ranks={MPI.COMM_WORLD.size} groups/set={args.bench} "
                f"agg={args.aggregation} kba={args.kba} sweep={args.sweep_type} P{args.order} "
                f"dirs={args.polar * args.azimuthal}: "
                f"setup {t_setup:.1f} s, one sweep of all {num_groups} groups {dt:.2f} s, "
                f"{dt / (n_unknowns * num_groups) * 1e9:.2f} ns per unknown"
            )
        return
    balance = sn.solve(problem, tol=args.tol)
    at_src = sn.volume_integrals(problem, src_lv)
    at_tgt = sn.volume_integrals(problem, tgt_lv)
    if args.save_fluxes:
        out_dir = Path(args.save_fluxes)
        out_dir.mkdir(parents=True, exist_ok=True)
        sn.write_fluxes(problem, quad, out_dir / f"{args.mode}_")

    if adjoint:
        estimate = float(np.dot(p["source_density"], at_src))
    else:
        estimate = float(np.dot(p["response"], at_tgt))
    if RANK == 0:
        tag = ("-noup" if args.no_upscatter else "") + args.prep.removeprefix("prep")
        if args.substitute:
            tag += "-sub"
        if args.ids:
            tag += "-ids"
        out = RUNS / "sn" / f"{args.mode}{tag}.npz"
        np.savez(out, at_source=at_src, at_target=at_tgt, **vars(args))
        n_dir = args.polar * args.azimuthal
        print(
            f"\n{args.mode}: {p['ids'].size} cells, {num_groups} groups, {n_dir} directions, "
            f"P{args.order}, {len(sets)} groupsets, {MPI.COMM_WORLD.size} ranks, "
            f"{time.time() - t0:.0f} s"
        )
        print("balance: " + ", ".join(f"{k} {v:.5g}" for k, v in balance.items()))
        print(f"U-235 fission rate density estimate: {estimate:.5e} /cm3-s")


if __name__ == "__main__":
    main()
