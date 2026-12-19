"""δR-guided design loop for caribu: raise the U-235 fission rate by changing the material in
cells of the Sn mesh, a fraction at a time. The loop itself, its trust region, stopping rules and
constraints are adjutant.design (see its docstring); this script defines the caribu problem.

Free cells: everything but the source and target cells and the beam tube with its aluminium wall
(x < 1.05 cm, |y|, |z| < 3.3 cm in 3D; r < the tube wall's radius in r-z), which the deuteron
beam needs. Candidates: void and every material in runs/mgxs/njoy.h5 (library.py). Solves run
sn_solve.py (3D) or sn_rz.py (--geometry rz) with --ids --library --save-fluxes; the δR map is
adjutant.dr or adjutant.dr_rz.

Writes runs/design/<name>/ (see adjutant.design.run). Runs made before the adaptive trust region,
such as runs/design/loop, cannot be resumed.

Usage: python design.py [--name NAME] [--geometry xyz|rz] [--ranks N] [--flux-dir DIR]
                        [the loop's options: python design.py --help]
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from adjutant import dr, dr_rz, sn
from adjutant.design import (  # noqa: F401  (re-exported for buildable.py, parametric.py)
    MIXTURE_IDS,
    Problem,
    Settings,
    add_arguments,
    masses,
    materials,
    propose,
    read_library,
    run,
)

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
LIBRARY = RUNS / "mgxs" / "njoy.h5"
FROZEN_BOXES = [(-20.0, 1.05, -3.3, 3.3, -3.3, 3.3)]  # beam tube and its wall


def in_box(p, box) -> np.ndarray:
    masks = [
        (sn.cell_centres(p[a]) > lo) & (sn.cell_centres(p[a]) < hi)
        for a, lo, hi in zip("xyz", box[0::2], box[1::2], strict=True)
    ]
    return masks[0][:, None, None] & masks[1][None, :, None] & masks[2][None, None, :]


def rz_cells(p):
    """Frozen cells and mean chords of the r-z mesh ([ir, ix, 1]): the source and target, and
    the beam tube with its side wall (r < tube wall radius, x < 1.05), as in 3D."""
    import model as caribu

    cr, cx = sn.cell_centres(p["r"]), sn.cell_centres(p["x"])

    def ring(r1, x0, x1):
        return (cr < r1)[:, None] & ((cx > x0) & (cx < x1))[None, :]

    fixed = ring(1.0, 0.55, 1.05) | ring(caribu.R_TARGET, 7.4, 7.9)
    fixed |= ring(caribu.R_TUBE_WALL, -20.0, 1.05)
    d_r, d_x = np.diff(p["r"]), np.diff(p["x"])
    chord = 2 / (1 / d_r[:, None] + 1 / d_x[None, :])
    return fixed[..., None], chord[..., None]


def solve(mode, ids_file, library, flux_dir, ranks, log, script="sn_solve.py") -> float:
    """Run sn_solve.py (or sn_rz.py); return its response estimate."""
    env = dict(os.environ, OMPI_MCA_hwloc_base_use_hwthreads_as_cpus="1")
    cmd = ["mpiexec", "-n", str(ranks), sys.executable, "-u", script, mode]
    cmd += ["--ids", str(ids_file), "--library", str(library), "--save-fluxes", str(flux_dir)]
    t0 = time.time()
    with open(log, "w") as f:
        proc = subprocess.run(cmd, cwd=HERE, env=env, stdout=f, stderr=subprocess.STDOUT)
    m = re.search(r"estimate: ([0-9.eE+-]+)", Path(log).read_text())
    if proc.returncode != 0 or not m:
        raise RuntimeError(f"{mode} solve failed; see {log}")
    value = float(m.group(1))
    print(f"  {mode}: R = {value:.5e} ({time.time() - t0:.0f} s)", flush=True)
    return value


def main():
    ap = argparse.ArgumentParser(description="δR-guided design loop for caribu")
    ap.add_argument("--name", default="adaptive")
    ap.add_argument(
        "--geometry",
        choices=["xyz", "rz"],
        default="xyz",
        help="rz: the cylindrical caribu on sn_rz.py's mesh (runs/sn/rz/mesh-r1.npz)",
    )
    ap.add_argument("--prep", default="prep-c2")
    ap.add_argument("--ranks", type=int, default=12)
    ap.add_argument("--flux-dir", type=Path, default=Path.home() / "adjutant-scratch/design")
    ap.add_argument(
        "--library",
        type=Path,
        default=LIBRARY,
        help="multigroup library; its materials are the candidates (library.py)",
    )
    add_arguments(ap)
    args = ap.parse_args()

    import materials as compendium

    rz = args.geometry == "rz"
    p = np.load(RUNS / "sn" / f"{args.prep}.npz")
    if rz:
        m = np.load(RUNS / "sn" / "rz" / "mesh-r1.npz")
        # The r-z mesh as [ir, ix, 1], so the loop sees three axes.
        p = {"ids": m["ids"][..., None], "r": m["r"], "x": m["x"], "source_rate": p["source_rate"]}
        fixed, chord = rz_cells(p)
        vol = (np.pi * np.diff(p["r"] ** 2)[:, None] * np.diff(p["x"])[None, :])[..., None]
        axes = "rx"
    else:
        fixed = in_box(p, p["source_box"]) | in_box(p, p["target_box"])
        for box in FROZEN_BOXES:
            fixed |= in_box(p, box)
        dx, dy, dz = (np.diff(p[a]) for a in "xyz")
        chord = 2 / (1 / dx[:, None, None] + 1 / dy[None, :, None] + 1 / dz[None, None, :])
        vol = np.einsum("i,j,k->ijk", dx, dy, dz)
        axes = "xyz"
    centres = np.meshgrid(*(sn.cell_centres(p[a]) for a in axes), indexing="ij")
    if rz:
        centres = [c[..., None] for c in centres]
    script = "sn_rz.py" if rz else "sn_solve.py"
    flux_dir = args.flux_dir / args.name
    fwd, adj = flux_dir / "forward_", flux_dir / "adjoint_"

    def solve_problem(mode, ids_file, lib_file, log):
        return solve(mode, ids_file, lib_file, flux_dir, args.ranks, log, script)

    def dr_map(ids, xs):
        cands = problem.candidates
        if rz:
            sens = dr_rz.sensitivities(fwd, adj, args.ranks, p["r"], p["x"])
            return dr_rz.substitution_map(sens, ids[..., 0], xs, cands)[..., None]
        sens = dr.sensitivities(fwd, adj, args.ranks, p["x"], p["y"], p["z"])
        return dr.substitution_map(sens, ids, xs, cands)  # [candidate, ix, iy, iz]

    candidates = sorted(read_library(args.library, len(p["source_rate"]))[0])
    problem = Problem(
        start_ids=p["ids"],
        library=args.library,
        groups=len(p["source_rate"]),
        fixed=fixed,
        chord=chord,
        vol=vol,
        centres=centres,
        density={c: compendium.material(c).density for c in candidates if c != sn.VOID},
        solve=solve_problem,
        dr_map=dr_map,
    )
    run(problem, Settings.from_args(args), RUNS / "design" / args.name)


if __name__ == "__main__":
    main()
