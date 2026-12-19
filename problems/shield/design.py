"""δR-guided design loop for the shield problem: lower the dose rate in the detector by changing
the material in the shield's cells, a fraction at a time (adjutant.design with --minimize, always
on here; see its docstring for the trust region, stopping rules and constraints).

Free cells: the shield cylinder (model.SHIELD), water at the start. Everything else (the source,
the void around, the detector) is fixed. Candidates: void and every material in
runs/mgxs/njoy.h5 (library.py). Solves run sn_rz.py with --ids --library --save-fluxes; the δR
map is adjutant.dr_rz.

Writes runs/design/<name>/ (see adjutant.design.run).

Usage: python design.py [--name NAME] [--ranks N] [--flux-dir DIR]
                        [the loop's options: python design.py --help]
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import model
import numpy as np
import sn_rz

from adjutant import dr_rz, rz, sn
from adjutant import materials as compendium
from adjutant.design import Problem, Settings, add_arguments, read_library, run

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
LIBRARY = RUNS / "mgxs" / "njoy.h5"


def solve(mode, ids_file, library, flux_dir, ranks, log) -> float:
    """Run sn_rz.py; return its dose rate estimate."""
    env = dict(os.environ, OMPI_MCA_hwloc_base_use_hwthreads_as_cpus="1")
    cmd = ["mpiexec", "-n", str(ranks), sys.executable, "-u", "sn_rz.py", mode]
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
    ap = argparse.ArgumentParser(description="δR-guided design loop for the shield problem")
    ap.add_argument("--name", default="rz")
    ap.add_argument("--ranks", type=int, default=12)
    ap.add_argument("--flux-dir", type=Path, default=Path.home() / "adjutant-scratch/shield")
    add_arguments(ap)
    args = ap.parse_args()
    args.minimize = True

    r, x, ids = sn_rz.mesh()
    # The r-z mesh as [ir, ix, 1], so the loop sees three axes.
    fixed = ~rz.in_box(r, x, model.SHIELD)[..., None]
    d_r, d_x = np.diff(r), np.diff(x)
    chord = (2 / (1 / d_r[:, None] + 1 / d_x[None, :]))[..., None]
    vol = (np.pi * np.diff(r**2)[:, None] * d_x[None, :])[..., None]
    centres = [
        c[..., None] for c in np.meshgrid(sn.cell_centres(r), sn.cell_centres(x), indexing="ij")
    ]
    groups = len(np.load(RUNS / "mgxs" / "njoy-response.npz")["dose"])
    flux_dir = args.flux_dir / args.name
    fwd, adj = flux_dir / "forward_", flux_dir / "adjoint_"

    def solve_problem(mode, ids_file, lib_file, log):
        return solve(mode, ids_file, lib_file, flux_dir, args.ranks, log)

    def dr_map(ids_, xs):
        sens = dr_rz.sensitivities(fwd, adj, args.ranks, r, x)
        return dr_rz.substitution_map(sens, ids_[..., 0], xs, problem.candidates)[..., None]

    candidates = sorted(read_library(LIBRARY, groups)[0])
    problem = Problem(
        start_ids=ids[..., None],
        library=LIBRARY,
        groups=groups,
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
