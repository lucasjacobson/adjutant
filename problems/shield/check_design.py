"""OpenMC check of shield designs from the design loop: the ring model of an iteration's mixtures
(adjutant.rz.ring_model on sn_rz.py's mesh), model.py's source, and the dose tally in the
detector's cells. Writes runs/design/<name>/openmc-<iteration>/ and openmc-check.json.

Usage: python check_design.py [--name NAME] --iteration N [--iteration M ...] [--particles P]
       [--batches B]
"""

import argparse
import json
from pathlib import Path

import model
import numpy as np
import openmc
import sn_rz

from adjutant import rz
from adjutant.design import read_library

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rz")
    ap.add_argument("--iteration", type=int, action="append", required=True)
    ap.add_argument("--particles", type=int, default=1_000_000)
    ap.add_argument("--batches", type=int, default=100)
    args = ap.parse_args()

    out = RUNS / "design" / args.name
    r, x, _ = sn_rz.mesh()
    groups = len(np.load(RUNS / "mgxs" / "njoy-response.npz")["dose"])
    saved = RUNS / "design" / args.name / "candidates.json"
    candidates = (
        json.loads(saved.read_text())
        if saved.exists()
        else sorted(read_library(RUNS / "mgxs" / "njoy.h5", groups)[0])
    )
    detector = rz.in_box(r, x, model.DETECTOR)
    source = rz.in_box(r, x, model.SOURCE)
    hist = {h["iteration"]: h for h in json.loads((out / "history.json").read_text())}
    results_file = out / "openmc-check.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    for it in args.iteration:
        frac = np.load(out / f"iter-{it:02d}-frac.npy")[:, :, 0]
        m, cells = rz.ring_model(r, x, frac, candidates, detector | source)
        both = np.argwhere(detector | source)
        det_cells = [c for c, (ir, ix) in zip(cells, both, strict=True) if detector[ir, ix]]
        src_cells = [c for c, (ir, ix) in zip(cells, both, strict=True) if source[ir, ix]]
        m.settings = model.settings(args.particles, args.batches, src_cells)
        m.tallies = openmc.Tallies([model.dose_tally(det_cells)])
        run_dir = out / f"openmc-{it:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        dose, std = model.dose_rate(m.run(cwd=run_dir))
        sn = hist[it]["response"]
        results[str(it)] = {"openmc": dose, "std": std, "sn": sn}
        results_file.write_text(json.dumps(results, indent=1))
        print(
            f"iteration {it}: OpenMC {dose:.5e} +/- {std / dose:.2%} pSv/s, "
            f"Sn {sn:.5e} ({sn / dose - 1:+.2%})",
            flush=True,
        )
    if len(results) > 1:
        first = results[min(results, key=int)]
        for it, v in sorted(results.items(), key=lambda kv: int(kv[0])):
            print(
                f"  {it}: OpenMC x{v['openmc'] / first['openmc']:.4g}, "
                f"Sn x{v['sn'] / first['sn']:.4g}"
            )


if __name__ == "__main__":
    main()
