"""The loop's design redrawn as a few turned parts, their sizes scanned in Sn.

    python buildable.py [--only NAME ...]      # runs/build/<case>/, runs/build/results.json
    python buildable.py --check NAME [--particles 20000000]    # OpenMC, the real source

Parts (cm), from what the loop (design.py) converged to: the target with ``be`` cm of beryllium; an
AlF3 core around and ahead of it in aluminium, widening again towards the filters; an MgF2 shell, a
cone from the beam tube to a cylinder against the lead; the start's cadmium and bismuth filters; a
disc of AlF3 behind them and a ring of heavy water in the cone's wall (both trade spare thermal flux
for fast dose); the cone to the exit, lined with MgF2; lead around everything. ``plug`` and ``ring``
(AlF3 on the axis and heavy water behind the filters) are the loop's too, but not needed.
"""

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import design  # noqa: E402
import model as bnct  # noqa: E402

from adjutant import sn  # noqa: E402

OUT = bnct.RUNS / "build"
AL, ALF3, MGF2, PB, BI, CD, BE, VOID = 13, 1002, 1003, 189, 28, 55, 25, 0
D2O = 391
BASE = {
    "be": 3.4, "core": 23.0, "core_r": 14.5, "wide": 19.3, "front": 23.0,
    "shell": 5.0, "liner": PB, "plug_length": 0.0, "lining": 4.0,
    "disc_r": 35.0, "disc": 4.0, "ring": (0.0, 0.0), "ring_length": 4.0, "wall": D2O,
}  # fmt: skip
CASES = {
    "final": {},
    "plug-8": {"plug_length": 8.0},
    "disc-r21.5": {"disc_r": 21.5},
    "disc-8": {"disc": 8.0},
    "d2o-in-disc": {"ring": (11.0, 14.5)},
    "no-d2o": {"wall": PB},
    "no-disc": {"disc": 0.0},
    "no-lining": {"lining": 0.0},
    "no-shell": {"shell": 0.0},
    "core-long": {"core": 45.0},
    "core-r18": {"core_r": 18.0},
    "front-19": {"front": 19.0},
    "liner-Cd": {"liner": CD},
}


def draw(prob, **changes):
    """The design (r, x, fractions, target) of the parts, one material per mesh cell."""
    p = {**BASE, **changes}
    L = bnct.Layout()
    r, x, f = prob.start(0.0)
    fixed = prob.fixed(r, x, 0.0)
    rc, xc = np.meshgrid(sn.cell_centres(r), sn.cell_centres(x), indexing="ij")
    end = L.front - design.EXIT_DEPTH
    cone = L.aperture + (35.0 - L.aperture) * (end - xc) / (end - 50.3)
    ids = np.full(rc.shape, PB)

    def put(mask, mid):
        ids[mask] = mid

    block = (rc < 35.0) & (xc > -35.0) & (xc < 45.0)
    put(block, AL)
    # The shell's cone: r from 9 at x = -17 to 35 at x = 8, measured square to its surface.
    slope = math.atan2(35.0 - 9.0, 8.0 + 17.0)
    depth = (xc + 17.0) * math.sin(slope) - (rc - 9.0) * math.cos(slope)
    if p["shell"]:
        put(block & (rc > 7.5) & (np.abs(depth) < p["shell"] / 2), MGF2)
        put(block & (rc > 31.7) & (xc > 8.0), MGF2)
    put((rc < 14.5) & (rc > 6) & (xc > -10.0) & (xc < 1.8) & (depth > 0), ALF3)
    put((rc < 11.0) & (xc > 1.8) & (xc < p["core"]), ALF3)
    put((rc < p["core_r"]) & (xc > 1.8) & (xc < p["wide"]), ALF3)
    # Ahead of the core: a cone of AlF3 widening from r = 11 to ``front`` at the filters.
    if p["front"]:
        edge = 11.0 + (p["front"] - 11.0) * np.clip((xc - 23.0) / 20.0, 0, 1)
        put((rc > 7.5) & (rc < edge) & (xc > 23.0) & (xc < 45.0), ALF3)
    put((rc < 6.0) & (xc > 1.8) & (xc < 1.8415 + p["be"]), BE)
    put((rc > 35.0) & (rc < 35.1) & (xc > -35.0) & (xc < 45.3), p["liner"])
    put((rc < 35.0) & (xc > 45.0) & (xc < 45.3), CD)
    put((rc < 35.0) & (xc > 45.3) & (xc < 50.3), BI)
    put((xc > 50.3) & (xc < end) & (rc < cone), VOID)
    put((xc > 50.3) & (xc < 74.0) & (rc < cone) & (rc > cone - p["lining"]), MGF2)
    behind = xc - 50.3
    put((behind > 0) & (behind < p["disc"]) & (rc < min(p["disc_r"], 35.0)), ALF3)
    put((behind > 0) & (behind < p["plug_length"]) & (rc < 7.5), ALF3)
    put((behind > 0) & (behind < p["ring_length"]) & (rc > p["ring"][0]) & (rc < p["ring"][1]), D2O)
    put((xc > 85.0) & (xc < 89.5) & (rc > 11.0) & (rc < 14.5), p["wall"])
    free = ~fixed
    f[free] = np.eye(len(prob.cand))[[prob.cand.index(i) for i in ids[free]]]
    return r, x, f, 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="+", default=list(CASES))
    ap.add_argument("--case", type=json.loads, help='another case: {"name": {"core": 30}, ...}')
    ap.add_argument("--bias", type=Path, required=True, help="history.json of a loop")
    ap.add_argument("--check", help="run OpenMC on this case")
    ap.add_argument("--particles", type=int, default=20_000_000)
    a = ap.parse_args()
    prob = design.Problem(OUT, 12, design.FLUXES / "build")
    hist = json.loads(a.bias.read_text())
    bias = [h for h in hist if "bias" in h][-1]["bias"]
    cases = a.case or {k: CASES[k] for k in a.only}
    if a.check:
        state = draw(prob, **cases[a.check])
        prob.forward(state, a.check)
        print(f"{a.check}: {bnct.show(prob.check(state, a.check, a.particles, 24))}")
        return

    def one(name):
        m = prob.forward(draw(prob, **cases[name]), name)
        over = design.overs(m, bias)
        limits = " ".join(f"{k} {v:+.3f}" for k, v in zip(design.LIMITED, over, strict=True))
        print(f"{name:16s} flux {m['flux'] * bias['flux']:.3e}  over limit {limits}", flush=True)
        return name, {**m, "over": over.tolist(), "case": cases[name]}

    with ThreadPoolExecutor(2) as pool:
        res = dict(pool.map(one, cases))
    f = OUT / "results.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **res}, indent=1, default=float))


if __name__ == "__main__":
    main()
