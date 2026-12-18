"""A few-part, lathe-turnable version of the r-z caribu design, its dimensions tuned with δR.

The design (from buildable.py's smoothed stage) as five turned parts in the free cells, laid down
in order, each later part over the earlier ones:

  BeO body          everything free
  PE skin           r > skin_r, or x < skin_x0, or x > skin_x1
  Be sleeve         r between the tube wall and be_r, x from be_x0 to the tube end (1.05 cm)
  PE moderator      r < pe_r, x from 1.05 cm to pe_x1
  D2O disc          r < d2o_r, x from d2o_x0 to the target (7.4 cm)

Every dimension sits on a mesh plane (a node index into r or x). Each iteration solves forward
and adjoint, maps δR (adjutant.dr_rz) for the current design, predicts the change of moving each
dimension by one plane either way (the sum of δR over the cells that change material), and tries
the best predicted moves with a forward solve until one raises R. It stops when no move is
predicted to gain more than --min-gain or none of the tried ones did.

Writes runs/design/<out>/ (iter-NN-frac.npy, history.json, params.json) for check_design.py and
plot_design.py --geometry rz. Usage: python parametric.py [--out rz-param] [--ranks 12]
"""

import argparse
import json
import time
from pathlib import Path

import design
import model as caribu
import numpy as np

from adjutant import dr_rz

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
BEO, PE, BE, D2O = 27, 275, 25, 391

# Initial dimensions (cm), read off buildable.py's smoothed design; snapped to the nearest plane.
START = {
    "skin_r": 19.39,
    "skin_x0": -17.06,
    "skin_x1": 17.98,
    "be_r": 5.64,
    "be_x0": -8.26,
    "pe_r": 7.05,
    "pe_x1": 9.92,
    "d2o_r": 5.64,
    "d2o_x0": 4.54,
}
AXIS = {k: ("r" if k.endswith("_r") else "x") for k in START}


def build(dims, cr, cx, fixed, base):
    """Material ids [ir, ix] of the design with dimensions ``dims`` (cm)."""
    ids = np.full(fixed.shape, BEO)
    rr, xx = np.meshgrid(cr, cx, indexing="ij")
    ids[(rr > dims["skin_r"]) | (xx < dims["skin_x0"]) | (xx > dims["skin_x1"])] = PE
    ids[(rr > caribu.R_TUBE_WALL) & (rr < dims["be_r"]) & (xx > dims["be_x0"]) & (xx < 1.05)] = BE
    ids[(rr < dims["pe_r"]) & (xx > 1.05) & (xx < dims["pe_x1"])] = PE
    ids[(rr < dims["d2o_r"]) & (xx > dims["d2o_x0"]) & (xx < 7.4)] = D2O
    ids[fixed] = base[fixed]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rz-param")
    ap.add_argument("--ranks", type=int, default=12)
    ap.add_argument("--iterations", type=int, default=40)
    ap.add_argument("--min-gain", type=float, default=0.001, help="x R")
    ap.add_argument("--tries", type=int, default=3, help="moves to try per δR map")
    args = ap.parse_args()

    out = RUNS / "design" / args.out
    out.mkdir(parents=True, exist_ok=True)
    m = np.load(RUNS / "sn" / "rz" / "mesh-r1.npz")
    nodes = {"r": m["r"], "x": m["x"]}
    cr, cx = 0.5 * (m["r"][1:] + m["r"][:-1]), 0.5 * (m["x"][1:] + m["x"][:-1])
    p = {"r": m["r"], "x": m["x"], "ids": m["ids"][..., None]}
    fixed = design.rz_cells(p)[0][..., 0]
    base = m["ids"]
    pure, _ = design.read_library(design.LIBRARY, 41)
    candidates = sorted(pure)
    xs = {i: (x["total"], x["scatter"].transpose(0, 2, 1)) for i, x in pure.items()}
    start_r = json.loads((RUNS / "design" / "rz" / "history.json").read_text())[0]["response"]
    flux_dir = Path.home() / "adjutant-scratch" / "design" / args.out

    # Dimensions as node indices.
    idx = {k: int(np.abs(nodes[AXIS[k]] - v).argmin()) for k, v in START.items()}

    def dims_of(ix):
        return {k: float(nodes[AXIS[k]][i]) for k, i in ix.items()}

    history = []
    t_start = time.time()

    def record(ids, r, extra):
        it = len(history)
        frac = (ids[..., None] == np.array(candidates)).astype(float)[:, :, None, :]
        np.save(out / f"iter-{it:02d}-frac.npy", frac)
        history.append(
            {
                "iteration": it,
                "response": r,
                "gain_on_start": r / start_r,
                "dims": dims_of(idx),
                "elapsed": time.time() - t_start,
                **extra,
            }
        )
        (out / "history.json").write_text(json.dumps(history, indent=1))
        (out / "params.json").write_text(json.dumps(dims_of(idx), indent=1))

    def forward(ids, tag):
        f = out / f"{tag}.npy"
        np.save(f, ids[..., None])
        return design.solve(
            "forward", f, design.LIBRARY, flux_dir, args.ranks, out / f"{tag}-fwd.log", "sn_rz.py"
        )

    ids = build(dims_of(idx), cr, cx, fixed, base)
    r = forward(ids, "current")
    print(f"start: {dims_of(idx)}\n  R = {r:.5e} (x{r / start_r:.2f})", flush=True)
    record(ids, r, {"move": None})
    for it in range(args.iterations):
        np.save(out / "current.npy", ids[..., None])
        design.solve(
            "adjoint",
            out / "current.npy",
            design.LIBRARY,
            flux_dir,
            args.ranks,
            out / "current-adj.log",
            "sn_rz.py",
        )
        sens = dr_rz.sensitivities(
            flux_dir / "forward_", flux_dir / "adjoint_", args.ranks, m["r"], m["x"]
        )
        dmap = dr_rz.substitution_map(sens, ids, xs, candidates)
        col = {c: k for k, c in enumerate(candidates)}
        moves = []
        for k in idx:
            for step in (-1, 1):
                trial = dict(idx, **{k: idx[k] + step})
                if not 0 <= trial[k] < len(nodes[AXIS[k]]):
                    continue
                new = build(dims_of(trial), cr, cx, fixed, base)
                changed = new != ids
                if not changed.any():
                    continue
                pred = sum(
                    dmap[col[int(new[c])]][c] for c in zip(*np.nonzero(changed), strict=True)
                )
                moves.append((float(pred), k, step, trial, new))
        moves.sort(key=lambda t: -t[0])
        print(f"=== iteration {it}: {len(moves)} moves; best predicted:", flush=True)
        for pred, k, step, _, new in moves[:5]:
            print(f"    {k} {step:+d} plane: {pred / r:+.2%} ({(new != ids).sum()} cells)")
        accepted = False
        for pred, k, step, trial, new in moves[: args.tries]:
            if pred < args.min_gain * r:
                break
            r_new = forward(new, "trial")
            print(
                f"  {k} {step:+d}: predicted {pred / r:+.2%}, actual {r_new / r - 1:+.2%}",
                flush=True,
            )
            if r_new > r:
                idx, ids, r = trial, new, r_new
                accepted = True
                record(ids, r, {"move": [k, step], "predicted": pred})
                break
        if not accepted:
            # The forward fluxes on disk may be a rejected trial's; none is needed any more.
            print("no move gains: done", flush=True)
            break
        # The accepted trial's forward fluxes are on disk; the next adjoint pairs with them.
    print(f"final: {dims_of(idx)}\n  R = {r:.5e} (x{r / start_r:.2f}), {len(history) - 1} moves")


if __name__ == "__main__":
    main()
