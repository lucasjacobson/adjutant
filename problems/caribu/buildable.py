"""From an r-z design.py run to a design of whole materials in a few turned parts.

Stages, each a design written as runs/design/<out>/iter-NN-frac.npy with its Sn response in
history.json, so check_design.py --geometry rz and plot_design.py --geometry rz work on it:

  0  the run's final design (fractional mixtures), for reference
  1  rounded: each ring cell takes its largest component
  2  smoothed: free cells repeatedly take the most common material of their 3 x 3 neighbourhood
     (when it holds at least --majority of them), then any part (a connected region of one
     material, 4-neighbour) smaller than --min-cells takes its neighbours' most common material
  3  five parts: the smoothed design read as five turned parts with dimensions on mesh planes
     (parametric.py, which also tries to tune those dimensions with δR)

A part in r-x is a solid of revolution with a stepped profile, which a lathe can make; the number
of parts and of profile steps measure how simple the design is.

Usage: python buildable.py [--run rz] [--out rz-build] [--min-cells 4] [--majority 6] [--ranks 12]
"""

import argparse
import json
import time
from pathlib import Path

import design
import numpy as np
import parametric
from scipy import ndimage

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
NAMES = {0: "void", 13: "Al", 25: "Be", 27: "BeO", 69: "graphite", 172: "Fe"}
NAMES.update({275: "PE", 391: "D2O", 392: "H2O"})


def onehot(ids, candidates):
    return (ids[..., None] == np.array(candidates)).astype(float)


def parts(ids, fixed):
    """Connected regions of one material among the free cells: list of (material, cell mask)."""
    out = []
    for m in np.unique(ids[~fixed]):
        lab, n = ndimage.label((ids == m) & ~fixed)
        out += [(int(m), lab == k) for k in range(1, n + 1)]
    return out


def steps(mask):
    """Profile steps of a part: changes of its radial extent from one axial column to the next."""
    cols = [np.flatnonzero(mask[:, j]) for j in range(mask.shape[1])]
    ext = [(c.min(), c.max()) if c.size else None for c in cols]
    return sum(1 for a, b in zip(ext, ext[1:], strict=False) if a and b and a != b)


def smooth(ids, fixed, majority, min_cells):
    ids = ids.copy()
    nr, nx = ids.shape
    for _ in range(50):
        changed = 0
        new = ids.copy()
        for i in range(nr):
            for j in range(nx):
                if fixed[i, j]:
                    continue
                win = ids[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2]
                ok = ~fixed[max(0, i - 1) : i + 2, max(0, j - 1) : j + 2]
                vals, counts = np.unique(win[ok], return_counts=True)
                k = counts.argmax()
                if vals[k] != ids[i, j] and counts[k] >= majority:
                    new[i, j] = vals[k]
                    changed += 1
        ids = new
        if not changed:
            break
    while True:
        small = [(m, mask) for m, mask in parts(ids, fixed) if mask.sum() < min_cells]
        if not small:
            break
        m, mask = min(small, key=lambda t: t[1].sum())
        ring = ndimage.binary_dilation(mask) & ~mask & ~fixed
        vals, counts = np.unique(ids[ring], return_counts=True)
        ids[mask] = vals[counts.argmax()]
    return ids


def describe(ids, fixed, label):
    ps = parts(ids, fixed)
    by = {}
    for m, mask in ps:
        by.setdefault(m, []).append(int(mask.sum()))
    text = ", ".join(f"{NAMES.get(m, m)} {len(v)} ({sum(v)} cells)" for m, v in sorted(by.items()))
    print(f"  {label}: {len(ps)} parts, {sum(steps(k) for _, k in ps)} profile steps: {text}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="rz")
    ap.add_argument("--out", default="rz-build")
    ap.add_argument("--min-cells", type=int, default=4)
    ap.add_argument("--majority", type=int, default=6)
    ap.add_argument("--ranks", type=int, default=12)
    args = ap.parse_args()

    run, out = RUNS / "design" / args.run, RUNS / "design" / args.out
    out.mkdir(parents=True, exist_ok=True)
    hist = json.loads((run / "history.json").read_text())
    final = [h for h in hist if not h.get("rejected")][-1]
    m = np.load(RUNS / "sn" / "rz" / "mesh-r1.npz")
    p = {"r": m["r"], "x": m["x"], "ids": m["ids"][..., None]}
    fixed = design.rz_cells(p)[0][..., 0]
    candidates = sorted(design.read_library(design.LIBRARY, 41)[0])

    frac0 = np.load(run / f"iter-{final['iteration']:02d}-frac.npy")
    rounded = np.array(candidates)[frac0[:, :, 0].argmax(-1)]
    rounded[fixed] = m["ids"][fixed]
    smoothed = smooth(rounded, fixed, args.majority, args.min_cells)
    print(f"from {args.run} iteration {final['iteration']} (R = {final['response']:.5e})")
    describe(rounded, fixed, "rounded")
    describe(smoothed, fixed, "smoothed")
    print(f"  smoothing changed {(smoothed != rounded).sum()} cells")

    nodes = {"r": m["r"], "x": m["x"]}
    dims = {}
    for k, v in parametric.START.items():
        e = nodes[parametric.AXIS[k]]
        dims[k] = float(e[np.abs(e - v).argmin()])
    mid = {a: 0.5 * (e[1:] + e[:-1]) for a, e in nodes.items()}
    five = parametric.build(dims, mid["r"], mid["x"], fixed, m["ids"])
    describe(five, fixed, "five parts")
    stages = [
        ("fractional", None),
        ("rounded", rounded),
        ("smoothed", smoothed),
        ("five parts", five),
    ]
    history = []
    flux_dir = Path.home() / "adjutant-scratch" / "design" / args.out
    for it, (label, ids) in enumerate(stages):
        if ids is None:
            frac, r = frac0, final["response"]
        else:
            frac = onehot(ids, candidates)[:, :, None, :]
            ids_file = out / f"iter-{it:02d}.npy"
            np.save(ids_file, ids[..., None])
            t0 = time.time()
            r = design.solve(
                "forward",
                ids_file,
                design.LIBRARY,
                flux_dir,
                args.ranks,
                out / f"iter-{it:02d}-fwd.log",
                "sn_rz.py",
            )
            change = r / final["response"] - 1
            print(f"  {label}: Sn R = {r:.5e} ({change:+.2%}), {time.time() - t0:.0f} s")
        np.save(out / f"iter-{it:02d}-frac.npy", frac)
        history.append({"iteration": it, "label": label, "response": r})
    # plot_design.py measures gain on iteration 0: put the start design's response there.
    start = hist[0]["response"]
    for h in history:
        h["gain"] = h["response"] / start
    (out / "history.json").write_text(json.dumps(history, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
