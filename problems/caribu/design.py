"""δR-guided design loop for caribu: raise the U-235 fission rate by changing the material in
cells of the Sn mesh, a fraction at a time.

Each cell holds a mixture of the candidate materials (volume fractions; at the start, its base
material). Each iteration:

1. solve forward and adjoint with the current mixtures (sn_solve.py --ids --library), angular
   fluxes saved;
2. compute, for every free cell and candidate, δR for replacing the cell's mixture by the
   candidate (adjutant.dr, first order);
3. move each chosen cell a fraction df of the way to its best candidate. First order only holds
   for small changes, so df is limited by a trust region on the change in the cell's optical
   thickness, df x max_g |Σt,cand - Σt,cell| x mean chord <= --tau (fractions in steps of
   --quantum). A strong absorber thus moves in small steps, and a weak one may swap at once.
   Cells are taken in order of the gain df x δR until the predicted total reaches --step x R or
   --max-cells cells.

The next iteration's solve gives the actual gain, logged against the prediction. A step that
lowers the response is undone and --tau halved.

Free cells: everything but the source and target cells and the beam tube with its aluminium wall
(x < 1.05 cm, |y|, |z| < 3.3 cm), which the deuteron beam needs. Candidates: void and every
material in runs/mgxs/njoy.h5 (library.py). Mixtures are mixed linearly in macroscopic cross
sections (no change of self-shielding).

Writes runs/design/<name>/: iter-NN-frac.npy (the mixtures solved in iteration NN, [ix, iy, iz,
candidate]), iter-NN.npy and iter-NN.h5 (the material map and library given to the solver),
history.json and the solves' logs. Resumable: rerun to continue.

Usage: python design.py [--name NAME] [--iterations N] [--step F] [--tau T] [--max-cells N]
                        [--min-gain F]
                        [--ranks N] [--flux-dir DIR]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from adjutant import dr, sn, xslib

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
LIBRARY = RUNS / "mgxs" / "njoy.h5"
FROZEN_BOXES = [(-20.0, 1.05, -3.3, 3.3, -3.3, 3.3)]  # beam tube and its wall
MIXTURE_IDS = 100_000  # material ids of mixtures start here


def in_box(p, box) -> np.ndarray:
    masks = [
        (sn.cell_centres(p[a]) > lo) & (sn.cell_centres(p[a]) < hi)
        for a, lo, hi in zip("xyz", box[0::2], box[1::2], strict=True)
    ]
    return masks[0][:, None, None] & masks[1][None, :, None] & masks[2][None, None, :]


def read_library(path, groups):
    """Candidate id -> total [G], absorption [G], scatter [ℓ][from][to] (highest group first)."""
    out = {sn.VOID: {"total": np.zeros(groups), "absorption": np.zeros(groups)}}
    with h5py.File(path, "r") as f:
        names = [n for n in f if n.startswith("m")]
        absorption = {n: f[n]["294K"]["absorption"][()] for n in names}
    order = 0
    for n in names:
        total, scatter = dr.read_openmc_xs(path, n)
        out[int(n[1:])] = {
            "total": total,
            "absorption": absorption[n],
            "scatter": scatter.transpose(0, 2, 1),
        }
        order = max(order, scatter.shape[0] - 1)
    out[sn.VOID]["scatter"] = np.zeros((order + 1, groups, groups))
    return out, order


def materials(frac, candidates, pure, quantum):
    """Material ids for the solver and the mixtures' cross sections.

    Cells whose mixture is one candidate get its id; every other distinct mixture gets an id from
    MIXTURE_IDS on. Returns ids [ix, iy, iz] and id -> cross sections for the mixtures."""
    steps = np.rint(frac / quantum).astype(np.int64)
    keys, inverse = np.unique(steps.reshape(-1, len(candidates)), axis=0, return_inverse=True)
    ids = np.zeros(len(keys), dtype=np.int64)
    mixed = {}
    for i, key in enumerate(keys):
        nz = np.flatnonzero(key)
        if nz.size == 1:
            ids[i] = candidates[nz[0]]
            continue
        ids[i] = MIXTURE_IDS + len(mixed)
        w = key / key.sum()
        mixed[int(ids[i])] = {
            k: sum(w[j] * pure[candidates[j]][k] for j in nz)
            for k in ("total", "absorption", "scatter")
        }
    return ids[inverse.ravel()].reshape(frac.shape[:3]), mixed


def solve(mode, ids_file, library, flux_dir, ranks, log) -> float:
    """Run sn_solve.py; return its response estimate."""
    env = dict(os.environ, OMPI_MCA_hwloc_base_use_hwthreads_as_cpus="1")
    cmd = ["mpiexec", "-n", str(ranks), sys.executable, "-u", "sn_solve.py", mode]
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="loop")
    ap.add_argument("--prep", default="prep-c2")
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--step", type=float, default=0.05, help="predicted gain per step, x R")
    ap.add_argument("--tau", type=float, default=0.5, help="trust region: max optical change")
    ap.add_argument("--quantum", type=float, default=0.05, help="volume fraction resolution")
    ap.add_argument("--max-cells", type=int, default=2000)
    ap.add_argument(
        "--min-gain", type=float, default=0.005, help="stop when a step predicts less, x R"
    )
    ap.add_argument("--ranks", type=int, default=12)
    ap.add_argument("--flux-dir", type=Path, default=Path.home() / "adjutant-scratch/design")
    args = ap.parse_args()

    p = np.load(RUNS / "sn" / f"{args.prep}.npz")
    out = RUNS / "design" / args.name
    out.mkdir(parents=True, exist_ok=True)
    hist_file = out / "history.json"
    history = json.loads(hist_file.read_text()) if hist_file.exists() else []

    groups = len(p["source_rate"])
    pure, order = read_library(LIBRARY, groups)
    candidates = sorted(pure)
    cand_total = np.array([pure[c]["total"] for c in candidates])  # [candidate, G]
    fixed = in_box(p, p["source_box"]) | in_box(p, p["target_box"])
    for box in FROZEN_BOXES:
        fixed |= in_box(p, box)
    dx, dy, dz = (np.diff(p[a]) for a in "xyz")
    chord = 2 / (1 / dx[:, None, None] + 1 / dy[None, :, None] + 1 / dz[None, None, :])
    print(f"{fixed.size - fixed.sum()} free cells, {len(candidates)} candidates", flush=True)

    start = len(history)
    if start:
        frac = np.load(out / f"iter-{start:02d}-frac.npy")
        tau = history[-1]["next_tau"]
    else:
        frac = np.zeros(p["ids"].shape + (len(candidates),))
        for k, c in enumerate(candidates):
            frac[..., k] = p["ids"] == c
        tau = args.tau
    with h5py.File(LIBRARY, "r") as f:
        edges = f.attrs["group structure"][()]
    flux_dir = args.flux_dir / args.name
    for it in range(start, start + args.iterations):
        print(f"=== iteration {it}: tau {tau:.3g}", flush=True)
        if it == 0:
            np.save(out / f"iter-{it:02d}-frac.npy", frac)
        ids, mixed = materials(frac, candidates, pure, args.quantum)
        ids_file, lib_file = out / f"iter-{it:02d}.npy", out / f"iter-{it:02d}.h5"
        np.save(ids_file, ids)
        used = {f"m{i}": pure[i] for i in np.unique(ids) if i in pure and i != sn.VOID}
        used.update({f"m{i}": x for i, x in mixed.items()})
        xslib.write_openmc(lib_file, used, edges, order)
        print(f"  {len(mixed)} mixtures", flush=True)

        log = out / f"iter-{it:02d}"
        r_fwd = solve("forward", ids_file, lib_file, flux_dir, args.ranks, f"{log}-fwd.log")
        r_adj = solve("adjoint", ids_file, lib_file, flux_dir, args.ranks, f"{log}-adj.log")
        entry = {"iteration": it, "response": r_fwd, "response_adjoint": r_adj, "tau": tau}
        accepted = [h for h in history if not h.get("rejected")]
        if accepted:
            prev = accepted[-1]
            entry["actual_gain"] = r_fwd - prev["response"]
            entry["predicted_gain"] = prev["predicted_gain_next"]
            print(
                f"  gain {entry['actual_gain'] / prev['response']:+.2%} actual, "
                f"{entry['predicted_gain'] / prev['response']:+.2%} predicted",
                flush=True,
            )
            if entry["actual_gain"] < 0:
                frac = np.load(out / f"iter-{prev['iteration']:02d}-frac.npy")
                tau /= 2
                entry.update(rejected=True, next_tau=tau)
                np.save(out / f"iter-{it + 1:02d}-frac.npy", frac)
                history.append(entry)
                hist_file.write_text(json.dumps(history, indent=1))
                print("  worse: undone, tau halved", flush=True)
                continue

        t0 = time.time()
        sens = dr.sensitivities(
            flux_dir / "forward_", flux_dir / "adjoint_", args.ranks, p["x"], p["y"], p["z"]
        )
        xs = {i: (x["total"], x["scatter"].transpose(0, 2, 1)) for i, x in pure.items()}
        xs.update({i: (x["total"], x["scatter"].transpose(0, 2, 1)) for i, x in mixed.items()})
        dmap = dr.substitution_map(sens, ids, xs, candidates)  # [candidate, ix, iy, iz]
        cell_total = np.einsum("xyzk,kg->xyzg", frac, cand_total)
        d_tau = np.abs(cand_total[:, None, None, None, :] - cell_total[None]).max(axis=-1) * chord
        df = np.minimum(1.0, tau / np.maximum(d_tau, 1e-30))
        df = np.floor(df / args.quantum) * args.quantum
        gain = np.where(fixed[None], -np.inf, df * dmap)
        best = gain.argmax(axis=0)
        best_gain = gain.max(axis=0)
        moves, total = [], 0.0
        for flat in np.argsort(-best_gain, axis=None)[: args.max_cells]:
            cell = np.unravel_index(flat, ids.shape)
            if best_gain[cell] <= 1e-5 * r_fwd or total >= args.step * r_fwd:
                break
            k = int(best[cell])
            f = float(df[(k, *cell)])
            moves.append(
                {
                    "cell": [int(c) for c in cell],
                    "to": int(candidates[k]),
                    "fraction": f,
                    "dr_full": float(dmap[(k, *cell)]),
                }
            )
            frac[cell] *= 1 - f
            frac[cell][k] += f
            total += float(best_gain[cell])
        to = {}
        for m in moves:
            to[m["to"]] = to.get(m["to"], 0) + 1
        print(
            f"  δR map {time.time() - t0:.0f} s; {len(moves)} moves "
            f"({', '.join(f'm{c} x{n}' for c, n in sorted(to.items()))}), "
            f"predicted {total / r_fwd:+.2%}",
            flush=True,
        )
        for m in moves[:5]:
            print(
                f"    cell {tuple(m['cell'])}: {m['fraction']:.2f} of m{m['to']}, "
                f"full-swap δR {m['dr_full'] / r_fwd:+.2%}",
                flush=True,
            )
        entry.update(moves=moves, predicted_gain_next=total, next_tau=tau)
        np.save(out / f"iter-{it + 1:02d}-frac.npy", frac)
        history.append(entry)
        hist_file.write_text(json.dumps(history, indent=1))
        if total < args.min_gain * r_fwd:
            print(f"predicted gain below {args.min_gain:.2%} of R: converged", flush=True)
            break
    good = [h for h in history if not h.get("rejected")]
    best_entry = max(good, key=lambda h: h["response"])
    print(
        f"best: iteration {best_entry['iteration']}, R = {best_entry['response']:.5e} "
        f"({best_entry['response'] / history[0]['response'] - 1:+.1%} on the start)",
        flush=True,
    )


if __name__ == "__main__":
    main()
