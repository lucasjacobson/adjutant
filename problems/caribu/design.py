"""δR-guided design loop for caribu: raise the U-235 fission rate by changing the material in
cells of the Sn mesh, a fraction at a time.

Each cell holds a mixture of the candidate materials (volume fractions; at the start, its base
material). The loop keeps an accepted design, its response R and its δR map, and a proposed
design made from them:

1. propose: move cells of the accepted design a fraction df of the way to their best candidate.
   First order only holds for small changes, so df is limited by a trust region on the change in
   the cell's optical thickness, df x max_g |Σt,cand - Σt,cell| x mean chord <= tau (fractions in
   steps of --quantum). Cells are taken in order of the gain df x δR until the predicted total
   reaches step x R (or --max-cells). A strong absorber thus moves in small steps, and a weak one
   may swap at once.
2. solve forward with the proposal (sn_solve.py --ids --library, fluxes saved). The ratio of the
   actual gain to the predicted one decides, as in a trust-region method:
   - below --accept (or no gain): rejected. tau and step shrink by --shrink and a new proposal is
     made from the same δR map, with no adjoint solve or map: a rejection costs one forward solve.
   - otherwise accepted; at or above --expand, tau and step grow by --grow (to --tau-max and
     --step-max). Then the adjoint solve and the δR map of the new design (adjutant.dr, first
     order) give the next proposal.
3. converged when a proposal predicts less than --min-gain x R even at --tau-max (tau is widened
   for this without a solve, except right after a rejection), or when --stop-after accepted steps
   in a row each gained less than --stop-gain x R.

Constraints (all optional):
- --max-mass KG: the mass of everything in the free cells stays at or below KG. Must be at least
  the start design's (printed at the start).
- --mass-of ID KG (repeatable): the same for one material (candidate id, e.g. 27 for BeO).
- --exclude ID ... : no cell may move toward these candidates (cells may still move away).
- --keep-out R0 R1 X0 X1 (r-z) or X0 X1 Y0 Y1 Z0 Z1 (3D), repeatable: cells whose centre is
  inside keep their start material.
Mass limits enter the proposal through a multiplier λ per limit: cells are ranked by
df x δR - Σ λ x (mass change), the smallest λ that meets each limit is found by bisection, and
moves that would still break a limit are skipped. So near a limit the loop trades mass: it may
take a little response out of a cell far from the target to free mass for one close to it.

Free cells: everything but the source and target cells and the beam tube with its aluminium wall
(x < 1.05 cm, |y|, |z| < 3.3 cm), which the deuteron beam needs. Candidates: void and every
material in runs/mgxs/njoy.h5 (library.py). Mixtures are mixed linearly in macroscopic cross
sections (no change of self-shielding).

Writes runs/design/<name>/: iter-NN-frac.npy (the mixtures solved in iteration NN, [ix, iy, iz,
candidate]), iter-NN.npy and iter-NN.h5 (the material map and library given to the solver),
history.json, state.npz (to resume) and the solves' logs. Resumable: rerun to continue. (Runs made
before the adaptive trust region, such as runs/design/loop, cannot be resumed with this version.)

With --grow 1 --shrink 0.5 --accept 0 this is the earlier fixed-limit loop, except that a
rejected step no longer costs a full iteration.

Usage: python design.py [--name NAME] [--iterations N] [--step F] [--tau T] [--grow G]
                        [--shrink S] [--accept A] [--expand E] [--step-max F] [--tau-max T]
                        [--max-cells N] [--min-gain F] [--ranks N] [--flux-dir DIR]
                        [--max-mass KG] [--mass-of ID KG] [--exclude ID ...] [--keep-out ...]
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

from adjutant import dr, dr_rz, sn, xslib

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


def masses(frac, ctx):
    """Mass [g] of each limited quantity (ctx["limits"]) over the free cells of a design."""
    if not ctx["limits"]:
        return np.zeros(0)
    w = np.einsum("xyzk,ck->cxyz", frac, ctx["limit_w"])
    return np.einsum("xyz,cxyz->c", np.where(ctx["fixed"], 0.0, ctx["vol"]), w)


def _select(score, gain, dm, mass0, caps, ctx, budget, floor):
    """Best move per cell by score, taken in score order until the gain budget is spent; moves
    that would take a limited mass over its cap (from mass0) are skipped. Returns the flat cell
    indices and candidates taken."""
    best = score.argmax(axis=0).ravel()
    best_score = score.max(axis=0).ravel()
    order = np.argsort(-best_score)
    order = order[best_score[order] > floor]
    k_of = best[order]
    g = gain.reshape(gain.shape[0], -1)[k_of, order]
    if not len(caps):
        take = np.cumsum(np.abs(g)) - np.abs(g) < budget
        n = int(min(take.sum(), ctx["max_cells"]))
        return order[:n], k_of[:n]
    d = dm.reshape(dm.shape[0], dm.shape[1], -1)[:, k_of, order]  # [C, moves]
    # The moves the budget allows, as without limits; if together they keep every limit, done.
    n = int(min((np.cumsum(np.abs(g)) - np.abs(g) < budget).sum(), ctx["max_cells"]))
    if np.all(mass0 + d[:, :n].sum(axis=1) <= caps):
        return order[:n], k_of[:n]
    # Otherwise take those moves that free mass first, then the others in score order, skipping
    # any that would break a limit.
    frees = np.all(d[:, :n] <= 0, axis=0)
    seq = np.concatenate([np.flatnonzero(frees), np.flatnonzero(~frees)])
    mass, taken = mass0.copy(), []
    for j in seq:
        if np.any((d[:, j] > 0) & (mass + d[:, j] > caps)):
            continue
        mass += d[:, j]
        taken.append(j)
    taken = np.sort(np.array(taken, dtype=np.int64))
    return order[taken], k_of[taken]


def propose(base, dmap, ctx, tau, budget, floor):
    """Move cells of the accepted design toward their best candidate (see the module docstring).

    Returns the proposed fractions, the moves and their predicted total gain."""
    cell_total = np.einsum("xyzk,kg->xyzg", base, ctx["cand_total"])
    d_tau = np.abs(ctx["cand_total"][:, None, None, None, :] - cell_total[None]).max(axis=-1)
    df = np.minimum(1.0, tau / np.maximum(d_tau * ctx["chord"], 1e-30))
    df = np.floor(df / ctx["quantum"] + 1e-9) * ctx["quantum"]
    gain = np.where(ctx["fixed"][None], -np.inf, df * dmap)
    gain[ctx["banned"]] = -np.inf
    score = gain
    caps = ctx["caps"]
    dm = None
    if len(caps):
        mass0 = masses(base, ctx)
        cell_w = np.einsum("xyzk,ck->cxyz", base, ctx["limit_w"])
        # Mass change of each move, per limit: [C, candidate, x, y, z].
        dm = (
            df[None]
            * ctx["vol"][None, None]
            * (ctx["limit_w"][:, :, None, None, None] - cell_w[:, None])
        )
        finite = np.isfinite(gain)
        lam = np.zeros(len(caps))

        def over(lam):
            sc = gain - np.einsum("c,ckxyz->kxyz", lam, dm)
            best = sc.argmax(axis=0)
            ok = np.take_along_axis(sc, best[None], 0)[0] > floor
            chosen = np.take_along_axis(
                dm, np.broadcast_to(best, dm.shape[:1] + best.shape)[:, None], 1
            )[:, 0]
            return mass0 + np.where(ok, chosen, 0.0).sum(axis=(1, 2, 3)) - caps

        scale = np.abs(gain[finite]).max() / max(np.abs(dm).max(), 1e-30) if finite.any() else 1.0
        for _ in range(6):
            for c in range(len(caps)):
                if over(lam)[c] <= 0 and lam[c] == 0:
                    continue
                lo, hi = 0.0, scale * 1e-6
                trial = lam.copy()
                for _ in range(80):
                    trial[c] = hi
                    if over(trial)[c] <= 0:
                        break
                    hi *= 2
                for _ in range(40):
                    trial[c] = 0.5 * (lo + hi)
                    if over(trial)[c] <= 0:
                        hi = trial[c]
                    else:
                        lo = trial[c]
                lam[c] = hi
        score = gain - np.einsum("c,ckxyz->kxyz", lam, dm)
        flat, k = _select(score, gain, dm, mass0, caps, ctx, budget, floor)
    else:
        flat, k = _select(score, gain, None, None, caps, ctx, budget, floor)
    cells = np.unravel_index(flat, base.shape[:3])
    f = df[(k, *cells)]
    frac = base.copy()
    frac[cells] *= (1 - f)[:, None]
    frac[(*cells, k)] += f
    g = gain[(k, *cells)]
    moves = [
        {
            "cell": [int(c[j]) for c in cells],
            "to": int(ctx["candidates"][k[j]]),
            "fraction": float(f[j]),
            "dr_full": float(dmap[(k[j], *(c[j] for c in cells))]),
        }
        for j in range(len(flat))
    ]
    return frac, moves, float(g.sum())


def describe(moves, total, r, t):
    to = {}
    for m in moves:
        to[m["to"]] = to.get(m["to"], 0) + 1
    print(
        f"  proposal ({t:.0f} s): {len(moves)} moves "
        f"({', '.join(f'm{c} x{n}' for c, n in sorted(to.items()))}), "
        f"predicted {total / r:+.2%}",
        flush=True,
    )
    for m in moves[:3]:
        print(
            f"    cell {tuple(m['cell'])}: {m['fraction']:.2f} of m{m['to']}, "
            f"full-swap δR {m['dr_full'] / r:+.2%}",
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="adaptive")
    ap.add_argument(
        "--geometry",
        choices=["xyz", "rz"],
        default="xyz",
        help="rz: the cylindrical caribu on sn_rz.py's mesh (runs/sn/rz/mesh-r1.npz)",
    )
    ap.add_argument("--prep", default="prep-c2")
    ap.add_argument("--iterations", type=int, default=60)
    ap.add_argument("--step", type=float, default=0.05, help="first predicted gain per step, x R")
    ap.add_argument("--tau", type=float, default=0.5, help="first trust region: max optical change")
    ap.add_argument("--grow", type=float, default=2.0, help="factor on step and tau when good")
    ap.add_argument("--shrink", type=float, default=0.5, help="factor on step and tau on reject")
    ap.add_argument("--accept", type=float, default=0.25, help="min actual/predicted to accept")
    ap.add_argument("--expand", type=float, default=0.6, help="actual/predicted to grow at")
    ap.add_argument("--step-max", type=float, default=2.0)
    ap.add_argument("--tau-max", type=float, default=8.0)
    ap.add_argument("--quantum", type=float, default=0.05, help="volume fraction resolution")
    ap.add_argument("--max-cells", type=int, default=10**9)
    ap.add_argument(
        "--min-gain", type=float, default=0.005, help="stop when a step predicts less, x R"
    )
    ap.add_argument(
        "--stop-gain", type=float, default=0.01, help="actual gain counted as small, x R"
    )
    ap.add_argument(
        "--stop-after", type=int, default=2, help="stop after this many small accepted steps"
    )
    ap.add_argument("--max-mass", type=float, help="kg in the free cells")
    ap.add_argument(
        "--mass-of",
        nargs=2,
        action="append",
        default=[],
        metavar=("ID", "KG"),
        help="kg of one candidate in the free cells",
    )
    ap.add_argument("--exclude", type=int, nargs="+", default=[], help="candidate ids")
    ap.add_argument(
        "--keep-out",
        type=float,
        nargs="+",
        action="append",
        default=[],
        help="R0 R1 X0 X1 (rz) or X0 X1 Y0 Y1 Z0 Z1: cells keep their start material",
    )
    ap.add_argument("--ranks", type=int, default=12)
    ap.add_argument("--flux-dir", type=Path, default=Path.home() / "adjutant-scratch/design")
    args = ap.parse_args()

    rz = args.geometry == "rz"
    p = np.load(RUNS / "sn" / f"{args.prep}.npz")
    if rz:
        m = np.load(RUNS / "sn" / "rz" / "mesh-r1.npz")
        # The r-z mesh as [ir, ix, 1], so the proposal code sees three axes.
        p = {"ids": m["ids"][..., None], "r": m["r"], "x": m["x"], "source_rate": p["source_rate"]}
    script = "sn_rz.py" if rz else "sn_solve.py"
    out = RUNS / "design" / args.name
    out.mkdir(parents=True, exist_ok=True)
    hist_file = out / "history.json"
    state_file = out / "state.npz"
    history = json.loads(hist_file.read_text()) if hist_file.exists() else []
    if history and not state_file.exists():
        sys.exit(f"{out} was made by the fixed-limit loop and cannot be resumed; use a new --name")

    groups = len(p["source_rate"])
    pure, order = read_library(LIBRARY, groups)
    candidates = sorted(pure)
    if rz:
        fixed, chord = rz_cells(p)
    else:
        fixed = in_box(p, p["source_box"]) | in_box(p, p["target_box"])
        for box in FROZEN_BOXES:
            fixed |= in_box(p, box)
        dx, dy, dz = (np.diff(p[a]) for a in "xyz")
        chord = 2 / (1 / dx[:, None, None] + 1 / dy[None, :, None] + 1 / dz[None, None, :])
    if rz:
        vol = (np.pi * np.diff(p["r"] ** 2)[:, None] * np.diff(p["x"])[None, :])[..., None]
        centres = np.meshgrid(*(0.5 * (p[a][1:] + p[a][:-1]) for a in "rx"), indexing="ij")
        centres = [c[..., None] for c in centres]
    else:
        vol = np.einsum("i,j,k->ijk", *(np.diff(p[a]) for a in "xyz"))
        centres = np.meshgrid(*(0.5 * (p[a][1:] + p[a][:-1]) for a in "xyz"), indexing="ij")
    keep = np.zeros_like(fixed)
    for box in args.keep_out:
        if len(box) != 2 * len(centres):
            sys.exit(f"--keep-out needs {2 * len(centres)} numbers for this geometry")
        inside = np.ones_like(fixed)
        for c, (a, b) in zip(centres, zip(box[::2], box[1::2], strict=True), strict=True):
            inside &= (c > a) & (c < b)
        keep |= inside
    fixed = fixed | keep
    import materials as compendium

    rho = np.array([0.0 if c == 0 else compendium.material(c).density for c in candidates])
    limits, caps = [], []
    if args.max_mass is not None:
        limits.append(("total", rho))
        caps.append(args.max_mass * 1e3)
    for cid, kg in args.mass_of:
        cid = int(cid)
        if cid not in candidates:
            sys.exit(f"--mass-of: {cid} is not a candidate")
        limits.append((f"m{cid}", np.where(np.array(candidates) == cid, rho, 0.0)))
        caps.append(float(kg) * 1e3)
    for cid in args.exclude:
        if cid not in candidates:
            sys.exit(f"--exclude: {cid} is not a candidate")
    ctx = {
        "candidates": candidates,
        "cand_total": np.array([pure[c]["total"] for c in candidates]),  # [candidate, G]
        "fixed": fixed,
        "chord": chord,
        "quantum": args.quantum,
        "max_cells": args.max_cells,
        "vol": vol,
        "banned": [k for k, c in enumerate(candidates) if c in args.exclude],
        "limits": [name for name, _ in limits],
        "limit_w": np.array([w for _, w in limits]).reshape(len(limits), len(candidates)),
        "caps": np.array(caps),
    }
    print(f"{fixed.size - fixed.sum()} free cells, {len(candidates)} candidates", flush=True)
    if keep.any():
        print(f"  {int(keep.sum())} cells kept out", flush=True)
    if args.exclude:
        print(f"  excluded: {args.exclude}", flush=True)
    start_frac = np.zeros(p["ids"].shape + (len(candidates),))
    for k, c in enumerate(candidates):
        start_frac[..., k] = p["ids"] == c
    m0 = masses(start_frac, ctx)
    for name, m, cap in zip(ctx["limits"], m0, ctx["caps"], strict=True):
        print(f"  mass limit {name}: start {m / 1e3:.1f} kg, cap {cap / 1e3:.1f} kg", flush=True)
        if m > cap * (1 + 1e-9):
            sys.exit(f"the start design already has {m / 1e3:.1f} kg of {name}: raise the cap")
    with h5py.File(LIBRARY, "r") as f:
        edges = f.attrs["group structure"][()]
    flux_dir = args.flux_dir / args.name

    start = len(history)
    if start:
        st = np.load(state_file)
        base = np.load(out / f"iter-{int(st['base_iteration']):02d}-frac.npy")
        frac = np.load(out / f"iter-{start:02d}-frac.npy")
        dmap = st["dmap"]
        r_base, predicted = float(st["r_base"]), float(st["predicted"])
        tau, step = float(st["tau"]), float(st["step"])
        base_it = int(st["base_iteration"])
        elapsed = history[-1]["elapsed"]
    else:
        frac = np.zeros(p["ids"].shape + (len(candidates),))
        for k, c in enumerate(candidates):
            frac[..., k] = p["ids"] == c
        base, dmap, r_base, predicted, base_it = None, None, None, 0.0, -1
        tau, step, elapsed = args.tau, args.step, 0.0

    for it in range(start, start + args.iterations):
        t_it = time.time()
        print(f"=== iteration {it}: tau {tau:.3g}, step {step:.3g}", flush=True)
        np.save(out / f"iter-{it:02d}-frac.npy", frac)
        ids, mixed = materials(frac, candidates, pure, args.quantum)
        ids_file, lib_file = out / f"iter-{it:02d}.npy", out / f"iter-{it:02d}.h5"
        np.save(ids_file, ids)
        used = {f"m{i}": pure[i] for i in np.unique(ids) if i in pure and i != sn.VOID}
        used.update({f"m{i}": x for i, x in mixed.items()})
        xslib.write_openmc(lib_file, used, edges, order)
        print(f"  {len(mixed)} mixtures", flush=True)

        log = out / f"iter-{it:02d}"
        r = solve("forward", ids_file, lib_file, flux_dir, args.ranks, f"{log}-fwd.log", script)
        entry = {"iteration": it, "response": r, "tau": tau, "step": step}
        if ctx["limits"]:
            entry["mass_kg"] = dict(
                zip(ctx["limits"], (masses(frac, ctx) / 1e3).round(3).tolist(), strict=True)
            )
            print(f"  mass: {entry['mass_kg']} kg", flush=True)
        if r_base is None:
            accepted = True
        else:
            actual = r - r_base
            ratio = actual / predicted if predicted > 0 else 0.0
            accepted = actual > 0 and ratio >= args.accept
            entry.update(
                actual_gain=actual / r_base,
                predicted_gain=predicted / r_base,
                ratio=ratio,
                base_iteration=base_it,
            )
            print(
                f"  gain {actual / r_base:+.2%} actual, {predicted / r_base:+.2%} predicted "
                f"(ratio {ratio:.2f}): {'accepted' if accepted else 'rejected'}",
                flush=True,
            )
        converged = ""
        if not accepted:
            tau, step = tau * args.shrink, step * args.shrink
            t0 = time.time()
            frac, moves, predicted = propose(base, dmap, ctx, tau, step * r_base, 1e-6 * r_base)
            describe(moves, predicted, r_base, time.time() - t0)
            entry["rejected"] = True
        else:
            if r_base is not None and entry["ratio"] >= args.expand:
                tau = min(tau * args.grow, args.tau_max)
                step = min(step * args.grow, args.step_max)
            base, r_base, base_it = frac, r, it
            entry["response_adjoint"] = solve(
                "adjoint", ids_file, lib_file, flux_dir, args.ranks, f"{log}-adj.log", script
            )
            t0 = time.time()
            xs = {i: (x["total"], x["scatter"].transpose(0, 2, 1)) for i, x in pure.items()}
            xs.update({i: (x["total"], x["scatter"].transpose(0, 2, 1)) for i, x in mixed.items()})
            fwd, adj = flux_dir / "forward_", flux_dir / "adjoint_"
            if rz:
                sens = dr_rz.sensitivities(fwd, adj, args.ranks, p["r"], p["x"])
                dmap = dr_rz.substitution_map(sens, ids[..., 0], xs, candidates)[..., None]
            else:
                sens = dr.sensitivities(fwd, adj, args.ranks, p["x"], p["y"], p["z"])
                dmap = dr.substitution_map(sens, ids, xs, candidates)  # [candidate, ix, iy, iz]
            print(f"  δR map {time.time() - t0:.0f} s", flush=True)
            # Right after a rejection the trust region has just found where first
            # order breaks down, so a small prediction is not a reason to widen it.
            after_reject = bool(history) and history[-1].get("rejected", False)
            while True:
                t0 = time.time()
                frac, moves, predicted = propose(base, dmap, ctx, tau, step * r, 1e-6 * r)
                describe(moves, predicted, r, time.time() - t0)
                if predicted >= args.min_gain * r or tau >= args.tau_max or after_reject:
                    break
                tau = min(tau * args.grow, args.tau_max)
                print(f"  below {args.min_gain:.2%}: tau to {tau:.3g}", flush=True)
            if predicted < args.min_gain * r:
                converged = f"predicted gain below {args.min_gain:.2%} of R at tau {tau:.3g}"
            small = 0
            for h in [*history, entry][::-1]:
                if h.get("rejected"):
                    continue
                if h.get("actual_gain", 1.0) >= args.stop_gain:
                    break
                small += 1
            if small >= args.stop_after:
                converged = (
                    f"{small} accepted steps in a row each gained under {args.stop_gain:.1%}"
                )
        elapsed += time.time() - t_it
        entry.update(moves=len(moves), next_tau=tau, next_step=step, elapsed=elapsed)
        np.save(out / f"iter-{it + 1:02d}-frac.npy", frac)
        np.savez(
            state_file,
            dmap=dmap,
            r_base=r_base,
            predicted=predicted,
            tau=tau,
            step=step,
            base_iteration=base_it,
        )
        history.append(entry)
        hist_file.write_text(json.dumps(history, indent=1))
        print(f"  elapsed {elapsed / 60:.1f} min", flush=True)
        if converged:
            print(f"{converged}: converged", flush=True)
            break
    good = [h for h in history if not h.get("rejected")]
    best_entry = max(good, key=lambda h: h["response"])
    print(
        f"best: iteration {best_entry['iteration']}, R = {best_entry['response']:.5e} "
        f"(x{best_entry['response'] / history[0]['response']:.2f} on the start), "
        f"{len(history)} iterations ({len(history) - len(good)} rejected), "
        f"{history[-1]['elapsed'] / 60:.0f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
