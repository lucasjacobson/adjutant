"""δR-guided design loop: change the material in cells of an Sn mesh, a fraction at a time, to
raise a response (or, with --minimize, lower it).

Each cell holds a mixture of the candidate materials (volume fractions; at the start, its base
material). The loop keeps an accepted design, its response R and its δR map, and a proposed
design made from them:

1. propose: move cells of the accepted design a fraction df of the way to their best candidate.
   First order only holds for small changes, so df is limited by a trust region on the change in
   the cell's optical thickness, df x max_g |Σt,cand - Σt,cell| x mean chord <= tau (fractions in
   steps of --quantum). Cells are taken in order of the gain df x δR until the predicted total
   reaches step x R (or --max-cells). A strong absorber thus moves in small steps, and a weak one
   may swap at once.
2. solve forward with the proposal (Problem.solve, fluxes saved). The ratio of the
   actual gain to the predicted one decides, as in a trust-region method:
   - below --accept (or no gain): rejected. tau and step shrink by --shrink and a new proposal is
     made from the same δR map, with no adjoint solve or map: a rejection costs one forward solve
     (with solves at once, see below, the adjoint already started runs to its end and is dropped).
   - otherwise accepted; at or above --expand, tau and step grow by --grow (to --tau-max and
     --step-max). Then the adjoint solve and the δR map of the new design (adjutant.dr, first
     order) give the next proposal.
3. converged when a proposal predicts less than --min-gain x R even at --tau-max (tau is widened
   for this without a solve, except right after a rejection), or when --stop-after accepted steps
   in a row each gained less than --stop-gain x R. Small gains stop the run only once the trust
   region has been tested: below --tau-max with no rejection in the last few iterations, tau
   and step grow instead and the loop goes on.

Escaping a local optimum (--escapes N): small moves cannot cross a design that is worse before
it is better, such as a dense core that first scatters more neutrons toward the tally. When the
loop would stop, it tries large moves instead: each of the problem's trial regions filled
whole with each candidate (one forward solve each, logged in trials.json). If the best beats
the current design by more than --stop-gain, the loop restarts from it with the starting trust
region; otherwise it stops. At most N such phases. With a screen (Problem.screen, a cheap model)
every trial is ranked by it and only the best --screen-top get a full solve.

Solves at once: when the problem allows it (Problem.solves_at_once > 1), the adjoint solve of a
step starts with its forward one, as both need only the design, and the full solves of a trial
phase run that many at a time. Two 12-rank solves at once on 12 cores take 75% of the time of
two in turn; --sequential turns this off.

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

Minimizing (--minimize, e.g. a dose behind a shield): the loop works on -δR, and a step's gain
is measured on the log of the response, ln(R_base / R), so that a shield can cut R by a large
factor in one step; to first order that is -ΣδR / R_base, the predicted gain. Raising keeps the
relative change, (R - R_base) / R_base. Either way gains are fractions of R and every option
reads the same.

Candidates and their cross sections come from an OpenMC-format multigroup library
(``read_library``); mixtures are mixed linearly in macroscopic cross sections (no change of
self-shielding) and written to a library per iteration for the solver.

A problem supplies a ``Problem``: its start material map, frozen cells, cell volumes, chords and
centres, candidate densities, and two callables, ``solve`` (forward or adjoint, fluxes saved) and
``dr_map`` (the δR map of the design just solved). ``add_arguments`` and ``Settings.from_args``
give every problem script the same options; ``run`` does the rest and writes, in ``out``:
iter-NN-frac.npy (the mixtures solved in iteration NN, [i, j, k, candidate]), iter-NN.npy and
iter-NN.h5 (the material map and library given to the solver), history.json, state.npz (to
resume; rerun to continue) and the solves' logs.

With --grow 1 --shrink 0.5 --accept 0 this is the earlier fixed-limit loop, except that a
rejected step costs only a forward solve.
"""

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from adjutant import dr, sn, xslib

MIXTURE_IDS = 100_000  # material ids of mixtures start here


@dataclass
class Problem:
    """What the loop needs from a problem. Arrays are on the mesh as three axes [i, j, k] (an r-z
    mesh as [ir, ix, 1])."""

    start_ids: np.ndarray  # material id per cell; every free cell's must be a candidate
    library: Path  # OpenMC-format multigroup library of the candidates (m<id> groups)
    groups: int
    fixed: np.ndarray  # bool: cells that keep their start material
    chord: np.ndarray  # mean chord per cell [cm], for the trust region
    vol: np.ndarray  # cell volume [cm³], for mass limits
    centres: Sequence[np.ndarray]  # cell centre per axis used by --keep-out, broadcastable
    density: dict[int, float]  # candidate id -> g/cm³ (void 0)
    # solve(mode, ids_file, library_file, log) -> response estimate; saves the angular fluxes
    # that dr_map reads.
    solve: Callable[[str, Path, Path, Path], float]
    # dr_map(ids, xs) -> δR [candidate, i, j, k] for the design just solved forward and
    # adjoint; xs maps every material id in ids to (total [G], scatter [ℓ][to][from]).
    dr_map: Callable[[np.ndarray, dict], np.ndarray]
    candidates: list[int] = field(default_factory=list)  # filled by run from the library
    # name -> bool mask of cells (shape of fixed) that a trial move fills with one candidate; or
    # a callable returning that dict, called when trials are made (after the design's forward
    # and adjoint solves, whose saved fluxes it may read)
    trial_regions: dict | Callable[[], dict] = field(default_factory=dict)
    # screen(frac, tag) -> a cheap estimate of the response of a fractional design, used to rank
    # trial moves; only the best --screen-top get a full solve. None: every trial is solved.
    screen: Callable[[np.ndarray, str], float] | None = None
    # screen_many([(frac, tag), ...]) -> responses: the same for many designs at once (in
    # parallel); used instead of screen when given
    screen_many: Callable[[list], list] | None = None
    # the start as fractions [i, j, k, candidate] (candidates in library order) instead of
    # start_ids; e.g. a design from a coarser model, remapped
    start_frac: np.ndarray | None = None
    # full solves that may run at the same time; above 1, solve must take a keyword slot=k
    # (0 <= k < solves_at_once) for forward solves run beside others, and save their fluxes
    # apart from the design's own (slot None)
    solves_at_once: int = 1


PROBE_WINDOW = 5  # iterations back that a rejection counts as having tested the trust region


@dataclass
class Settings:
    step: float = 0.05
    tau: float = 0.5
    grow: float = 2.0
    shrink: float = 0.5
    accept: float = 0.25
    expand: float = 0.6
    step_max: float = 2.0
    tau_max: float = 8.0
    quantum: float = 0.05
    max_cells: int = 10**9
    min_gain: float = 0.005
    stop_gain: float = 0.01
    stop_after: int = 2
    escapes: int = 0  # trial phases allowed when the loop would stop
    screen_top: int = 5  # trials confirmed with a full solve after screening
    iterations: int = 60
    max_mass: float | None = None
    mass_of: list = field(default_factory=list)  # [(id, kg)]
    exclude: list = field(default_factory=list)
    keep_out: list = field(default_factory=list)  # boxes, two numbers per axis in centres
    minimize: bool = False
    sequential: bool = False  # one solve at a time even where the problem allows more

    @classmethod
    def from_args(cls, args):
        names = cls.__dataclass_fields__
        return cls(**{k: getattr(args, k) for k in names if hasattr(args, k)})


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """The loop's options, for a problem's command line."""
    d = Settings()
    ap.add_argument("--iterations", type=int, default=d.iterations)
    ap.add_argument("--minimize", action="store_true", help="lower the response instead")
    ap.add_argument("--step", type=float, default=d.step, help="first predicted gain per step, x R")
    ap.add_argument(
        "--tau", type=float, default=d.tau, help="first trust region: max optical change"
    )
    ap.add_argument("--grow", type=float, default=d.grow, help="factor on step and tau when good")
    ap.add_argument(
        "--shrink", type=float, default=d.shrink, help="factor on step and tau on reject"
    )
    ap.add_argument("--accept", type=float, default=d.accept, help="min actual/predicted to accept")
    ap.add_argument("--expand", type=float, default=d.expand, help="actual/predicted to grow at")
    ap.add_argument("--step-max", type=float, default=d.step_max)
    ap.add_argument("--tau-max", type=float, default=d.tau_max)
    ap.add_argument("--quantum", type=float, default=d.quantum, help="volume fraction resolution")
    ap.add_argument("--max-cells", type=int, default=d.max_cells)
    ap.add_argument(
        "--escapes",
        type=int,
        default=d.escapes,
        help="when converged, try filling each trial region with each candidate, up to N times",
    )
    ap.add_argument(
        "--screen-top", type=int, default=d.screen_top, help="screened trials given a full solve"
    )
    ap.add_argument(
        "--sequential",
        action="store_true",
        help="one full solve at a time (default: adjoint beside forward, trials in parallel)",
    )
    ap.add_argument(
        "--min-gain", type=float, default=d.min_gain, help="stop when a step predicts less, x R"
    )
    ap.add_argument(
        "--stop-gain", type=float, default=d.stop_gain, help="actual gain counted as small, x R"
    )
    ap.add_argument(
        "--stop-after", type=int, default=d.stop_after, help="stop after this many small steps"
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
        help="two numbers (low, high) per mesh axis: cells inside keep their start material",
    )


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


def run(problem: Problem, s: Settings, out: Path) -> list[dict]:
    """The design loop (module docstring); returns the history. Resumes a run left in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    hist_file = out / "history.json"
    state_file = out / "state.npz"
    history = json.loads(hist_file.read_text()) if hist_file.exists() else []
    if history and not state_file.exists():
        sys.exit(f"{out} was made by the fixed-limit loop and cannot be resumed; use a new name")

    pure, order = read_library(problem.library, problem.groups)
    candidates = sorted(pure)
    problem.candidates = candidates
    at_once = 1 if s.sequential else max(1, problem.solves_at_once)
    side = ThreadPoolExecutor(1)  # the adjoint beside the forward, when at_once > 1
    # The order of the fractions' last axis, for plots and checks made after the library changes.
    (out / "candidates.json").write_text(json.dumps(candidates))
    fixed = problem.fixed.copy()
    keep = np.zeros_like(fixed)
    for box in s.keep_out:
        if len(box) != 2 * len(problem.centres):
            sys.exit(f"--keep-out needs {2 * len(problem.centres)} numbers for this mesh")
        inside = np.ones_like(fixed)
        for c, (a, b) in zip(problem.centres, zip(box[::2], box[1::2], strict=True), strict=True):
            inside &= (c > a) & (c < b)
        keep |= inside
    fixed |= keep
    rho = np.array([problem.density.get(c, 0.0) for c in candidates])
    limits, caps = [], []
    if s.max_mass is not None:
        limits.append(("total", rho))
        caps.append(s.max_mass * 1e3)
    for cid, kg in s.mass_of:
        cid = int(cid)
        if cid not in candidates:
            sys.exit(f"--mass-of: {cid} is not a candidate")
        limits.append((f"m{cid}", np.where(np.array(candidates) == cid, rho, 0.0)))
        caps.append(float(kg) * 1e3)
    for cid in s.exclude:
        if cid not in candidates:
            sys.exit(f"--exclude: {cid} is not a candidate")
    ctx = {
        "candidates": candidates,
        "cand_total": np.array([pure[c]["total"] for c in candidates]),  # [candidate, G]
        "fixed": fixed,
        "chord": problem.chord,
        "quantum": s.quantum,
        "max_cells": s.max_cells,
        "vol": problem.vol,
        "banned": [k for k, c in enumerate(candidates) if c in s.exclude],
        "limits": [name for name, _ in limits],
        "limit_w": np.array([w for _, w in limits]).reshape(len(limits), len(candidates)),
        "caps": np.array(caps),
    }
    print(f"{fixed.size - fixed.sum()} free cells, {len(candidates)} candidates", flush=True)
    if keep.any():
        print(f"  {int(keep.sum())} cells kept out", flush=True)
    if s.exclude:
        print(f"  excluded: {s.exclude}", flush=True)
    if problem.start_frac is not None:
        start_frac = problem.start_frac
    else:
        start_frac = np.zeros(problem.start_ids.shape + (len(candidates),))
        for k, c in enumerate(candidates):
            start_frac[..., k] = problem.start_ids == c
    m0 = masses(start_frac, ctx)
    for name, m, cap in zip(ctx["limits"], m0, ctx["caps"], strict=True):
        print(f"  mass limit {name}: start {m / 1e3:.1f} kg, cap {cap / 1e3:.1f} kg", flush=True)
        if m > cap * (1 + 1e-9):
            sys.exit(f"the start design already has {m / 1e3:.1f} kg of {name}: raise the cap")
    with h5py.File(problem.library, "r") as f:
        edges = f.attrs["group structure"][()]
    xs_pure = {i: (x["total"], x["scatter"].transpose(0, 2, 1)) for i, x in pure.items()}

    start = len(history)
    if start:
        st = np.load(state_file)
        base_it = int(st["base_iteration"])
        frac = np.load(out / f"iter-{start:02d}-frac.npy")
        r_base, predicted = float(st["r_base"]), float(st["predicted"])
        if base_it < 0 or math.isnan(r_base):  # restarting from a trial move
            base, dmap, r_base, base_it = None, None, None, -1
        else:
            base = np.load(out / f"iter-{base_it:02d}-frac.npy")
            dmap = st["dmap"]
        tau, step = float(st["tau"]), float(st["step"])
        escapes = int(st["escapes"]) if "escapes" in st else 0
        elapsed = history[-1]["elapsed"]
    else:
        frac = start_frac
        base, dmap, r_base, predicted, base_it = None, None, None, 0.0, -1
        tau, step, elapsed = s.tau, s.step, 0.0
        escapes = 0

    def trial_phase(it):
        """Fill each trial region with each candidate; returns (response, frac, name) of the
        best fully solved trial, or None."""
        trials_file = out / "trials.json"
        log_all = json.loads(trials_file.read_text()) if trials_file.exists() else []
        better = (lambda a, b: a < b) if s.minimize else (lambda a, b: a > b)
        regions = problem.trial_regions
        regions = regions() if callable(regions) else regions
        trials, seen = [], set()
        for name, mask in regions.items():
            cells = mask & ~fixed
            for k, c in enumerate(candidates):
                if c in s.exclude:
                    continue
                f = base.copy()
                f[cells] = 0.0
                f[cells, k] = 1.0
                key = f.round(6).tobytes()
                if np.allclose(f, base) or key in seen:
                    continue
                if ctx["limits"] and np.any(masses(f, ctx) > ctx["caps"] * (1 + 1e-9)):
                    continue
                seen.add(key)
                trials.append({"region": name, "fill": c, "frac": f})
        # Swaps: every free cell's fraction of a material the design uses goes to another
        # candidate (all Li-PE -> W, say): large moves shaped by what the loop has found.
        free_cells = ~fixed[..., 0]
        used_k = [
            k
            for k in range(len(candidates))
            if candidates[k] != sn.VOID and base[..., 0, :][free_cells][:, k].sum() > 0.5
        ]
        for a in used_k:
            for k, c in enumerate(candidates):
                if c in s.exclude or k == a:
                    continue
                f = base.copy()
                f[~fixed, k] += f[~fixed, a]
                f[~fixed, a] = 0.0
                key = f.round(6).tobytes()
                if key in seen:
                    continue
                if ctx["limits"] and np.any(masses(f, ctx) > ctx["caps"] * (1 + 1e-9)):
                    continue
                seen.add(key)
                trials.append({"region": f"swap-m{candidates[a]}", "fill": c, "frac": f})
        print(
            f"  {len(trials)} trials ({len(regions)} regions, swaps of {len(used_k)})", flush=True
        )
        if (problem.screen or problem.screen_many) and len(trials) > s.screen_top:
            t0 = time.time()
            jobs = [(base, f"screen-{it:02d}-base")] + [
                (t["frac"], f"screen-{it:02d}-{t['region']}-m{t['fill']}") for t in trials
            ]
            if problem.screen_many is not None:
                values = problem.screen_many(jobs)
            else:
                values = [problem.screen(f, tag) for f, tag in jobs]
            r_screen = values[0]
            for t, v in zip(trials, values[1:], strict=True):
                t["screen"] = v
                t["screen_ratio"] = v / r_screen
            trials.sort(key=lambda t: t["screen_ratio"], reverse=not s.minimize)
            print(
                f"  screened in {time.time() - t0:.0f} s; best: "
                + ", ".join(
                    f"{t['region']} <- m{t['fill']} {t['screen_ratio']:.3f}x"
                    for t in trials[: s.screen_top]
                ),
                flush=True,
            )
            for t in trials[s.screen_top :]:
                log_all.append(
                    {
                        "after_iteration": it,
                        "region": t["region"],
                        "fill": t["fill"],
                        "screen_ratio": t["screen_ratio"],
                    }
                )
            trials = trials[: s.screen_top]
        best = None
        tags = []
        for t in trials:
            tag = f"trial-{it:02d}-{t['region']}-m{t['fill']}"
            t_ids, t_mixed = materials(t["frac"], candidates, pure, s.quantum)
            t_used = {f"m{i}": pure[i] for i in np.unique(t_ids) if i in pure and i != sn.VOID}
            t_used.update({f"m{i}": x for i, x in t_mixed.items()})
            np.save(out / f"{tag}.npy", t_ids)
            xslib.write_openmc(out / f"{tag}.h5", t_used, edges, order)
            tags.append(tag)
        if at_once > 1:
            slots = list(range(at_once))

            def solve_trial(tag):
                k = slots.pop()
                try:
                    return problem.solve(
                        "forward", out / f"{tag}.npy", out / f"{tag}.h5", out / f"{tag}.log", slot=k
                    )
                finally:
                    slots.append(k)

            with ThreadPoolExecutor(at_once) as pool:
                responses = list(pool.map(solve_trial, tags))
        else:
            responses = [
                problem.solve("forward", out / f"{tag}.npy", out / f"{tag}.h5", out / f"{tag}.log")
                for tag in tags
            ]
        for t, rt in zip(trials, responses, strict=True):
            name, c, f = t["region"], t["fill"], t["frac"]
            print(f"  trial {name} <- m{c}: R = {rt:.5e} ({rt / r_base:.3f} x)", flush=True)
            entry_t = {"after_iteration": it, "region": name, "fill": c, "response": rt}
            if "screen_ratio" in t:
                entry_t["screen_ratio"] = t["screen_ratio"]
            log_all.append(entry_t)
            trials_file.write_text(json.dumps(log_all, indent=1))
            if best is None or better(rt, best[0]):
                best = (rt, f, f"{name} <- m{c}")
        trials_file.write_text(json.dumps(log_all, indent=1))
        if regions:
            np.savez(out / f"regions-{it:02d}.npz", **{k: v for k, v in regions.items()})
        return best

    for it in range(start, start + s.iterations):
        t_it = time.time()
        print(f"=== iteration {it}: tau {tau:.3g}, step {step:.3g}", flush=True)
        np.save(out / f"iter-{it:02d}-frac.npy", frac)
        ids, mixed = materials(frac, candidates, pure, s.quantum)
        ids_file, lib_file = out / f"iter-{it:02d}.npy", out / f"iter-{it:02d}.h5"
        np.save(ids_file, ids)
        used = {f"m{i}": pure[i] for i in np.unique(ids) if i in pure and i != sn.VOID}
        used.update({f"m{i}": x for i, x in mixed.items()})
        xslib.write_openmc(lib_file, used, edges, order)
        print(f"  {len(mixed)} mixtures", flush=True)

        log = out / f"iter-{it:02d}"
        adjoint = None
        if at_once > 1:  # the adjoint beside the forward; dropped if the step is rejected
            adjoint = side.submit(
                problem.solve, "adjoint", ids_file, lib_file, Path(f"{log}-adj.log")
            )
        r = problem.solve("forward", ids_file, lib_file, Path(f"{log}-fwd.log"))
        entry = {"iteration": it, "response": r, "tau": tau, "step": step}
        if ctx["limits"]:
            entry["mass_kg"] = dict(
                zip(ctx["limits"], (masses(frac, ctx) / 1e3).round(3).tolist(), strict=True)
            )
            print(f"  mass: {entry['mass_kg']} kg", flush=True)
        if r_base is None:
            accepted = True
        else:
            if s.minimize:
                actual = math.log(r_base / r) if r > 0 else math.inf
            else:
                actual = (r - r_base) / r_base
            ratio = actual / (predicted / r_base) if predicted > 0 else 0.0
            accepted = actual > 0 and ratio >= s.accept
            entry.update(
                actual_gain=actual,
                predicted_gain=predicted / r_base,
                ratio=ratio,
                base_iteration=base_it,
            )
            print(
                f"  gain {actual:+.2%} actual, {predicted / r_base:+.2%} predicted "
                f"(ratio {ratio:.2f}): {'accepted' if accepted else 'rejected'}",
                flush=True,
            )
        converged = ""
        if not accepted:
            if adjoint is not None:
                adjoint.result()  # let it finish before the next solve reuses its files
            tau, step = tau * s.shrink, step * s.shrink
            t0 = time.time()
            frac, moves, predicted = propose(base, dmap, ctx, tau, step * r_base, 1e-6 * r_base)
            describe(moves, predicted, r_base, time.time() - t0)
            entry["rejected"] = True
        else:
            if r_base is not None and entry["ratio"] >= s.expand:
                tau = min(tau * s.grow, s.tau_max)
                step = min(step * s.grow, s.step_max)
            base, r_base, base_it = frac, r, it
            if adjoint is not None:
                entry["response_adjoint"] = adjoint.result()
            else:
                entry["response_adjoint"] = problem.solve(
                    "adjoint", ids_file, lib_file, Path(f"{log}-adj.log")
                )
            t0 = time.time()
            xs = dict(xs_pure)
            xs.update({i: (x["total"], x["scatter"].transpose(0, 2, 1)) for i, x in mixed.items()})
            dmap = problem.dr_map(ids, xs)
            if s.minimize:
                dmap = -dmap  # gains are reductions
            print(f"  δR map {time.time() - t0:.0f} s", flush=True)
            # Right after a rejection the trust region has just found where first
            # order breaks down, so a small prediction is not a reason to widen it.
            after_reject = bool(history) and history[-1].get("rejected", False)
            while True:
                t0 = time.time()
                frac, moves, predicted = propose(base, dmap, ctx, tau, step * r, 1e-6 * r)
                describe(moves, predicted, r, time.time() - t0)
                if predicted >= s.min_gain * r or tau >= s.tau_max or after_reject:
                    break
                tau = min(tau * s.grow, s.tau_max)
                print(f"  below {s.min_gain:.2%}: tau to {tau:.3g}", flush=True)
            if predicted < s.min_gain * r:
                converged = f"predicted gain below {s.min_gain:.2%} of R at tau {tau:.3g}"
            small = 0
            for h in [*history, entry][::-1]:
                if h.get("rejected"):
                    continue
                if h.get("actual_gain", 1.0) >= s.stop_gain:
                    break
                small += 1
            # Small gains end the run only once larger moves have been tried: if the trust
            # region is below its maximum and nothing was rejected lately (so it is small
            # because it never grew, not because first order broke down), widen it and go on.
            recent_reject = any(h.get("rejected") for h in history[-PROBE_WINDOW:])
            if small >= s.stop_after and tau < s.tau_max and not recent_reject:
                tau, step = min(tau * s.grow, s.tau_max), min(step * s.grow, s.step_max)
                print(f"  small gains at a small trust region: tau to {tau:.3g}", flush=True)
                t0 = time.time()
                frac, moves, predicted = propose(base, dmap, ctx, tau, step * r, 1e-6 * r)
                describe(moves, predicted, r, time.time() - t0)
                entry["probe"] = True
            elif small >= s.stop_after:
                converged = f"{small} accepted steps in a row each gained under {s.stop_gain:.1%}"
        if converged and escapes < s.escapes and problem.trial_regions:
            escapes += 1
            print(f"  {converged}; trial moves ({escapes}/{s.escapes})", flush=True)
            best = trial_phase(it)
            if best is not None:
                rt, f_best, what = best
                gain = math.log(r_base / rt) if s.minimize else (rt - r_base) / r_base
                if gain > s.stop_gain:
                    print(f"  best trial {what}: {gain:+.2%}; restarting from it", flush=True)
                    frac, moves = f_best, []
                    base, dmap, r_base, base_it, predicted = None, None, None, -1, 0.0
                    tau, step = s.tau, s.step
                    entry["escape"] = what
                    converged = ""
                else:
                    converged += f"; best trial {what} gained {gain:+.2%}"
        elapsed += time.time() - t_it
        entry.update(moves=len(moves), next_tau=tau, next_step=step, elapsed=elapsed)
        np.save(out / f"iter-{it + 1:02d}-frac.npy", frac)
        np.savez(
            state_file,
            dmap=dmap if dmap is not None else np.zeros(0),
            r_base=r_base if r_base is not None else math.nan,
            predicted=predicted,
            tau=tau,
            step=step,
            base_iteration=base_it,
            escapes=escapes,
        )
        history.append(entry)
        hist_file.write_text(json.dumps(history, indent=1))
        print(f"  elapsed {elapsed / 60:.1f} min", flush=True)
        if converged:
            print(f"{converged}: converged", flush=True)
            break
    good = [h for h in history if not h.get("rejected")]
    best_entry = (min if s.minimize else max)(good, key=lambda h: h["response"])
    print(
        f"best: iteration {best_entry['iteration']}, R = {best_entry['response']:.5e} "
        f"(x{best_entry['response'] / history[0]['response']:.3g} on the start), "
        f"{len(history)} iterations ({len(history) - len(good)} rejected), "
        f"{history[-1]['elapsed'] / 60:.0f} min",
        flush=True,
    )
    side.shutdown()
    return history
