"""The BNCT beam shaping assembly designed with deltaR: the most epithermal flux at the aperture
that keeps the fast dose, gamma dose and thermal flux per epithermal neutron within IAEA's limits.

    python design.py [--name loop] [--iterations 40]     # runs/design/<name>/

Free: everything inside the lead's outer radius from the back of the reflector to the exit plate,
except the target with its cooling and the beam tube. The exit (exit_study.py: EXIT_DEPTH cm of
LiF in lithiated polyethylene) is fixed. J/phi, whose adjoint the r-z solver cannot do, is steered
by the flux in a wide disc past the aperture (sn_rz.HALO_SLOPE).

A step is adjutant.minmass's with the flux in place of the mass: an adjoint for each response gives
ln R's change for every cell and candidate; each cell takes the candidate with the best
d ln(flux) - sum_k lambda_k d ln(R_k / flux) - kappa d(impurity), in order of gain per change until
their gross change reaches ``step``; the prices lambda_k are bisected so each ratio is predicted to
come to its limit. ``--pure`` finishes a design:
it rounds every free cell to its main material, then swaps whole cells only; raise ``--kappas``
first, until little is left to round. Two step sizes are
solved at once and the better kept if the merit

    ln(flux) - sum_k mu_k max(0, over_k) - kappa * impurity,   over_k = ln(ratio_k / limit_k)

rises. The solver's source is isotropic and the real one is not, so ratios are multiplied by
``bias``, OpenMC's value with the real source over Sn's, measured at the start and every
--check-every accepted steps. After each check the target is tried at +-TARGET_STEP cm.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exit_study  # noqa: E402
import model as bnct  # noqa: E402
import sn_rz as rzs  # noqa: E402

from adjutant import dr_rz, rz, sn  # noqa: E402

FLUXES = Path.home() / "adjutant-scratch" / "bnct"
EXIT_DEPTH, EXIT_OUTER = 3.0, 25.0
RATIOS = ("fast", "gamma", "thermal")
LIMITED = (*RATIOS, "direction")
ADJOINTS = (*rzs.RESPONSES, "halo")
KAPPAS = (0.0, 0.1, 0.3, 1.0)
TARGET_STEP = 5.0
DRIFT = 0.05  # expected change of ln(bias) between checks
TOLERANCE = 0.02
MU = np.array([2.0, 2.0, 2.0, 5.0])  # merit lost per unit over each limit


class Problem:
    def __init__(self, out, ranks, flux_dir):
        self.out, self.ranks, self.flux_dir = out, ranks, flux_dir
        self.lib = rzs.library()
        self.pure, self.order, self.cand = self.lib
        self.total = np.array([self.pure[c]["total"] for c in self.cand])
        self.allowed = np.array([c == sn.VOID or c in rzs.CANDIDATES for c in self.cand])
        self.env = dict(os.environ, OMPI_MCA_hwloc_base_use_hwthreads_as_cpus="1")

    # --- geometry ---

    def mesh(self, t):
        L = bnct.Layout(target=t)
        return rzs.nodes(L, 4.0, (EXIT_OUTER,), (L.front - EXIT_DEPTH,))

    def fixed(self, r, x, t):
        """Mask of the fixed cells: target, cooling and tube; exit; aperture, room, concrete."""
        L = bnct.Layout()
        rc, xc = np.meshgrid(sn.cell_centres(r), sn.cell_centres(x), indexing="ij")
        free = (rc < L.reflector) & (xc > L.back) & (xc < L.front)
        free &= ~((rc < 6.0325) & (xc < t + 1.8415))
        free &= ~((rc < EXIT_OUTER) & (xc > L.front - EXIT_DEPTH))
        return ~free

    def start(self, t):
        L = bnct.Layout(target=t)
        r, x = self.mesh(t)

        def parts(a, b):
            return exit_study.parts(a, b, L, EXIT_DEPTH, exit_study.MIX, EXIT_OUTER)

        f = rzs.fractions(r, x, parts, self.cand)
        return r, x, exit_study.pure(f)

    def moved(self, state, t):
        """The design with its target at ``t``: free cells keep their material; those the target
        leaves take that of the first free ring outside it."""
        r0, x0, f0, t0 = state
        r, x, base = self.start(t)
        fixed0, rows = self.fixed(r0, x0, t0), np.arange(len(r0) - 1)
        fill = f0.copy()
        for ix in range(len(x0) - 1):
            free = rows[~fixed0[:, ix]]
            if free.size:
                inner = rows[: free[0]]
                if free[0] <= np.searchsorted(r0, 6.1):
                    fill[inner, ix] = f0[free[0], ix]
        new = rz.remap(fill, r0, x0, r, x)
        fixed = self.fixed(r, x, t)
        new[fixed] = base[fixed]
        new[..., ~self.allowed] = np.where(fixed[..., None], new[..., ~self.allowed], 0.0)
        return r, x, rzs.std.quantize(new, rzs.QUANTUM), t

    # --- solves ---

    def _mpi(self, words, log):
        cmd = ["mpiexec", "--bind-to", "none", "-n", str(self.ranks), sys.executable, "sn_rz.py"]
        p = subprocess.run(
            [*cmd, *map(str, words)], cwd=bnct.HERE, env=self.env, capture_output=True, text=True
        )
        log.write_text(p.stdout + p.stderr)
        if p.returncode or not re.search(r"solve [\d.]+ s", p.stdout):
            raise RuntimeError(f"solve failed: {log}")

    def forward(self, state, tag):
        r, x, f, t = state
        d = self.out / tag
        rzs.write_design(d, r, x, f, t, self.lib)
        self._mpi(["forward", "--design", d, "--fluxes", self.flux_dir / tag], d / "fwd.log")
        return json.loads((d / "metrics.json").read_text())

    def gradient(self, state, tag):
        """d ln R_k [response, candidate, ir, ix] for filling each cell with each candidate."""
        r, x, f, t = state
        d = self.out / tag
        ids, mixed = rzs.write_design(d, r, x, f, t, self.lib)
        xs = {
            i: (v["total"], v["scatter"].transpose(0, 2, 1))
            for i, v in {**self.pure, **mixed}.items()
        }
        m = json.loads((d / "metrics.json").read_text())

        def one(name):
            flux = self.flux_dir / f"adj-{name}"
            words = ["adjoint", "--design", d, "--response", name, "--fluxes", flux]
            self._mpi(words, d / f"adj-{name}.log")
            sens = dr_rz.sensitivities(
                self.flux_dir / tag / "forward_", flux / "adjoint_", self.ranks, r, x
            )
            value = m["flux"] * (1.0 if name == "flux" else m[name])
            est = float(re.search(r"estimate: (\S+)", (d / f"adj-{name}.log").read_text())[1])
            if abs(est / value - 1) > 0.05:
                print(f"  {name}: adjoint / forward {est / value:.3f}", flush=True)
            return dr_rz.substitution_map(sens, ids, xs, self.cand) / value

        with ThreadPoolExecutor(2) as pool:
            return np.array(list(pool.map(one, ADJOINTS)))

    def check(self, state, tag, particles, threads):
        """OpenMC with the real source on this design."""
        d, flux = self.out / tag, self.flux_dir / "all"
        words = ["adjoint", "--design", d, "--response", "all", "--fluxes", flux]
        self._mpi(words, d / "adj-all.log")
        cmd = [sys.executable, "sn_rz.py", "check", "--design", d, "--fluxes", flux, "--ranks"]
        cmd += [self.ranks, "--particles", particles, "--threads", threads]
        with open(d / "openmc.log", "w") as log:
            subprocess.run([str(c) for c in cmd], cwd=bnct.HERE, stdout=log, stderr=log, check=True)
        return json.loads((d / "openmc" / "result.json").read_text())


# --- One step ---


def impurity(f):
    return 1.0 - (f**2).sum(axis=-1)


def overs(m, bias):
    """ln(value / limit) of each of LIMITED; positive is over."""
    over = [math.log(m[k] * bias[k] / bnct.LIMITS[k]) for k in RATIOS]
    return np.array([*over, math.log(bnct.MIN_DIRECTION / (m["direction"] + bias["direction"]))])


def merit(m, bias, f, w, kappa):
    bad = float((MU * np.maximum(overs(m, bias), 0.0)).sum())
    return math.log(m["flux"]) - bad - kappa * float((impurity(f) * w).sum())


def propose(prob, state, g, over, tau, step, kappa, pure=False):
    """The state after one step, the predicted changes of ln(flux) and the ratios, and the prices;
    None if no move helps."""
    r, x, f, t = state
    free = ~prob.fixed(r, x, t)
    dr_, dx = np.diff(r), np.diff(x)
    vol = (np.pi * np.diff(r**2)[:, None] * dx[None, :])[free]
    chord = (2 / (1 / dr_[:, None] + 1 / dx[None, :]))[free]
    h = f[free]
    dl = g[:, :, free]  # [response, candidate, cell]
    dl = np.concatenate([dl[:1], dl[1:] - dl[:1]])  # ln flux, ln ratios
    dl = dl[[ADJOINTS.index(k) for k in ("flux", *RATIOS, "halo")]]
    dl[-1] *= -rzs.HALO_SLOPE  # d ln(limit / (J/phi))
    d_tau = np.abs(prob.total[:, None, :] - (h @ prob.total)[None]).max(axis=-1)
    df = np.minimum(1.0, tau / np.maximum(d_tau * chord, 1e-30))
    df = np.floor(df / rzs.QUANTUM + 1e-9) * rzs.QUANTUM * prob.allowed[:, None]
    if pure:  # whole cells, where the change is small enough for the gradient to hold
        df = np.where(df > 0.999, 1.0, 0.0)
    dp = df * dl
    big = np.abs(dp).max(axis=0)
    eye = np.eye(len(prob.cand))
    before = impurity(h)
    dirt = np.empty_like(df)
    for k in range(len(eye)):
        a = df[k][:, None]
        dirt[k] = (impurity(h * (1 - a) + a * eye[k]) - before) * vol / vol.sum()
    cell = np.arange(h.shape[0])
    want = np.clip(-over, -step, step)

    def moves(lam):
        score = np.where(df > 0, -dp[0] + np.tensordot(lam, dp[1:], 1) + kappa * dirt, 0.0)
        k = score.argmin(axis=0)
        s, p = score[k, cell], big[k, cell]
        o = np.argsort(s / (p + 1e-3 * step))
        o = o[s[o] < -1e-9]
        o = o[: int(np.searchsorted(np.cumsum(p[o]), step)) + 1]
        return k, o, dp[:, k[o], o].sum(axis=1)

    lam = np.zeros(len(over))
    for _ in range(5):
        for z in range(len(lam)):

            def high(v, z=z):
                trial = lam.copy()
                trial[z] = v
                return moves(trial)[2][1 + z] > want[z]

            if not high(0.0):
                lam[z] = 0.0
                continue
            lo, hi = 0.0, 0.01
            while high(hi) and hi < 100:
                lo, hi = hi, 2 * hi
            for _ in range(20):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if high(mid) else (lo, mid)
            lam[z] = hi
    k, o, net = moves(lam)
    if not o.size:
        return None
    a = df[k[o], o][:, None]
    h = h.copy()
    h[o] = h[o] * (1 - a) + a * eye[k[o]]
    new = f.copy()
    new[free] = rzs.std.quantize(h, rzs.QUANTUM)
    return (r, x, new, t), net, lam


def search(prob, a):
    t0 = time.time()
    hist = []
    prob.out.mkdir(parents=True, exist_ok=True)
    (prob.out / "candidates.json").write_text(json.dumps([int(c) for c in prob.cand]))

    def weight(s):
        v = np.pi * np.diff(s[0] ** 2)[:, None] * np.diff(s[1])[None, :]
        v = np.where(prob.fixed(s[0], s[1], s[3]), 0.0, v)
        return v / v.sum()

    def log(tag, m, note=""):
        o = overs(m, bias)
        hist.append({"tag": tag, "note": note, "target": state[3], "over": o.tolist(), **m})
        hist[-1]["elapsed"] = time.time() - t0
        (prob.out / "history.json").write_text(json.dumps(hist, indent=1, default=float))
        print(
            f"{tag:9s} {(time.time() - t0) / 60:5.1f} min  flux {m['flux']:.3e}  "
            f"mixed {(impurity(state[2]) * weight(state)).sum():.4f}  over limit "
            + " ".join(f"{k} {v:+.2f}" for k, v in zip(LIMITED, o, strict=True))
            + f"  J/phi {m['direction'] + bias['direction']:.3f}  {note}",
            flush=True,
        )

    def calibrate(tag):
        got = prob.check(state, tag, a.particles, 2 * prob.ranks)
        # A running mean, weighted by the errors, with DRIFT for the change from design to design.
        for k in ("flux", *RATIOS):
            var[k] += DRIFT**2
            gain = var[k] / (var[k] + got[k + "_err"] ** 2)
            bias[k] *= (got[k] / m[k] / bias[k]) ** gain
            var[k] *= 1 - gain
        bias["direction"] += 0.5 * (got["direction"] - m["direction"] - bias["direction"])
        print(f"  OpenMC, real source: {bnct.show(got)}", flush=True)
        print("  bias: " + ", ".join(f"{k} {v:.3f}" for k, v in bias.items()), flush=True)
        ok = bool(overs(m, bias).max() < 3 * TOLERANCE)
        hist.append({"tag": tag, "openmc": got, "bias": dict(bias), "target": state[3], "ok": ok})
        (prob.out / "history.json").write_text(json.dumps(hist, indent=1, default=float))

    bias = {"flux": 1.15, "fast": 1.45, "gamma": 1.0, "thermal": 1.0, "direction": -0.015}
    var = dict.fromkeys(bias, 0.15**2)
    if a.resume:  # a step's directory of an earlier run, with the bias that run had
        old = json.loads((a.resume.parent / "history.json").read_text())
        bias.update([h for h in old if "bias" in h][-1]["bias"])
        var = dict.fromkeys(bias, DRIFT**2)
        n = np.load(a.resume / "nodes.npz")
        t = float((a.resume / "target.txt").read_text())
        f = np.load(a.resume / "frac.npy")
        if a.pure:
            free = ~prob.fixed(n["r"], n["x"], t)
            f[free] = np.eye(f.shape[-1])[f[free].argmax(axis=-1)]
        state = (n["r"], n["x"], f, t)
    else:
        state = (*prob.start(a.target), a.target)
    m = prob.forward(state, "it000")
    log("it000", m, "start")
    calibrate("it000")
    tag, it, accepted, tau, step = "it000", 0, 0, a.tau, a.step
    for kappa in (0.0,) if a.pure else a.kappas:
        grad, small, rejects = None, 0, 0
        tau, step = max(tau, a.tau / 2), max(step, a.step / 2)
        while it < a.iterations:
            w = weight(state)
            now = merit(m, bias, state[2], w, kappa)
            if grad is None:
                grad = prob.gradient(state, tag)
            sizes = [(tau, step), (tau / 1.5 if a.pure else tau / 2.5, step / 2.5)]
            props = [propose(prob, state, grad, overs(m, bias), *z, kappa, a.pure) for z in sizes]
            if None in props:
                break
            it += 1
            tags = [f"it{it:03d}{s}" for s in "ab"]
            with ThreadPoolExecutor(2) as pool:
                ms = list(pool.map(prob.forward, [p[0] for p in props], tags))
            vals = [merit(v, bias, p[0][2], w, kappa) for v, p in zip(ms, props, strict=True)]
            b = int(np.argmax(vals))
            gain = vals[b] - now
            note = f"kappa {kappa} tau {sizes[b][0]:.2f} step {sizes[b][1]:.2f} gain {gain:+.4f}"
            real = [math.log(ms[b]["flux"] / m["flux"]), *(overs(ms[b], bias) - overs(m, bias))]
            pairs = zip(props[b][1], real, strict=True)
            note += " predicted/actual " + " ".join(f"{u:+.2f}/{v:+.2f}" for u, v in pairs)
            note += " prices " + " ".join(f"{v:.2f}" for v in props[b][2])
            if gain <= 0:
                rejects += 1
                log(tags[b], ms[b], note + " REJECTED")
                tau, step = (tau / 1.5, step / 3) if a.pure else (tau / 5, step / 5)
                if rejects >= (4 if a.pure else 2) or step < 0.01:
                    break
                continue
            for old in (tag, tags[1 - b]):  # some 0.3 GB each
                shutil.rmtree(prob.flux_dir / old, ignore_errors=True)
            state, m, tag, grad, rejects = props[b][0], ms[b], tags[b], None, 0
            accepted += 1
            log(tag, m, note)
            tau, step = (tau * 1.4, step * 1.4) if b == 0 else (tau / 1.6, step / 1.6)
            tau, step = min(tau, 8.0 if a.pure else 3.0), min(step, 1.0)
            small = small + 1 if gain < a.stop_gain else 0
            if accepted % a.check_every == 0:
                calibrate(tag)
                now = merit(m, bias, state[2], weight(state), 0.0)
                shifts = [state[3] - TARGET_STEP, state[3] + TARGET_STEP]
                tries = [prob.moved(state, v) for v in shifts]
                tt = [f"it{it:03d}{s}" for s in ("back", "fore")]
                with ThreadPoolExecutor(2) as pool:
                    mt = list(pool.map(prob.forward, tries, tt))
                vt = [merit(v, bias, s[2], weight(s), 0.0) for v, s in zip(mt, tries, strict=True)]
                q = int(np.argmax(vt))
                print(
                    f"  target {shifts[0]:g}: {vt[0] - now:+.4f}, {shifts[1]:g}: "
                    f"{vt[1] - now:+.4f}",
                    flush=True,
                )
                if vt[q] > now:
                    state, m, tag = tries[q], mt[q], tt[q]
                    log(tag, m, f"target moved to {state[3]:g}")
                    small = 0
            if small >= 3:
                break
    calibrate(tag)
    log("final", m, f"= {tag}")
    print("DONE", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--name", default="loop")
    p.add_argument("--resume", type=Path, help="start from this step's directory")
    p.add_argument("--iterations", type=int, default=40)
    p.add_argument("--target", type=float, default=0.0)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--step", type=float, default=0.3)
    p.add_argument("--stop-gain", type=float, default=0.005)
    p.add_argument("--check-every", type=int, default=5)
    p.add_argument("--particles", type=int, default=1_000_000)
    p.add_argument("--ranks", type=int, default=12)
    p.add_argument("--kappas", type=float, nargs="+", default=KAPPAS, help="mixing penalties")
    p.add_argument("--pure", action="store_true", help="with --resume: whole cells only")
    a = p.parse_args()
    search(Problem(bnct.RUNS / "design" / a.name, a.ranks, FLUXES / a.name), a)


if __name__ == "__main__":
    main()
