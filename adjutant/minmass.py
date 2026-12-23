"""The lightest shield that keeps the dose at or below a limit everywhere: a wraparound wall
(standard.Layout's ``cavity``) with the "mass" objective.

    python -m adjutant.minmass PROBLEM COMMAND [options]

  limit    the dose limit, and what a wall full of each of --materials attenuates
  search   the δR-guided loop over mixtures (x<factor>/<name>/)
  layers   a search's design as nested layers of whole materials, tuned (adjutant.layers)
  plot     a design on a section through the axis
  check    OpenMC on a design, segment by segment, against the limit

The limit is the highest mean dose of any tally segment with the design region empty, divided by
the problem's ``attenuation``. The unshielded dose is OpenMC's for every model: a small source in a
void is where discrete ordinates are worst (ray effects). Results are in runs/<source>/x<factor>/.

Zones: one adjoint per segment would be slow, and one for all of them misleads: it guards the
hottest segment while the wall in front of another is stripped. So the segments are split into
ZONES runs of neighbours (front, corner, side), and each zone follows the p-norm of its segments'
doses D_s,

    P = (Σ_s D_s^p)^(1/p),   δP = Σ_s w_s δD_s,   w_s = (D_s / P)^(p-1),

a smooth stand-in for its highest one. An adjoint solve per zone, its source each segment's
response times w_s, gives the δR map of ln P for every cell and candidate. The weights come from the
forward solve; the zones' adjoints then run at the same time. Whether a design meets the limit is
judged on the highest dose itself.

A step: moving a fraction df of a cell to candidate k changes zone z's ln P by df g_zk (g = δR / P,
first order; attenuation makes ln P, not P, close to linear) and the mass by δm_k. df is limited by
the trust region tau on the change in optical thickness, as in adjutant.design. Each cell takes the
candidate with the most negative δm / M_ref + Σ_z λ_z df g_zk; moves are taken in order of that gain
per change in ln P until their gross change reaches ``step``. The λ_z, the prices of dose in mass,
are found by bisection so that each zone's predicted dose comes to the limit, moving at most
``step``; a zone below the limit that no move brings up to it has λ = 0. A step is accepted if it
lowers the merit

    mass / M_ref + μ max(0, ln(D_max / limit)),

if it does not go more than OVERSHOOT past the limit, and if ln D_max came out near its prediction:
thinning many cells at once raises the dose faster than the first-order sum says.

Blocks: the source and tube need cells far thinner than the rest, and across the wall those make
slivers; emptied, they are slits from the source to the tally that few directions see. So cells
narrower than NARROW are joined to their neighbour and change together.

Mixing: a design has to end in whole materials, so a component's mass counts
f ρ (1 + κ (1 - f)) at volume fraction f: a mixture, with void too, weighs more in the loop than it
does. κ rises through KAPPAS, each stage run until steps stop paying.

Early check: a long run on a model that is wrong for the problem is wasted (the D-T wall's coarse
model reads doses about 3 times too low). So a search after --check-after accepted steps, and
layers on its first shape, run a short OpenMC check and stop if the peak dose is off by more than
CHECK_LIMIT.
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from adjutant import design as loop
from adjutant import dr_rz, layers, rz, sn, xslib
from adjutant import materials as compendium
from adjutant import standard as std

NORM = 8  # p of the p-norm
ZONES = 3
NARROW = 1.0  # cm: narrower rows and columns of cells are joined to the next one
KAPPAS = (0.0, 0.3, 0.6, 1.0, 1.5)
QUANTUM = 0.01  # volume fraction resolution
TOLERANCE = 0.01  # ln(D_max / limit) counted as meeting the limit
OVERSHOOT = 0.15  # most a step may raise ln(D_max / limit) above the limit
CHECK_LIMIT = 0.3  # |ln(OpenMC / Sn)| of the peak dose at which the early check stops a run
CHECK_BATCHES = 10  # of the early check
SLOPE_AZIMUTHAL = 16  # azimuthal directions of the layers' slope solves on the coarse model
PRICE = 0.1  # least μ in the merit: about what a factor e in dose costs, x the reference mass


def peak(doses) -> float:
    return float(np.max(doses))


def joined(nodes) -> np.ndarray:
    """The block of each cell along one axis: cells narrower than NARROW go with the next one."""
    block, out = 0, []
    for width in np.diff(nodes):
        out.append(block)
        if width >= NARROW - 1e-9:
            block += 1
    return np.array(out)


def zones(n: int) -> list[np.ndarray]:
    """The segments of each zone."""
    return np.array_split(np.arange(n), ZONES)


def norm_weights(doses, p: int = NORM):
    """P and the weights dP/dD_s."""
    d = np.asarray(doses, dtype=float)
    top = d.max()
    norm = top * float(((d / top) ** p).sum() ** (1 / p))
    return norm, (d / norm) ** (p - 1)


@dataclass
class Model:
    """Solves on a problem's mesh (or on ``nodes``), with files in ``out``."""

    spec: std.Spec
    source: str
    out: Path
    flux_dir: Path
    ranks: int = 12
    tol: float = 1e-6
    nodes: tuple | None = None
    azimuthal: int | None = None  # directions, if not the problem's
    pure: dict = field(init=False)
    candidates: list = field(init=False)

    def __post_init__(self):
        import h5py

        self.out.mkdir(parents=True, exist_ok=True)
        groups = len(np.load(self.spec.response_file)["response"])
        self.pure, self.order = loop.read_library(self.spec.library, groups)
        self.candidates = sorted(self.pure)
        self.rho = np.array(
            [0.0 if c == sn.VOID else compendium.material(c).density for c in self.candidates]
        )
        self.cand_total = np.array([self.pure[c]["total"] for c in self.candidates])
        with h5py.File(self.spec.library, "r") as f:
            self.edges = f.attrs["group structure"][()]
        L = self.spec.layout
        self.r, self.x, self.ids, self.fixed = std.mesh(L)
        if self.nodes is not None:
            self.set_nodes(*self.nodes)
        else:
            self._volumes()

    def set_nodes(self, r, x):
        """Use the mesh with these nodes, which must include every plane of the layout's boxes."""
        L = self.spec.layout
        self.nodes = (np.asarray(r, float), np.asarray(x, float))
        self.r, self.x = self.nodes
        steel = rz.in_box(self.r, self.x, L.tube_wall) | rz.in_box(self.r, self.x, L.cap)
        self.fixed = ~np.any([rz.in_box(self.r, self.x, b) for b in L.design_boxes], axis=0)
        self.ids = np.where(steel, std.SS304, np.where(self.fixed, sn.VOID, compendium.WATER))
        self._volumes()

    def _volumes(self):
        dr_, dx = np.diff(self.r), np.diff(self.x)
        self.vol = np.pi * np.diff(self.r**2)[:, None] * dx[None, :]
        # Blocks of joined free cells: each free cell's block, and the blocks' volumes and chords.
        br, bx = joined(self.r), joined(self.x)
        ids = br[:, None] * (bx[-1] + 1) + bx[None, :]
        used, self.block = np.unique(ids[~self.fixed], return_inverse=True)
        self.block_vol = np.bincount(self.block, self.vol[~self.fixed])
        size_r, size_x = np.bincount(br, dr_), np.bincount(bx, dx)
        jr, jx = np.divmod(used, bx[-1] + 1)
        self.block_chord = 2 / (1 / size_r[jr] + 1 / size_x[jx])

    def by_block(self, frac) -> np.ndarray:
        """Volume-mean fractions [block, candidate] of the free cells' blocks."""
        w = self.vol[~self.fixed][:, None] * frac[~self.fixed]
        out = np.zeros((self.block_vol.size, frac.shape[-1]))
        np.add.at(out, self.block, w)
        return out / self.block_vol[:, None]

    def spread(self, frac, blocks) -> np.ndarray:
        """``frac`` with the free cells at their blocks' fractions."""
        out = frac.copy()
        out[~self.fixed] = std.quantize(blocks, QUANTUM)[self.block]
        return out

    def filled(self, cid: int) -> np.ndarray:
        """The design region full of one material, as fractions [ir, ix, candidate]."""
        ids = np.where(self.fixed, self.ids, cid)
        return (ids[..., None] == np.array(self.candidates)).astype(float)

    def mass(self, frac, kappa: float = 0.0) -> float:
        """kg in the design region; with ``kappa``, mixtures weighted as in the loop."""
        m = (frac * (1 + kappa * (1 - frac))) @ self.rho
        return float((m * self.vol)[~self.fixed].sum() / 1e3)

    def write(self, frac, tag):
        """The solver's material map and library for a design; returns them and what the δR map
        needs."""
        ids, mixed = loop.materials(frac[:, :, None, :], self.candidates, self.pure, QUANTUM)
        used = {f"m{i}": self.pure[i] for i in np.unique(ids) if i in self.pure and i != sn.VOID}
        used.update({f"m{i}": xs for i, xs in mixed.items()})
        ids_file, lib_file = self.out / f"{tag}.npy", self.out / f"{tag}.h5"
        np.save(ids_file, ids)
        xslib.write_openmc(lib_file, used, self.edges, self.order)
        return ids[..., 0], mixed, ids_file, lib_file

    def _extra(self, tag):
        extra = ["--tol", self.tol]
        if self.azimuthal:
            extra += ["--azimuthal", self.azimuthal]
        if self.nodes is not None:
            f = self.out / f"{tag}-nodes.npz"
            np.savez(f, r=self.r, x=self.x)
            extra += ["--nodes", f]
        return extra

    def forward(self, frac, tag) -> np.ndarray:
        """Each segment's dose rate (pSv/s)."""
        _, _, ids_file, lib_file = self.write(frac, tag)
        parts = self.out / f"{tag}-doses.npy"
        std.run_sn(
            self.spec,
            self.source,
            "forward",
            ids_file,
            lib_file,
            self.flux_dir,
            self.ranks,
            self.out / f"{tag}-fwd.log",
            quiet=True,
            extra=["--parts", parts, *self._extra(tag)],
        )
        return np.load(parts)

    def adjoint(self, frac, weights, tag, flux_dir=None):
        """An adjoint solve, its response the segments' doses times ``weights``, fluxes saved.
        Returns that sum and the design's material ids and mixtures."""
        ids, mixed, ids_file, lib_file = self.write(frac, tag)
        w_file = self.out / f"{tag}-weights.npy"
        np.save(w_file, weights)
        value = std.run_sn(
            self.spec,
            self.source,
            "adjoint",
            ids_file,
            lib_file,
            flux_dir or self.flux_dir,
            self.ranks,
            self.out / f"{tag}-adj.log",
            quiet=True,
            extra=["--weights", w_file, *self._extra(tag)],
        )
        return value, ids, mixed

    def gradient(self, frac, doses, tag) -> tuple[np.ndarray, float]:
        """δ ln P [zone, candidate, ir, ix] for filling each cell with each candidate, from the
        last forward solve and an adjoint one per zone; and the largest difference of an adjoint's
        P from the forward's."""

        def one(z, segments):
            norm, some = norm_weights(doses[segments])
            w = np.zeros(len(doses))
            w[segments] = some
            flux_dir = self.flux_dir / f"zone-{z}"
            value, ids, mixed = self.adjoint(frac, w, f"{tag}-z{z}", flux_dir)
            xs = {
                i: (v["total"], v["scatter"].transpose(0, 2, 1))
                for i, v in {**self.pure, **mixed}.items()
            }
            fwd, adj = self.flux_dir / "forward_", flux_dir / "adjoint_"
            sens = dr_rz.sensitivities(fwd, adj, self.ranks, self.r, self.x)
            return dr_rz.substitution_map(sens, ids, xs, self.candidates) / norm, value / norm

        with ThreadPoolExecutor(ZONES) as pool:
            out = list(pool.map(one, range(ZONES), zones(len(doses))))
        return np.array([g for g, _ in out]), max(abs(v - 1) for _, v in out)


def unshielded(spec: std.Spec, source: str) -> dict:
    """The segment doses with the design region empty, from OpenMC, run once for a layout."""
    f = spec.source_runs(source) / "unshielded.json"
    L = spec.layout
    size = [L.cavity, L.distance, L.radius, L.back, L.segment]
    if not f.exists() or json.loads(f.read_text()).get("layout") != size:
        r, x, ids, fixed = std.mesh(spec.layout)
        ids = np.where(fixed, ids, sn.VOID)
        candidates = [sn.VOID, std.SS304]
        frac = (ids[..., None] == np.array(candidates)).astype(float)
        out = run_openmc(spec, source, r, x, frac, candidates, f.parent / "unshielded", 10**6, 20)
        f.write_text(json.dumps({**out, "layout": size}, indent=1))
    return json.loads(f.read_text())


# --- One step ---


def propose(model, frac, g, tau, step, over, kappa, m_ref):
    """The moves of one step (module docstring) from ``frac``, whose zones are at ``over`` =
    ln(D_max / limit). Returns the new design, the zones' predicted changes, their λ and the number
    of moves; None if no move helps."""
    f = model.by_block(frac)  # [cell, candidate]: a cell here is a block
    vol, chord = model.block_vol, model.block_chord
    g_free = g[:, :, ~model.fixed]
    g = np.zeros((*g.shape[:2], vol.size))
    for z, k in np.ndindex(g.shape[:2]):
        g[z, k] = np.bincount(model.block, g_free[z, k], vol.size)
    total = f @ model.cand_total
    d_tau = np.abs(model.cand_total[:, None, :] - total[None]).max(axis=-1)
    df = np.minimum(1.0, tau / np.maximum(d_tau * chord, 1e-30))
    df = np.floor(df / QUANTUM + 1e-9) * QUANTUM  # [candidate, cell]
    dp = df * g  # [zone, candidate, cell]
    big = np.abs(dp).max(axis=0)

    def weigh(h):  # kg/l of a mixture, as counted with kappa
        return (h * (1 + kappa * (1 - h))) @ model.rho

    before = weigh(f)
    after = np.empty_like(df)
    eye = np.eye(len(model.candidates))
    for k in range(len(eye)):
        after[k] = weigh(f * (1 - df[k][:, None]) + df[k][:, None] * eye[k])
    dm = (after - before) * vol / 1e3 / m_ref
    cell = np.arange(df.shape[1])
    want = np.clip(-over, -step, step)

    def moves(lam):
        score = np.where(df > 0, dm + np.tensordot(lam, dp, 1), 0.0)
        k = score.argmin(axis=0)
        s, p = score[k, cell], big[k, cell]
        order = np.argsort(s / (p + 1e-3 * step))
        order = order[s[order] < -1e-9]
        gross = np.cumsum(p[order])
        order = order[: int(np.searchsorted(gross, step)) + 1]
        return k, order, dp[:, k[order], order].sum(axis=1)

    lam = np.zeros(len(over))
    for _ in range(6):
        for z in range(len(lam)):
            trial = lam.copy()

            def high(v, z=z, trial=trial):
                trial[z] = v
                return moves(trial)[2][z] > want[z]

            if not high(0.0):
                lam[z] = 0.0
                continue
            lo, hi = 0.0, 1e-3
            while high(hi) and hi < 1e3:
                lo, hi = hi, 2 * hi
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if high(mid) else (lo, mid)
            lam[z] = hi
    k, order, net = moves(lam)
    if not order.size:
        return None
    new = f.copy()
    a = df[k[order], order][:, None]
    new[order] = new[order] * (1 - a) + a * eye[k[order]]
    return model.spread(frac, new), net, lam, int(order.size)


def search(model: Model, start: np.ndarray, ref: dict, args) -> list[dict]:
    """The loop from ``start``; resumes nothing: a finished run is left alone."""
    lim, m_ref = ref["limit"], ref["mass"]
    (model.out / "candidates.json").write_text(json.dumps(model.candidates))
    hist_file = model.out / "history.json"
    print(f"limit {lim:.4e} pSv/s, reference {m_ref:.0f} kg", flush=True)
    t0 = time.time()
    base = model.spread(start, model.by_block(start))
    doses = model.forward(base, "iter-000")
    history = []

    def record(it, frac, doses, **kw):
        np.save(model.out / f"iter-{it:03d}-frac.npy", frac)
        over = math.log(peak(doses) / lim)
        purity = float(
            (frac.max(-1) * model.vol)[~model.fixed].sum() / model.vol[~model.fixed].sum()
        )
        e = {
            "iteration": it,
            "mass": model.mass(frac),
            "peak": peak(doses),
            "over": over,
            "segment": int(np.argmax(doses)),
            "purity": purity,
            "elapsed": time.time() - t0,
            **kw,
        }
        history.append(e)
        hist_file.write_text(json.dumps(history, indent=1))
        flag = "" if e.get("accepted", True) else "  REJECTED"
        print(
            f"{it:3d} {e['elapsed'] / 60:5.1f} min  mass {e['mass']:7.1f} kg "
            f"({e['mass'] / m_ref:.3f})  ln(D/limit) {over:+.3f}  pure {purity:.3f}  "
            f"kappa {kw.get('kappa', 0):.1f} tau {kw.get('tau', 0):.2f} "
            f"step {kw.get('step', 0):.2f} moves {kw.get('moves', 0)}{flag}",
            flush=True,
        )
        return over

    def zone_over(doses):
        return np.array([math.log(peak(doses[s]) / lim) for s in zones(len(doses))])

    over = record(0, base, doses)
    tau, step, it = args.tau, args.step, 0
    accepted, checked = 0, args.check_after <= 0
    for kappa in KAPPAS:
        grad = None
        small = rejects = 0
        for _ in range(args.per_stage):
            if it >= args.iterations:
                break
            if grad is None:
                if not checked and accepted >= args.check_after:
                    checked = True
                    early_check(model, base, doses, "early", args)
                grad, off = model.gradient(base, doses, f"iter-{it:03d}-base")
                if off > 0.03:
                    print(f"  adjoint and forward differ by {off:.1%}", flush=True)
            by_zone = zone_over(doses)
            p = propose(model, base, grad, tau, step, by_zone, kappa, m_ref)
            if p is None:
                break
            new, net, lam, n = p
            it += 1
            new_doses = model.forward(new, f"iter-{it:03d}")
            new_over = math.log(peak(new_doses) / lim)
            mu = max(1.5 * float(lam.sum()), PRICE)

            def merit(frac, v, kappa=kappa, mu=mu):
                return model.mass(frac, kappa) / m_ref + mu * max(0.0, v)

            gain = merit(base, over) - merit(new, new_over)
            error = float(np.abs(zone_over(new_doses) - by_zone - net).max())
            ok = gain > 0 or (over > TOLERANCE and new_over < over)
            ok &= new_over <= max(over, 0.0) + OVERSHOOT and error <= max(step, OVERSHOOT)
            kw = dict(kappa=kappa, tau=tau, step=step, moves=n, gain=gain, error=error)
            kw.update(price=lam.tolist(), predicted=net.tolist())
            kw["zones"] = zone_over(new_doses).tolist()
            record(it, new, new_doses, accepted=ok, **kw)
            good = error < 0.3 * step
            if ok:
                base, doses, over, grad = new, new_doses, new_over, None
                accepted += 1
                small = small + 1 if gain < args.stop_gain and new_over < TOLERANCE else 0
                rejects = 0
                if good:
                    tau, step = min(tau * 1.5, args.tau_max), min(step * 1.5, args.step_max)
            else:
                rejects += 1
            if not ok or error > 0.6 * step:
                tau, step = max(tau * 0.5, 0.1), max(step * 0.5, 0.01)
            if small >= 3 or rejects >= 4:
                break
        tau, step = max(tau, args.tau), max(step, args.step / 2)
    np.save(model.out / "final-frac.npy", base)
    np.savez(model.out / "final-nodes.npz", r=model.r, x=model.x)
    (model.out / "final.json").write_text(
        json.dumps({"mass": model.mass(base), "over": over, "doses": doses.tolist()}, indent=1)
    )
    print(
        f"done: {model.mass(base):.1f} kg, x{model.mass(base) / m_ref:.3f} of the reference, "
        f"ln(D/limit) {over:+.3f}, {(time.time() - t0) / 60:.1f} min",
        flush=True,
    )
    return history


# --- OpenMC ---


def run_openmc(
    spec, source, r, x, frac, candidates, run, particles, batches, windows=None, threads=None
) -> dict:
    """OpenMC on a design's ring model, in the directory ``run``: each segment's mean dose rate and
    its standard deviation (pSv/s), and the part of each particle."""
    import openmc

    segments = spec.layout.segments
    which = np.full((len(r) - 1, len(x) - 1), -1)
    for k, b in enumerate(segments):
        which[rz.in_box(r, x, b)] = k
    m, cells = rz.ring_model(r, x, frac, candidates, which >= 0, QUANTUM)
    owner = which[which >= 0]  # the segment of each tally cell, in ring_model's order
    m.settings = std.settings(spec, source, particles, batches, windows=windows)
    m.tallies = openmc.Tallies(std.response_tallies(spec, cells))
    run.mkdir(parents=True, exist_ok=True)
    statepoint = m.run(cwd=run, threads=threads, output=False)
    size = np.array([rz.volume(b) for b in segments])
    out = {}
    mean, var = np.zeros(len(segments)), np.zeros(len(segments))
    with openmc.StatePoint(statepoint) as sp:
        for t in sp.tallies.values():
            if not t.name.startswith("response "):
                continue
            part = np.bincount(owner, t.mean.ravel(), len(segments)) / size
            mean += part
            var += np.bincount(owner, t.std_dev.ravel() ** 2, len(segments)) / size**2
            out[t.name.split()[1]] = part.tolist()
    out.update(mean=mean.tolist(), std=np.sqrt(var).tolist())
    return out


def check(model: Model, frac, tag, particles, batches, threads=None, doses=None) -> dict:
    """OpenMC on a design's ring model: each segment's mean dose rate and its standard deviation
    (pSv/s). Weight windows from an adjoint that weights each segment by 1 / its Sn dose
    (forward-weighted CADIS), so that all are scored about equally well. ``doses``: the design's
    Sn doses, if already solved."""
    from adjutant import cadis

    spec, r, x = model.spec, model.r, model.x
    if doses is None:
        doses = model.forward(frac, tag)
    model.adjoint(frac, 1 / doses, tag)
    importance = cadis.adjoint_scalar(model.flux_dir / "adjoint_", model.ranks, r, x)
    target = cadis.target_weights(
        importance,
        std.source_density(spec, model.source),
        rz.in_box(r, x, spec.layout.source),
        model.vol,
    )
    rsp = np.load(spec.response_file)
    windows = cadis.weight_windows(r, x, target, rsp["group_edges"], rsp["gamma_edges"])
    out = run_openmc(
        spec,
        model.source,
        r,
        x,
        frac,
        model.candidates,
        model.out / f"openmc-{tag}",
        particles,
        batches,
        windows,
        threads,
    )
    out.update(sn=doses.tolist(), mass=model.mass(frac))
    (model.out / f"openmc-{tag}.json").write_text(json.dumps(out, indent=1))
    return out


def early_check(model: Model, frac, doses, tag, args, margin=0.0) -> None:
    """Stop the run if OpenMC's peak dose on this design is not within CHECK_LIMIT of Sn's (times
    exp(``margin``), the correction in use). The check is kept as openmc-<tag>.json."""
    t0 = time.time()
    np.save(model.out / f"{tag}-frac.npy", frac)
    np.savez(model.out / f"{tag}-nodes.npz", r=model.r, x=model.x)
    res = check(model, frac, tag, args.particles, CHECK_BATCHES, args.threads, doses)
    mean, std_ = np.array(res["mean"]), np.array(res["std"])
    k = int(mean.argmax())
    ratio = mean[k] / peak(doses * np.exp(margin))
    off = abs(math.log(ratio))
    print(
        f"  early check: OpenMC / Sn {ratio:.2f} +/- {ratio * std_[k] / mean[k]:.2f} "
        f"at the peak ({(time.time() - t0) / 60:.1f} min)",
        flush=True,
    )
    if off > CHECK_LIMIT:
        raise SystemExit(
            f"stopped: this model's peak dose is off by a factor {math.exp(off):.2f}. Use a "
            f"better model, or layers --correct {model.out / f'openmc-{tag}.json'}; "
            "--check-after 0 runs without this check."
        )


# --- Command line ---


def plot(model: Model, frac, title: str, path: Path) -> None:
    """The design on a section through the axis, cells blended by volume fraction."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from scripts.standard import FIXED, NAMES, blend, colour, draw_section

    fig, ax = plt.subplots(figsize=(6.4, 8.6))
    draw_section(ax, model.spec, model.r, model.x, blend(frac, model.candidates))
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("r (cm), mirrored")
    ax.set_title(title, fontsize=10)
    top = frac[~model.fixed].max(axis=0)
    handles = [
        Patch(fc=colour(c), label=NAMES.get(c, str(c)))
        for c, most in zip(model.candidates, top, strict=True)
        if c != sn.VOID and most > 0.05
    ]
    handles.append(Patch(fc="white", ec="#999", label="void"))
    handles += [Patch(fc=c, label=n) for n, c in FIXED.items()]
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def report_check(name, res, bare, factor):
    """Print a design's OpenMC doses against the limit, the unshielded peak / ``factor``."""
    mean, std_, sn_ = (np.array(res[k]) for k in ("mean", "std", "sn"))
    top, k = int(np.argmax(bare["mean"])), int(mean.argmax())
    ratio = mean[k] / bare["mean"][top] * factor
    sd = ratio * math.hypot(std_[k] / mean[k], bare["std"][top] / bare["mean"][top])
    print(
        f"{name}: {res['mass']:.1f} kg, OpenMC peak {mean[k]:.4e} pSv/s in segment {k} = "
        f"{ratio:.3f} +/- {sd:.3f} of the limit (attenuation {factor / ratio:.0f}); Sn / OpenMC "
        f"per segment {(sn_ / mean).min():.2f} to {(sn_ / mean).max():.2f}",
        flush=True,
    )


TOL_HELP = (
    "of the solves. Do not loosen it: against 1e-8, doses of two thick D-T walls were up to 2.5%% "
    "and 10%% low at 1e-6, and on the first 6%% at 1e-5 and 28%% at 1e-4"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("problem")
    ap.add_argument("command", choices=["limit", "search", "layers", "plot", "check"])
    ap.add_argument("--source", choices=std.SOURCES)
    ap.add_argument("--coarse", action="store_true", help="on the coarse model (standard.COARSE)")
    ap.add_argument("--name", default="loop")
    ap.add_argument("--start", type=int, help="fill the design region with this at the start")
    ap.add_argument("--resume", type=Path, help="or start from this design (NAME-frac.npy)")
    ap.add_argument("--ranks", type=int, default=12)
    ap.add_argument("--tol", type=float, default=1e-6, help=TOL_HELP)
    ap.add_argument("--flux-dir", type=Path, default=Path.home() / "adjutant-scratch")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--per-stage", type=int, default=30, help="most iterations at one kappa")
    ap.add_argument("--tau", type=float, default=1.0, help="first trust region")
    ap.add_argument("--tau-max", type=float, default=6.0)
    ap.add_argument("--step", type=float, default=0.3, help="first gross change of ln P per step")
    ap.add_argument("--step-max", type=float, default=1.0)
    ap.add_argument("--stop-gain", type=float, default=0.003, help="small gain, x reference mass")
    ap.add_argument(
        "--materials", type=int, nargs="+", help="limit: fill with these; layers: inside to outside"
    )
    ap.add_argument("--steps", type=int, default=4, help="layers: most steps of a layer")
    ap.add_argument("--from-shape", type=Path, help="layers: start from this NAME-shape.json")
    ap.add_argument("--workers", type=int, default=layers.WORKERS, help="layers: solves at once")
    ap.add_argument(
        "--coarse-slopes", action="store_true", help="layers: slopes from the coarse model"
    )
    ap.add_argument(
        "--slope-azimuthal",
        type=int,
        help=f"layers: azimuthal directions of the slope solves (coarse model: {SLOPE_AZIMUTHAL}; "
        "full: the problem's)",
    )
    ap.add_argument(
        "--check-after",
        type=int,
        default=5,
        help="search: accepted steps before the early OpenMC check (layers: checks its start); "
        "0 for none",
    )
    ap.add_argument("--margin", type=float, default=0.0, help="layers: ln(limit / dose) to keep")
    ap.add_argument(
        "--correct",
        type=Path,
        help="layers: scale each segment's dose by OpenMC / Sn of this check (openmc-NAME.json)",
    )
    ap.add_argument("--save-as", default="layers", help="layers: name of the resulting design")
    ap.add_argument("--design", default="final", help="plot, check: NAME-frac.npy in the run")
    ap.add_argument("--particles", type=int, default=100_000, help="check: per batch")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    layers.WORKERS = args.workers

    spec = std.load(args.problem)
    source = args.source or spec.source
    if spec.objective != "mass":
        ap.error(f"{spec.name} does not have the mass objective")
    name = spec.name
    bare = unshielded(spec, source)
    if args.coarse:
        spec = std.coarse_spec(spec, source)
        name += "-coarse"
    tag = "limit" if args.command == "limit" else args.name
    out = spec.source_runs(source) / f"x{spec.attenuation:g}" / tag
    flux_dir = args.flux_dir / name / f"{source}-x{spec.attenuation:g}-{tag}-{args.command}"
    model = Model(spec, source, out, flux_dir, args.ranks, args.tol)
    ref = {
        "limit": max(bare["mean"]) / spec.attenuation,
        "mass": model.mass(model.filled(spec.reference)),
    }
    if args.command == "limit":
        k = int(np.argmax(bare["mean"]))
        print(
            f"unshielded peak {bare['mean'][k]:.4e} pSv/s (+/- {bare['std'][k]:.1e}) in segment "
            f"{k}; limit {ref['limit']:.4e} pSv/s"
        )
        for m in args.materials or [spec.reference]:
            frac = model.filled(m)
            doses = model.forward(frac, f"filled-{m}")
            k = int(doses.argmax())
            print(
                f"  full of m{m}: {model.mass(frac):7.1f} kg, attenuation "
                f"{bare['mean'][int(np.argmax(bare['mean']))] / doses[k]:.4g} (segment {k})",
                flush=True,
            )
        return
    if args.command == "search":
        start = model.filled(args.start or spec.reference)
        if args.resume:
            start = np.load(args.resume)
        search(model, start, ref, args)
        return
    if args.design == "reference" or args.from_shape:
        frac = model.filled(spec.reference)
    else:
        nodes = out / f"{args.design}-nodes.npz"
        if nodes.exists():
            with np.load(nodes) as f:
                model.set_nodes(f["r"], f["x"])
        frac = np.load(out / f"{args.design}-frac.npy")
    if args.command == "layers":
        if args.from_shape:
            shape = layers.Shape(json.loads(args.from_shape.read_text()))
        else:
            shape = layers.fit(model, frac, args.materials, args.steps)
        slope_model = None
        margin = args.margin
        if args.correct:
            seen = json.loads(args.correct.read_text())
            margin = margin + np.log(np.array(seen["mean"]) / np.array(seen["sn"]))
        if args.coarse_slopes and not args.coarse:
            c = std.coarse_spec(spec, source)
            slope_model = Model(
                c, source, out / "slopes", flux_dir / "slopes", args.ranks, args.tol
            )
        on_coarse = args.coarse or slope_model is not None
        slope_azimuthal = args.slope_azimuthal or (SLOPE_AZIMUTHAL if on_coarse else None)

        def verify(frac, doses):
            if args.check_after > 0:
                early_check(model, frac, doses, f"{args.save_as}-early", args, margin)

        s, frac, doses, _ = layers.tune(
            model,
            shape,
            ref["limit"],
            ref["mass"],
            margin,
            args.iterations,
            args.save_as,
            slope_model,
            slope_azimuthal,
            verify,
        )
        np.save(out / f"{args.save_as}-frac.npy", frac)
        np.savez(out / f"{args.save_as}-nodes.npz", r=model.r, x=model.x)
        (out / f"{args.save_as}-shape.json").write_text(json.dumps(s.layers(), indent=1))
        (out / "candidates.json").write_text(json.dumps(model.candidates))
        print(
            f"{args.save_as}: {model.mass(frac):.2f} kg, x{model.mass(frac) / ref['mass']:.4f} of "
            f"the reference, peak / limit {peak(doses * np.exp(margin)) / ref['limit']:.3f} with "
            "the margin"
        )
        return
    if args.command == "plot":
        title = f"{spec.name}, {source}: {tag} {args.design}, {model.mass(frac):.0f} kg"
        plot(model, frac, title, out / f"{args.design}.png")
    else:
        res = check(model, frac, args.design, args.particles, args.batches, args.threads)
        report_check(args.design, res, bare, spec.attenuation)


if __name__ == "__main__":
    main()
