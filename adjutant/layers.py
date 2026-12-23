"""A minimum-mass wall (adjutant.minmass) as nested layers of whole materials with real dimensions.

A layer is a stack of cylinders about the axis, all starting at the same x (``back``): step j
fills r < R_j up to x = X_j, with R falling and X rising from step to step, less the source cavity
and the layers inside it. Such a part can be turned or cast, and its faces need not follow the
search's mesh: the solver's mesh gets a plane at every face.

``fit`` reads a search's design this way, keeping each layer's volume. ``tune`` then moves the
faces. With a dozen dimensions left, their slopes are cheapest and most reliable as differences:
each dimension is moved by DELTA and the design solved, WORKERS at a time, which gives the change of
ln D for every segment. The unmoved design is solved again beside them, on as many ranks: at the
default tolerance the rank count alone moved a thick D-T wall's doses by up to 8.5%, more than most
of the moves did. On the coarse model all of these use fewer azimuthal directions, which changed
the slopes by 0.7%. (Slopes from the δR map cost about as much, one adjoint per
zone, and were too low for the side segments.) A small linear program picks the moves that cut mass
most while every segment stays at or below the limit. A step is kept if it lowers

    mass / M_ref + PRICE max(0, ln(D_max / limit) + margin),

and after each solve the slopes are corrected along the step just made to give what it did
(Broyden's update). Last, the dimensions are rounded to ROUND, and faces grown by ROUND, those that
lower the dose most for their mass first, until the rounded design meets the limit.

The slopes may come from another model (``slope_model``), such as the coarse one for the full one:
cheap, but at the rear of the side, where neutrons round the wall's back edge, the two differ too
much for that.
"""

import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from adjutant import sn
from adjutant import standard as std

ROUND = 0.5  # cm, of the final dimensions
GAP = 1.0  # cm: least difference between one step and the next
THIN = 3.0  # cm: a fitted step of a smaller radius is dropped
PRICE = 2.0  # of ln D over the limit, x the reference mass: well above what mass can win back
DELTA = 1.5  # cm, of the differences: less and the change of mesh swamps the effect
WORKERS, WORKER_RANKS = 6, 4  # solves at once for the slopes, and ranks each


class Shape:
    """Layers inside to outside: materials, and a flat vector of dimensions (cm): for each layer
    its back, then R and X of each step."""

    def __init__(self, layers):
        """``layers``: dicts with material, back and steps [[R, X], ...]."""
        self.materials = [int(la["material"]) for la in layers]
        self.counts = [len(la["steps"]) for la in layers]
        self.v = np.array(
            [u for la in layers for u in (la["back"], *np.ravel(la["steps"]))], dtype=float
        )

    def at(self, v) -> "Shape":
        new = object.__new__(Shape)
        new.materials, new.counts, new.v = self.materials, self.counts, np.array(v, dtype=float)
        return new

    def layers(self) -> list[dict]:
        out, i = [], 0
        for m, n in zip(self.materials, self.counts, strict=True):
            steps = self.v[i + 1 : i + 1 + 2 * n].reshape(n, 2)
            out.append({"material": m, "back": float(self.v[i]), "steps": steps.tolist()})
            i += 1 + 2 * n
        return out

    def kinds(self) -> list[str]:
        """What each entry of ``v`` is: back, r or x."""
        return [u for n in self.counts for u in ("back", *(("r", "x") * n))]

    def rows(self):
        """Linear constraints A v <= b that keep each layer's steps in order."""
        a, b, i = [], [], 0
        for n in self.counts:
            for j in range(n - 1):
                r, x = i + 1 + 2 * j, i + 2 + 2 * j
                for hi, lo in ((r, r + 2), (x + 2, x)):  # v[hi] >= v[lo] + GAP
                    row = np.zeros(self.v.size)
                    row[lo], row[hi] = 1.0, -1.0
                    a.append(row)
                    b.append(-GAP)
            i += 1 + 2 * n
        return np.array(a).reshape(-1, self.v.size), np.array(b)

    def bounds(self, layout):
        """Lowest and highest value of each entry of ``v``."""
        lo, hi = [], []
        for kind in self.kinds():
            a, b = {
                "back": (-layout.back, 0.0),
                "r": (GAP, layout.distance),
                "x": (GAP, layout.distance),
            }[kind]
            lo.append(a)
            hi.append(b)
        return np.array(lo), np.array(hi)

    def place(self, model):
        """Put a mesh plane at every face and return the design on it [ir, ix, candidate]."""
        pr = [v for la in self.layers() for v, _ in la["steps"]]
        px = [v for la in self.layers() for v in (la["back"], *(x for _, x in la["steps"]))]
        r, x, _, _ = std.mesh(model.spec.layout, pr, px)
        model.set_nodes(r, x)
        rc, xc = np.meshgrid(sn.cell_centres(r), sn.cell_centres(x), indexing="ij")
        ids = np.where(model.fixed, model.ids, sn.VOID)
        for la in reversed(self.layers()):  # outside first: inner layers overwrite
            inside = np.any([(rc < a) & (xc < b) for a, b in la["steps"]], axis=0)
            ids[~model.fixed & inside & (xc > la["back"])] = la["material"]
        return (ids[..., None] == np.array(model.candidates)).astype(float)

    def text(self) -> str:
        return "; ".join(
            f"m{la['material']} from x = {la['back']:.2f}: "
            + ", ".join(f"r < {a:.2f} to x = {b:.2f}" for a, b in la["steps"])
            for la in self.layers()
        )


def fit(model, frac, materials, steps: int) -> Shape:
    """A design on ``model``'s mesh as nested layers of ``materials`` (inside to outside), each of
    at most ``steps`` steps and with the same volume as in the design. The outermost layer takes
    every other material but void."""
    r, x, L = model.r, model.x, model.spec.layout
    cx = sn.cell_centres(x)
    front = np.flatnonzero((cx > 0) & (cx < L.distance))
    ring = np.pi * np.diff(r**2)
    void = model.candidates.index(sn.VOID)
    layers = []
    for n in range(len(materials)):
        last = n == len(materials) - 1
        cols = [model.candidates.index(m) for m in materials[: n + 1]]
        solid = 1 - frac[..., void] if last else frac[..., cols].sum(-1)
        solid = np.where(model.fixed, 0.0, solid)
        area = (solid * ring[:, None]).sum(0)  # of each column
        hole = np.where(cx < L.cavity, np.pi * L.cavity**2, 0.0)
        r2 = np.where(area > 0, (area + hole) / np.pi, 0.0)  # squared radius of that area
        y = np.maximum.accumulate(r2[front][::-1])[::-1]  # falling with x
        w = np.diff(x)[front]
        y *= (r2[front] * w).sum() / max((y * w).sum(), 1e-30)
        # Best piecewise-constant profile of at most ``steps`` pieces, by dynamic programming.
        size = len(y)
        cost, cut = np.full((steps + 1, size + 1), np.inf), np.zeros((steps + 1, size + 1), int)
        cost[:, 0] = 0.0
        for s in range(1, steps + 1):
            for b in range(1, size + 1):
                for a in range(b):
                    mean = np.average(y[a:b], weights=w[a:b])
                    c = cost[s - 1, a] + (w[a:b] * (y[a:b] - mean) ** 2).sum()
                    if c < cost[s, b] - 1e-12:
                        cost[s, b], cut[s, b] = c, a
        pieces, b, s = [], size, steps
        while b > 0:
            a = cut[s, b]
            pieces.append((np.average(y[a:b], weights=w[a:b]), x[front[b - 1] + 1]))
            b, s = a, s - 1
        out = []
        for q, end in reversed(pieces):
            radius = math.sqrt(q)
            if radius < THIN or (end <= L.cavity and radius <= L.cavity):
                continue
            if out and radius > out[-1][0] - GAP:  # too alike: one step
                out[-1][1] = float(end)
            else:
                out.append([radius, float(end)])
        behind = (area * np.diff(x))[cx < 0].sum() / max(area[front[0]], 1e-30)
        layers.append({"material": materials[n], "back": -min(behind, L.back), "steps": out})
    return Shape(layers)


def differences(model, shape: Shape, tag: str, azimuthal: int | None = None):
    """d ln D / dv [segment, entry] and d mass / dv [entry] (kg/cm) by moving each dimension of
    ``shape``, solved alongside. ``azimuthal``: directions of the solves, if not the model's."""
    lo, hi = shape.bounds(model.spec.layout)
    a, b = shape.rows()
    m0 = model.mass(shape.place(model))
    free = list(range(WORKERS))

    def solve(v, name):
        w = free.pop()
        try:
            m = copy.copy(model)
            m.flux_dir, m.ranks = model.flux_dir / f"slope-{w}", WORKER_RANKS
            m.azimuthal = azimuthal or model.azimuthal
            frac = shape.at(v).place(m)
            return np.log(m.forward(frac, name)), m.mass(frac)
        finally:
            free.append(w)

    def one(i):
        for d in (DELTA, -DELTA):
            v = shape.v.copy()
            v[i] += d
            if lo[i] <= v[i] <= hi[i] and np.all(a @ v <= b + 1e-9):
                break
        else:
            return None
        return d, *solve(v, f"{tag}-d{i}")

    with ThreadPoolExecutor(WORKERS) as pool:
        base = pool.submit(solve, shape.v, f"{tag}-base")
        got = list(pool.map(one, range(shape.v.size)))
    ref = base.result()[0]
    dp, dm = np.zeros((len(ref), shape.v.size)), np.zeros(shape.v.size)
    for i, g in enumerate(got):
        if g is not None:  # else: no room to move this one either way
            d, ln_dose, mass = g
            dp[:, i], dm[i] = (ln_dose - ref) / d, (mass - m0) / d
    return dp, dm


def tune(
    model,
    shape,
    lim,
    m_ref,
    margin,
    iterations,
    name,
    slope_model=None,
    slope_azimuthal=None,
    verify=None,
):
    """Move the faces for the least mass with every segment at or below ``lim`` exp(-margin)
    (``margin``: a number, or one per segment, such as ln(OpenMC / Sn) to correct a cheap model),
    then round the dimensions. ``slope_azimuthal``: directions of the slope solves (differences);
    ``verify(design, doses)`` is called on the starting shape, before any slopes. Returns
    the shape, its design, its segment doses and the history."""
    from scipy.optimize import linprog

    t0, history = time.time(), []
    lo, hi = shape.bounds(model.spec.layout)
    a, b = shape.rows()

    def solve(s, tag):
        frac = s.place(model)
        doses = model.forward(frac, tag)
        return frac, doses, model.mass(frac), np.log(doses / lim) + margin

    def merit(mass, over):
        return mass / m_ref + PRICE * max(0.0, over.max())

    def record(s, mass, over, note):
        k = int(over.argmax())
        e = {"mass": mass, "over": float(over[k]), "segment": k, "note": note, "layers": s.layers()}
        e["elapsed"] = time.time() - t0
        history.append(e)
        (model.out / f"{name}-history.json").write_text(json.dumps(history, indent=1))
        print(
            f"{len(history) - 1:3d} {(time.time() - t0) / 60:5.1f} min  {mass:7.2f} kg  "
            f"ln(D/limit) + margin {over[k]:+.3f} in segment {k}  {note}\n      {s.text()}",
            flush=True,
        )

    def slopes_at(s, tag):
        if slope_model is None:
            return differences(model, s, tag, slope_azimuthal)
        return differences(slope_model, s, f"{tag}-c", slope_azimuthal)

    def learn(dp, move, change):
        return dp + np.outer(change - dp @ move, move) / max(move @ move, 1e-12)

    frac, doses, mass, over = solve(shape, f"{name}-start")
    record(shape, mass, over, "start")
    if verify is not None:
        verify(frac, doses)
    trust, slopes, small = 1.5, None, 0
    for _ in range(iterations):
        if slopes is None:
            slopes = slopes_at(shape, f"{name}-slope")
        dp, dm = slopes
        n = shape.v.size
        # Unknowns: the moves, and the highest remaining excess.
        c = np.append(dm / m_ref, PRICE)
        a_ub = np.block([[dp, -np.ones((len(over), 1))], [a, np.zeros((len(a), 1))]])
        b_ub = np.concatenate([-over, b - a @ shape.v])
        box = [
            (max(-trust, p - v), min(trust, q - v)) for v, p, q in zip(shape.v, lo, hi, strict=True)
        ]
        lp = linprog(c, A_ub=a_ub, b_ub=b_ub, bounds=[*box, (0, None)])
        if lp.status != 0:
            raise RuntimeError(f"no step from {shape.text()}: {lp.message}")
        move = lp.x[:n]
        new = shape.at(shape.v + move)
        f1, d1, m1, o1 = solve(new, f"{name}-step")
        gain = merit(mass, over) - merit(m1, o1)
        record(new, m1, o1, f"trust {trust:.2f}" + ("" if gain > 0 else "  REJECTED"))
        dp = learn(dp, move, o1 - over)
        if gain > 0:
            small = small + 1 if gain < 0.01 * mass / m_ref and o1.max() < 0.02 else 0
            shape, frac, doses, mass, over = new, f1, d1, m1, o1
            # Fresh slopes after a long way; else the corrected ones.
            slopes = None if np.abs(move).max() > 1.0 and slope_model is None else (dp, dm)
            trust = min(trust * 1.3, 3.0)
        else:
            slopes = (dp, dm)
            trust *= 0.5
        if small >= 2 or trust < 0.15:
            break

    # Round, then grow one face at a time; a growth that does not help is undone and not retried.
    v = np.round(shape.v / ROUND) * ROUND
    s = shape.at(v)
    dp, dm = slopes or slopes_at(shape, f"{name}-slope")
    frac, doses, mass, over = solve(s, f"{name}-round")
    record(s, mass, over, "rounded")
    banned = set()
    for _ in range(20):
        if over.max() <= 0:
            break
        best, pick = 0.0, None
        excess = np.maximum(over, 0).sum()
        for i in np.flatnonzero(np.abs(dm) > 0):
            d = math.copysign(ROUND, dm[i])  # the direction that adds mass
            u = v.copy()
            u[i] += d
            if i in banned or not lo[i] <= u[i] <= hi[i] or np.any(a @ u > b + 1e-9):
                continue
            rate = (excess - np.maximum(over + dp[:, i] * d, 0).sum()) / (dm[i] * d)
            if rate > best:
                best, pick = rate, (i, d)
        if pick is None:
            break
        u = v.copy()
        u[pick[0]] += pick[1]
        s1 = shape.at(u)
        f1, d1, m1, o1 = solve(s1, f"{name}-round")
        ok = np.maximum(o1, 0).sum() < excess
        record(s1, m1, o1, "grown" if ok else "grown  REJECTED")
        dp = learn(dp, u - v, o1 - over)
        if ok:
            v, s, frac, doses, over = u, s1, f1, d1, o1
        else:
            banned.add(pick[0])
    s.place(model)  # the mesh of the shape returned
    return s, frac, doses, history
