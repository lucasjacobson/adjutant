"""The standard r-z layout that the design problems share, and everything a problem needs on it.

Every problem is the same geometry, symmetric about the x axis (dimensions in cm, ``Layout``):

    r
    30 +---------------------------------------------------------------+
       |                         design region                         |
       |                  (every cell not listed below)                |
     5 |                                                   +----+      |
     3 +=======================================+           |    |      |
       |  source tube (void), SS304 wall 0.5    #  cap      |tally     |
     0 +---------------------------------------+#----------+----+------+
      -15                                      0 0.5       20   22     37  x

- source tube: void, r < 2.5, from the back of the world to x = 0, with a 0.5 cm SS304 wall
  (2.5 < r < 3) and a 0.5 cm SS304 end cap (0 < x < 0.5), the target backing;
- source: a beam-target D-D or D-T source, a 320 keV deuteron beam 1 cm in radius stopping in a
  thin titanium hydride film on the cap's face at x = 0, 10^11 n/s;
- tally: a void cylinder r < 5, 20 < x < 22, where the response is scored;
- design region: everything else inside r < 30, -15 < x < 37, water at the start; vacuum outside.

A problem (problems/standard/<name>/problem.toml) picks the objective (maximize or minimize),
the response (``u235-fission``, U-235 fission per atom in the tally, or ``dose``, the effective
dose rate, AP), the default source, the candidates and any layout changes.
``scripts/standard.py`` runs every step on it; outputs go to problems/standard/<name>/runs/
(runs/<source>/ where they depend on the source).

The Sn solves and the OpenMC checks emit the source isotropically (beam-target's positions and
spectrum, directions uniform): OpenSn's r-z volume sources are isotropic. ``openmc --anisotropic``
gives the real source's answer for comparison.
"""

import json
import math
import os
import re
import subprocess
import sys
import time
import tomllib
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

from adjutant import materials as compendium
from adjutant import mgxs, rz, sn, xslib

SS304 = 331
SOURCES = ("DD", "DT")
RESPONSES = ("u235-fission", "dose")
FAST = 1e5  # eV: fast-fine groups keep every group of the generic library above this
ORDER = int(os.environ.get("ADJUTANT_ORDER", 3))  # scattering order of the problem libraries
STRENGTH = 1e11  # n/s
BEAM = {"energy": "320 keV", "radius": 1.0}  # deuterons, both sources
FILM = {  # the target film on the cap's face, thicker than the beam's range
    "DD": {"name": "TiD1.5", "density": "2.6 g/cm3", "atoms": "{ Ti = 1.0, D = 1.5 }"},
    "DT": {"name": "TiT1.5", "density": "2.68 g/cm3", "atoms": "{ Ti = 1.0, T = 1.5 }"},
}


SOURCE_DEPTH = 0.05  # cm: thickness of the Sn source layer


@dataclass(frozen=True)
class Layout:
    radius: float = 30.0  # world
    back: float = 15.0  # the world starts at x = -back
    distance: float = 20.0  # source (x = 0) to the tally's front face
    tally_radius: float = 5.0
    tally_length: float = 2.0
    beyond: float = 15.0  # world past the tally
    tube_radius: float = 2.5  # inside
    wall: float = 0.5  # SS304 wall and end cap
    cell: float = 2.0  # target mesh size: 2 cm matched 1 cm to 1% (moderator, D-D)
    # Above 0, a wraparound wall: a void cavity (r and x below ``cavity``) around the source, the
    # design region from there to r and x = distance, and a tally of tally_length outside it, in
    # front (+x) and at the side (+r, x > 0), scored in ``segments`` about ``segment`` cm long.
    # Open to vacuum behind (x = -back). The radius must be distance + tally_length.
    cavity: float = 0.0
    segment: float = 5.5
    # Above 0, a graded mesh: cells at most near_cell for r < near_radius and for
    # -near_back < x < near_front (bands across the grid), at most ``cell`` elsewhere. The tally
    # keeps its length there, however many columns that is.
    near_cell: float = 0.0
    near_radius: float = 8.0
    near_back: float = 3.0
    near_front: float = 12.5

    @property
    def end(self) -> float:
        return self.distance + self.tally_length + self.beyond

    # Boxes (rmin, rmax, xmin, xmax)
    @property
    def world(self):
        return (0.0, self.radius, -self.back, self.end)

    @property
    def tube(self):
        return (0.0, self.tube_radius, -self.back, 0.0)

    @property
    def tube_wall(self):
        return (self.tube_radius, self.tube_radius + self.wall, -self.back, self.wall)

    @property
    def cap(self):
        return (0.0, self.tube_radius, 0.0, self.wall)

    @property
    def source(self):
        """Where the Sn solve puts the source: a thin layer of the cap's inner face, where the
        beam stops (beam-target's film is 5 µm; the whole 0.5 cm cap put the source 0.25 cm nearer
        the tally on average, 3-5% high)."""
        return (0.0, BEAM["radius"], 0.0, SOURCE_DEPTH)

    @property
    def tally(self):
        return (0.0, self.tally_radius, self.distance, self.distance + self.tally_length)

    @property
    def tally_boxes(self) -> list:
        """The boxes the tally is made of: one, or a wraparound wall's front disc and side ring."""
        if self.cavity <= 0:
            return [self.tally]
        return [
            (0.0, self.radius, self.distance, self.end),
            (self.distance, self.radius, 0.0, self.distance),
        ]

    @property
    def segment_edges(self) -> list:
        """Where the segments of a wraparound wall's tally end, in r (front) and x (side)."""
        n = max(1, round((self.distance - self.cavity) / self.segment))
        inner = np.linspace(self.cavity, self.distance, n + 1)
        return [0.0, *(float(round(v, 9)) for v in inner)]

    @property
    def segments(self) -> list:
        """The boxes a wraparound wall's dose limit applies to: rings of the front disc from the
        axis out, the corner, then rings of the side from the corner back to x = 0."""
        e, d = self.segment_edges, self.distance
        pairs = list(zip(e[:-1], e[1:], strict=True))
        front = [(a, b, d, self.end) for a, b in pairs]
        side = [(d, self.radius, a, b) for a, b in reversed(pairs)]
        return [*front, (d, self.radius, d, self.end), *side]

    @property
    def design_boxes(self) -> list | None:
        """The design region of a wraparound wall, else None: all that is not fixed."""
        if self.cavity <= 0:
            return None
        c, d = self.cavity, self.distance
        if not self.tube_radius + self.wall <= c < d:
            raise ValueError("the cavity must hold the tube and end before the tally")
        if abs(self.radius - d - self.tally_length) > 1e-9 or self.beyond:
            raise ValueError("a wall problem needs radius = distance + tally_length and beyond = 0")
        return [(0.0, d, c, d), (c, d, -self.back, c)]


@dataclass
class Spec:
    """A problem: problems/<name>/problem.toml."""

    name: str
    dir: Path
    objective: str  # maximize | minimize | mass (adjutant.minmass)
    response: str
    source: str
    candidates: tuple[int, ...]
    layout: Layout
    groups: str = "fast-fine"  # neutron groups (group_edges)
    start: int = compendium.WATER
    polar: int = 32  # Sn directions (product quadrature)
    azimuthal: int = 64
    order: int = ORDER  # scattering order (P_N) of the library and the solves
    base: Path | None = None  # a problem whose source and library this one uses
    reference: int | None = None  # mass: a wall full of this is the scale of mass
    attenuation: float = 0.0  # mass: limit = the unshielded peak segment dose / this

    @property
    def minimize(self) -> bool:
        return self.objective == "minimize"

    @property
    def gammas(self) -> bool:
        """Coupled neutron-gamma transport: for a dose, which counts both."""
        return self.response == "dose"

    @property
    def runs(self) -> Path:
        return self.dir / "runs"

    def source_runs(self, source: str | None = None) -> Path:
        return self.runs / (source or self.source).lower()

    @property
    def data(self) -> Path:
        """Where the source and library are: runs/, or the base problem's."""
        return (self.base or self.dir) / "runs"

    @property
    def library(self) -> Path:
        return self.data / "mgxs" / "njoy.h5"

    @property
    def response_file(self) -> Path:
        return self.data / "mgxs" / "response.npz"

    @property
    def void_xs(self) -> Path:
        return self.data / "mgxs" / "void.xs"


def load(problem: str | Path) -> Spec:
    """The problem in directory ``problem`` (or problems/standard/<problem>). With ``base`` (another
    problem's directory), keys not given are the base's, and so are the source and library."""
    d = Path(problem)
    if not (d / "problem.toml").exists():
        d = Path(__file__).resolve().parents[1] / "problems" / "standard" / str(problem)
    cfg = tomllib.loads((d / "problem.toml").read_text())
    base = None
    if "base" in cfg:
        base = (d / cfg["base"]).resolve()
        base_cfg = tomllib.loads((base / "problem.toml").read_text())
        if "base" in base_cfg:
            raise ValueError(f"{base} has a base itself")
        for key in ("candidates", "groups", "order", "response"):  # fixed by the library
            if key in cfg and cfg[key] != base_cfg.get(key, cfg[key]):
                raise ValueError(f"{key} must be the base problem's")
        cfg = {**base_cfg, **cfg, "layout": {**base_cfg.get("layout", {}), **cfg.get("layout", {})}}
    names = {f.name for f in fields(Layout)}
    unknown = set(cfg.get("layout", {})) - names
    if unknown:
        raise ValueError(f"unknown layout keys {sorted(unknown)}")
    spec = Spec(
        name=d.name,
        dir=d.resolve(),
        objective=cfg["objective"],
        response=cfg["response"],
        source=cfg.get("source", "DD"),
        candidates=tuple(cfg["candidates"]),
        layout=replace(Layout(), **cfg.get("layout", {})),
        groups=cfg.get("groups", "fast-fine"),
        polar=cfg.get("polar", 32),
        azimuthal=cfg.get("azimuthal", 64),
        order=cfg.get("order", ORDER),
        base=base,
        reference=cfg.get("reference"),
        attenuation=float(cfg.get("attenuation", 0.0)),
    )
    if spec.objective not in ("maximize", "minimize", "mass"):
        raise ValueError(f"objective must be maximize, minimize or mass, not {spec.objective}")
    if (spec.objective == "mass") != (spec.layout.cavity > 0):
        raise ValueError("the mass objective goes with a wraparound wall (layout cavity)")
    if spec.objective == "mass" and spec.reference not in spec.candidates:
        raise ValueError("the mass objective needs a reference material among the candidates")
    if spec.objective == "mass" and spec.attenuation <= 1:
        raise ValueError("the mass objective needs an attenuation above 1")
    if spec.response not in RESPONSES:
        raise ValueError(f"response must be one of {RESPONSES}, not {spec.response}")
    if spec.source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, not {spec.source}")
    if spec.start not in spec.candidates:
        raise ValueError(f"the start material {spec.start} must be a candidate")
    return spec


# --- Mesh ---


def _nodes(planes, cell, near=None):
    """Nodes with a plane at each of ``planes`` and cells at most ``cell``; ``near`` = (lo, hi,
    size): at most ``size`` between lo and hi."""
    if near:
        planes = [*planes, *near[:2]]
    planes = sorted(set(planes))
    counts = []
    for a, b in zip(planes[:-1], planes[1:], strict=True):
        size = near[2] if near and near[0] <= (a + b) / 2 <= near[1] else cell
        counts.append(max(1, math.ceil((b - a) / size - 1e-9)))
    return sn.mesh_nodes(planes, counts)


def mesh(layout: Layout, planes_r=(), planes_x=()):
    """Nodes r, x (a plane on every boundary and at ``planes_r`` and ``planes_x``, cells at most
    ``layout.cell``), the start material map [ir, ix] with water in the design region, and the
    fixed cells [ir, ix]."""
    L = layout
    boxes = [L.world, L.tube, L.tube_wall, L.cap, L.source, L.tally]
    if L.design_boxes:
        boxes += [*L.design_boxes, *L.segments]
    near_r = near_x = None
    if L.near_cell > 0:
        if L.cavity <= 0 and L.distance + L.tally_length > L.near_front + 1e-9:
            raise ValueError("the tally must lie in the fine part of a graded mesh (near_front)")
        near_r = (0.0, L.near_radius, L.near_cell)
        near_x = (-L.near_back, L.near_front, L.near_cell)
    r = _nodes([*planes_r, *(v for b in boxes for v in b[:2])], L.cell, near_r)
    x = _nodes([*planes_x, *(v for b in boxes for v in b[2:])], L.cell, near_x)
    steel = rz.in_box(r, x, L.tube_wall) | rz.in_box(r, x, L.cap)
    fixed = steel | rz.in_box(r, x, L.tube) | rz.in_box(r, x, L.tally)
    if L.design_boxes:
        fixed |= ~np.any([rz.in_box(r, x, b) for b in L.design_boxes], axis=0)
    ids = np.where(fixed, sn.VOID, compendium.WATER)
    ids[steel] = SS304
    return r, x, ids, fixed


def tally_box(spec: Spec, r, x, at: float | None = None):
    """The tally box: the layout's, or with ``at`` (an x coordinate) the mesh column containing
    it, out to the tally radius (a tally moved by the design loop's --tally-step). On a graded
    mesh, the columns that make up the tally's length centred nearest ``at``."""
    if at is None:
        return spec.layout.tally
    if spec.layout.near_cell > 0:
        spans = _tally_spans(spec.layout, x)
        a, b = min(spans, key=lambda s: abs((x[s[0]] + x[s[1]]) / 2 - at))
        return (0.0, spec.layout.tally_radius, float(x[a]), float(x[b]))
    j = int(np.searchsorted(x, at)) - 1
    if not 0 <= j < len(x) - 1:
        raise ValueError(f"tally position {at} is outside the mesh")
    return (0.0, spec.layout.tally_radius, float(x[j]), float(x[j + 1]))


def _tally_spans(L: Layout, x) -> list[tuple[int, int]]:
    """The places on the mesh for a tally past the end cap, as node index pairs: each run of
    columns exactly its length long on a graded mesh, else each column."""
    first = int(np.searchsorted(x, L.wall - 1e-9))
    if L.near_cell <= 0:
        return [(j, j + 1) for j in range(first, len(x) - 1)]
    ends = [(j, int(np.abs(x - x[j] - L.tally_length).argmin())) for j in range(first, len(x) - 1)]
    return [(a, b) for a, b in ends if abs(x[b] - x[a] - L.tally_length) < 1e-6]


def tally_positions(spec: Spec, r, x, fixed):
    """Where --tally-step may put the tally: each place past the end cap (_tally_spans) whose
    cells out to the tally radius are all free (apart from the tally's own). Returns the column
    indices of each, their centres, the tally masks [ir, ix], and the index of the layout's."""
    L = spec.layout
    tally0 = rz.in_box(r, x, L.tally)
    other = fixed & ~tally0
    rows = sn.cell_centres(r) < L.tally_radius
    spans = [(a, b) for a, b in _tally_spans(L, x) if not other[rows, a:b].any()]
    cols = [list(range(a, b)) for a, b in spans]
    masks = []
    for j in cols:
        m = np.zeros_like(fixed)
        m[np.ix_(rows, j)] = True
        masks.append(m)
    start = next((k for k, m in enumerate(masks) if np.array_equal(m, tally0)), None)
    if start is None:
        raise ValueError("the layout's tally is not one of the places it could move to")
    return cols, [float(x[a] + x[b]) / 2 for a, b in spans], masks, start


# --- Source ---


def beam_target_input(source: str) -> str:
    film = FILM[source]
    return f"""# beam-target input for the standard layout's {source} source (adjutant.standard).
[materials."{film["name"]}"]
phase   = "solid"
density = "{film["density"]}"
atoms   = {film["atoms"]}

[regions.film]
material      = "{film["name"]}"
length        = "5 um"  # thicker than the beam's range: the beam stops in it
position_bins = 20

[cases.{source.lower()}]
beam              = "deuteron"
regions           = ["film"]
beam_energy_entry = "{BEAM["energy"]}"
yield_total       = {STRENGTH:g}  # n/s
beam_radius_entry = "{BEAM["radius"]:g} cm"
angle_bin_width   = "3 deg"
energy_bin_width  = "0.01 MeV"
stopping_power    = "icru49"
nuclear_data      = ["drosg"]
beam_direction    = "+x"
entry_position    = ["0 cm", "0 cm", "0 cm"]
"""


def source_h5(spec: Spec, source: str) -> Path:
    return spec.data / source.lower() / "source" / source.lower() / "source.h5"


def make_source(spec: Spec, source: str) -> Path:
    """Run beam-target for ``source`` (once); returns its source.h5."""
    out = source_h5(spec, source)
    if out.exists():
        return out
    top = out.parents[1]
    top.mkdir(parents=True, exist_ok=True)
    toml = top / "source.toml"
    toml.write_text(beam_target_input(source))
    subprocess.run(["beam-target", str(toml), "-o", str(top), "--no-plots"], check=True)
    return out


def openmc_sources(spec: Spec, source: str, isotropic: bool = True):
    """beam-target's sources (one per depth and angle bin); directions uniform if isotropic."""
    import openmc
    from beamtarget.openmc_source import get_openmc_sources

    srcs = get_openmc_sources(make_source(spec, source))
    if isotropic:
        for s in srcs:
            s.angle = openmc.stats.Isotropic()
    return srcs


# --- Library and response ---


def group_edges(fine, name: str = "fast-fine") -> np.ndarray:
    """Neutron group edges (eV, ascending). 'fast-fine': SCALE-44 below FAST and the generic
    library's own groups above (78 groups); otherwise an openmc.mgxs structure (e.g. SCALE-44),
    whose edges must be edges of the generic library."""
    coarse = np.asarray(mgxs.energy_groups("SCALE-44").group_edges, dtype=float)
    fine = np.asarray(fine, dtype=float)
    if name == "fast-fine":
        return np.union1d(coarse[coarse <= FAST], fine[fine > FAST])
    if name == "fine":
        return fine
    return np.asarray(mgxs.energy_groups(name).group_edges, dtype=float)


def dose_coefficients(fine, particle="neutron") -> np.ndarray:
    """Effective dose per fluence, AP (pSv cm²), at each fine group's middle, highest first."""
    import openmc.data

    e, c = openmc.data.dose_coefficients(particle, geometry="AP")
    mid = np.sqrt(fine[1:] * fine[:-1])
    return np.exp(np.interp(np.log(mid), np.log(e), np.log(c)))[::-1]


def endf_dir() -> Path:
    """ENDF-6 evaluations (neutrons/, photoat/): $ADJUTANT_ENDF, else ~/adjutant-data/endf81."""
    return Path(os.environ.get("ADJUTANT_ENDF", Path.home() / "adjutant-data/endf81"))


def build_library(spec: Spec, library: Path | None = None) -> None:
    """The candidates and the fixed materials, mixed from the NJOY library, Bondarenko-shielded
    as infinite media of themselves, collapsed to fast-fine groups at the problem's scattering
    order (P3 unless it sets one); and the response per group (U-235 fission at infinite
    dilution, barns; or dose per fluence, pSv cm²).

    For a dose the library is coupled neutron-gamma (adjutant.gammalib): the neutron groups, then
    the 24 gamma groups, with photon production at infinite dilution; the gamma data are made
    with NJOY on first use (needs njoy on the PATH and ``endf_dir``). Its "group structure" is
    then only group numbers; the energies are in the response file."""
    from adjutant import gammalib

    library = library or xslib.default_library()
    materials = compendium.candidates(sorted({*spec.candidates, SS304}))
    names = set()
    for m in materials.values():
        names |= set(xslib.entries_for([m]))
    if spec.response == "u235-fission":
        names.add("U235")
    lib = xslib.load(library, sorted(names))
    fine, weights = lib["group_edges"], lib["weights"]
    edges = group_edges(fine, spec.groups)
    gam = None
    if spec.gammas:
        nuclides = sorted({n for m in materials.values() for n in m.get_nuclide_atom_densities()})
        elements = sorted({gammalib.element_of(n) for n in nuclides})
        gammalib.build(endf_dir(), Path(library).parent, nuclides, elements, fine, order=spec.order)
        gam = gammalib.load(library, nuclides, elements, spec.order)
    out = {}
    for mid, m in materials.items():
        xs = xslib.collapse(xslib.material_xs(lib, m, shield=True), fine, weights, edges)
        if gam is not None:
            production, photon = gammalib.material_gamma(gam, m)
            production = gammalib.collapse_rows(production, fine, weights, edges)
            xs = gammalib.coupled(xs, production, photon)
        out[f"m{mid}"] = xs
        print(f"m{mid} {m.name}: shielded", flush=True)
    n_n = len(edges) - 1
    n_g = len(gammalib.GAMMA_EDGES) - 1 if gam is not None else 0
    spec.library.parent.mkdir(parents=True, exist_ok=True)
    structure = edges if gam is None else np.arange(n_n + n_g + 1, dtype=float)
    xslib.write_openmc(spec.library, out, structure, order=spec.order)
    if spec.response == "u235-fission":
        per_group = xslib.collapse_vector(lib["entries"]["U235"]["fission"], fine, weights, edges)
    else:
        per_group = xslib.collapse_vector(dose_coefficients(fine), fine, weights, edges)
        if gam is not None:
            per_group = np.concatenate(
                [per_group, dose_coefficients(gammalib.GAMMA_EDGES, "photon")]
            )
    extra = {"gamma_edges": gammalib.GAMMA_EDGES} if gam is not None else {}
    np.savez(
        spec.response_file,
        group_edges=edges,
        response=per_group,
        kind=spec.response,
        neutron_groups=n_n,
        **extra,
    )
    sn.write_void_xs(spec.void_xs, n_n + n_g)
    print(
        f"wrote {spec.library} ({len(out)} materials, {n_n} neutron + {n_g} gamma groups, "
        f"P{spec.order})"
    )


def response_vector(spec: Spec, box=None) -> np.ndarray:
    """Response per group per unit flux integrated over the tally (``box``, default the
    layout's): its mean over the tally (fissions per U-235 atom per second, or pSv/s)."""
    rsp = np.load(spec.response_file)
    scale = 1e-24 if spec.response == "u235-fission" else 1.0  # barns -> cm²
    return rsp["response"] * scale / rz.volume(box or spec.layout.tally)


def source_density(spec: Spec, source: str) -> np.ndarray:
    """Emission per cm³ per group in the Sn source box (highest group first)."""
    cache = spec.data / source.lower() / "source-groups.npz"
    edges = np.load(spec.response_file)["group_edges"]
    if cache.exists():
        c = np.load(cache)
        if np.array_equal(c["group_edges"], edges):
            return c["density"]
    rate = sn.group_strengths(openmc_sources(spec, source), edges)
    n_all = len(np.load(spec.response_file)["response"])
    rate = np.concatenate([rate, np.zeros(n_all - len(rate))])  # no gamma source
    density = rate / rz.volume(spec.layout.source)
    np.savez(cache, group_edges=edges, density=density)
    return density


UNITS = {"u235-fission": "fissions per U-235 atom per s", "dose": "pSv/s"}


# --- Sn ---


def sn_solve(
    spec,
    source,
    mode,
    ids=None,
    library=None,
    save_fluxes=None,
    tally_at=None,
    nodes=None,
    weights=None,
    **kw,
) -> dict:
    """rz.solve on the layout's mesh; ``ids`` defaults to the start design, ``tally_at`` moves
    the tally (tally_box). ``nodes`` = (r, x) replaces the mesh (``ids`` is then needed). On a
    wraparound wall the response is each segment's mean dose (``parts``), times ``weights`` (one
    per segment, default 1). Call under MPI."""
    from mpi4py import MPI

    r, x, start, _ = mesh(spec.layout)
    if nodes is not None:
        r, x = nodes
    if spec.layout.cavity > 0:
        box = spec.layout.segments
        w = np.ones(len(box)) if weights is None else np.asarray(weights, dtype=float)
        response = np.array([v * response_vector(spec, b) for v, b in zip(w, box, strict=True)])
    else:
        box = tally_box(spec, r, x, tally_at)
        response = response_vector(spec, box)
    if MPI.COMM_WORLD.rank == 0:
        source_density(spec, source)  # computed once, then read from the cache by every rank
    MPI.COMM_WORLD.Barrier()
    kw["polar"] = kw.get("polar") or spec.polar
    kw["azimuthal"] = kw.get("azimuthal") or spec.azimuthal
    kw["order"] = kw.get("order") or spec.order
    return rz.solve(
        mode,
        r,
        x,
        start if ids is None else ids,
        library or spec.library,
        spec.layout.source,
        source_density(spec, source),
        box,
        response,
        spec.void_xs,
        save_fluxes=save_fluxes,
        neutron_groups=int(np.load(spec.response_file)["neutron_groups"]),
        **kw,
    )


# --- OpenMC ---


def u235_fission_filter():
    """U-235 microscopic fission cross section (barns) at the temperature nearest 294 K."""
    import openmc
    import openmc.data

    lib = openmc.data.DataLibrary.from_xml()
    path = next(m["path"] for m in lib.libraries if "U235" in m["materials"])
    u235 = openmc.data.IncidentNeutron.from_hdf5(path)
    temp = min(u235.temperatures, key=lambda t: abs(float(t.rstrip("K")) - 294))
    return openmc.EnergyFunctionFilter.from_tabulated1d(u235[18].xs[temp])


def response_tallies(spec: Spec, cells) -> list:
    """The response in ``cells``: U-235 fission (flux x σ_f), or the dose from neutrons and, with
    gammas, from photons (flux x dose coefficients, one tally per particle)."""
    import openmc

    if spec.response == "u235-fission":
        t = openmc.Tally(name="response neutron")
        t.filters = [openmc.CellFilter(cells), u235_fission_filter()]
        t.scores = ["flux"]
        return [t]
    out = []
    for particle in ("neutron", "photon") if spec.gammas else ("neutron",):
        e, c = openmc.data.dose_coefficients(particle, geometry="AP")
        t = openmc.Tally(name=f"response {particle}")
        t.filters = [
            openmc.CellFilter(cells),
            openmc.ParticleFilter([particle]),
            openmc.EnergyFunctionFilter(e, c, interpolation="log-log"),
        ]
        t.scores = ["flux"]
        out.append(t)
    return out


def read_response(spec: Spec, statepoint: Path, parts: bool = False, box=None):
    """The mean response and its standard deviation (OpenMC already scales by the source
    strength); with ``parts``, also {particle: (mean, std)}. ``box``: the tally, if moved."""
    import openmc

    k = (1e-24 if spec.response == "u235-fission" else 1.0) / rz.volume(box or spec.layout.tally)
    each = {}
    with openmc.StatePoint(statepoint) as sp:
        for t in sp.tallies.values():
            if t.name.startswith("response "):
                each[t.name.split()[1]] = (
                    float(t.mean.sum() * k),
                    float(math.sqrt((t.std_dev**2).sum()) * k),
                )
    mean = sum(m for m, _ in each.values())
    std = math.sqrt(sum(sd**2 for _, sd in each.values()))
    return (mean, std, each) if parts else (mean, std)


def settings(spec, source, particles, batches, isotropic=True, windows=None):
    """Fixed-source settings; ``windows`` (cadis_windows) turns weight windows on."""
    import openmc

    s = openmc.Settings()
    if windows:
        s.weight_windows = windows
        s.weight_windows_on = True
    s.run_mode = "fixed source"
    s.particles, s.batches = particles, batches
    s.source = openmc_sources(spec, source, isotropic)
    s.photon_transport = spec.gammas
    s.output = {"tallies": False}
    return s


def csg_model(spec, source, particles, batches, isotropic=True, windows=None):
    """The start design as CSG cylinders about the x axis."""
    import openmc

    L = spec.layout
    if L.cavity > 0:
        raise ValueError("a wraparound wall has no CSG model: use adjutant.minmass's check")
    # One surface per position, shared by every cell that touches it; the world's are vacuum.
    planes, cylinders = {}, {}

    def plane(v):
        if v not in planes:
            edge = v in (L.world[2], L.world[3])
            planes[v] = openmc.XPlane(v, boundary_type="vacuum" if edge else "transmission")
        return planes[v]

    def cylinder(v):
        if v not in cylinders:
            edge = v == L.radius
            cylinders[v] = openmc.XCylinder(r=v, boundary_type="vacuum" if edge else "transmission")
        return cylinders[v]

    def cyl(b):
        reg = -cylinder(b[1]) & +plane(b[2]) & -plane(b[3])
        return reg if b[0] == 0 else reg & +cylinder(b[0])

    water, steel = compendium.material(compendium.WATER), compendium.material(SS304)
    world = cyl(L.world)
    tube = openmc.Cell(name="tube", region=cyl(L.tube))
    wall = openmc.Cell(name="wall", fill=steel, region=cyl(L.tube_wall))
    cap = openmc.Cell(name="cap", fill=steel, region=cyl(L.cap))
    tally = openmc.Cell(name="tally", region=cyl(L.tally))
    fixed = [tube, wall, cap, tally]
    cells = [*fixed]
    design = openmc.Cell(name="design", fill=water, region=world)
    for c in fixed:
        design.region &= ~c.region
    cells.append(design)
    model = openmc.Model(geometry=openmc.Geometry(cells))
    model.materials = openmc.Materials([water, steel])
    model.settings = settings(spec, source, particles, batches, isotropic, windows)
    model.tallies = openmc.Tallies(response_tallies(spec, [tally]))
    return model


def ring_check(
    spec, source, frac, candidates, particles, batches, run_dir, windows=None, tally_at=None
):
    """OpenMC on the ring model of a design (``frac`` [ir, ix, candidate])."""
    import openmc

    r, x, _, _ = mesh(spec.layout)
    box = tally_box(spec, r, x, tally_at)
    tally = rz.in_box(r, x, box)
    model, cells = rz.ring_model(r, x, frac, candidates, tally)
    model.settings = settings(spec, source, particles, batches, windows=windows)
    model.tallies = openmc.Tallies(response_tallies(spec, cells))
    run_dir.mkdir(parents=True, exist_ok=True)
    return read_response(spec, model.run(cwd=run_dir), box=box)


# --- Running solves from Python (the design loop, CADIS) ---


def run_sn(
    spec,
    source,
    mode,
    ids_file,
    lib_file,
    flux_dir,
    ranks,
    log,
    quiet=False,
    tally_at=None,
    extra=(),
) -> float:
    """scripts/standard.py sn under mpiexec, fluxes saved in ``flux_dir``; returns its estimate.
    ``ids_file`` and ``lib_file`` may be None for the start design and library; ``extra``: more
    options for the command."""
    script = Path(__file__).resolve().parents[1] / "scripts" / "standard.py"
    env = dict(os.environ, OMPI_MCA_hwloc_base_use_hwthreads_as_cpus="1")
    cmd = ["mpiexec", "-n", str(ranks), sys.executable, "-u", str(script)]
    cmd += [str(spec.dir), "sn", mode, "--source", source, "--save-fluxes", str(flux_dir)]
    if ids_file is not None:
        cmd += ["--ids", str(ids_file)]
    if lib_file is not None:
        cmd += ["--library", str(lib_file)]
    if tally_at is not None:
        cmd += ["--tally-at", repr(float(tally_at))]
    cmd += [str(v) for v in extra]
    t0 = time.time()
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        proc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    m = re.search(r"estimate: ([0-9.eE+-]+)", Path(log).read_text())
    if proc.returncode != 0 or not m:
        raise RuntimeError(f"{mode} solve failed; see {log}")
    value = float(m.group(1))
    if not quiet:
        print(f"  {mode}: R = {value:.5e} ({time.time() - t0:.0f} s)", flush=True)
    return value


def cadis_windows(
    spec, source, work: Path, ids_file=None, lib_file=None, ranks: int = 12, tally_at=None
):
    """CADIS weight windows (adjutant.cadis) for a design: an adjoint solve of it, saved in
    ``work``, turned into OpenMC weight windows."""
    from adjutant import cadis

    flux_dir = Path(work) / "adjoint-fluxes"
    run_sn(
        spec,
        source,
        "adjoint",
        ids_file,
        lib_file,
        flux_dir,
        ranks,
        Path(work) / "adjoint.log",
        tally_at=tally_at,
    )
    r, x, _, _ = mesh(spec.layout)
    importance = cadis.adjoint_scalar(flux_dir / "adjoint_", ranks, r, x)
    vol = np.pi * np.diff(r**2)[:, None] * np.diff(x)[None, :]
    target = cadis.target_weights(
        importance, source_density(spec, source), rz.in_box(r, x, spec.layout.source), vol
    )
    rsp = np.load(spec.response_file)
    gamma = rsp["gamma_edges"] if "gamma_edges" in rsp else None
    return cadis.weight_windows(r, x, target, rsp["group_edges"], gamma)


# --- Design loop ---


def start_design(spec, r, x, ids, fixed, fill=None, core=None):
    """The start material map: water in the design region, or ``fill`` (a candidate id) there;
    ``core`` = (id, radius) also fills the cells between the cap and the tally (centre r below
    radius) with that candidate."""
    ids = ids.copy()
    for c in [fill, core[0] if core else None]:
        if c is not None and c not in spec.candidates and c != sn.VOID:
            raise ValueError(f"start material {c} is not a candidate of {spec.name}")
    if fill is not None:
        ids[~fixed] = fill
    if core:
        cid, radius = int(core[0]), float(core[1])
        rc, xc = np.meshgrid(sn.cell_centres(r), sn.cell_centres(x), indexing="ij")
        L = spec.layout
        ids[~fixed & (rc < radius) & (xc > L.wall) & (xc < L.distance)] = cid
    return ids


TRIAL_RADII = (5.0, 10.0)  # cm: cores between the cap and the tally (--trial-cores)
# Trial bands, as fractions of the free volume: the contributon finely, flux and importance
# (near the source and near the tally) more coarsely.
BAND_FRACTIONS = {
    "contributon": (0.01, 0.03, 0.1, 0.3),
    "flux": (0.02, 0.1),
    "importance": (0.02, 0.1),
}
SCREEN_WORKERS, SCREEN_RANKS = 6, 4  # coarse solves at once, and ranks each
# Full solves at once (on --ranks each): the adjoint beside the forward, trials in pairs. Two
# 12-rank solves at once took 153 s on the 12 cores, against 203 s in turn; one solve on 24
# ranks was no faster than on 12.
SOLVES_AT_ONCE = 2
# The coarse model, for screening trials and --coarse-first. 16 polar directions, not 8: at 8 the
# model could not tell a good D-T shield (mostly void) from one 1.7x worse, and a loop on it
# found the worse one; the azimuthal count barely matters (16x32 = 16x64 to 0.1%).
COARSE = {"cell": 4.0, "groups": "SCALE-44", "polar": 16, "azimuthal": 32}


def coarse_spec(spec: Spec, source: str) -> Spec:
    """The problem on the coarse screening model (COARSE), in runs/coarse/, with its source and
    library built on first use. A solve takes about 8 s. It ranks large moves like the full model
    but not their size; a loop run on it (--coarse-first) and remapped to the full mesh landed
    within 4% of the full loop's D-T shield in half the time."""
    d = spec.runs / "coarse"
    d.mkdir(parents=True, exist_ok=True)
    layout = replace(spec.layout, cell=COARSE["cell"], near_cell=2 * spec.layout.near_cell)
    shared = coarse_spec(load(spec.base), source).dir if spec.base else None
    lines = [
        "# Coarse screening model of the problem one directory up (adjutant.standard.COARSE).",
        f'objective = "{spec.objective}"',
        f'response = "{spec.response}"',
        f'source = "{spec.source}"',  # runs name theirs, so those of both can share this file
        f"candidates = {list(spec.candidates)}",
        f'groups = "{COARSE["groups"]}"',
        f"polar = {COARSE['polar']}",
        f"azimuthal = {COARSE['azimuthal']}",
        f"order = {spec.order}",
        *([f'base = "{shared.as_posix()}"'] if shared else []),
        *([f"reference = {spec.reference}"] if spec.reference is not None else []),
        *([f"attenuation = {spec.attenuation}"] if spec.attenuation else []),
        "",
        "[layout]",
        *(f"{f.name} = {getattr(layout, f.name)}" for f in fields(Layout)),
    ]
    text = "\n".join(lines) + "\n"
    toml = d / "problem.toml"
    if not toml.exists() or toml.read_text() != text:
        new = d / f"problem.toml.{os.getpid()}"  # then swapped in: another run may be reading it
        new.write_text(text)
        new.replace(toml)
    coarse = load(d)
    make_source(coarse, source)  # once: it returns at once if built
    if not coarse.library.exists():
        build_library(coarse)
    return coarse


def band_regions(fine_r, fine_x, free, fwd, adj) -> dict[str, np.ndarray]:
    """Trial regions from a design's solves: the free cells with the highest forward flux, the
    highest adjoint flux (importance) and the highest contributon (their product, summed over
    groups), each taking the top BAND_FRACTIONS of the free volume. fwd, adj: [ir, ix, g]."""
    vol = np.pi * np.diff(fine_r**2)[:, None] * np.diff(fine_x)[None, :]
    fields_ = {
        "flux": fwd.sum(axis=-1),
        "importance": adj.sum(axis=-1),
        "contributon": (fwd * adj).sum(axis=-1),
    }
    out = {}
    for name, v in fields_.items():
        order = np.argsort(-np.where(free, v, -np.inf), axis=None)
        cum = np.cumsum(vol.ravel()[order])
        total = vol[free].sum()
        for frac in BAND_FRACTIONS[name]:
            n = int(np.searchsorted(cum, frac * total)) + 1
            mask = np.zeros(vol.size, dtype=bool)
            mask[order[:n]] = True
            out[f"{name}{round(frac * 100)}"] = (mask.reshape(vol.shape) & free)[..., None]
    return out


def trial_regions(layout: Layout, r, x) -> dict[str, np.ndarray]:
    """The regions a trial move fills whole (adjutant.design --escapes): cores about the axis
    from the cap to the tally, the tally's radius and twice it. Masks [ir, ix, 1]."""
    rc, xc = np.meshgrid(sn.cell_centres(r), sn.cell_centres(x), indexing="ij")
    between = (xc > layout.wall) & (xc < layout.distance)
    return {f"core{radius:g}": ((rc < radius) & between)[..., None] for radius in TRIAL_RADII}


def quantize(frac: np.ndarray, quantum: float) -> np.ndarray:
    """Fractions [..., candidate] rounded to multiples of ``quantum`` that still sum to 1 in each
    cell (largest remainders round up)."""
    n = round(1 / quantum)
    f = frac / frac.sum(-1, keepdims=True) * n
    steps = np.floor(f)
    short = (n - steps.sum(-1)).astype(int)
    rank = np.argsort(np.argsort(-(f - steps), axis=-1), axis=-1)
    steps += rank < short[..., None]
    return steps / n


def design(spec: Spec, source: str, args) -> list[dict]:
    """adjutant.design.run on the layout: free cells are the design region. With
    --coarse-first, design_coarse_first."""
    if getattr(args, "coarse_first", False):
        return design_coarse_first(spec, source, args)
    return _design(spec, source, args)


COARSE_FINISH = {"tau": 2.0, "step": 0.2}  # trust region the full-model finish starts from


def design_coarse_first(spec: Spec, source: str, args) -> list[dict]:
    """The loop on the coarse model (COARSE) to convergence, escapes included, in
    design/<name>/coarse; then its best design, remapped to the full mesh, finished on the full
    model in design/<name>. Coarse solves take about 8 s against 80 s, and the coarse model
    finds the shape of the design; the finish corrects what it gets wrong (it underrates dense
    metals by 10-30%), starting from a mid-sized trust region (COARSE_FINISH). The finish runs one
    trial phase if an escape helped on the coarse model, none otherwise: its trial phases cost
    most of its time, and on the three standard runs only the first, after coarse escapes, ever
    gained."""
    from copy import copy

    out = spec.source_runs(source) / "design" / args.name
    c = coarse_spec(spec, source)
    t0 = time.time()
    a1 = copy(args)
    a1.coarse_first = False
    print("=== coarse stage", flush=True)
    h1 = _design(c, source, a1, screen_spec=c, out=out / "coarse", flux_name=f"{args.name}-coarse")
    t1 = time.time() - t0
    ok = [e for e in h1 if not e.get("rejected")]
    best = (min if spec.minimize else max)(ok, key=lambda e: e["response"])
    fc = np.load(out / "coarse" / f"iter-{best['iteration']:02d}-frac.npy")
    cand = json.loads((out / "coarse" / "candidates.json").read_text())
    r, x, ids, fixed = mesh(spec.layout)
    cr, cx, _, _ = mesh(c.layout)
    f = rz.remap(fc[:, :, 0, :], cr, cx, r, x)
    tx = best.get("tally_at")  # where --tally-step left the tally, if it moved
    if not args.tally_step and args.tally_at is not None:
        tx = args.tally_at  # held: the full column nearest what was asked, not the coarse one
    if tx is not None:
        _, xs_, masks, _ = tally_positions(spec, r, x, fixed)
        new = masks[int(np.argmin(np.abs(np.array(xs_) - tx)))]
        fixed = (fixed & ~rz.in_box(r, x, spec.layout.tally)) | new
        ids = ids.copy()
        ids[new] = sn.VOID
        print(f"=== the tally is at x = {tx:.2f} after the coarse stage", flush=True)
    for k, cid in enumerate(cand):  # fixed cells exactly as in the full start
        f[fixed, k] = ids[fixed] == cid
    f = quantize(f, args.quantum)
    print(
        f"=== full stage, from coarse iteration {best['iteration']} "
        f"(coarse R = {best['response']:.5e}, {t1 / 60:.0f} min)",
        flush=True,
    )
    a2 = copy(args)
    a2.coarse_first = False
    a2.tau, a2.step = COARSE_FINISH["tau"], COARSE_FINISH["step"]
    used = [e["escape"] for e in h1 if e.get("escape")]
    a2.escapes = min(args.escapes, 1) if used else 0
    print(
        f"=== full stage escapes: {a2.escapes} "
        f"(coarse stage used {', '.join(used) if used else 'none'})",
        flush=True,
    )
    h2 = _design(
        spec, source, a2, start_frac=f[:, :, None, :], start_candidates=cand, start_tally_x=tx
    )
    print(
        f"coarse-first: {(t1 + h2[-1].get('elapsed', 0)) / 60:.0f} min "
        f"({t1 / 60:.0f} coarse, {h2[-1].get('elapsed', 0) / 60:.0f} full)",
        flush=True,
    )
    return h2


def _design(
    spec: Spec,
    source: str,
    args,
    screen_spec: Spec | None = None,
    out: Path | None = None,
    flux_name: str | None = None,
    start_frac: np.ndarray | None = None,
    start_candidates: list | None = None,
    start_tally_x: float | None = None,
) -> list[dict]:
    """The loop on ``spec``: trials screened on ``screen_spec`` (default: the coarse model),
    results in ``out`` (default: design/<name>), starting from ``start_frac`` if given, and
    the tally starting in the column nearest ``start_tally_x`` (default --tally-at), where it
    stays unless --tally-step lets it move."""
    from adjutant import cadis, dr_rz
    from adjutant.design import Problem, Settings, materials, read_library, run

    r, x, ids, fixed = mesh(spec.layout)
    ids = start_design(spec, r, x, ids, fixed, args.start, args.start_core)
    if start_tally_x is None:
        start_tally_x = getattr(args, "tally_at", None)
    moving = getattr(args, "tally_step", 0) > 0 or start_tally_x is not None
    if moving:
        cols, position_x, tally_masks, start_pos = tally_positions(spec, r, x, fixed)
        if start_tally_x is not None:
            start_pos = int(np.argmin(np.abs(np.array(position_x) - start_tally_x)))
            tally0 = rz.in_box(r, x, spec.layout.tally)
            fixed = (fixed & ~tally0) | tally_masks[start_pos]
            ids[tally0] = args.start or compendium.WATER
            ids[tally_masks[start_pos]] = sn.VOID
    d_r, d_x = np.diff(r), np.diff(x)
    chord = (2 / (1 / d_r[:, None] + 1 / d_x[None, :]))[..., None]
    vol = (np.pi * np.diff(r**2)[:, None] * d_x[None, :])[..., None]
    centres = [
        c[..., None] for c in np.meshgrid(sn.cell_centres(r), sn.cell_centres(x), indexing="ij")
    ]
    groups = len(np.load(spec.response_file)["response"])
    flux_dir = args.flux_dir / spec.name / (flux_name or args.name)
    fwd, adj = flux_dir / "forward_", flux_dir / "adjoint_"
    out = out or spec.source_runs(source) / "design" / args.name
    out.mkdir(parents=True, exist_ok=True)

    here = {}  # the tally position of the latest solves, for the screening of their trials

    def solve(mode, ids_file, lib_file, log, slot=None, position=None):
        fd = flux_dir if slot is None else flux_dir / f"slot-{slot}"
        at = None if position is None else position_x[position]
        here["x"] = at
        return run_sn(spec, source, mode, ids_file, lib_file, fd, args.ranks, log, tally_at=at)

    def position_response():
        """The response at every tally position from the last forward fluxes (mean over the
        tally of the per-group response times the flux; the units cancel in the loop)."""
        phi = cadis.adjoint_scalar(fwd, args.ranks, r, x)
        dens = phi @ np.load(spec.response_file)["response"]  # [ir, ix]
        v = vol[..., 0]
        return np.array([(dens * v)[m].sum() / v[m].sum() for m in tally_masks])

    def move_tally(frac, a, b):
        """The tally from columns cols[a] to cols[b]; the material of the columns it enters goes
        to those it leaves."""
        rows = sn.cell_centres(r) < spec.layout.tally_radius
        enters = [j for j in cols[b] if j not in cols[a]]
        leaves = [j for j in cols[a] if j not in cols[b]]
        new = frac.copy()
        void = np.zeros(frac.shape[-1])
        void[problem.candidates.index(sn.VOID)] = 1.0
        for i, j in zip(leaves, enters, strict=True):
            new[rows, i] = frac[rows, j]
            new[rows, j] = void
        return new

    def dr_map(ids_, xs):
        sens = dr_rz.sensitivities(fwd, adj, args.ranks, r, x)
        return dr_rz.substitution_map(sens, ids_[..., 0], xs, problem.candidates)[..., None]

    def regions():
        from adjutant import cadis

        fwd_phi = cadis.adjoint_scalar(fwd, args.ranks, r, x)
        adj_phi = cadis.adjoint_scalar(adj, args.ranks, r, x)
        out_r = band_regions(r, x, ~fixed, fwd_phi, adj_phi)
        if getattr(args, "trial_cores", False):
            out_r.update(trial_regions(spec.layout, r, x))
        return out_r

    coarse_state = {}

    def screen(frac, tag, worker=0, ranks=None):
        """The fractional design on the coarse model: its response."""
        if not coarse_state:
            c = screen_spec or coarse_spec(spec, source)
            cr, cx, _, _ = mesh(c.layout)
            c_groups = len(np.load(c.response_file)["response"])
            c_pure, c_order = read_library(c.library, c_groups)
            if sorted(c_pure) != problem.candidates:
                raise ValueError("the coarse library's materials differ from the full one's")
            import h5py

            with h5py.File(c.library, "r") as f:
                c_edges = f.attrs["group structure"][()]
            coarse_state.update(spec=c, r=cr, x=cx, pure=c_pure, order=c_order, edges=c_edges)
        cs = coarse_state
        fc = rz.remap(frac[:, :, 0, :], r, x, cs["r"], cs["x"])[:, :, None, :]
        ids_c, mixed_c = materials(fc, problem.candidates, cs["pure"], args.quantum)
        used = {
            f"m{i}": cs["pure"][i] for i in np.unique(ids_c) if i in cs["pure"] and i != sn.VOID
        }
        used.update({f"m{i}": xm for i, xm in mixed_c.items()})
        work = out / "screen"
        work.mkdir(exist_ok=True)
        ids_file, lib_file = work / f"ids-{worker}.npy", work / f"lib-{worker}.h5"
        np.save(ids_file, ids_c)
        xslib.write_openmc(lib_file, used, cs["edges"], cs["order"])
        return run_sn(
            cs["spec"],
            source,
            "forward",
            ids_file,
            lib_file,
            flux_dir / f"screen-{worker}",
            ranks or args.ranks,
            work / f"{tag}.log",
            quiet=True,
            tally_at=here.get("x"),
        )

    def screen_many(jobs):
        """screen for many designs, SCREEN_WORKERS at a time on SCREEN_RANKS ranks each."""
        from concurrent.futures import ThreadPoolExecutor

        screen(*jobs[0])  # builds the coarse model once, before the workers start
        slots = list(range(SCREEN_WORKERS))

        def one(job):
            w = slots.pop()
            try:
                return screen(job[0], job[1], worker=w, ranks=SCREEN_RANKS)
            finally:
                slots.append(w)

        with ThreadPoolExecutor(SCREEN_WORKERS) as pool:
            return list(pool.map(one, jobs))

    in_library = sorted(read_library(spec.library, groups)[0])
    if start_candidates is not None and list(start_candidates) != in_library:
        raise ValueError("the start design's candidates differ from the library's")
    s = Settings.from_args(args)
    s.minimize = spec.minimize
    # Materials in the library that are not candidates (the fixed SS304) never fill a cell.
    s.exclude = sorted(
        {*s.exclude, *(c for c in in_library if c not in (sn.VOID, *spec.candidates))}
    )
    problem = Problem(
        start_ids=ids[..., None],
        library=spec.library,
        groups=groups,
        fixed=fixed[..., None],
        chord=chord,
        vol=vol,
        centres=centres,
        density={c: compendium.material(c).density for c in in_library if c != sn.VOID},
        solve=solve,
        dr_map=dr_map,
        trial_regions=regions,
        screen=screen if getattr(args, "screen", True) else None,
        screen_many=screen_many if getattr(args, "screen", True) else None,
        start_frac=start_frac,
        solves_at_once=SOLVES_AT_ONCE,
    )
    if moving:
        problem.positions = [m[..., None] for m in tally_masks]
        problem.position_x = position_x
        problem.start_position = start_pos
        problem.position_response = position_response
        problem.move_tally = move_tally
    (out / "problem.json").write_text(
        json.dumps({"problem": spec.name, "source": source, "objective": spec.objective}, indent=1)
    )
    return run(problem, s, out)
