"""BNCT beam shaping assembly: an epithermal neutron beam from 18 MeV protons on beryllium.

A cylindrical (r-z) version of a 2021 design, the proton beam along +x, toward the patient.
Dimensions in cm; the target's cooled face is at x = 0 and moves with ``target``:

  - beam tube (void, Al wall) from the back of the world to a 0.21 cm Be target, then cooling
    water, an Al clamp and a 10.16 cm Be multiplier;
  - moderator (80 wt% AlF3, 20% Al), r < 35, -35 < x < 45, lined with 1 mm Cd;
  - 3 mm Cd thermal filter and 5 cm Bi gamma filter, 45 < x < 50.3;
  - air cone from r = 35 to the 7.5 cm aperture at x = 100.3; lead reflector around it all;
  - patient room, r < 40, x > 100.3, lead-walled; the beam is scored on the aperture;
  - borated M-1 concrete outside the lead, which returns some neutrons to the beam.

Beam quality (``METRICS``) follows IAEA, Advances in BNCT (2023), free in air at the aperture:
epithermal flux (0.5 eV - 10 keV) >= 5e8 /cm2/s, fast-neutron and gamma dose per epithermal
fluence <= 7e-13 and 2e-13 Gy cm2, thermal/epithermal flux <= 0.05, J/phi >= 0.7. Doses are
kerma in ICRP soft tissue. J/phi is taken for the epithermal neutrons.

    python model.py source                  # beam-target's source (once)
    python model.py openmc [--particles N]  # the start design in OpenMC
"""

import argparse
import functools
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
sys.path.insert(0, str(HERE.parents[1]))

from adjutant import materials as compendium  # noqa: E402

STRENGTH = 2.85e13  # n/s: 0.3 mA of 18 MeV protons on thick Be
THERMAL, EPITHERMAL = 0.5, 1e4  # eV: upper limits
LIMITS = {"fast": 7e-13, "gamma": 2e-13, "thermal": 0.05}
MIN_FLUX, MIN_DIRECTION = 5e8, 0.7
FLUENTAL = 9001  # the start's moderator: 80 wt% AlF3, 20% Al
# ICRP soft tissue, weight fractions
TISSUE = {
    "H": 0.104472, "C": 0.23219, "N": 0.02488, "O": 0.630238, "Na": 0.00113, "Mg": 0.00013,
    "P": 0.00133, "S": 0.00199, "Cl": 0.00134, "K": 0.00199, "Ca": 0.00023,
}  # fmt: skip


@dataclass(frozen=True)
class Layout:
    target: float = 0.0  # x of the target's cooled face
    back: float = -60.0  # rear face of the reflector
    front: float = 100.3  # the aperture
    reflector: float = 67.7  # radius with the area of the original's 120 cm square
    aperture: float = 7.5
    room: float = 40.0  # patient room radius
    end: float = 180.0
    shield: float = 40.0  # heavy concrete outside the reflector


def fluental():
    import openmc

    m = openmc.Material(material_id=FLUENTAL, name="80% AlF3, 20% Al")
    al, f = openmc.data.atomic_mass("Al27"), openmc.data.atomic_mass("F19")
    alf3 = 0.8 / (al + 3 * f)
    m.add_nuclide("Al27", alf3 + 0.2 / al, "ao")
    m.add_nuclide("F19", 3 * alf3, "ao")
    m.set_density("g/cm3", 1 / (0.8 / 3.1 + 0.2 / 2.6989))
    return m


# --- Responses ---


@functools.cache
def tissue_kerma():
    """Neutron kerma per fluence in tissue: energies (eV) and Gy cm2, from the data library."""
    import openmc
    import openmc.data

    lib = openmc.data.DataLibrary.from_xml()
    where = {m: e["path"] for e in lib.libraries if e["type"] == "neutron" for m in e["materials"]}
    grid = np.geomspace(1e-5, 2e7, 6000)
    total = np.zeros_like(grid)
    for el, w in TISSUE.items():
        iso = openmc.data.isotopes(el)
        mass = sum(a * openmc.data.atomic_mass(n) for n, a in iso)
        for nuc, a in iso:
            if nuc not in where:
                continue
            data = openmc.data.IncidentNeutron.from_hdf5(where[nuc])
            h = data[301].xs["294K"](grid)  # eV b
            total += w * a / mass * openmc.data.AVOGADRO * h * 1e-24  # eV cm2/g
    return grid, total * 1.602176634e-19 * 1e3


def photon_kerma():
    """Photon kerma per fluence in tissue: energies (eV) and Gy cm2."""
    import openmc.data

    e = np.geomspace(1e3, 2e7, 400)
    mu = sum(w * openmc.data.mass_energy_absorption_coefficient(el)(e) for el, w in TISSUE.items())
    return e, mu * e * 1.602176634e-19 * 1e3


def tallies(cells, plane):
    """The aperture's fluxes, doses and outgoing currents, over its ``cells``."""
    import openmc

    bins = openmc.EnergyFilter([0.0, THERMAL, EPITHERMAL, 2e7])
    neutron, photon = openmc.ParticleFilter(["neutron"]), openmc.ParticleFilter(["photon"])
    inside = openmc.CellFilter(cells)
    out = []

    def add(name, filters, score):
        t = openmc.Tally(name=name)
        t.filters, t.scores = filters, [score]
        out.append(t)

    add("flux", [inside, neutron, bins], "flux")
    kn = openmc.EnergyFunctionFilter(*tissue_kerma(), interpolation="log-log")
    add("dose", [inside, neutron, bins, kn], "flux")
    kp = openmc.EnergyFunctionFilter(*photon_kerma(), interpolation="log-log")
    add("gamma", [inside, photon, kp], "flux")
    forward = [openmc.SurfaceFilter([plane]), openmc.CellFromFilter(cells), neutron, bins]
    add("current", forward, "current")
    return openmc.Tallies(out)


def metrics(phi, dose, gamma, current=None) -> dict:
    """Beam quality from [thermal, epithermal, fast] flux, tissue kerma and current."""
    e = phi[1]
    m = {"flux": e, "fast": dose[2] / e, "gamma": gamma / e, "thermal": phi[0] / e}
    if current is not None:
        m["direction"] = current[1] / e
        m["direction_total"] = sum(current) / sum(phi)
    return m


def read(statepoint, volume, area) -> dict:
    """metrics of an OpenMC run, with relative errors ``<name>_err`` of the numerators."""
    import openmc

    bins = {"flux": 3, "dose": 3, "gamma": 1, "current": 3}
    with openmc.StatePoint(statepoint) as sp:
        got = {}
        for name, n in bins.items():
            t = sp.get_tally(name=name)
            k = area if name == "current" else volume
            mean, sd = t.mean.reshape(-1, n), t.std_dev.reshape(-1, n)  # [cell, energy]
            got[name] = (mean.sum(axis=0) / k, np.sqrt((sd**2).sum(axis=0)) / k)
    f, d, g, j = (got[n][0] for n in ("flux", "dose", "gamma", "current"))
    m = metrics(f, d, g[0], j)
    err = {"flux": got["flux"][1][1] / f[1], "fast": got["dose"][1][2] / d[2]}
    err.update(gamma=got["gamma"][1][0] / g[0], thermal=got["flux"][1][0] / f[0])
    err["direction"] = got["current"][1][1] / j[1]
    return {**m, **{f"{k}_err": v for k, v in err.items()}}


def show(m: dict) -> str:
    parts = []
    for k in ("flux", "fast", "gamma", "thermal", "direction", "direction_total"):
        if k in m:
            e = f" ({m[k + '_err']:.1%})" if k + "_err" in m else ""
            parts.append(f"{k} {m[k]:.3g}{e}")
    return ", ".join(parts)


# --- Sources ---

ENDF_P = "/mnt/c/Files/repos/beam-target/tests/data/endf/ENDF-B-VIII.1"


def make_source() -> Path:
    """beam-target: 18 MeV protons, a wobbled Gaussian beam, stopping in 0.21 cm of Be."""
    top = RUNS / "source"
    out = top / "pbe" / "source.h5"
    if out.exists():
        return out
    top.mkdir(parents=True, exist_ok=True)
    data = os.environ.get("ADJUTANT_PROTON_ENDF", ENDF_P)
    (top / "source.toml").write_text(f"""# 18 MeV protons on Be (problems/bnct/model.py)
[materials.Be]
phase   = "solid"
density = "1.848 g/cm3"
atoms   = {{ Be = 1.0 }}

[regions.target]
material          = "Be"
length            = "0.21 cm"
wall_radius       = "4.75 cm"
position_bins     = 7
position_substeps = 60

[cases.pbe]
beam               = "proton"
regions            = ["target"]
beam_energy_entry  = "18 MeV"
yield_total        = {STRENGTH:g}  # n/s
beam_sigma         = "1.55793 cm"
beam_wobble_radius = "1.25703 cm"
beam_max_radius    = "3.5 cm"
angle_bin_width    = "10 deg"
energy_bin_width   = "0.1 MeV"
stopping_power     = "icru49"
nuclear_data       = ["{data}"]
beam_direction     = "+x"
entry_position     = ["-0.21 cm", "0 cm", "0 cm"]
""")
    cmd = ["beam-target", str(top / "source.toml"), "-o", str(top), "--no-plots"]
    subprocess.run(cmd, check=True)
    return out


def sources(target=0.0, isotropic=False, sdef: Path | None = None):
    """OpenMC sources with the target's face at x = ``target``: beam-target's, or an MCNP
    ``sdef`` file's (read_sdef)."""
    import openmc
    from beamtarget.openmc_source import get_openmc_sources

    srcs = read_sdef(sdef) if sdef else get_openmc_sources(make_source())
    for s in srcs:
        if isotropic:
            s.angle = openmc.stats.Isotropic()
        o = np.array(s.space.origin, float)
        o[0] += target
        s.space.origin = o
    return srcs


def read_sdef(path: Path):
    """The 2021 MCNP source: energy bins (si3, sp3), a direction distribution per bin (ds4), a
    radial distribution (si2, sp2) and a uniform depth (si1), about +x."""
    import openmc

    cards, key = {}, None
    for line in Path(path).read_text().splitlines():
        if line.lower().startswith("c") or not line.strip():
            continue
        if line[:5].strip():
            key, *rest = line.split()
            cards[key.lower()] = rest
        else:
            cards[key] += line.split()

    def values(words):
        out = []
        for i, w in enumerate(words):
            if w[0].isalpha():
                continue
            if w.endswith("i"):
                n, a, b = int(w[:-1]), float(words[i - 1]), float(words[i + 1])
                out += [a + (b - a) * k / (n + 1) for k in range(1, n + 1)]
            else:
                out.append(float(w))
        return np.array(out)

    r, pr = values(cards["si2"]), values(cards["sp2"])
    e, pe = values(cards["si3"]) * 1e6, values(cards["sp3"])[1:]
    x0, x1 = values(cards["si1"])
    which = [int(w) for w in cards["ds4"] if not w[0].isalpha()]
    space = {
        "r": openmc.stats.Tabular(r, pr, "linear-linear"),
        "phi": openmc.stats.Uniform(0, 2 * np.pi),
        "z": openmc.stats.Uniform(x0, x1),
    }
    out = []
    for i, p in enumerate(pe / pe.sum()):
        mu, pm = values(cards[f"si{which[i]}"]), values(cards[f"sp{which[i]}"])
        s = openmc.IndependentSource()
        s.space = openmc.stats.CylindricalIndependent(
            **space, origin=(0, 0, 0), r_dir=(0.0, 1.0, 0.0), z_dir=(1.0, 0.0, 0.0)
        )
        s.energy = openmc.stats.Uniform(e[i], e[i + 1])
        s.angle = openmc.stats.PolarAzimuthal(
            mu=openmc.stats.Tabular(mu, pm, "linear-linear"),
            reference_uvw=(1.0, 0.0, 0.0),
            reference_vwu=(0.0, 1.0, 0.0),
        )
        s.strength = STRENGTH * p
        out.append(s)
    return out


# --- OpenMC model of the start design ---


def start_model(L: Layout = Layout(), sdef=None, isotropic=False):
    """The start design in cones and cylinders. Returns the model and its aperture's volume and
    area."""
    import openmc

    void = None
    m = compendium.candidates([4, 13, 25, 28, 55, 189, 392, 99])
    m[FLUENTAL] = fluental()
    concrete = m[99]  # outside the reflector
    planes, cyls = {}, {}

    def px(v):
        return planes.setdefault(v, openmc.XPlane(v))

    def cyl(v):
        return cyls.setdefault(v, openmc.XCylinder(r=v))

    def ring(r0, r1, a, b):
        reg = -cyl(r1) & +px(a) & -px(b)
        return reg if r0 == 0 else reg & +cyl(r0)

    t = L.target
    r_out = L.reflector + L.shield
    x_out = L.back - L.shield
    cells, taken = [], []

    def add(name, fill, region):
        """Cells in priority order: each excludes those before it."""
        for other in taken:
            region = region & ~other
        c = openmc.Cell(name=name, fill=fill, region=region)
        cells.append(c)
        return c

    def solid(name, fill, region):
        c = add(name, fill, region)
        taken.append(region)
        return c

    front2 = L.front + 0.1
    tally = solid("aperture", m[4], ring(0, L.aperture, L.front, front2))
    solid("tube void", void, ring(0, 4.4, x_out, t - 0.21))
    solid("target", m[25], ring(0, 4.75, t - 0.21, t))
    solid("water", m[392], ring(0, 3.8227, t, t + 0.33))
    solid("multiplier", m[25], ring(0, 5.87375, t + 1.8415, t + 12.0015))
    solid("tube and clamp", m[13], ring(0, 5.715, x_out, t + 1.8415))
    solid("gap", m[4], ring(0, 6.0325, x_out, t + 1.8415))
    solid("moderator", m[FLUENTAL], ring(0, 35.0, -35.0, 45.0))
    solid("Cd filter", m[55], ring(0, 35.0, 45.0, 45.3))
    solid("Cd liner", m[55], ring(35.0, 35.1, -35.0, 45.3))
    solid("Bi", m[28], ring(0, 35.0, 45.3, 50.3))
    slope = (35.0 - L.aperture) / (L.front - 50.3)
    apex = L.front + L.aperture / slope
    cone = openmc.XCone(x0=apex, r2=slope**2)
    solid("cone", m[4], -cone & +px(50.3) & -px(L.front))
    solid("room", m[4], ring(0, L.room, L.front, L.end))
    solid("reflector", m[189], ring(0, L.reflector, L.back, L.end))
    world = ring(0, r_out, x_out, L.end)
    add("concrete", concrete, world)
    cyl(r_out).boundary_type = "vacuum"
    px(x_out).boundary_type = px(L.end).boundary_type = "vacuum"
    model = openmc.Model(openmc.Geometry(cells))
    model.materials = openmc.Materials(list(m.values()))
    model.tallies = tallies([tally], px(front2))
    model.settings.run_mode = "fixed source"
    model.settings.source = sources(t, isotropic, sdef)
    model.settings.photon_transport = True
    model.settings.output = {"tallies": False}
    area = np.pi * L.aperture**2
    return model, 0.1 * area, area


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("command", choices=("source", "openmc"))
    p.add_argument("--particles", type=int, default=5_000_000)
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--target", type=float, default=0.0)
    p.add_argument("--end", type=float, default=Layout.end, help="x where the room ends")
    p.add_argument("--sdef", type=Path, help="use this MCNP source file instead of beam-target")
    p.add_argument("--isotropic", action="store_true")
    p.add_argument("--threads", type=int)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--name", default="openmc")
    a = p.parse_args()
    if a.command == "source":
        print(make_source())
        return
    model, vol, area = start_model(Layout(target=a.target, end=a.end), a.sdef, a.isotropic)
    model.settings.batches = a.batches
    model.settings.particles = a.particles // a.batches
    model.settings.seed = a.seed
    run = RUNS / a.name
    run.mkdir(parents=True, exist_ok=True)
    res = read(model.run(cwd=run, threads=a.threads), vol, area)
    (run / "result.json").write_text(json.dumps(res, indent=1))
    print(f"RESULT {a.name}: {show(res)}", flush=True)


if __name__ == "__main__":
    main()
