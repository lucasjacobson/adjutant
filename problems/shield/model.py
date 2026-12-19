"""Shield: a second test problem for the design loop, where the response is lowered, not raised.

A Cf-252 neutron source behind a cylindrical shield, and the neutron dose rate in a small detector
on the far side, all symmetric about the x axis (r-z):

- source: Cf-252 (Watt spectrum, a = 1.025 MeV, b = 2.926 /MeV, cut at 20 MeV), 1e9 n/s,
  uniform and isotropic in a void cylinder r < 1 cm, -1 < x < 1 cm;
- shield: the design volume, r < 30 cm, 5 < x < 35 cm, water at the start (84.8 kg);
- detector: a void cylinder r < 5 cm, 40 < x < 45 cm; the response is the mean neutron dose rate
  in it, effective dose for an anterior-posterior exposure (ICRP 116, openmc.data's
  coefficients), in pSv/s;
- everything else void, the world r < 35 cm, -5 < x < 50 cm, vacuum outside.

Every path from the source to the detector crosses the shield (the shield's shadow covers the
detector, and a neutron leaving the shield's side moves away from the axis for good), so all the
dose comes through it. Neutrons only: the capture gammas that hydrogenous and borated shields make
are left out (a caveat, see the README).

``python model.py`` runs the OpenMC reference: the real (CSG) model, 10^8 histories, in
runs/openmc. Usage: python model.py [--particles N] [--batches B]
"""

import argparse
from pathlib import Path

import numpy as np
import openmc

from adjutant import materials as compendium

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"

STRENGTH = 1e9  # n/s
SOURCE = (0.0, 1.0, -1.0, 1.0)  # rmin, rmax, xmin, xmax (cm)
SHIELD = (0.0, 30.0, 5.0, 35.0)
DETECTOR = (0.0, 5.0, 40.0, 45.0)
WORLD = (0.0, 35.0, -5.0, 50.0)
START = compendium.WATER
E_MAX = 20e6  # eV
WATT = (1.025e6, 2.926e-6)  # a (eV), b (1/eV)


def watt_spectrum(points: int = 4000) -> openmc.stats.Tabular:
    """Cf-252 Watt spectrum, a histogram up to E_MAX (the data's limit)."""
    a, b = WATT
    edges = np.logspace(1, np.log10(E_MAX), points + 1)
    mid = np.sqrt(edges[1:] * edges[:-1])
    p = np.exp(-mid / a) * np.sinh(np.sqrt(b * mid))
    p /= (p * np.diff(edges)).sum()
    return openmc.stats.Tabular(edges, np.append(p, 0.0), interpolation="histogram")


def group_spectrum(edges: np.ndarray) -> np.ndarray:
    """Fraction of source neutrons per group (``edges`` ascending, eV), highest group first."""
    t = watt_spectrum()
    e, p = np.asarray(t.x), np.asarray(t.p)
    cdf = np.concatenate([[0.0], np.cumsum(p[:-1] * np.diff(e))])
    frac = np.diff(np.interp(edges, e, cdf, left=0.0, right=1.0))
    return frac[::-1] / frac.sum()


def dose_function() -> openmc.EnergyFunctionFilter:
    """Effective dose per fluence, AP (pSv cm²), as a tally filter."""
    e, c = openmc.data.dose_coefficients("neutron", geometry="AP")
    return openmc.EnergyFunctionFilter(e, c, interpolation="log-log")


def volume(b) -> float:
    return float(np.pi * (b[1] ** 2 - b[0] ** 2) * (b[3] - b[2]))


def source(domains=None) -> openmc.IndependentSource:
    """The Cf-252 source, uniform in the source cylinder (``domains``: the cells that make it)."""
    r0, r1, x0, x1 = SOURCE
    kw = {"constraints": {"domains": domains}} if domains is not None else {}
    return openmc.IndependentSource(
        space=openmc.stats.Box((x0, -r1, -r1), (x1, r1, r1)),
        angle=openmc.stats.Isotropic(),
        energy=watt_spectrum(),
        strength=STRENGTH,
        **kw,
    )


def settings(particles: int, batches: int, domains) -> openmc.Settings:
    s = openmc.Settings()
    s.run_mode = "fixed source"
    s.particles, s.batches = particles, batches
    s.source = source(domains)
    s.output = {"tallies": False}
    return s


def dose_tally(cells) -> openmc.Tally:
    t = openmc.Tally(name="dose")
    t.filters = [openmc.CellFilter(cells), dose_function()]
    t.scores = ["flux"]
    return t


def dose_rate(statepoint: Path) -> tuple[float, float]:
    """Mean dose rate in the detector (pSv/s) and its standard deviation. OpenMC already scales
    tallies by the source strength (n/s), so only the volume is divided out."""
    with openmc.StatePoint(statepoint) as sp:
        t = sp.get_tally(name="dose")
        mean, std = t.mean.sum(), np.sqrt((t.std_dev**2).sum())
    k = 1.0 / volume(DETECTOR)
    return float(mean * k), float(std * k)


def build_model(particles: int = 1_000_000, batches: int = 10) -> openmc.Model:
    """The real model: CSG cylinders about the x axis."""
    water = compendium.material(START)

    def cyl(b):
        r0, r1, x0, x1 = b
        reg = -openmc.XCylinder(r=r1) & +openmc.XPlane(x0) & -openmc.XPlane(x1)
        return reg if r0 == 0 else reg & +openmc.XCylinder(r=r0)

    world_cyl = openmc.XCylinder(r=WORLD[1], boundary_type="vacuum")
    lo = openmc.XPlane(WORLD[2], boundary_type="vacuum")
    hi = openmc.XPlane(WORLD[3], boundary_type="vacuum")
    src = openmc.Cell(name="source", region=cyl(SOURCE))
    shield = openmc.Cell(name="shield", fill=water, region=cyl(SHIELD))
    det = openmc.Cell(name="detector", region=cyl(DETECTOR))
    rest = openmc.Cell(
        name="void",
        region=-world_cyl & +lo & -hi & ~src.region & ~shield.region & ~det.region,
    )
    model = openmc.Model(geometry=openmc.Geometry([src, shield, det, rest]))
    model.materials = openmc.Materials([water])
    model.settings = settings(particles, batches, [src])
    model.tallies = openmc.Tallies([dose_tally([det])])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particles", type=int, default=1_000_000)
    ap.add_argument("--batches", type=int, default=100)
    args = ap.parse_args()
    out = RUNS / "openmc"
    out.mkdir(parents=True, exist_ok=True)
    sp = build_model(args.particles, args.batches).run(cwd=out)
    d, s = dose_rate(sp)
    print(f"dose rate in the detector: {d:.5e} +/- {s / d:.2%} pSv/s ({d * 3.6e-3:.4g} uSv/h)")


if __name__ == "__main__":
    main()
