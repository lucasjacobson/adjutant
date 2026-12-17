"""Caribu's multigroup library and response from the generic NJOY library: no OpenMC run.

Mixes every material in materials.py from the per-nuclide NJOY library (adjutant.njoylib,
default ~/adjutant-data/njoy80/xslib.h5, or $ADJUTANT_XSLIB), self-shields it (Bondarenko) and
collapses it to SCALE-44 cut at the top source energy (41 groups), P3. Writes runs/mgxs/:

  njoy.h5           OpenMC MGXS library, datasets m<id> for the base design's materials and
                    every candidate (U-235 left out: fissile, and δR has no fission term)
  njoy-response.npz the response: U-235's fission cross section (barns) collapsed to the groups
                    at infinite dilution (the target is a tally in a void cell), and the edges

The base design's thin parts are shielded as slabs: the 3 mm iron window and the 3 mm aluminium
beam-tube wall, with the escape term 1/(2 x 0.3 cm). Water, and every other candidate, is
shielded as an infinite medium of itself.

Usage: python library.py [--library PATH]
"""

import argparse
from pathlib import Path

import materials as mats
import numpy as np
from model import source

from adjutant import mgxs, xslib

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "mgxs"
ORDER = 3
ESCAPE = {mats.IRON: 1 / 0.6, mats.ALUMINUM: 1 / 0.6}  # 1/cm: 1/(mean chord of a 3 mm slab)


def group_edges() -> np.ndarray:
    """SCALE-44 cut at the highest source energy, ascending (eV)."""
    e_max = max(float(np.max(s.energy.x)) for s in source())
    return np.asarray(mgxs.energy_groups("SCALE-44", e_max=e_max).group_edges, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", type=Path, default=xslib.default_library())
    args = ap.parse_args()

    edges = group_edges()
    materials = {mid: m for mid, m in mats.candidates().items() if mid != mats.URANIUM}
    names = set()
    for m in materials.values():
        names |= set(xslib.entries_for([m]))
    lib = xslib.load(args.library, sorted(names | {"U235"}))
    fine, weights = lib["group_edges"], lib["weights"]

    out = {}
    for mid, m in materials.items():
        escape = ESCAPE.get(mid, 0.0)
        xs = xslib.material_xs(lib, m, shield=True, escape=escape)
        out[f"m{mid}"] = xslib.collapse(xs, fine, weights, edges)
        print(f"m{mid} {m.name}: shielded" + (f", escape {escape:.3g}/cm" if escape else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    xslib.write_openmc(OUT / "njoy.h5", out, edges, order=ORDER)
    sigma = xslib.collapse_vector(lib["entries"]["U235"]["fission"], fine, weights, edges)
    np.savez(OUT / "njoy-response.npz", group_edges=edges, sigma=sigma)
    print(f"wrote {OUT / 'njoy.h5'} ({len(out)} materials, {len(edges) - 1} groups, P{ORDER})")
    print(f"wrote {OUT / 'njoy-response.npz'} (U-235 fission, from {args.library})")


if __name__ == "__main__":
    main()
