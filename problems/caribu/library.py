"""Caribu's multigroup library and response from the generic NJOY library: no OpenMC run.

Mixes every material in materials.py from the per-nuclide NJOY library (adjutant.njoylib,
default ~/adjutant-data/njoy80/xslib.h5, or $ADJUTANT_XSLIB), self-shields it (Bondarenko) and
collapses it to SCALE-44 cut at the top source energy (41 groups), P3. Writes runs/mgxs/:

  njoy.h5           OpenMC MGXS library, datasets m<id> for the base design's materials and
                    PADVANTG's candidates (materials.PADVANTG; the solves' default library)
  njoy-reflector.h5 the same with the newer list (materials.CANDIDATES), for design.py --library
  njoy-response.npz the response: U-235's fission cross section (barns) collapsed to the groups
                    at infinite dilution (the target is a tally in a void cell), and the edges

The base design's thin parts are shielded as slabs: the 3 mm iron window and the 3 mm aluminium
beam-tube wall, with the escape term 1/(2 x 0.3 cm). Water, and every other candidate, is
shielded as an infinite medium of itself. U-235 is left out of both: it is fissile, and δR has
no fission term. --set builds one of the two only.

Usage: python library.py [--set reflector|padvantg] [--library PATH]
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
    ap.add_argument("--set", choices=sorted(mats.SETS), help="build one candidate list only")
    args = ap.parse_args()
    sets = [args.set] if args.set else sorted(mats.SETS)

    edges = group_edges()
    materials = {
        mid: m
        for name in sets
        for mid, m in mats.candidates(mats.SETS[name]).items()
        if mid != mats.URANIUM
    }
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
    for name in sets:
        lib_file = OUT / mats.LIBRARIES[name]
        ids = [mid for mid in mats.candidates(mats.SETS[name]) if mid != mats.URANIUM]
        xslib.write_openmc(lib_file, {f"m{i}": out[f"m{i}"] for i in ids}, edges, order=ORDER)
        print(f"wrote {lib_file} ({len(ids)} materials, {len(edges) - 1} groups, P{ORDER})")
    sigma = xslib.collapse_vector(lib["entries"]["U235"]["fission"], fine, weights, edges)
    np.savez(OUT / "njoy-response.npz", group_edges=edges, sigma=sigma)
    print(f"wrote {OUT / 'njoy-response.npz'} (U-235 fission, from {args.library})")


if __name__ == "__main__":
    main()
