"""The shield problem's multigroup library and response, from the generic NJOY library.

Mixes the problem's candidates (CANDIDATES, from adjutant.materials) from the per-nuclide NJOY
library (adjutant.njoylib, default ~/adjutant-data/njoy80/xslib.h5, or $ADJUTANT_XSLIB), self-
shields each as an infinite medium of itself (Bondarenko) and collapses it to 'fast-fine' groups:
SCALE-44 below 0.1 MeV and every group of the generic library above (78 groups to 20 MeV), P3. Deep
penetration needs the fast groups: against OpenMC, SCALE-44 is 5.8% low and fast-fine 2.4% (the
full 256 groups 2.1%, at three times the cost). The response, the effective dose per fluence (AP,
pSv cm²), is evaluated at each fine group's middle and collapsed the same way. Writes runs/mgxs/:

  njoy.h5            OpenMC MGXS library, datasets m<id>
  njoy-response.npz  dose per fluence per group (pSv cm², highest group first), the source
                     spectrum per group, and the edges
  void.xs            an OpenSn library for void cells

--groups NAME (an openmc.mgxs group structure such as SCALE-44; 'fine': the library's own
groups; 'fast-fine', the default), --order L and --tag T (written as njoy<T>.h5,
njoy<T>-response.npz and void<T>.xs) are for testing the library's choices.

Usage: python library.py [--library PATH] [--groups NAME] [--order L] [--tag T]
"""

import argparse
from pathlib import Path

import model
import numpy as np
import openmc

from adjutant import materials as compendium
from adjutant import mgxs, sn, xslib

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "mgxs"
ORDER = 3
# The δR candidates (void is always one): hydrogenous moderators (water, polyethylene, the
# hydrides), thermal absorbers (borated and lithium-loaded polyethylene, B4C), dense materials for
# fast neutrons (Fe, stainless steel, Cu, W, Pb) and concrete. Left out of the compendium's other
# entries: air (void already), Al and Zircaloy (light structural, nearly transparent), Be, BeO,
# graphite and D2O (reflectors and moderators: Be multiplies neutrons by (n,2n), and none
# absorbs), and elemental B and Gd (B4C and the loaded polyethylenes are the practical forms).
CANDIDATES = (42, 109, 112, 172, 189, 274, 275, 331, 364, 369, 392, 409, 1001)
FAST = 1e5  # eV: above this, fast-fine keeps every group of the generic library


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", type=Path, default=xslib.default_library())
    ap.add_argument("--groups", default="fast-fine")
    ap.add_argument("--order", type=int, default=ORDER)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    materials = compendium.candidates(CANDIDATES)
    names = set()
    for m in materials.values():
        names |= set(xslib.entries_for([m]))
    lib = xslib.load(args.library, sorted(names))
    fine, weights = lib["group_edges"], lib["weights"]
    if args.groups == "fine":  # the library's own groups, uncollapsed
        edges = np.asarray(fine, dtype=float)
    elif args.groups == "fast-fine":  # SCALE-44 below FAST, the library's own groups above
        coarse = np.asarray(mgxs.energy_groups("SCALE-44").group_edges, dtype=float)
        fine_e = np.asarray(fine, dtype=float)
        edges = np.union1d(coarse[coarse <= FAST], fine_e[fine_e > FAST])
    else:
        groups = mgxs.energy_groups(args.groups, e_max=model.E_MAX)
        edges = np.asarray(groups.group_edges, dtype=float)

    out = {}
    for mid, m in materials.items():
        out[f"m{mid}"] = xslib.collapse(
            xslib.material_xs(lib, m, shield=True), fine, weights, edges
        )
        print(f"m{mid} {m.name}: shielded")
    OUT.mkdir(parents=True, exist_ok=True)
    xslib.write_openmc(OUT / f"njoy{args.tag}.h5", out, edges, order=args.order)

    e, c = openmc.data.dose_coefficients("neutron", geometry="AP")
    mid = np.sqrt(fine[1:] * fine[:-1])
    dose_fine = np.exp(np.interp(np.log(mid), np.log(e), np.log(c)))[::-1]  # highest first
    dose = xslib.collapse_vector(dose_fine, fine, weights, edges)
    spectrum = model.group_spectrum(edges)
    np.savez(OUT / f"njoy{args.tag}-response.npz", group_edges=edges, dose=dose, spectrum=spectrum)
    sn.write_void_xs(OUT / f"void{args.tag}.xs", len(edges) - 1)
    print(f"wrote njoy{args.tag}.h5 ({len(out)} materials, {len(edges) - 1} groups, P{args.order})")
    print(f"dose per fluence {dose.min():.3g}-{dose.max():.3g} pSv cm²")


if __name__ == "__main__":
    main()
