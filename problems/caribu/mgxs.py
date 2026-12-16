"""Multigroup library for caribu, weighted by the problem's own continuous-energy flux.

Runs the continuous-energy model (model.py) with material-wise MGXS tallies and writes runs/mgxs/:
  mgxs.h5       OpenMC MGXS library: datasets m13 (Al 6061), m172 (Fe), m392 (H2O) at 294 K, in
                the chosen group structure cut at the top source energy (SCALE-44 -> 41 groups)
  response.npz  the response: group-averaged U-235 fission cross section over the target (barns),
                the Monte Carlo group flux there, and the group edges
and prints the worst statistical errors.

Usage: python mgxs.py [--particles N] [--batches B] [--threads T] [--groups NAME] [--order L]
                      [--reuse]
"""

import argparse
import os

import numpy as np
from model import TALLY_CELL, TALLY_CELL_VOLUME, build_model, u235_atom_density, u235_fission_filter

from adjutant import mgxs

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particles", type=int, default=1_000_000)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--groups", default="SCALE-44")
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--reuse", action="store_true", help="re-export from the existing statepoint")
    args = ap.parse_args()

    model = build_model(args.particles, args.batches)
    # Drop groups above the source's highest energy: nothing ever reaches them.
    groups = mgxs.energy_groups(args.groups, e_max=mgxs.source_max_energy(model))
    lib = mgxs.add_library(model, groups=groups, legendre_order=args.order)
    cell = model.geometry.get_all_cells()[TALLY_CELL]
    mgxs.add_group_response(model, "response", cell, u235_fission_filter(), lib.energy_groups)

    out = os.path.join(HERE, "runs", "mgxs")
    os.makedirs(out, exist_ok=True)
    if args.reuse:
        sp_path = os.path.join(out, f"statepoint.{args.batches}.h5")
    else:
        sp_path = model.run(cwd=out, threads=args.threads)

    names = mgxs.export_opensn(lib, sp_path, os.path.join(out, "mgxs.h5"))
    resp = mgxs.group_response(sp_path, "response")
    np.savez(
        os.path.join(out, "response.npz"),
        group_edges=lib.energy_groups.group_edges,  # ascending eV
        **resp,
    )

    edges = lib.energy_groups.group_edges
    print(
        f"\n{args.groups} below {edges[-1]:.3g} eV ({lib.energy_groups.num_groups} groups), "
        f"P{args.order}: {names}"
    )
    print("worst relative std. dev. (groups with >=1% of the material's flux; matrix entries")
    print("with >=1% of their row):")
    for name, row in mgxs.relative_errors(lib).items():
        print(f"  {name}: " + ", ".join(f"{t} {v:.3f}" for t, v in row.items()))
    print("worst |absorption - (total - nu-scatter)| / absorption, same groups:")
    print("  " + ", ".join(f"{k} {v:.3%}" for k, v in mgxs.absorption_balance(lib).items()))

    # The group collapse preserves the continuous-energy response by construction; check it.
    scale = u235_atom_density() / TALLY_CELL_VOLUME
    rate = resp["rate"].sum() * scale
    err = np.sqrt((resp["rate_std"] ** 2).sum()) * scale
    print(f"response from group tallies: {rate:.5e} +/- {err:.1e} fission/cm^3-s")
    print(f"zero-flux groups in cell {TALLY_CELL}: {np.flatnonzero(resp['flux'] == 0).tolist()}")


if __name__ == "__main__":
    main()
