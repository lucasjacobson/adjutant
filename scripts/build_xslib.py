"""Build adjutant's generic per-nuclide library (adjutant.xslib) for every nuclide and bound
nuclide in OpenMC's cross section library, once. Resumable: rerun after an interruption.

Usage: python scripts/build_xslib.py OUT_DIR [--per-group N] [--batch N] [--threads N]
       python scripts/build_xslib.py OUT_DIR --list   (entries and estimated cost only)
"""

import argparse

import numpy as np
import openmc.mgxs

from adjutant import xslib

# SCALE-252 from 1e-5 eV plus the SCALE-44 edges it lacks, so SCALE-44 (and caribu's groups,
# SCALE-44 cut at a source energy) collapse from it exactly.
_FINE = openmc.mgxs.GROUP_STRUCTURES["SCALE-252"]
EDGES = np.unique(np.concatenate([_FINE[_FINE >= 1e-5], openmc.mgxs.GROUP_STRUCTURES["SCALE-44"]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--per-group", type=int, default=200_000, help="source neutrons per group")
    ap.add_argument("--batch", type=int, default=25, help="entries per OpenMC run")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    entries = xslib.all_entries()
    n_bound = sum(":" in n for n in entries)
    histories = len(entries) * (EDGES.size - 1) * args.per_group
    print(
        f"{len(entries)} entries ({n_bound} bound), {EDGES.size - 1} groups, "
        f"{histories:.3g} histories (about {histories / 2.6e6 / 3600:.1f} h at 2.6e6/s)",
        flush=True,
    )
    if args.list:
        print(", ".join(entries))
        return
    xslib.build_all(
        args.out_dir,
        EDGES,
        entries,
        batch=args.batch,
        particles_per_group=args.per_group,
        threads=args.threads,
    )


if __name__ == "__main__":
    main()
