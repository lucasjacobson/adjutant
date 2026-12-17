"""Build adjutant's generic per-nuclide library with NJOY (adjutant.njoylib) from a directory of
ENDF-6 evaluations holding neutrons/ and thermal_scatt/. Resumable: rerun after an interruption.

Usage: python scripts/build_njoylib.py ENDF_DIR OUT_DIR [--processes N] [--only NAME ...]
"""

import argparse

import numpy as np
import openmc.mgxs

from adjutant import njoylib

# SCALE-252 from 1e-5 eV plus the SCALE-44 edges it lacks (as scripts/build_xslib.py).
_FINE = openmc.mgxs.GROUP_STRUCTURES["SCALE-252"]
EDGES = np.unique(np.concatenate([_FINE[_FINE >= 1e-5], openmc.mgxs.GROUP_STRUCTURES["SCALE-44"]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("endf_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--processes", type=int, default=20)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    njoylib.build_all(args.endf_dir, args.out_dir, EDGES, processes=args.processes, only=args.only)


if __name__ == "__main__":
    main()
