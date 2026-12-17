"""Generic multigroup library for the δR candidates: runs/mgxs/generic.h5.

Every material in materials.py except U-235 (fissile: δR has no fission term yet) is weighted by
one fixed spectrum (adjutant.mgxs.weighting_spectrum: Maxwellian, 1/E, fission), its density
scaled to about one mean free path, in the same groups as runs/mgxs/mgxs.h5. The base design's
materials are included, so that δR uses the same kind of data for the material a cell has and the
one it might get. Void needs no data. The transport solves keep the problem-weighted library.

Run mgxs.py first (for the groups). Usage: python generic_mgxs.py [--particles N] [--threads T]
"""

import argparse
import os
from pathlib import Path

import materials as mats
import numpy as np

from adjutant import mgxs

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "mgxs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particles", type=int, default=200_000_000)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument(
        "--only",
        type=int,
        nargs="+",
        metavar="ID",
        help="rebuild just these materials and replace their datasets in generic.h5",
    )
    args = ap.parse_args()

    edges = np.load(OUT / "response.npz")["group_edges"]
    candidates = [m for mid, m in mats.candidates().items() if mid != mats.URANIUM]
    if args.only:
        candidates = [m for m in candidates if m.id in args.only]
    work = OUT / "generic"
    work.mkdir(parents=True, exist_ok=True)
    path = OUT / ("generic-part.h5" if args.only else "generic.h5")
    lib = mgxs.generic_library(
        candidates,
        edges,
        path,
        particles=args.particles,
        threads=args.threads,
        cwd=work,
    )
    names = [mgxs.dataset_name(m) for m in lib.domains]
    if args.only:
        import h5py

        with h5py.File(path, "r") as src, h5py.File(OUT / "generic.h5", "r+") as dst:
            for name in names:
                del dst[name]
                src.copy(src[name], dst, name=name)
        path.unlink()
        path = OUT / "generic.h5"
    print(f"\nwrote {names} to {path}")
    print("worst relative std. dev. (groups with >=1% of the flux; matrix entries >=1% of row):")
    for name, row in mgxs.relative_errors(lib).items():
        print(f"  {name}: " + ", ".join(f"{t} {v:.3f}" for t, v in row.items()))


if __name__ == "__main__":
    main()
