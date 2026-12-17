"""Inputs for the OpenSn solves of caribu (needs OpenMC, not OpenSn); writes runs/sn/prep.npz.

* The mesh is PADVANTG's ADVANTG mesh for this problem (43 x 44 x 44, planes on every material
  boundary), with each cell's material found at its centre.
* The forward source is beam-target's, emitted isotropically from the beam spot: the cells at the
  end of the beam tube within |y|, |z| < 0.92 cm (the beam has a 1 cm radius). ADVANTG and so
  PADVANTG treated sources the same way. Its group spectrum is beam-target's spectrum
  integrated over angle.
* The adjoint source is the response: U-235 atom density x group fission cross section
  / target volume, over the target, so that sum_g q+_g integral(phi_g) is the fission rate
  density.
* The cross sections and the response's fission cross section come from the generic NJOY library
  (library.py: runs/mgxs/njoy.h5 and njoy-response.npz; the default) or, with --library openmc,
  from the problem's own continuous-energy run (mgxs.py: mgxs.h5 and response.npz). The library
  is recorded in prep.npz, and sn_solve.py uses it.

Run library.py (or mgxs.py) first. Usage: python sn_prep.py [--coarsen N] [--library njoy|openmc]
"""

import argparse
from pathlib import Path

import model as caribu
import numpy as np

from adjutant import sn

HERE = Path(__file__).resolve().parent
MGXS = HERE / "runs" / "mgxs"
OUT = HERE / "runs" / "sn"

# PADVANTG's mesh (problem-1 advantg_template.txt): coarse planes and intervals between them.
MESH_X = ([-20.0, 0.55, 1.05, 1.35, 5.6, 6.35, 6.65, 7.4, 7.9, 20.0], [21, 1, 1, 4, 1, 1, 1, 1, 12])
MESH_YZ = (
    [-20.0, -12.5, -7.5, -5.0, -3.3, -3.0, -2.75, 2.75, 3.0, 3.3, 5.0, 7.5, 12.5, 20.0],
    [7, 5, 3, 2, 1, 1, 6, 1, 1, 2, 3, 5, 7],
)
SPOT = 0.92  # |y|, |z| half-width of the source region; mesh planes at +/-0.9167
SOURCE_BOX = (0.55, 1.05, -SPOT, SPOT, -SPOT, SPOT)
TARGET_BOX = (7.4, 7.9, -5.0, 5.0, -5.0, 5.0)


def region_volume(x, y, z, box) -> float:
    """Volume of the mesh cells whose centre lies inside ``box`` (xmin, xmax, ymin, ...)."""
    vols = []
    for nodes, lo, hi in ((x, box[0], box[1]), (y, box[2], box[3]), (z, box[4], box[5])):
        c = sn.cell_centres(nodes)
        vols.append(np.diff(nodes)[(c > lo) & (c < hi)].sum())
    return float(np.prod(vols))


def coarsen(mesh, factor: int):
    """Divide every interval count by ``factor`` (rounding up), keeping the planes."""
    bounds, ints = mesh
    return bounds, [-(-n // factor) for n in ints]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--coarsen",
        type=int,
        default=2,
        help="divide PADVANTG's interval counts by this; writes prep-c<N>.npz (prep.npz for 1)",
    )
    ap.add_argument("--library", default="njoy", choices=["njoy", "openmc"])
    args = ap.parse_args()
    library, response_file = {
        "njoy": (MGXS / "njoy.h5", MGXS / "njoy-response.npz"),
        "openmc": (MGXS / "mgxs.h5", MGXS / "response.npz"),
    }[args.library]
    mx, myz = coarsen(MESH_X, args.coarsen), coarsen(MESH_YZ, args.coarsen)
    x, y, z = sn.mesh_nodes(*mx), sn.mesh_nodes(*myz), sn.mesh_nodes(*myz)
    ids = sn.material_ids(caribu.geometry(), x, y, z)

    resp = np.load(response_file)
    edges = resp["group_edges"]
    names = sorted({f"m{i}" for i in np.unique(ids) if i != sn.VOID})
    strengths = sn.group_strengths(caribu.source(), edges)
    v_src = region_volume(x, y, z, SOURCE_BOX)
    v_tgt = region_volume(x, y, z, TARGET_BOX)
    if not np.isclose(v_tgt, caribu.TALLY_CELL_VOLUME):
        raise RuntimeError(f"target region volume {v_tgt} != {caribu.TALLY_CELL_VOLUME}")
    response = caribu.u235_atom_density() * resp["sigma"] / v_tgt
    first_up = sn.upscatter_groups(library, names)

    OUT.mkdir(parents=True, exist_ok=True)
    sn.write_void_xs(OUT / "void.xs", len(strengths))
    # ADVANTG-style library without upscatter, for like-for-like comparisons.
    sn.drop_upscatter(library, OUT / "mgxs_noup.h5", names)
    np.savez(
        OUT / ("prep.npz" if args.coarsen == 1 else f"prep-c{args.coarsen}.npz"),
        x=x,
        y=y,
        z=z,
        ids=ids,
        names=np.array(names),
        group_edges=edges,
        source_rate=strengths,  # n/s per group
        source_density=strengths / v_src,  # n/cm3-s per group, over SOURCE_BOX
        response=response,  # 1/cm per cm3, over TARGET_BOX
        source_box=np.array(SOURCE_BOX),
        target_box=np.array(TARGET_BOX),
        first_upscatter=-1 if first_up is None else first_up,
        library=str(library.relative_to(HERE)),
    )
    counts = {int(i): int((ids == i).sum()) for i in np.unique(ids)}
    print(f"mesh {ids.shape} = {ids.size} cells; cells per block {counts}")
    print(f"source {strengths.sum():.4e} n/s over {v_src:.4f} cm3; target {v_tgt} cm3")
    print(f"{len(strengths)} groups; upscatter from group {first_up}; library {library.name}")


if __name__ == "__main__":
    main()
