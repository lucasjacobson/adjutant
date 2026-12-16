"""δR map of caribu: the first-order change in the response for filling each mesh cell with each
candidate material, from the forward and adjoint solves' flux files.

Run the solves with --save-fluxes DIR first (same mesh, same number of ranks), e.g.

    mpiexec -n 12 python sn_solve.py forward --save-fluxes DIR
    mpiexec -n 12 python sn_solve.py adjoint --save-fluxes DIR
    python dr_map.py DIR --ranks 12

Writes runs/sn/dr<tag>.npz: ``dr`` [candidate, ix, iy, iz] in 1/cm3-s (NaN in the source and
target cells, where the source or the response would change too), the candidates, the mesh, and
the per-cell sensitivity to the total cross section. ``--box`` prints the summed δR over the cells
whose centres lie in a box, to compare with a direct re-solve (sn_solve.py --substitute).

The candidates are void and every material in the library: by default runs/mgxs/generic.h5
(generic_mgxs.py), used for the cell's current material too, so each difference compares like
with like; --library problem uses the solves' own library (the base design's three materials).
"""

import argparse
from pathlib import Path

import numpy as np

from adjutant import dr, sn

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def in_box(p, box):
    masks = [
        (sn.cell_centres(p[a]) > lo) & (sn.cell_centres(p[a]) < hi)
        for a, lo, hi in zip("xyz", box[0::2], box[1::2], strict=True)
    ]
    return masks[0][:, None, None] & masks[1][None, :, None] & masks[2][None, None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fluxes", help="directory sn_solve.py --save-fluxes wrote to")
    ap.add_argument("--ranks", type=int, default=12)
    ap.add_argument("--prep", default="prep-c2")
    ap.add_argument(
        "--library",
        default="generic",
        choices=["generic", "problem"],
        help="cross sections for δR: generic.h5 (every candidate) or the solves' own mgxs.h5",
    )
    ap.add_argument(
        "--box",
        nargs=7,
        action="append",
        default=[],
        metavar=("MAT", "XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="print the summed δR for filling this box with MAT",
    )
    args = ap.parse_args()

    p = np.load(RUNS / "sn" / f"{args.prep}.npz")
    flux_dir = Path(args.fluxes)
    sens = dr.sensitivities(
        flux_dir / "forward_", flux_dir / "adjoint_", args.ranks, p["x"], p["y"], p["z"]
    )
    groups = sens["total"].shape[-1]
    xs = {sn.VOID: (np.zeros(groups), np.zeros((1, groups, groups)))}
    library = RUNS / "mgxs" / ("generic.h5" if args.library == "generic" else "mgxs.h5")
    import h5py

    with h5py.File(library, "r") as f:
        names = [n for n in f if n.startswith("m")]
    for name in names:
        xs[int(name[1:])] = dr.read_openmc_xs(library, name)
    candidates = sorted(xs)
    ids = p["ids"]
    dmap = dr.substitution_map(sens, ids, xs, candidates)
    fixed = in_box(p, p["source_box"]) | in_box(p, p["target_box"])
    dmap[:, fixed] = np.nan

    # The response from the flux moments, as a check that the files are complete.
    vol = sens["volume"]
    tgt = in_box(p, p["target_box"])
    # Corner-averaged scalar flux x volume: PWLD's cell integral of phi_0 is V M.sum(0) . phi.
    weights = dr.pwld_hex_mass().sum(axis=0)
    phi0 = np.einsum("i,xyzig->xyzg", weights, sens["phi"][..., :, 0, :])
    response = float((phi0[tgt] * vol[tgt][:, None]).sum(axis=0) @ p["response"])

    tag = args.prep.removeprefix("prep") + ("" if args.library == "generic" else "-problem")
    out = RUNS / "sn" / f"dr{tag}.npz"
    np.savez(
        out,
        dr=dmap,
        candidates=np.array(candidates),
        ids=ids,
        x=p["x"],
        y=p["y"],
        z=p["z"],
        total_sensitivity=sens["total"],
        volume=vol,
        response=response,
    )
    print(f"response from the forward flux moments: {response:.5e} /cm3-s")
    print(f"wrote {out}")
    for k, c in enumerate(candidates):
        d = dmap[k]
        lo, hi = np.nanargmin(d), np.nanargmax(d)
        print(
            f"  fill with m{c}: δR from {np.nanmin(d):+.3e} (cell {np.unravel_index(lo, d.shape)})"
            f" to {np.nanmax(d):+.3e} (cell {np.unravel_index(hi, d.shape)}), total "
            f"{np.nansum(d):+.3e}"
        )
    for box in args.box:
        mat, b = int(box[0]), [float(v) for v in box[1:]]
        sel = in_box(p, b)
        k = candidates.index(mat)
        print(
            f"box {b} filled with m{mat}: {sel.sum()} cells (were {np.unique(ids[sel]).tolist()}),"
            f" summed δR {np.nansum(dmap[k][sel]):+.5e} ({np.nansum(dmap[k][sel]) / response:+.4%})"
        )


if __name__ == "__main__":
    main()
