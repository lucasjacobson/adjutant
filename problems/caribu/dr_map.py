"""δR map of caribu: the first-order change in the response for filling each mesh cell with each
candidate material, from forward and adjoint angular fluxes, of either solver:

* OpenSn (``--solver opensn``, the default): run the solves with --save-fluxes DIR first (same
  mesh, same number of ranks), e.g.

      mpiexec -n 12 python sn_solve.py forward --save-fluxes DIR
      mpiexec -n 12 python sn_solve.py adjoint --save-fluxes DIR
      python dr_map.py DIR --ranks 12

  The candidates are void and every material in the library: by default runs/mgxs/njoy.h5
  (library.py, the generic NJOY library, self-shielded), used for the cell's current material
  too, so each difference compares like with like; --library generic uses the Monte Carlo
  generic library (generic_mgxs.py), --library problem the problem-weighted one (mgxs.py: the
  base design's three materials).

* ADVANTG / Denovo (``--solver advantg``): DIR is an ADVANTG run directory holding forward/ and
  adjoint/ runs made with ``denovo_write_angular_flux true`` (adjutant.advantg). The cross
  sections are ADVANTG's own working library, as Denovo used it (its P_N order and transport
  correction): it holds every material in the MCNP deck, so the candidates are all of them, and
  the mesh, materials, source cells and response come from the run too. ADVANTG's adjoint
  source is the MCNP tally's response without its 1/volume, so δR is divided by the tally
  cell's volume to give 1/cm3-s.

Either way, fissile candidates are left out (δR has no fission term).

Writes runs/sn/dr<tag>.npz: ``dr`` [candidate, ix, iy, iz] in 1/cm3-s (NaN in the source and
target cells, where the source or the response would change too), the candidates, the mesh, and
the per-cell sensitivity to the total cross section. ``--box`` prints the summed δR over the cells
whose centres lie in a box, to compare with a direct re-solve (sn_solve.py --substitute).
"""

import argparse
from pathlib import Path

import numpy as np

from adjutant import advantg, dr, sn

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def in_box(mesh, box):
    masks = [
        (sn.cell_centres(mesh[a]) > lo) & (sn.cell_centres(mesh[a]) < hi)
        for a, lo, hi in zip("xyz", box[0::2], box[1::2], strict=True)
    ]
    return masks[0][:, None, None] & masks[1][None, :, None] & masks[2][None, None, :]


def opensn_inputs(args, p):
    """Sensitivities, cross sections, fissile materials, cells to leave out, response, tag."""
    flux_dir = Path(args.fluxes)
    sens = dr.sensitivities(
        flux_dir / "forward_", flux_dir / "adjoint_", args.ranks, p["x"], p["y"], p["z"]
    )
    sens.update(x=p["x"], y=p["y"], z=p["z"], ids=p["ids"])
    groups = sens["total"].shape[-1]
    xs = {sn.VOID: (np.zeros(groups), np.zeros((1, groups, groups)))}
    library = (
        RUNS
        / "mgxs"
        / {"njoy": "njoy.h5", "generic": "generic.h5", "problem": "mgxs.h5"}[args.library]
    )
    import h5py

    with h5py.File(library, "r") as f:
        names = [n for n in f if n.startswith("m")]
    for name in names:
        xs[int(name[1:])] = dr.read_openmc_xs(library, name)
    fixed = in_box(p, p["source_box"]) | in_box(p, p["target_box"])
    # The response from the flux moments, as a check that the files are complete.
    vol = sens["volume"]
    tgt = in_box(p, p["target_box"])
    # Corner-averaged scalar flux x volume: PWLD's cell integral of phi_0 is V M.sum(0) . phi.
    phi0 = np.einsum("i,xyzig->xyzg", sens["mass"].sum(axis=0), sens["phi"][..., :, 0, :])
    response = float((phi0[tgt] * vol[tgt][:, None]).sum(axis=0) @ p["response"])
    tag = args.prep.removeprefix("prep") + ("" if args.library == "njoy" else f"-{args.library}")
    return sens, xs, set(), fixed, response, tag


def advantg_inputs(args):
    """As opensn_inputs, from an ADVANTG run directory."""
    run = Path(args.fluxes)
    sens = advantg.sensitivities(run)
    xs, fissile = advantg.cross_sections(run, args.transport_correction)
    # ADVANTG's adjoint source is the F4 tally's response function times its multiplier (the
    # source rate) but not divided by the tally volume: dividing by it gives 1/cm3-s.
    import model as caribu

    scale = 1.0 / caribu.TALLY_CELL_VOLUME
    for key in ("total", "phi"):
        sens[key] = sens[key] * scale
    response = sens["response"] * scale
    fixed = (sens["source"].sum(axis=-1) > 0) | (sens["source_adj"].sum(axis=-1) > 0)
    print(
        f"ADVANTG run {run}: {sens['ids'].size} cells, {sens['total'].shape[-1]} groups, "
        f"P{sens['ell'].max()}, {int(fixed.sum())} source and response cells left out"
    )
    tag = "-" + (run.name if run.name.startswith("advantg") else "advantg-" + run.name)
    if args.transport_correction:
        tag += f"-tc{args.transport_correction}"
    return sens, xs, fissile, fixed, response, tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "fluxes", help="directory sn_solve.py --save-fluxes wrote to, or an ADVANTG run directory"
    )
    ap.add_argument("--solver", default="opensn", choices=["opensn", "advantg"])
    ap.add_argument("--ranks", type=int, default=12, help="OpenSn: ranks the solves ran on")
    ap.add_argument(
        "--prep", default="prep-c2", help="OpenSn: the solves' inputs, runs/sn/<PREP>.npz"
    )
    ap.add_argument(
        "--library",
        default="njoy",
        choices=["njoy", "generic", "problem"],
        help="OpenSn: cross sections for δR: njoy.h5 or generic.h5 (every candidate), mgxs.h5",
    )
    ap.add_argument(
        "--transport-correction",
        choices=["diagonal", "none"],
        help="ADVANTG: override the transport correction the run used",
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

    if args.solver == "opensn":
        p = np.load(RUNS / "sn" / f"{args.prep}.npz")
        sens, xs, fissile, fixed, response, tag = opensn_inputs(args, p)
    else:
        if args.library != "njoy":
            ap.error("--library is for OpenSn; ADVANTG uses its own working library")
        sens, xs, fissile, fixed, response, tag = advantg_inputs(args)
    ids = sens["ids"]
    missing = set(np.unique(ids).tolist()) - set(xs)
    if missing:
        raise SystemExit(f"materials {sorted(missing)} are in the mesh but not the library")
    candidates = sorted(set(xs) - fissile)
    dmap = dr.substitution_map(sens, ids, xs, candidates)
    dmap[:, fixed] = np.nan

    out = RUNS / "sn" / f"dr{tag}.npz"
    np.savez(
        out,
        dr=dmap,
        candidates=np.array(candidates),
        ids=ids,
        x=sens["x"],
        y=sens["y"],
        z=sens["z"],
        total_sensitivity=sens["total"],
        volume=sens["volume"],
        response=response,
    )
    print(f"response from the forward flux: {response:.5e} /cm3-s")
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
        sel = in_box(sens, b)
        k = candidates.index(mat)
        print(
            f"box {b} filled with m{mat}: {sel.sum()} cells (were {np.unique(ids[sel]).tolist()}),"
            f" summed δR {np.nansum(dmap[k][sel]):+.5e} ({np.nansum(dmap[k][sel]) / response:+.4%})"
        )


if __name__ == "__main__":
    main()
