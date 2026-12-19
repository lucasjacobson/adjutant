"""Check a design from design.py with OpenMC: the Sn mesh as a voxel model, each cell its mixture
of real materials (continuous energy), the beam-target source emitting isotropically, as the
Sn solves have it.

Each voxel's material is its candidates' nuclides mixed by volume fraction (fractions in steps of
design.py's quantum), with each component's thermal scattering tables; where two components
bind the same nuclide differently (H in water and in polyethylene, Be in the metal and in BeO),
the larger component's table is kept. The response is the U-235 fission
rate density over the target voxels, as in sn_solve.py.

``--real`` runs the continuous-geometry model (model.py) instead, to measure the voxelization.
``--geometry rz`` checks a design.py --geometry rz run on rings about the beam axis instead.

Writes runs/design/<name>/openmc-<label>/. Usage:

    python check_design.py --iteration 0 --iteration 18 [--name loop] [--particles N]
    python check_design.py --real
"""

import argparse
import functools
import json
import os
from pathlib import Path

import h5py
import materials as mats
import numpy as np
import openmc
from model import build_model, source, u235_atom_density, u235_fission_filter

from adjutant import sn

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
QUANTUM = 0.05


@functools.cache
def sab_nuclides(table: str) -> frozenset[str]:
    """Nuclides a thermal scattering table applies to, from the data library."""
    for entry in openmc.data.DataLibrary.from_xml().libraries:
        if entry["type"] == "thermal" and table in entry["materials"]:
            with h5py.File(entry["path"]) as f:
                return frozenset(n.decode() for n in f[table].attrs["nuclides"])
    raise KeyError(f"thermal scattering table {table} is not in the data library")


def mixture(components: list[tuple[openmc.Material, float]], name: str) -> openmc.Material | None:
    """Volume-fraction mixture of materials (fractions may sum to less than 1: the rest is void)."""
    dens = {}
    for m, f in components:
        for nuc, n in m.get_nuclide_atom_densities().items():
            dens[nuc] = dens.get(nuc, 0.0) + f * n
    if not dens:
        return None
    out = openmc.Material(name=name)
    for nuc, n in sorted(dens.items()):
        out.add_nuclide(nuc, n)
    out.set_density("sum")
    tables, bound = [], set()
    for m, _ in sorted(components, key=lambda c: -c[1]):
        for table, _frac in m._sab:
            nucs = sab_nuclides(table)
            if table in tables or nucs & bound:
                continue
            tables.append(table)
            bound |= nucs
    for table in tables:
        out.add_s_alpha_beta(table)
    return out


def mixtures(frac, candidates):
    """One OpenMC material (None for void) per distinct mixture, and each cell's index."""
    pure = {c: mats.material(c) for c in candidates if c != sn.VOID}
    steps = np.rint(frac / QUANTUM).astype(np.int64)
    keys, inverse = np.unique(steps.reshape(-1, len(candidates)), axis=0, return_inverse=True)
    made = []
    for i, key in enumerate(keys):
        comps = [
            (pure[candidates[j]], key[j] * QUANTUM)
            for j in np.flatnonzero(key)
            if candidates[j] != sn.VOID
        ]
        made.append(mixture(comps, f"mix {i}"))
    return made, inverse.reshape(frac.shape[:-1])


def settings_and_tally(model, made, target_cells, particles, batches):
    model.materials = openmc.Materials([m for m in made if m is not None])
    s = openmc.Settings()
    s.run_mode = "fixed source"
    s.particles, s.batches = particles, batches
    s.source = source()
    for src in s.source:
        src.angle = openmc.stats.Isotropic()
    s.output = {"tallies": False}
    model.settings = s
    t = openmc.Tally(name="target")
    t.filters = [openmc.CellFilter(target_cells), u235_fission_filter()]
    t.scores = ["flux"]
    model.tallies = openmc.Tallies([t])


def ring_model(m, frac, candidates, particles, batches) -> openmc.Model:
    """Ring model of an r-z design (sn_rz.py's mesh ``m``, frac [ir, ix, 1, candidate]) about
    the x axis: each ring an annulus between two x planes, nested by radius."""
    import model as caribu

    made, inverse = mixtures(frac[:, :, 0], candidates)
    r, x = np.asarray(m["r"], float), np.asarray(m["x"], float)
    cyl = [None] + [openmc.XCylinder(r=v) for v in r[1:]]
    cyl[-1].boundary_type = "vacuum"
    xp = [openmc.XPlane(v) for v in x]
    xp[0].boundary_type = xp[-1].boundary_type = "vacuum"
    cr, cx = sn.cell_centres(r), sn.cell_centres(x)
    target = (cr < caribu.R_TARGET)[:, None] & ((cx > 7.4) & (cx < 7.9))[None, :]
    target_cells, rings = [], []
    for ir in range(len(r) - 1):
        slabs = []
        for ix in range(len(x) - 1):
            c = openmc.Cell(fill=made[inverse[ir, ix]], region=+xp[ix] & -xp[ix + 1])
            slabs.append(c)
            if target[ir, ix]:
                target_cells.append(c)
        region = -cyl[ir + 1] & +xp[0] & -xp[-1]
        if cyl[ir] is not None:
            region &= +cyl[ir]
        rings.append(openmc.Cell(fill=openmc.Universe(cells=slabs), region=region))
    model = openmc.Model(geometry=openmc.Geometry(openmc.Universe(cells=rings)))
    settings_and_tally(model, made, target_cells, particles, batches)
    return model


def voxel_model(p, frac, candidates, particles, batches) -> tuple[openmc.Model, list[int]]:
    """Nested-universe voxel model of the mesh; returns it and the target voxels' cell ids."""
    pure = {c: mats.material(c) for c in candidates if c != sn.VOID}
    steps = np.rint(frac / QUANTUM).astype(np.int64)
    keys, inverse = np.unique(steps.reshape(-1, len(candidates)), axis=0, return_inverse=True)
    inverse = inverse.reshape(frac.shape[:3])
    made = []
    for i, key in enumerate(keys):
        comps = [
            (pure[candidates[j]], key[j] * QUANTUM)
            for j in np.flatnonzero(key)
            if candidates[j] != sn.VOID
        ]
        made.append(mixture(comps, f"mix {i}"))
    x, y, z = (np.asarray(p[a], dtype=float) for a in "xyz")
    xp = [openmc.XPlane(v) for v in x]
    yp = [openmc.YPlane(v) for v in y]
    zp = [openmc.ZPlane(v) for v in z]
    for s in (xp[0], xp[-1], yp[0], yp[-1], zp[0], zp[-1]):
        s.boundary_type = "vacuum"
    target = in_box(p, p["target_box"])
    target_cells, x_cells = [], []
    for ix in range(len(x) - 1):
        y_cells = []
        for iy in range(len(y) - 1):
            z_cells = []
            for iz in range(len(z) - 1):
                c = openmc.Cell(fill=made[inverse[ix, iy, iz]], region=+zp[iz] & -zp[iz + 1])
                z_cells.append(c)
                if target[ix, iy, iz]:
                    target_cells.append(c)
            y_cells.append(
                openmc.Cell(fill=openmc.Universe(cells=z_cells), region=+yp[iy] & -yp[iy + 1])
            )
        x_cells.append(
            openmc.Cell(
                fill=openmc.Universe(cells=y_cells),
                region=+xp[ix] & -xp[ix + 1] & +yp[0] & -yp[-1] & +zp[0] & -zp[-1],
            )
        )
    geom = openmc.Geometry(openmc.Universe(cells=x_cells))
    model = openmc.Model(geometry=geom)
    model.materials = openmc.Materials([m for m in made if m is not None])
    s = openmc.Settings()
    s.run_mode = "fixed source"
    s.particles, s.batches = particles, batches
    s.source = source()
    for src in s.source:
        src.angle = openmc.stats.Isotropic()
    s.output = {"tallies": False}
    model.settings = s
    t = openmc.Tally(name="target")
    t.filters = [openmc.CellFilter(target_cells), u235_fission_filter()]
    t.scores = ["flux"]
    model.tallies = openmc.Tallies([t])
    return model, [c.id for c in target_cells]


def in_box(p, box):
    masks = [
        (sn.cell_centres(p[a]) > lo) & (sn.cell_centres(p[a]) < hi)
        for a, lo, hi in zip("xyz", box[0::2], box[1::2], strict=True)
    ]
    return masks[0][:, None, None] & masks[1][None, :, None] & masks[2][None, None, :]


def response(statepoint: Path, volume: float) -> tuple[float, float]:
    """U-235 fission rate density (1/cm3-s) and its standard deviation."""
    with openmc.StatePoint(statepoint) as sp:
        names = {t.name for t in sp.tallies.values()}
        name = "target" if "target" in names else "U-235 fission (flux x sigma_f, b cm/s)"
        t = sp.get_tally(name=name)
        mean, std = t.mean.sum(), np.sqrt((t.std_dev**2).sum())
    k = u235_atom_density() / volume
    return float(mean * k), float(std * k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="loop")
    ap.add_argument("--prep", default="prep-c2")
    ap.add_argument("--iteration", type=int, action="append", default=[])
    ap.add_argument("--real", action="store_true", help="run the continuous-geometry model")
    ap.add_argument("--particles", type=int, default=1_000_000)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--geometry", choices=["xyz", "rz"], default="xyz", help="as design.py")
    args = ap.parse_args()

    p = np.load(RUNS / "sn" / f"{args.prep}.npz")
    dx, dy, dz = (np.diff(p[a]) for a in "xyz")
    vol = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    target_volume = float(vol[in_box(p, p["target_box"])].sum())
    out = RUNS / "design" / args.name
    runs = [("real", None)] if args.real else [(f"iter{i:02d}", i) for i in args.iteration]
    history = (
        json.loads((out / "history.json").read_text()) if (out / "history.json").exists() else []
    )
    for label, it in runs:
        work = out / f"openmc-{label}"
        work.mkdir(parents=True, exist_ok=True)
        if it is None:
            model = build_model(args.particles, args.batches, isotropic=True)
            volume = 50.0
        else:
            frac = np.load(out / f"iter-{it:02d}-frac.npy")
            from design import LIBRARY, read_library

            saved = out / "candidates.json"
            candidates = (
                json.loads(saved.read_text())
                if saved.exists()
                else sorted(read_library(LIBRARY, len(p["source_rate"]))[0])
            )
            if args.geometry == "rz":
                mesh = np.load(RUNS / "sn" / "rz" / "mesh-r1.npz")
                model = ring_model(mesh, frac, candidates, args.particles, args.batches)
                volume = 50.0  # pi R_target^2 x 0.5 cm
            else:
                model, _ = voxel_model(p, frac, candidates, args.particles, args.batches)
                volume = target_volume
        print(f"=== {label}: {len(model.materials)} materials, target {volume:.4g} cm3", flush=True)
        sp = model.run(cwd=work, threads=args.threads)
        r, s = response(sp, volume)
        line = f"{label}: OpenMC R = {r:.5e} +/- {s / r:.2%}"
        sn_r = next((h["response"] for h in history if h["iteration"] == it), None)
        if sn_r is not None:
            line += f"; Sn {sn_r:.5e} ({sn_r / r - 1:+.2%})"
        print(line, flush=True)
        with open(out / "openmc-check.log", "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
