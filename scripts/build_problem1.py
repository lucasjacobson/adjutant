"""Build the continuous-energy OpenMC model for PADVANTG problem-1.

Starts from the openmc_mcnp_adapter conversion of mcnp_full.i, then:
  * drops the far-away "dummy" cells (they only existed so ADVANTG would load
    every candidate material) and the imp:n=0 graveyard, and puts vacuum
    boundaries on the +/-20 cm outer box;
  * keeps every material in materials.xml so later multigroup steps can use them;
  * rebuilds the D-D beam source from mcnp_source.txt (disk, angle bins with
    angle-dependent energy spectra);
  * adds tally F204: U-235 fission rate density in void cell 131.

Usage: python build_problem1.py [--particles N] [--batches B] [--outdir DIR]
"""

import argparse
import math
from pathlib import Path

import numpy as np
import openmc
import openmc.data

from mcnp_cards import dist, read_cards

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "problem-1"

# Physical constants for the MCNP fm204 multiplier (see mcnp_tallies.txt)
SOURCE_STRENGTH = 1e11  # n/s
FM204 = 4.89368e9  # S * 1e-24 * rho * NA / A for U-235
TALLY_CELL = 131
TALLY_CELL_VOLUME = 0.5 * 10.0 * 10.0  # rpp 7.4..7.9 x -5..5 x -5..5


def build_source(src_file: Path, disk_cell: openmc.Cell) -> list[openmc.IndependentSource]:
    cards = read_cards(src_file)

    # Angular bins: si3 H (bin edges in mu w.r.t. vec = +x), sp3 bin probabilities
    opt, mu_edges, mu_p = dist(cards, 3)
    assert opt == "H" and len(mu_edges) == len(mu_p) and mu_p[0] == 0.0
    # ds4 S: one energy distribution per angular bin
    ds = cards["ds4"]
    assert ds[0].upper() == "S"
    e_dists = [int(x) for x in ds[1:]]
    assert len(e_dists) == len(mu_edges) - 1

    # Spatial: disk radius 1 cm at x = 1.0, axis +x, depth 3.3 um (ignored; << mesh)
    x0 = 1.0
    depth = 3.3e-4
    box = openmc.stats.Box([x0, -1.0, -1.0], [x0 + depth, 1.0, 1.0])

    # OpenMC scales tallies by total source strength, so normalize to 1 to get
    # results per source neutron (as MCNP reports them).
    total_p = sum(mu_p[1:])
    sources = []
    for k, n in enumerate(e_dists):
        p = mu_p[k + 1] / total_p
        if p <= 0:
            continue
        eopt, e_mev, e_p = dist(cards, n)
        assert eopt == "A"
        energy = openmc.stats.Tabular(np.array(e_mev) * 1e6, e_p, interpolation="linear-linear")
        angle = openmc.stats.PolarAzimuthal(
            mu=openmc.stats.Uniform(mu_edges[k], mu_edges[k + 1]),
            phi=openmc.stats.Uniform(0.0, 2 * math.pi),
            reference_uvw=(1.0, 0.0, 0.0),
            reference_vwu=(0.0, 1.0, 0.0),  # azimuth reference; any direction not along +x
        )
        sources.append(
            openmc.IndependentSource(
                space=box,
                angle=angle,
                energy=energy,
                strength=p,
                constraints={"domains": [disk_cell]},
            )
        )
    return sources


def u235_fission_filter() -> openmc.EnergyFunctionFilter:
    lib = openmc.data.DataLibrary.from_xml()
    path = next(m["path"] for m in lib.libraries if "U235" in m["materials"])
    u235 = openmc.data.IncidentNeutron.from_hdf5(path)
    temps = sorted(u235.temperatures, key=lambda t: abs(float(t.rstrip("K")) - 294))
    xs = u235[18].xs[temps[0]]
    return openmc.EnergyFunctionFilter.from_tabulated1d(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particles", type=int, default=100_000)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--outdir", default=str(P1 / "openmc" / "ce"))
    args = ap.parse_args()

    model = openmc.Model.from_model_xml(P1 / "openmc" / "converted" / "model.xml")
    geom = model.geometry
    cells = geom.get_all_cells()

    # --- Geometry cleanup -------------------------------------------------
    root = geom.root_universe
    for cid in [*range(901, 917), 999]:
        root.remove_cell(cells[cid])
    surfaces = geom.get_all_surfaces()
    outer = {"x": (-20.0, 20.0), "y": (-20.0, 20.0), "z": (-20.0, 20.0)}
    for s in surfaces.values():
        if s.type in ("x-plane", "y-plane", "z-plane"):
            axis = s.type[0]
            val = getattr(s, f"{axis}0")
            if val in outer[axis]:
                s.boundary_type = "vacuum"

    # Split the target chamber so the beam disk is a cell we can constrain to
    chamber = cells[121]
    disk_cyl = openmc.XCylinder(r=1.0)
    disk_cell = openmc.Cell(name="beam disk", fill=None, region=chamber.region & -disk_cyl)
    chamber.region = chamber.region & +disk_cyl
    root.add_cell(disk_cell)

    # The CE run only needs materials that are actually placed (the dummy-cell
    # materials are still in converted/model.xml for the multigroup work).
    model.materials = openmc.Materials(geom.get_all_materials().values())

    # --- Settings ---------------------------------------------------------
    s = openmc.Settings()
    s.run_mode = "fixed source"
    s.particles = args.particles
    s.batches = args.batches
    s.source = build_source(P1 / "mcnp" / "mcnp_source.txt", disk_cell)
    s.output = {"summary": True}
    model.settings = s

    # --- Tallies ----------------------------------------------------------
    cf = openmc.CellFilter([cells[TALLY_CELL]])
    t_fis = openmc.Tally(name="F204 U-235 fission (flux x sigma_f, b*cm per src)")
    t_fis.filters = [cf, u235_fission_filter()]
    t_fis.scores = ["flux"]
    t_flux = openmc.Tally(name="flux in tally cell")
    t_flux.filters = [cf]
    t_flux.scores = ["flux"]
    model.tallies = openmc.Tallies([t_fis, t_flux])

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    model.export_to_model_xml(out / "model.xml")
    print(
        f"wrote {out / 'model.xml'}: {len(s.source)} source terms, "
        f"{args.particles} x {args.batches} particles"
    )


if __name__ == "__main__":
    main()
