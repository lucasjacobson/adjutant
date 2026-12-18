"""The caribu test problem as a continuous-energy OpenMC model.

A D-D neutron source (a 320 keV deuteron beam stopping in a thin TiD film at x = 1 cm, at the end
of an evacuated aluminium beam tube) sits in a 25 x 25 cm water moderator. Behind the moderator
are a 3 mm iron window in an iron frame, then a 5 mm thick, 10 x 10 cm U-235 fission target. The
response is the U-235 fission rate density in that target. This is the first test problem of
PADVANTG, modeled after Argonne's 2019 design studies of a neutron-induced fission source for
CARIBU.

The fission target is a void cell with a tally: the response uses U-235 at full density
(19.1 g/cm3) but leaves it out of the transport, as the original MCNP F4/FM tally did.

The neutron source comes from beam-target (source.toml); run it first:

    beam-target problems/caribu/source.toml -o problems/caribu/runs/source

Its sources carry their rates (n/s) as strengths, so tallies come out per second.

All dimensions in cm, inside a 40 cm cube centred on the origin with vacuum boundaries:

    x:  -20 ........... 1.05 1.35 ........ 5.6  6.35 6.65 7.4  7.9 ...... 20
        |  beam tube (void, |y|,|z| < 3)   |   |water| Fe |void|U235| void  |
        |  Al tube wall to |y|,|z| < 3.3       |
        |  water moderator, |y|,|z| < 12.5     | window region |y|,|z| < 7.5,
                                                 iron frame out to 20

A cylindrical variant (--cylindrical) turns every square cross section into a circle of the same
area about the beam (x) axis, for r-z transport: world r < 22.57, moderator 14.10, tube 3.385,
tube wall 3.723, window opening 8.463, target 5.642 (volume still 50 cm3).

Usage: python model.py [--particles N] [--batches B] [--isotropic] [--cylindrical] [--outdir DIR]
(writes model.xml)
"""

import argparse
import math
from pathlib import Path

import materials as mats
import openmc
import openmc.data
from beamtarget.openmc_source import get_openmc_sources
from openmc.model import RectangularParallelepiped as Box

HERE = Path(__file__).resolve().parent

SOURCE_H5 = HERE / "runs" / "source" / "caribu" / "source.h5"
TALLY_CELL = 131
TALLY_CELL_VOLUME = 0.5 * 10.0 * 10.0  # cm3
U235_DENSITY = 19.1  # g/cm3, for the response only


def u235_atom_density() -> float:
    """U-235 atoms per barn-cm in the fission target: (flux x sigma_f in b) x this = rate/cm3."""
    return U235_DENSITY * openmc.data.AVOGADRO / openmc.data.atomic_mass("U235") * 1e-24


def equal_area_radius(half_width: float) -> float:
    """Radius of the circle with the area of a square of this half-width."""
    return 2 * half_width / math.sqrt(math.pi)


# Radii of the cylindrical variant, from the square half-widths.
R_WORLD, R_MODERATOR, R_OPENING = (equal_area_radius(h) for h in (20.0, 12.5, 7.5))
R_TUBE, R_TUBE_WALL, R_TARGET = (equal_area_radius(h) for h in (3.0, 3.3, 5.0))


def geometry_rz() -> openmc.Geometry:
    """The cylindrical variant: the same axial layout, each square section an equal-area circle."""
    water = mats.material(mats.WATER)
    iron = mats.material(mats.IRON)
    aluminum = mats.material(mats.ALUMINUM)
    xp = {v: openmc.XPlane(v) for v in (1.05, 1.35, 5.6, 6.35, 6.65, 7.4, 7.9)}
    xmin = openmc.XPlane(-20, boundary_type="vacuum")
    xmax = openmc.XPlane(20, boundary_type="vacuum")
    cyl = {
        r: openmc.XCylinder(r=r) for r in (R_TUBE, R_TUBE_WALL, R_TARGET, R_OPENING, R_MODERATOR)
    }
    world = openmc.XCylinder(r=R_WORLD, boundary_type="vacuum")
    inside = +xmin & -xmax & -world
    tube = +xmin & -xp[1.05] & -cyl[R_TUBE]
    tube_wall = +xmin & -xp[1.35] & -cyl[R_TUBE_WALL] & ~tube
    moderator = +xmin & -xp[5.6] & -cyl[R_MODERATOR]
    slab = +xp[5.6] & -xp[7.4] & -world
    opening = +xp[5.6] & -xp[7.4] & -cyl[R_OPENING]
    window = +xp[6.35] & -xp[6.65] & -cyl[R_OPENING]
    target = +xp[7.4] & -xp[7.9] & -cyl[R_TARGET]
    cells = [
        openmc.Cell(101, "iron window and frame", iron, window | (slab & ~opening)),
        openmc.Cell(
            111,
            "water moderator",
            water,
            (moderator & ~tube & ~tube_wall) | (opening & -xp[6.35]),
        ),
        openmc.Cell(121, "beam tube", None, tube),
        openmc.Cell(122, "beam tube wall", aluminum, tube_wall),
        openmc.Cell(TALLY_CELL, "U-235 fission target (tally)", None, target),
        openmc.Cell(801, "void around moderator", None, inside & -xp[5.6] & +cyl[R_MODERATOR]),
        openmc.Cell(
            802,
            "void behind window",
            None,
            (inside & +xp[7.4] & ~target) | (opening & +xp[6.65]),
        ),
    ]
    return openmc.Geometry(cells)


def geometry() -> openmc.Geometry:
    water = mats.material(mats.WATER)
    iron = mats.material(mats.IRON)
    aluminum = mats.material(mats.ALUMINUM)

    world = Box(-20, 20, -20, 20, -20, 20)
    moderator = Box(-20, 5.6, -12.5, 12.5, -12.5, 12.5)
    tube_wall = Box(-20, 1.35, -3.3, 3.3, -3.3, 3.3)
    tube = Box(-20, 1.05, -3.0, 3.0, -3.0, 3.0)
    window_slab = Box(5.6, 7.4, -20, 20, -20, 20)  # iron frame + window region
    window_opening = Box(5.6, 7.4, -7.5, 7.5, -7.5, 7.5)
    window = Box(6.35, 6.65, -7.5, 7.5, -7.5, 7.5)
    target = Box(7.4, 7.9, -5, 5, -5, 5)

    inside = -world
    cells = [
        openmc.Cell(101, "iron window and frame", iron, -window | (-window_slab & +window_opening)),
        openmc.Cell(
            111,
            "water moderator",
            water,
            (-moderator & +tube_wall) | (-window_opening & -window.xmin),
        ),
        openmc.Cell(121, "beam tube", None, -tube),
        openmc.Cell(122, "beam tube wall", aluminum, -tube_wall & +tube),
        openmc.Cell(TALLY_CELL, "U-235 fission target (tally)", None, -target),
        openmc.Cell(801, "void around moderator", None, inside & -window_slab.xmin & +moderator),
        openmc.Cell(
            802,
            "void behind window",
            None,
            (inside & +window_slab.xmax & +target) | (-window_opening & +window.xmax),
        ),
    ]
    geom = openmc.Geometry(cells)
    # Several boxes have their own planes on the world boundary; make all of them vacuum so a
    # particle leaving the world can't cross a coincident transmission plane instead.
    for s in geom.get_all_surfaces().values():
        if s.type in ("x-plane", "y-plane", "z-plane") and abs(getattr(s, f"{s.type[0]}0")) == 20:
            s.boundary_type = "vacuum"
    return geom


def source(path: Path = SOURCE_H5) -> list[openmc.IndependentSource]:
    """The beam-target D-D source: one source per (depth bin, 3-degree angle bin)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run  beam-target {HERE / 'source.toml'} -o {path.parents[1]}"
        )
    return get_openmc_sources(path)


def u235_fission_filter() -> openmc.EnergyFunctionFilter:
    """U-235 microscopic fission cross section (barns) at the temperature nearest 294 K."""
    lib = openmc.data.DataLibrary.from_xml()
    path = next(m["path"] for m in lib.libraries if "U235" in m["materials"])
    u235 = openmc.data.IncidentNeutron.from_hdf5(path)
    temp = min(u235.temperatures, key=lambda t: abs(float(t.rstrip("K")) - 294))
    return openmc.EnergyFunctionFilter.from_tabulated1d(u235[18].xs[temp])


def build_model(
    particles: int = 100_000,
    batches: int = 10,
    isotropic: bool = False,
    cylindrical: bool = False,
) -> openmc.Model:
    """The model with its tallies. ``isotropic`` emits every source term isotropically (same
    positions and spectra), the source the deterministic solves use; ``cylindrical`` uses the
    equal-area cylindrical variant (geometry_rz)."""
    geom = geometry_rz() if cylindrical else geometry()
    model = openmc.Model(geometry=geom)
    model.materials = openmc.Materials(geom.get_all_materials().values())

    s = openmc.Settings()
    s.run_mode = "fixed source"
    s.particles = particles
    s.batches = batches
    s.source = source()
    if isotropic:
        for src in s.source:
            src.angle = openmc.stats.Isotropic()
    s.output = {"summary": True}
    model.settings = s

    cf = openmc.CellFilter([geom.get_all_cells()[TALLY_CELL]])
    fission = openmc.Tally(name="U-235 fission (flux x sigma_f, b cm/s)")
    fission.filters = [cf, u235_fission_filter()]
    fission.scores = ["flux"]
    flux = openmc.Tally(name="flux in tally cell")
    flux.filters = [cf]
    flux.scores = ["flux"]
    model.tallies = openmc.Tallies([fission, flux])
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--particles", type=int, default=100_000)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--isotropic", action="store_true", help="emit the source isotropically")
    ap.add_argument("--cylindrical", action="store_true", help="equal-area cylindrical variant")
    ap.add_argument("--outdir", default=None, help="default runs/openmc[-rz][-iso]")
    args = ap.parse_args()

    model = build_model(args.particles, args.batches, args.isotropic, args.cylindrical)
    if args.outdir is None:
        name = "openmc" + ("-rz" if args.cylindrical else "") + ("-iso" if args.isotropic else "")
        args.outdir = HERE / "runs" / name
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    model.export_to_model_xml(out / "model.xml")
    print(
        f"wrote {out / 'model.xml'}: {len(model.settings.source)} source terms, "
        f"{args.particles} x {args.batches} particles"
    )


if __name__ == "__main__":
    main()
