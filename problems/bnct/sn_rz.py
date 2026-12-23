"""The BNCT problem in OpenSn r-z: mesh, multigroup library, solves and beam quality.

    python sn_rz.py library                     # runs/mgxs/ (gamma data made on first use)
    mpiexec -n 12 python sn_rz.py forward --design DIR     # all responses, and J/phi
    mpiexec -n 12 python sn_rz.py adjoint --design DIR --response flux

A design is a directory with ``frac.npy`` [ir, ix, candidate], ``nodes.npz`` (r, x),
``ids.npy``, ``lib.h5`` and ``target.txt``; ``write_design`` makes it. The source is emitted
isotropically (OpenSn's r-z sources are), at the target.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model as bnct  # noqa: E402

from adjutant import design as loop  # noqa: E402
from adjutant import gammalib, rz, sn, xslib  # noqa: E402
from adjutant import materials as compendium  # noqa: E402
from adjutant import standard as std  # noqa: E402

MGXS = bnct.RUNS / "mgxs"
SDEF = bnct.RUNS / "ref" / "sdef-0deg.txt"  # the 2021 source; beam-target's if absent
RESPONSES = ("flux", "fast", "gamma", "thermal")
# J/phi has no adjoint here (it would need a directional source). Its stand-in is the epithermal
# flux over a wide disc just past the aperture, which the neutrons leaving sideways fill: over 77
# designs ln(J/phi) = const + HALO_SLOPE ln(halo / flux) to 0.1% (correlation -0.98).
HALO_RADIUS, HALO_DEPTH, HALO_SLOPE = 25.0, 7.8, -0.25
CONCRETE = 99
CONCRETE_DEPTH = 20.0  # of the outer concrete, enough for what it returns
MODERATORS = (7, 13, 1002, 1003, 1004, 1005, 1009, 391)
METALS = (172, 189, 28, 227, 362)
REFLECTORS = (25, 27, 69)
ABSORBERS = (55, 42, 1001, 1006, 1007, 1008)
CANDIDATES = (*MODERATORS, *METALS, *REFLECTORS, *ABSORBERS)
FIXED = (392, CONCRETE)  # used by fixed parts only
ORDER, POLAR, AZIMUTHAL = 3, 8, 16  # 16 x 64 changes the flux 1%, the gamma dose 15%
APERTURE_DEPTH = 0.2
# The patient room is cut here. Its full 80 cm of lead walls return neutrons to the aperture (10%
# of the flux, and J/phi 0.57 instead of 0.62) that are not the beam's.
SN_END = 120.0
QUANTUM = 0.01  # volume fraction resolution


def group_edges(fine) -> np.ndarray:
    """About 50 neutron groups: every library group from 3.7 keV to 0.2 MeV (the F, Al and Mg
    resonances around the 10 keV limit), few in the thermal range, 0.5 eV an edge."""
    fine = np.asarray(fine, float)
    low = [1e-5, 1e-2, 2.53e-2, 5e-2, 0.1, 0.2, 0.5, 1.0, 1.77, 3.0, 4.75, 10, 30, 100, 550, 1500]
    mid = fine[(fine > 3e3) & (fine < 2.1e5)]
    high = [4e5, 6.7e5, 9e5, 1.2e6, 1.4e6, 1.85e6, 2.354e6, 3e6, 4.8e6, 6.434e6, 8.187e6, 1e7]
    high += [1.284e7, 2e7]
    want = np.array([*low, *mid, *high])
    return np.unique(fine[[int(np.argmin(np.abs(fine - v))) for v in want]])


def band_fraction(edges, lo, hi):
    """Fraction of each group (ascending) inside lo..hi, for a flux of 1/E."""
    a, b = np.maximum(edges[:-1], lo), np.minimum(edges[1:], hi)
    return np.where(b > a, np.log(np.maximum(b, 1e-99) / a) / np.log(edges[1:] / edges[:-1]), 0.0)


def build_library() -> None:
    library = xslib.default_library()
    mats = compendium.candidates(sorted({*CANDIDATES, *FIXED}))
    lib = xslib.load(library, sorted({n for m in mats.values() for n in xslib.entries_for([m])}))
    fine, weights = lib["group_edges"], lib["weights"]
    edges = group_edges(fine)
    nuclides = sorted({n for m in mats.values() for n in m.get_nuclide_atom_densities()})
    elements = sorted({gammalib.element_of(n) for n in nuclides})
    endf, top = std.endf_dir(), Path(library).parent
    gammalib.build(endf, top, nuclides, elements, fine, order=ORDER)
    gam = gammalib.load(library, nuclides, elements, ORDER)
    out = {}
    for mid, m in mats.items():
        xs = xslib.collapse(xslib.material_xs(lib, m, shield=True), fine, weights, edges)
        production, photon = gammalib.material_gamma(gam, m)
        production = gammalib.collapse_rows(production, fine, weights, edges)
        out[f"m{mid}"] = gammalib.coupled(xs, production, photon)
    n_n, n_g = len(edges) - 1, len(gammalib.GAMMA_EDGES) - 1
    MGXS.mkdir(parents=True, exist_ok=True)
    xslib.write_openmc(MGXS / "lib.h5", out, np.arange(n_n + n_g + 1, dtype=float), order=ORDER)
    sn.write_void_xs(MGXS / "void.xs", n_n + n_g)

    def mean(e, k, edges, lo=0.0):
        """Group means of a response (1/E flux inside a group), over the part above ``lo``."""
        out = []
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            g = np.geomspace(max(a, 1e-5), b, 200)
            out.append(np.mean(np.exp(np.interp(np.log(g), np.log(e), np.log(k))) * (g > lo)))
        return np.array(out)

    rows = {
        "flux": band_fraction(edges, bnct.THERMAL, bnct.EPITHERMAL),
        "fast": mean(*bnct.tissue_kerma(), edges, bnct.EPITHERMAL),
        "thermal": band_fraction(edges, 1e-5, bnct.THERMAL),
        "all": np.ones(n_n),
    }
    resp = {k: np.concatenate([v[::-1], np.zeros(n_g)]) for k, v in rows.items()}
    g = mean(*bnct.photon_kerma(), gammalib.GAMMA_EDGES)[::-1]
    resp["gamma"] = np.concatenate([np.zeros(n_n), g])
    np.savez(
        MGXS / "response.npz", group_edges=edges, gamma_edges=gammalib.GAMMA_EDGES,
        neutron_groups=n_n, **resp,
    )  # fmt: skip
    print(f"{len(out)} materials, {n_n} neutron + {n_g} gamma groups, P{ORDER}")


def source_groups() -> np.ndarray:
    """n/s per group, highest first, gamma groups zero."""
    f = MGXS / "source.npy"
    if not f.exists():
        z = np.load(MGXS / "response.npz")
        srcs = bnct.sources(sdef=SDEF if SDEF.exists() else None)
        rate = sn.group_strengths(srcs, z["group_edges"])
        np.save(f, np.concatenate([rate, np.zeros(len(z["flux"]) - len(rate))]))
    return np.load(f)


# --- Geometry ---


def start_ids(rho, x, L):
    """Material fractions of the start design at points: list of (mask, [(id, fraction), ...]),
    later ones on top. Void where nothing is said."""
    t = L.target
    f_alf3 = (0.8 / 3.1) / (0.8 / 3.1 + 0.2 / 2.6989)
    cone = L.aperture + (35.0 - L.aperture) * (L.front - x) / (L.front - 50.3)

    def ring(r0, r1, a, b):
        return (rho >= r0) & (rho < r1) & (x >= a) & (x < b)

    return [
        (rho >= 0, [(CONCRETE, 1.0)]),
        (ring(0, L.reflector, L.back, 1e9), [(189, 1.0)]),
        (ring(0, L.room, L.front, 1e9), [(0, 1.0)]),
        ((x >= 50.3) & (x < L.front) & (rho < cone), [(0, 1.0)]),
        (ring(0, 35.0, 45.3, 50.3), [(28, 1.0)]),
        (ring(35.0, 35.1, -35.0, 45.3), [(55, 1.0)]),
        (ring(0, 35.0, 45.0, 45.3), [(55, 1.0)]),
        (ring(0, 35.0, -35.0, 45.0), [(1002, f_alf3), (13, 1 - f_alf3)]),
        *target_parts(rho, x, t),
    ]


def target_parts(rho, x, t):
    """The beam tube, target and its cooling (fixed parts that move with the target), and the
    multiplier."""

    def ring(r1, a, b):
        return (rho < r1) & (x >= a) & (x < b)

    return [
        (ring(5.87375, t + 1.8415, t + 12.0015), [(25, 1.0)]),
        (ring(6.0325, -1e9, t + 1.8415), [(0, 1.0)]),
        (ring(5.715, -1e9, t + 1.8415), [(13, 1.0)]),
        (ring(3.8227, t, t + 0.33), [(392, 1.0)]),
        (ring(4.4, -1e9, t - 0.21), [(0, 1.0)]),
        (ring(4.75, t - 0.21, t), [(25, 1.0)]),
    ]


def nodes(L=None, cell=4.0, planes_r=(), planes_x=(), end=SN_END):
    """Mesh nodes: planes on the parts' faces, cells at most ``cell``."""
    L = L or bnct.Layout()
    t = L.target
    r = [0.0, 3.5, 4.4, 5.9, L.aperture, 35.0, 35.1, L.room, L.reflector, *planes_r]
    x = [L.back, -35.0, t - 0.21, t, t + 1.8415, t + 12.0015, 45.0, 45.3, 50.3]
    x += [L.front, L.front + APERTURE_DEPTH, end, *planes_x]
    outer = [CONCRETE_DEPTH / 4, CONCRETE_DEPTH / 2, CONCRETE_DEPTH]
    r = np.concatenate([std._nodes(r, cell), [L.reflector + v for v in outer]])
    return r, np.concatenate([[L.back - v for v in outer[::-1]], std._nodes(x, cell)])


def fractions(r, x, parts, candidates, sub=8):
    """Volume fractions [ir, ix, candidate] of ``parts(rho, x)`` on the mesh, by sampling each cell
    at sub x sub points equally spaced in r^2 and x; rounded to QUANTUM."""
    u = (np.arange(sub) + 0.5) / sub
    rho = np.sqrt(r[:-1, None] ** 2 + np.diff(r**2)[:, None] * u).ravel()
    xs = (x[:-1, None] + np.diff(x)[:, None] * u).ravel()
    rr, xx = np.meshgrid(rho, xs, indexing="ij")
    f = np.zeros((*rr.shape, len(candidates)))
    f[..., candidates.index(sn.VOID)] = 1.0
    for mask, mix in parts(rr, xx):
        row = np.zeros(len(candidates))
        for cid, w in mix:
            row[candidates.index(cid)] += w
        f[mask] = row
    f = f.reshape(len(r) - 1, sub, len(x) - 1, sub, -1).mean(axis=(1, 3))
    return std.quantize(f, QUANTUM)


def library():
    """{id: cross sections} (void included), their order, and the candidate ids in order."""
    groups = len(np.load(MGXS / "response.npz")["flux"])
    pure, order = loop.read_library(MGXS / "lib.h5", groups)
    return pure, order, sorted(pure)


def write_design(out: Path, r, x, frac, target=0.0, lib=None, quantum=QUANTUM):
    """The solver's files for a design; returns (ids, mixtures)."""
    pure, order, cand = lib or library()
    out.mkdir(parents=True, exist_ok=True)
    ids, mixed = loop.materials(frac[:, :, None, :], cand, pure, quantum)
    used = {f"m{i}": pure[i] for i in np.unique(ids) if i in pure and i != sn.VOID}
    used.update({f"m{i}": v for i, v in mixed.items()})
    groups = len(np.load(MGXS / "response.npz")["flux"])
    xslib.write_openmc(out / "lib.h5", used, np.arange(groups + 1.0), order)
    np.save(out / "ids.npy", ids[..., 0])
    np.save(out / "frac.npy", frac)
    np.savez(out / "nodes.npz", r=r, x=x)
    (out / "target.txt").write_text(repr(float(target)))
    return ids[..., 0], mixed


def aperture_box(L=None):
    L = L or bnct.Layout()
    return (0.0, L.aperture, L.front, L.front + APERTURE_DEPTH)


def halo_box(L=None):
    x = aperture_box(L)[3]
    return (0.0, HALO_RADIUS, x, x + HALO_DEPTH)


# --- Solves (under MPI) ---


def aperture_current(prefix, ranks, box, cell_volume_total, weights):
    """Mean partial current (+x) over the aperture cells for each row of ``weights`` [row, g], and
    the scalar flux the same way, from the saved forward angular fluxes."""
    from adjutant import dr_rz

    j, phi = np.zeros(len(weights)), np.zeros(len(weights))
    for rank in range(ranks):
        nd, psi, e = dr_rz._read_rank(str(prefix), rank)
        c = nd.mean(axis=1)
        inside = (c[:, 0] < box[1]) & (c[:, 1] > box[2]) & (c[:, 1] < box[3])
        if not inside.any():
            continue
        mass = dr_rz.pwld_rz_mass(nd[inside]).sum(axis=2)  # node volumes (2 pi r)
        mu = e["omega"][:, AXIAL]
        w = e["weight"] / e["weight"].sum()
        per = np.einsum("cn,cndg->dg", mass, psi[inside], optimize=True)  # [direction, g]
        j += weights @ ((w * np.maximum(mu, 0)) @ per)
        phi += weights @ (w @ per)
    return j / phi


AXIAL = 1  # component of OpenSn's r-z directions along the axis


def solve(args):
    from mpi4py import MPI

    rank, size = MPI.COMM_WORLD.rank, MPI.COMM_WORLD.size
    d = args.design
    z = np.load(MGXS / "response.npz")
    n = np.load(d / "nodes.npz")
    r, x = n["r"], n["x"]
    t = float((d / "target.txt").read_text())
    box = aperture_box()
    src = (0.0, 3.5, t - 0.21, t)
    halo = halo_box()
    rows = np.array([z[k] for k in RESPONSES]) / rz.volume(box)
    halo_row = z["flux"] / rz.volume(halo)
    boxes = [box] * len(rows) + [halo]
    lib = d / "lib.h5"
    if args.mode == "adjoint":
        lib = d / f"lib-{args.response}.h5"  # its own copy: solves of one design run at once
        if rank == 0:
            shutil.copy(d / "lib.h5", lib)
        MPI.COMM_WORLD.Barrier()
        if args.response == "all":  # each response over its value: for weight windows
            m = json.loads((d / "metrics.json").read_text())
            value = [m["flux"], *(m[k] * m["flux"] for k in RESPONSES[1:])]
            rows, boxes = (rows / np.array(value)[:, None]).sum(axis=0), box
        elif args.response == "halo":
            rows, boxes = halo_row, halo
        else:
            boxes = box
            rows = rows[RESPONSES.index(args.response)]
    else:
        rows = np.concatenate([rows, halo_row[None]])
    res = rz.solve(
        args.mode, r, x, np.load(d / "ids.npy"), lib, src,
        source_groups() / rz.volume(src), boxes, rows,
        MGXS / "void.xs", polar=args.polar, azimuthal=args.azimuthal, order=ORDER, tol=args.tol,
        save_fluxes=args.fluxes, neutron_groups=int(z["neutron_groups"]),
    )  # fmt: skip
    MPI.COMM_WORLD.Barrier()
    if rank:
        return
    if args.mode == "adjoint":
        print(f"estimate: {res['estimate']:.6e}")
    else:
        flux, fast, gamma, thermal, spread = res["parts"]
        m = {"flux": flux, "fast": fast / flux, "gamma": gamma / flux, "thermal": thermal / flux}
        m["halo"] = spread / flux
        w = np.array([z["flux"], z["all"]])
        m["direction"], m["direction_total"] = aperture_current(
            args.fluxes / "forward_", size, box, rz.volume(box), w
        )
        (d / "metrics.json").write_text(json.dumps({k: float(v) for k, v in m.items()}, indent=1))
        print("METRICS " + bnct.show(m))
    print(f"setup {res['t_setup']:.1f} s, solve {res['t_solve']:.1f} s", flush=True)


# --- OpenMC on the solver's own mesh and materials ---


def check(args):
    """OpenMC on a design's ring model, with weight windows from an "all" adjoint (in
    ``args.fluxes``, made by ``args.ranks`` ranks) unless ``args.ranks`` is 0."""

    from adjutant import cadis

    d = args.design
    n = np.load(d / "nodes.npz")
    r, x = n["r"], n["x"]
    t = float((d / "target.txt").read_text())
    box = aperture_box()
    tally = rz.in_box(r, x, box)
    m, cells = rz.ring_model(r, x, np.load(d / "frac.npy"), library()[2], tally, QUANTUM)
    sdef = SDEF if SDEF.exists() and not args.beam_target else None
    m.settings.source = bnct.sources(t, args.isotropic, sdef)
    m.settings.run_mode = "fixed source"
    m.settings.photon_transport = True
    m.settings.batches = 20
    m.settings.particles = args.particles // 20
    m.settings.output = {"tallies": False}
    if args.ranks:
        z = np.load(MGXS / "response.npz")
        imp = cadis.adjoint_scalar(args.fluxes / "adjoint_", args.ranks, r, x)
        vol = np.pi * np.diff(r**2)[:, None] * np.diff(x)[None, :]
        src = rz.in_box(r, x, (0.0, 3.5, t - 0.21, t))
        w = cadis.target_weights(imp, source_groups(), src, vol)
        m.settings.weight_windows = cadis.weight_windows(
            r, x, w, z["group_edges"], z["gamma_edges"]
        )
        m.settings.weight_windows_on = True
        m.settings.max_history_splits = 1000
    planes = m.geometry.get_all_surfaces().values()
    front = next(s for s in planes if s.type == "x-plane" and abs(s.x0 - box[3]) < 1e-9)
    m.tallies = bnct.tallies(cells, front)
    run = d / args.name
    run.mkdir(parents=True, exist_ok=True)
    area = np.pi * box[1] ** 2
    res = bnct.read(m.run(cwd=run, threads=args.threads), rz.volume(box), area)
    (run / "result.json").write_text(json.dumps(res, indent=1))
    print(f"RESULT {d.name}/{args.name}: {bnct.show(res)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("mode", choices=("library", "start", "forward", "adjoint", "check"))
    p.add_argument("--design", type=Path)
    p.add_argument("--response", choices=(*RESPONSES, "halo", "all"))
    p.add_argument("--fluxes", type=Path, help="where angular fluxes go (a Linux file system)")
    p.add_argument("--cell", type=float, default=4.0)
    p.add_argument("--target", type=float, default=0.0)
    p.add_argument("--end", type=float, default=SN_END, help="x where the room ends")
    p.add_argument("--polar", type=int, default=POLAR)
    p.add_argument("--azimuthal", type=int, default=AZIMUTHAL)
    p.add_argument("--tol", type=float, default=1e-5)
    p.add_argument("--particles", type=int, default=2_000_000)
    p.add_argument("--threads", type=int)
    p.add_argument("--ranks", type=int, default=0, help="check: the adjoint's (0: no windows)")
    p.add_argument("--isotropic", action="store_true")
    p.add_argument("--beam-target", action="store_true", help="check: beam-target's source")
    p.add_argument("--name", default="openmc")
    a = p.parse_args()
    if a.mode == "library":
        build_library()
        source_groups()
    elif a.mode == "start":
        L = bnct.Layout(target=a.target)
        r, x = nodes(L, a.cell, end=a.end)
        lib = library()
        f = fractions(r, x, lambda rho, xx: start_ids(rho, xx, L), lib[2])
        write_design(a.design, r, x, f, a.target, lib)
        print(f"{len(r) - 1} x {len(x) - 1} = {f.shape[0] * f.shape[1]} cells")
    elif a.mode == "check":
        check(a)
    else:
        solve(a)


if __name__ == "__main__":
    main()
