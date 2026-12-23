"""Run a standard-layout problem (adjutant.standard) step by step.

    python scripts/standard.py PROBLEM COMMAND [options]

PROBLEM is a directory with a problem.toml, or a name under problems/standard/. Commands:

  source      run beam-target for the source (--source DD|DT; default the problem's)
  library     the multigroup library and response from the NJOY library (runs/mgxs/)
  openmc      OpenMC on the start design's CSG model (runs/<source>/openmc/); --anisotropic for
              the real source's directions
  sn MODE     OpenSn forward or adjoint (under mpiexec); --ids FILE for a design's material map
  design      the δR-guided design loop (runs/<source>/design/<name>/; options: --help)
  check       OpenMC on the ring model of design iterations (--name, --iteration N ...)
  plot        a design run's material mix and volumes (--name, --iterations N ...)
  geometry    the start design on an r-z section, with the mesh (runs/geometry.png)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adjutant import standard as std  # noqa: E402

NAMES = {
    0: "void",
    4: "air",
    7: "Al2O3",
    13: "Al",
    25: "Be",
    27: "BeO",
    28: "Bi",
    41: "B",
    42: "B4C",
    55: "Cd",
    69: "graphite",
    87: "barite concrete",
    90: "colemanite concrete",
    101: "magnetite concrete",
    109: "concrete",
    112: "Cu",
    144: "Gd",
    172: "Fe",
    189: "Pb",
    196: "LiH",
    227: "Ni",
    274: "borated PE",
    275: "PE",
    324: "borated SS",
    331: "SS304",
    362: "Ti",
    364: "TiH2",
    369: "W",
    391: "D2O",
    392: "H2O",
    406: "Zircaloy",
    409: "ZrH2",
    1001: "Li-PE",
    1002: "AlF3",
    1003: "MgF2",
    1004: "CaF2",
    1005: "TiF3",
    1006: "LiF (Li-6)",
    1007: "Li2CO3 (Li-6)",
    1008: "borated PE 5%",
    1009: "PTFE",
}
COLOURS = {  # caribu's plots' colours where they share a material
    392: "#257de0",  # H2O, blue
    275: "#00b894",  # PE, aqua
    27: "#f47230",  # BeO, orange
    25: "#f2a600",  # Be, yellow
    391: "#008a17",  # D2O, green
    172: "#6a4ce2",  # Fe, violet
    112: "#4d4d4d",  # Cu, dark grey
    69: "#ee7fac",  # graphite, pink
    409: "#c2410c",  # ZrH2, dark orange
    364: "#a16207",  # TiH2, ochre
    369: "#be185d",  # W, magenta
    274: "#65a30d",  # borated PE, lime
    1001: "#ec4647",  # Li-PE, red
    331: "#334155",  # SS304, slate
    42: "#155e75",  # B4C, dark teal
    189: "#8b5e3c",  # Pb, brown
    109: "#b8a88a",  # concrete, tan
    87: "#7c8f5a",  # barite concrete, olive
    90: "#d9b44a",  # colemanite-baryte concrete, straw
    101: "#5b4636",  # magnetite concrete, dark brown
    196: "#7fd1e8",  # LiH, pale blue
    324: "#8a94a6",  # borated stainless steel, grey blue
    13: "#b9c4cf",  # Al, light grey
    7: "#7a9cc6",  # Al2O3, dull blue
    28: "#c77dff",  # Bi, lilac
    55: "#111111",  # Cd, black
    362: "#d4a017",  # Ti, gold
    1002: "#4cc9b0",  # AlF3, turquoise
    1003: "#2d6a4f",  # MgF2, deep green
    1004: "#a3b18a",  # CaF2, sage
    1005: "#e9c46a",  # TiF3, sand
    1006: "#ff8fa3",  # LiF, rose
    1009: "#f4a6d7",  # PTFE, light pink
}
OTHER = "#9c9c9c"
FIXED = {"tube wall and cap (SS304)": "#334155", "tally": "#edae49"}


def colour(cid):
    return COLOURS.get(cid, OTHER)


def cmd_sn(spec, source, args):
    from mpi4py import MPI

    ids = nodes = None
    if args.nodes:
        with np.load(args.nodes) as f:
            nodes = (f["r"], f["x"])
    if args.ids:
        r, x = nodes or std.mesh(spec.layout)[:2]
        ids = np.load(args.ids).reshape(len(r) - 1, len(x) - 1)
    res = std.sn_solve(
        spec,
        source,
        args.mode,
        ids=ids,
        library=args.library,
        save_fluxes=args.save_fluxes,
        tally_at=args.tally_at,
        nodes=nodes,
        weights=np.load(args.weights) if args.weights else None,
        polar=args.polar,
        azimuthal=args.azimuthal,
        order=args.order,
        tol=args.tol,
    )
    if MPI.COMM_WORLD.rank == 0:
        out = spec.source_runs(source) / "sn"
        out.mkdir(parents=True, exist_ok=True)
        if not args.ids:
            np.savez(out / f"{args.mode}.npz", **{k: v for k, v in res.items() if k != "balance"})
        print(
            f"\n{args.mode} ({source}): {args.polar or spec.polar}x"
            f"{args.azimuthal or spec.azimuthal}, P{args.order or spec.order}, "
            f"{res['groupsets']} groupsets, {MPI.COMM_WORLD.size} ranks: "
            f"setup {res['t_setup']:.1f} s, solve {res['t_solve']:.1f} s"
        )
        print("balance: " + ", ".join(f"{k} {v:.5g}" for k, v in res["balance"].items()))
        if args.parts:
            np.save(args.parts, res["parts"])
        print(f"estimate: {res['estimate']:.5e} {std.UNITS[spec.response]}")


def cmd_openmc(spec, source, args):
    name = "openmc" + ("-aniso" if args.anisotropic else "") + ("-cadis" if args.cadis else "")
    out = spec.source_runs(source) / name
    out.mkdir(parents=True, exist_ok=True)
    windows = std.cadis_windows(spec, source, out, ranks=args.ranks) if args.cadis else None
    model = std.csg_model(
        spec, source, args.particles, args.batches, not args.anisotropic, windows=windows
    )
    mean, sd, parts = std.read_response(spec, model.run(cwd=out), parts=True)
    print(f"response: {mean:.5e} +/- {sd / mean:.2%} {std.UNITS[spec.response]}")
    for k, (m, s) in parts.items():
        print(f"  {k}: {m:.5e} +/- {s / m:.2%}")
    (out / "result.json").write_text(json.dumps({"mean": mean, "std": sd, "parts": parts}))


def run_dir(spec, source, name):
    return spec.source_runs(source) / "design" / name


def cmd_check(spec, source, args):
    out = run_dir(spec, source, args.name)
    candidates = json.loads((out / "candidates.json").read_text())
    hist = {h["iteration"]: h for h in json.loads((out / "history.json").read_text())}
    results_file = out / "openmc-check.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else {}
    for it in args.iteration:
        frac = np.load(out / f"iter-{it:02d}-frac.npy")[:, :, 0]
        run = out / f"openmc-{it:02d}"
        windows = None
        at = hist[it].get("tally_at")
        if args.cadis:
            ids, lib = out / f"iter-{it:02d}.npy", out / f"iter-{it:02d}.h5"
            windows = std.cadis_windows(spec, source, run, ids, lib, ranks=args.ranks, tally_at=at)
        mean, sd = std.ring_check(
            spec, source, frac, candidates, args.particles, args.batches, run, windows, at
        )
        sn_value = hist[it]["response"]
        results[str(it)] = {"openmc": mean, "std": sd, "sn": sn_value}
        results_file.write_text(json.dumps(results, indent=1))
        print(
            f"iteration {it}: OpenMC {mean:.5e} +/- {sd / mean:.2%}, "
            f"Sn {sn_value:.5e} ({sn_value / mean - 1:+.2%})",
            flush=True,
        )
    first = results[min(results, key=int)]
    for it, v in sorted(results.items(), key=lambda kv: int(kv[0])):
        print(
            f"  {it}: OpenMC x{v['openmc'] / first['openmc']:.4g}, Sn x{v['sn'] / first['sn']:.4g}"
        )


def draw_section(ax, spec, r, x, rgb, tally=None):
    """Cells coloured ``rgb`` [ir, ix, 3] at their positions, mirrored about r = 0; ``tally``:
    its box, if moved."""
    from matplotlib.patches import Rectangle

    for ir in range(len(r) - 1):
        for ix in range(len(x) - 1):
            for lo in (r[ir], -r[ir + 1]):
                ax.add_patch(
                    Rectangle(
                        (x[ix], lo), x[ix + 1] - x[ix], r[ir + 1] - r[ir], fc=rgb[ir, ix], ec="none"
                    )
                )
    L = spec.layout
    for b, c in (
        (L.tube_wall, FIXED["tube wall and cap (SS304)"]),
        (L.cap, FIXED["tube wall and cap (SS304)"]),
        *((b, FIXED["tally"]) for b in ([tally] if tally else L.tally_boxes)),
    ):
        for lo in (b[0], -b[1]):
            ax.add_patch(Rectangle((b[2], lo), b[3] - b[2], b[1] - b[0], fc=c, ec="none"))
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-r[-1], r[-1])
    ax.set_aspect("equal")


def blend(f2d, candidates):
    from matplotlib.colors import to_rgb

    rgb = np.ones(f2d.shape[:2] + (3,))
    for k, cid in enumerate(candidates):
        if cid != 0:
            rgb += f2d[..., k, None] * (np.array(to_rgb(colour(cid))) - 1.0)
    return np.clip(rgb, 0, 1)


def cmd_plot(spec, source, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc"})
    run = run_dir(spec, source, args.name)
    title = args.title or f"{spec.name}, {source} source, run {args.name}"
    hist = json.loads((run / "history.json").read_text())
    good = [h for h in hist if not h.get("rejected")]
    its = args.iterations or [good[0]["iteration"], good[-1]["iteration"]]
    r0 = hist[0]["response"]
    cands = json.loads((run / "candidates.json").read_text())
    r, x, _, fixed = std.mesh(spec.layout)
    free = ~fixed
    vol = np.pi * np.diff(r**2)[:, None] * np.diff(x)[None, :]
    out = run / "plots"
    out.mkdir(parents=True, exist_ok=True)
    what = "fission rate" if spec.response == "u235-fission" else "dose rate"

    ncol = min(3, len(its))
    nrow = -(-len(its) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow + 0.9), squeeze=False)
    used = set()
    for ax in axes.flat[len(its) :]:
        ax.axis("off")
    for ax, it in zip(axes.flat, its, strict=False):
        f = np.load(run / f"iter-{it:02d}-frac.npy")[:, :, 0]
        used |= {cands[k] for k in range(len(cands)) if f[..., k][free].max() > 0.05}
        h_it = next(h for h in hist if h["iteration"] == it)
        box = std.tally_box(spec, r, x, h_it["tally_at"]) if "tally_at" in h_it else None
        draw_section(ax, spec, r, x, blend(f, cands), box)
        resp = h_it["response"]
        ax.set_title(f"iteration {it}: {what} x{resp / r0:.3g}")
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("r (cm), mirrored")
    handles = [Patch(fc=colour(c), label=NAMES.get(c, str(c))) for c in cands if c in used and c]
    if 0 in used:
        handles.append(Patch(fc="white", ec="#999", label="void"))
    handles += [Patch(fc=c, label=n) for n, c in FIXED.items()]
    fig.suptitle(f"{title}\nmaterial mix on a section through the axis; cells blend by fraction")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 7), frameon=False)
    fig.savefig(out / "mix.png", dpi=150)
    plt.close(fig)

    iters = [h["iteration"] for h in good]
    vols = np.array(
        [
            [
                (np.load(run / f"iter-{it:02d}-frac.npy")[:, :, 0][..., k] * vol)[free].sum() / 1e3
                for k in range(len(cands))
            ]
            for it in iters
        ]
    )
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True, height_ratios=(2, 1))
    for k, c in enumerate(cands):
        if vols[:, k].max() < 0.5:
            continue
        a1.plot(
            iters,
            vols[:, k],
            color=colour(c) if c else "#191919",
            lw=2,
            ls="--" if c == 0 else "-",
            label=NAMES.get(c, str(c)),
        )
    a1.legend(frameon=False, ncol=3)
    a1.set_ylabel("volume in the design region (litres)")
    a1.grid(alpha=0.3)
    plot = a2.semilogy if spec.minimize else a2.plot
    plot(iters, [h["response"] / r0 for h in good], color="#191919", lw=2, marker="o", ms=4)
    rej = [h for h in hist if h.get("rejected")]
    plot(
        [h["iteration"] for h in rej],
        [h["response"] / r0 for h in rej],
        "x",
        color="#ec4647",
        label="rejected",
    )
    a2.set_ylabel(f"{what}, x start")
    a2.set_xlabel("iteration")
    a2.grid(alpha=0.3, which="both")
    a2.legend(frameon=False)
    fig.suptitle(f"{title}\nvolume of each material, and the {what}")
    fig.tight_layout()
    fig.savefig(out / "volumes.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out / 'mix.png'} and {out / 'volumes.png'}")


def cmd_geometry(spec, source, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Patch, Rectangle

    r, x, ids, _ = std.mesh(spec.layout)
    rgb = np.ones(ids.shape + (3,))
    rgb[ids == 392] = to_rgb(colour(392))
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    draw_section(ax, spec, r, x, rgb)
    for v in r:
        ax.axhline(v, color="#bbbbbb", lw=0.3)
        ax.axhline(-v, color="#bbbbbb", lw=0.3)
    for v in x:
        ax.axvline(v, color="#bbbbbb", lw=0.3)
    s = spec.layout.source
    for lo in (s[0], -s[1]):
        ax.add_patch(Rectangle((s[2], lo), s[3] - s[2], s[1] - s[0], fc="#d1495b", ec="none"))
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("r (cm), mirrored")
    what = f"cavity {spec.layout.cavity:g} cm, " if spec.layout.cavity else ""
    ax.set_title(
        f"Standard layout ({spec.name}): start design, {what}{len(r) - 1} x {len(x) - 1} mesh cells"
    )
    handles = [
        Patch(fc=colour(392), label="H2O (design region)"),
        Patch(fc="white", ec="#999", label="void (fixed)"),
    ]
    handles += [Patch(fc=c, label=n) for n, c in FIXED.items()]
    handles.append(Patch(fc="#d1495b", label="source (beam spot)"))
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    spec.runs.mkdir(parents=True, exist_ok=True)
    fig.savefig(spec.runs / "geometry.png", dpi=150)
    print(f"wrote {spec.runs / 'geometry.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("problem")
    sub = ap.add_subparsers(dest="command", required=True)

    def add(name):
        p = sub.add_parser(name)
        p.add_argument("--source", choices=std.SOURCES)
        return p

    add("source")
    p = add("library")
    p.add_argument("--library", type=Path, help="the per-nuclide NJOY library")
    p = add("openmc")
    p.add_argument("--particles", type=int, default=1_000_000)
    p.add_argument("--batches", type=int, default=100)
    p.add_argument("--anisotropic", action="store_true")
    p.add_argument("--cadis", action="store_true", help="CADIS weight windows from an Sn adjoint")
    p.add_argument("--ranks", type=int, default=12, help="for the adjoint solve")
    p = add("sn")
    p.add_argument("mode", choices=["forward", "adjoint"])
    p.add_argument("--polar", type=int, help="default: the problem's (32)")
    p.add_argument("--azimuthal", type=int, help="default: the problem's (64)")
    p.add_argument("--order", type=int, help="default: the problem's (3)")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--ids", type=Path)
    p.add_argument("--library", type=Path)
    p.add_argument("--save-fluxes", type=Path, metavar="DIR")
    p.add_argument("--tally-at", type=float, metavar="X", help="the tally in the column at x")
    p.add_argument("--nodes", type=Path, help="npz with the mesh nodes r and x (with --ids)")
    p.add_argument("--weights", type=Path, help="wall: weight of each tally segment (npy)")
    p.add_argument("--parts", type=Path, help="wall: write each segment's dose here (npy)")
    p = add("design")
    from adjutant.design import add_arguments

    p.add_argument("--name", default="loop")
    p.add_argument("--ranks", type=int, default=12)
    p.add_argument("--flux-dir", type=Path, default=Path.home() / "adjutant-scratch")
    p.add_argument("--start", type=int, metavar="ID", help="fill the design region with ID")
    p.add_argument(
        "--start-core",
        nargs=2,
        type=float,
        metavar=("ID", "RADIUS"),
        help="and a core of ID out to RADIUS cm between the cap and the tally",
    )
    p.add_argument(
        "--tally-at",
        type=float,
        metavar="X",
        help="start the tally in the column nearest x; it stays there without --tally-step",
    )
    p.add_argument("--trial-cores", action="store_true", help="add the fixed cores to the trials")
    p.add_argument(
        "--coarse-first",
        action="store_true",
        help="run the loop on the coarse model first, then finish on the full one",
    )
    p.add_argument(
        "--no-screen", dest="screen", action="store_false", help="solve every trial in full"
    )
    add_arguments(p)
    p = add("check")
    p.add_argument("--name", default="loop")
    p.add_argument("--iteration", type=int, action="append", required=True)
    p.add_argument("--particles", type=int, default=1_000_000)
    p.add_argument("--batches", type=int, default=10)
    p.add_argument("--cadis", action="store_true", help="CADIS weight windows from an Sn adjoint")
    p.add_argument("--ranks", type=int, default=12, help="for the adjoint solve")
    p = add("plot")
    p.add_argument("--name", default="loop")
    p.add_argument("--iterations", type=int, nargs="+")
    p.add_argument("--title")
    add("geometry")
    args = ap.parse_args()

    spec = std.load(args.problem)
    source = args.source or spec.source
    if spec.base and args.command in ("source", "library"):
        sys.exit(f"{spec.name} uses the source and library of {spec.base.name}: build them there")
    if args.command == "source":
        print(std.make_source(spec, source))
    elif args.command == "library":
        std.build_library(spec, args.library)
    elif args.command == "openmc":
        cmd_openmc(spec, source, args)
    elif args.command == "sn":
        cmd_sn(spec, source, args)
    elif args.command == "design":
        std.design(spec, source, args)
    elif args.command == "check":
        cmd_check(spec, source, args)
    elif args.command == "plot":
        cmd_plot(spec, source, args)
    elif args.command == "geometry":
        cmd_geometry(spec, source, args)


if __name__ == "__main__":
    main()
