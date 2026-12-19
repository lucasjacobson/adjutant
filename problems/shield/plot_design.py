"""Plot a shield design-loop run: the material mix on an r-z section at chosen iterations, and
each material's volume and the dose rate against iteration. Colours follow caribu's plots.

Writes runs/design/<name>/plots/mix.png and volumes.png.

Usage: python plot_design.py [--name NAME] [--iterations N ...] [--title TEXT]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import model  # noqa: E402
import numpy as np  # noqa: E402
import sn_rz  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from adjutant.design import read_library  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
NAMES = {
    0: "void",
    4: "air",
    13: "Al",
    25: "Be",
    27: "BeO",
    41: "B",
    69: "graphite",
    109: "concrete",
    112: "Cu",
    144: "Gd",
    172: "Fe",
    274: "borated PE",
    275: "PE",
    391: "D2O",
    392: "H2O",
    406: "Zircaloy",
    42: "B4C",
    189: "Pb",
    331: "SS304",
    364: "TiH2",
    369: "W",
    409: "ZrH2",
    1001: "Li-PE",
}
SLOTS = {  # caribu's colours for the shared materials; the shield's own take the freed slots
    392: "#257de0",  # H2O, blue
    275: "#00b894",  # PE, aqua
    172: "#6a4ce2",  # Fe, violet
    112: "#4d4d4d",  # Cu, dark grey
    409: "#f47230",  # ZrH2, orange
    364: "#f2a600",  # TiH2, yellow
    369: "#ee7fac",  # W, magenta
    274: "#008a17",  # borated PE, green
    1001: "#ec4647",  # Li-PE, red
}
OTHER = "#9c9c9c"  # concrete, B4C, Pb, SS304 and the rest: light grey
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc", "figure.facecolor": "white"})


def colour(cid):
    return SLOTS.get(cid, OTHER)


def blend(f2d, candidates):
    """Cell colours: fraction-weighted mix of the material colours, void white."""
    rgb = np.ones(f2d.shape[:2] + (3,))
    for k, cid in enumerate(candidates):
        if cid != 0:
            rgb += f2d[..., k, None] * (np.array(to_rgb(colour(cid))) - 1.0)
    return np.clip(rgb, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="rz")
    ap.add_argument("--iterations", type=int, nargs="+")
    ap.add_argument("--title", help="first line of every figure's title (default: Run <name>)")
    args = ap.parse_args()
    run = RUNS / "design" / args.name
    title = args.title or f"Run {args.name}"
    hist = json.loads((run / "history.json").read_text())
    good = [h for h in hist if not h.get("rejected")]
    its = args.iterations or [good[0]["iteration"], good[-1]["iteration"]]
    r0 = hist[0]["response"]
    groups = len(np.load(RUNS / "mgxs" / "njoy-response.npz")["dose"])
    saved = RUNS / "design" / args.name / "candidates.json"
    cands = (
        json.loads(saved.read_text())
        if saved.exists()
        else sorted(read_library(RUNS / "mgxs" / "njoy.h5", groups)[0])
    )
    r, x, ids = sn_rz.mesh()
    vol = np.pi * np.diff(r**2)[:, None] * np.diff(x)[None, :]
    free = ids == model.START
    out = run / "plots"
    out.mkdir(parents=True, exist_ok=True)

    # 1. Material mix at the chosen iterations.
    fig, axes = plt.subplots(1, len(its), figsize=(3.1 * len(its), 4.4), squeeze=False)
    used = set()
    for ax, it in zip(axes[0], its, strict=True):
        f = np.load(run / f"iter-{it:02d}-frac.npy")[:, :, 0]
        used |= {cands[k] for k in range(len(cands)) if f[..., k][free].max() > 0.05}
        img = blend(f, cands)
        # Each mesh cell at its own position (the mesh is not uniform), mirrored about r = 0.
        for ir in range(len(r) - 1):
            for ix in range(len(x) - 1):
                for lo in (r[ir], -r[ir + 1]):
                    ax.add_patch(
                        Rectangle(
                            (x[ix], lo),
                            x[ix + 1] - x[ix],
                            r[ir + 1] - r[ir],
                            fc=img[ir, ix],
                            ec="none",
                        )
                    )
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(-r[-1], r[-1])
        ax.set_aspect("equal")
        for (rr0, rr1, xx0, xx1), c in ((model.SOURCE, "#d1495b"), (model.DETECTOR, "#edae49")):
            for lo in (rr0, -rr1):
                ax.add_patch(Rectangle((xx0, lo), xx1 - xx0, rr1 - rr0, fc=c, ec="none"))
        sh = model.SHIELD
        ax.add_patch(
            Rectangle((sh[2], -sh[1]), sh[3] - sh[2], 2 * sh[1], fc="none", ec="#191919", lw=0.6)
        )
        resp = next(h["response"] for h in hist if h["iteration"] == it)
        ax.set_title(f"iteration {it}: dose x{resp / r0:.3g}")
        ax.set_xlabel("x (cm)")
        ax.set_ylabel("r (cm), mirrored" if ax is axes[0][0] else "")
    handles = [
        Patch(fc=colour(c), ec="#999" if c == 0 else "none", label=NAMES.get(c, str(c)))
        for c in cands
        if c in used
    ]
    if 0 in used:
        handles = [h for h in handles if h.get_label() != "void"]
        handles.append(Patch(fc="white", ec="#999", label="void"))
    handles += [
        Patch(fc="#d1495b", label="source (fixed)"),
        Patch(fc="#edae49", label="detector (fixed)"),
    ]
    fig.suptitle(f"{title}\nShield design: material mix (cells blend their materials' colours)")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.savefig(out / "mix.png", dpi=150)
    plt.close(fig)

    # 2. Volumes and dose against iteration (accepted designs).
    iters = [h["iteration"] for h in good]
    vols = []
    for it in iters:
        f = np.load(run / f"iter-{it:02d}-frac.npy")[:, :, 0]
        vols.append([(f[..., k] * vol)[free].sum() / 1e3 for k in range(len(cands))])
    vols = np.array(vols)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True, height_ratios=(2, 1))
    for k, c in enumerate(cands):
        if vols[:, k].max() < 0.5:
            continue
        style = {"ls": "--"} if c == 0 else {}
        a1.plot(
            iters,
            vols[:, k],
            color=colour(c) if c else "#191919",
            lw=2,
            label=NAMES.get(c, str(c)),
            **style,
        )
    a1.legend(frameon=False, ncol=3)
    a1.set_ylabel("volume in the shield (litres)")
    a1.grid(alpha=0.3)
    a2.semilogy(iters, [h["response"] / r0 for h in good], color="#191919", lw=2, marker="o", ms=4)
    rej = [h for h in hist if h.get("rejected")]
    a2.semilogy(
        [h["iteration"] for h in rej],
        [h["response"] / r0 for h in rej],
        "x",
        color="#ec4647",
        label="rejected",
    )
    a2.set_ylabel("dose rate, x start")
    a2.set_xlabel("iteration")
    a2.grid(alpha=0.3, which="both")
    a2.legend(frameon=False)
    fig.suptitle(f"{title}\nShield design: volume of each material, and the dose rate")
    fig.tight_layout()
    fig.savefig(out / "volumes.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out / 'mix.png'} and {out / 'volumes.png'}")


if __name__ == "__main__":
    main()
