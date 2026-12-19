"""Pictures of how a design.py run changed the geometry.

Writes runs/design/<name>/plots/:
  fractions-xy.png   each material's volume fraction on the z = 0 mid-plane (one column per
                     material, one row per iteration), on one sequential ramp
  mix-xy.png         the same slices with each cell's materials blended into one colour
                     (void white), one panel per iteration
  mix-xz.png         as mix-xy.png, on the y = 0 mid-plane
  volumes.png        net volume of each material against iteration, with the response
  mix-xy.gif         mix-xy for every accepted iteration, as an animation

Rejected iterations (their files hold the proposal that was turned down) are left out; the
response panel marks them.

With --geometry rz (a design.py --geometry rz run) the slices are one section through the beam
axis, r mirrored about it: fractions-rz.png, mix-rz.png, mix-rz.gif and volumes.png.

Usage: python plot_design.py [--name loop] [--prep prep-c2] [--iterations 0 3 9 18 27 36]
       [--geometry xyz|rz] [--title TEXT]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"

# Candidate ids as design.py orders them (sorted), and the short names used here.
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
    189: "Pb",
    364: "TiH2",
    369: "W",
    409: "ZrH2",
}
PADVANTG = [0, 4, 13, 25, 27, 41, 69, 109, 112, 144, 172, 274, 275, 391, 392, 406]
# Fixed categorical slots (validated default palette), assigned by material, not by rank.
SLOTS = {
    392: "#257de0",  # H2O, blue
    27: "#f47230",  # BeO, orange
    275: "#00b894",  # PE, aqua
    25: "#f2a600",  # Be, yellow
    69: "#ee7fac",  # graphite, magenta
    391: "#008a17",  # D2O, green
    172: "#6a4ce2",  # Fe, violet
    13: "#ec4647",  # Al, red
    112: "#4d4d4d",  # Cu, dark grey (concrete and others stay light grey)
}
OTHER = "#9c9c9c"  # any candidate outside the eight slots
RAMP = LinearSegmentedColormap.from_list(
    "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
TEXT = "#191919"
TEXT2 = "#666666"
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": TEXT,
        "axes.labelcolor": TEXT2,
        "axes.edgecolor": "#cccccc",
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "figure.facecolor": "white",
    }
)


def boxes(ax, p, plane, labels=True):
    """Outline the beam-target source and the U-235 target on a slice."""
    a, b = {"xy": (0, 2), "xz": (0, 4), "rz": (0, 2)}[plane]
    for key, label in (("source_box", "source"), ("target_box", "target")):
        bx = p[key]
        ax.add_patch(
            Rectangle(
                (bx[a], bx[b]),
                bx[a + 1] - bx[a],
                bx[b + 1] - bx[b],
                fill=False,
                ec=TEXT,
                lw=0.8,
            )
        )
        if not labels:
            continue
        ax.annotate(
            label,
            (bx[a] + (bx[a + 1] - bx[a]) / 2, bx[b + 1]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
            color=TEXT,
        )


def spread(ys, gap):
    """Label positions at least gap apart, each run of crowded labels centred on its values."""
    groups = [[y] for y in ys]
    merged = True
    while merged:
        merged = False
        placed = []
        for g in groups:
            if placed:
                prev = placed[-1]
                top = np.mean(prev) + (len(prev) - 1) * gap / 2
                bottom = np.mean(g) - (len(g) - 1) * gap / 2
                if bottom - top < gap:
                    placed[-1] = prev + g
                    merged = True
                    continue
            placed.append(g)
        groups = placed
    out = []
    for g in groups:
        out += list(np.mean(g) + (np.arange(len(g)) - (len(g) - 1) / 2) * gap)
    return out


def slice_of(frac, p, plane):
    """Fractions on the mid-plane cell layer: [i, j, candidate] and the two edge arrays."""
    if plane == "rz":
        # [ir, ix, 1, c] mirrored about the axis: the section through it, [ix, -r..r, c].
        fr = frac[:, :, 0, :]
        both = np.concatenate([fr[::-1], fr], axis=0).transpose(1, 0, 2)
        return both, p["x"], np.concatenate([-p["r"][::-1], p["r"][1:]])
    if plane == "xy":
        k = np.searchsorted(p["z"], 0.0) - 1
        return frac[:, :, k, :], p["x"], p["y"]
    k = np.searchsorted(p["y"], 0.0) - 1
    return frac[:, k, :, :], p["x"], p["z"]


def blend(f2d, candidates):
    """Cell colours: fraction-weighted mix of the material colours, void (and leftover) white."""
    rgb = np.ones(f2d.shape[:2] + (3,))
    for c, cid in enumerate(candidates):
        if cid == 0:
            continue
        col = np.array(to_rgb(SLOTS.get(cid, OTHER)))
        rgb += f2d[..., c, None] * (col - 1.0)
    return np.clip(rgb, 0, 1)


def setup(ax, e1, e2, plane):
    ax.set_xlim(e1[0], e1[-1])
    ax.set_ylim(e2[0], e2[-1])
    ax.set_aspect("equal")
    ax.tick_params(length=2, labelsize=7)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", default="loop")
    ap.add_argument("--prep", default="prep-c2")
    ap.add_argument("--iterations", type=int, nargs="+", default=[0, 3, 9, 18, 27, 36])
    ap.add_argument("--geometry", choices=["xyz", "rz"], default="xyz", help="as design.py")
    ap.add_argument("--title", help="names the run in every image (default: the run's name)")
    args = ap.parse_args()
    rz = args.geometry == "rz"
    head = args.title or f"Run {args.name}"
    main_plane = "rz" if rz else "xy"
    planes = ("rz",) if rz else ("xy", "xz")
    across = {"xy": "y", "xz": "z", "rz": "r"}
    section = {
        "xy": "the z = 0 mid-plane",
        "xz": "the y = 0 mid-plane",
        "rz": "a section through the beam axis (r mirrored)",
    }

    run = RUNS / "design" / args.name
    out = run / "plots"
    out.mkdir(exist_ok=True)
    p = np.load(RUNS / "sn" / f"{args.prep}.npz")
    if rz:
        import model as caribu

        m = np.load(RUNS / "sn" / "rz" / "mesh-r1.npz")
        rt = caribu.R_TARGET
        p = {
            "r": m["r"],
            "x": m["x"],
            "source_box": np.array([0.55, 1.05, -1.0, 1.0, -1.0, 1.0]),
            "target_box": np.array([7.4, 7.9, -rt, rt, -rt, rt]),
        }
    history = json.loads((run / "history.json").read_text())
    r0 = history[0]["response"]
    # A run may give each design its gain on some other start, and a label (buildable.py).
    gain = {h["iteration"]: h.get("gain", h["response"] / r0) for h in history}
    labels = {h["iteration"]: h.get("label", f"iteration {h['iteration']}") for h in history}
    # A rejected iteration's file holds the proposal that was turned down: plot accepted ones.
    acc = [h["iteration"] for h in history if not h.get("rejected")]
    rejected = [h["iteration"] for h in history if h.get("rejected")]
    last = acc[-1]
    fracs = {i: np.load(run / f"iter-{i:02d}-frac.npy") for i in acc}
    # The run's candidate order; runs made before it was saved all used PADVANTG's list.
    saved = run / "candidates.json"
    candidates = json.loads(saved.read_text()) if saved.exists() else PADVANTG
    assert fracs[0].shape[-1] == len(candidates)
    if rz:
        ring = np.pi * np.diff(p["r"] ** 2)
        vol = (ring[:, None] * np.diff(p["x"])[None, :])[..., None]
    else:
        vol = np.einsum("i,j,k->ijk", *(np.diff(p[a]) for a in "xyz"))
    volumes = np.array([np.einsum("ijk,ijkc->c", vol, fracs[i]) for i in acc])
    used = [
        c
        for c, cid in enumerate(candidates)
        if cid != 0 and (volumes[:, c] > 1.0).any() and cid != 501
    ]
    used.sort(key=lambda c: -volumes[-1, c])
    its = [i for i in args.iterations if i in fracs]
    if skipped := sorted(set(args.iterations) - set(its)):
        print(f"skipped (rejected or not run): {skipped}")

    # 1. Fraction of each material, rows = iterations, columns = materials.
    fig, axs = plt.subplots(
        len(its),
        len(used),
        figsize=(1.55 * len(used) + 0.8, 1.6 * len(its) + 0.6),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for r, it in enumerate(its):
        f2d, e1, e2 = slice_of(fracs[it], p, main_plane)
        for c_i, c in enumerate(used):
            ax = axs[r, c_i]
            im = ax.pcolormesh(e1, e2, f2d[..., c].T, cmap=RAMP, vmin=0, vmax=1, rasterized=True)
            boxes(ax, p, main_plane, labels=False)
            setup(ax, e1, e2, main_plane)
            if r == 0:
                ax.set_title(NAMES[candidates[c]], fontsize=9)
            if c_i == 0:
                ax.set_ylabel(
                    f"{labels[it]}\nR x{gain[it]:.1f}\n{across[main_plane]} [cm]", fontsize=8
                )
            if r == len(its) - 1:
                ax.set_xlabel("x [cm]")
    cb = fig.colorbar(im, ax=axs, shrink=0.4, pad=0.01, aspect=30)
    cb.set_label("volume fraction")
    cb.outline.set_visible(False)
    fig.suptitle(
        f"{head}\nVolume fraction of each material on {section[main_plane]} (beam along +x;"
        " outlines: source left, target right)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.savefig(out / f"fractions-{main_plane}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Blended material map per iteration, both mid-planes.
    # Materials without a slot share one grey, so the legend names them together.
    legend = [
        Patch(fc=SLOTS[candidates[c]], ec="none", label=NAMES[candidates[c]])
        for c in used
        if candidates[c] in SLOTS
    ]
    grey = [NAMES[candidates[c]] for c in used if candidates[c] not in SLOTS]
    if grey:
        legend.append(Patch(fc=OTHER, ec="none", label=", ".join(grey)))
    legend.append(Patch(fc="white", ec="#cccccc", label="void"))
    for plane in planes:
        n = len(its)
        cols = 2 if n == 4 else min(n, 3)
        rows = -(-n // cols)
        fig, axs = plt.subplots(
            rows, cols, figsize=(3.3 * cols, 3.3 * rows + 0.6), sharex=True, sharey=True
        )
        axs = np.atleast_1d(axs).ravel()
        for ax, it in zip(axs, its, strict=False):
            f2d, e1, e2 = slice_of(fracs[it], p, plane)
            ax.pcolormesh(e1, e2, blend(f2d, candidates).transpose(1, 0, 2), rasterized=True)
            boxes(ax, p, plane)
            setup(ax, e1, e2, plane)
            ax.set_title(f"{labels[it]}: R x{gain[it]:.1f}", fontsize=9, loc="left")
        for ax in axs[n:]:
            ax.set_visible(False)
        for ax in axs[:n:cols]:
            ax.set_ylabel(f"{across[plane]} [cm]")
        for ax in axs[max(0, n - cols) : n]:
            ax.set_xlabel("x [cm]")
        fig.legend(
            handles=legend,
            loc="lower center",
            ncol=len(legend),
            frameon=False,
            bbox_to_anchor=(0.5, -0.02),
        )
        fig.suptitle(
            f"{head}\nMaterial mix on {section[plane]}; colours blend by volume fraction",
            x=0.01,
            ha="left",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(out / f"mix-{plane}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 3. Volumes against iteration, response on its own panel (no second y axis).
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(7.5, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    itx = np.array(acc)
    change = volumes - volumes[0]
    void_c = candidates.index(0)
    lines = [(void_c, "void", "#666666")] + [
        (c, NAMES[candidates[c]], SLOTS.get(candidates[c], OTHER)) for c in used
    ]
    for c, _label, col in lines:
        a1.plot(itx, change[:, c], color=col, lw=2, ls="--" if c == void_c else "-")
    ends = sorted(lines, key=lambda t: change[-1, t[0]])
    ys = spread([change[-1, c] for c, _, _ in ends], 0.04 * (change.max() - change.min()))
    for (c, label, col), y in zip(ends, ys, strict=True):
        a1.annotate(
            label,
            (last, change[-1, c]),
            xytext=(last + 0.8, y),
            va="center",
            fontsize=8,
            color=TEXT,
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.8},
        )
    a1.axhline(0, color="#cccccc", lw=0.8)
    a1.set_ylabel("net volume change [cm³]")
    a1.set_xlim(0, last + 5)
    a1.grid(axis="y", color="#eeeeee", lw=0.6)
    a1.spines[["top", "right"]].set_visible(False)
    a2.plot(itx, [gain[i] for i in itx], color="#257de0", lw=2)
    if rejected:
        a2.plot(
            rejected,
            [gain[i] for i in rejected],
            "x",
            color="#666666",
            ms=5,
            label="rejected step (forward solve only)",
        )
        a2.legend(loc="upper left", frameon=False, fontsize=8)
    a2.set_ylabel("response, x start")
    a2.set_xlabel("iteration")
    a2.grid(axis="y", color="#eeeeee", lw=0.6)
    a2.spines[["top", "right"]].set_visible(False)
    a2.annotate(
        f"x{gain[last]:.1f}",
        (last, gain[last]),
        xytext=(4, 0),
        textcoords="offset points",
        va="center",
        fontsize=8,
    )
    fig.suptitle(
        f"{head}\nMaterial volume moved by the design loop, and the response it bought",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out / "volumes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Animation of the blended x-y slice through every iteration.
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    f2d, e1, e2 = slice_of(fracs[0], p, main_plane)
    mesh = ax.pcolormesh(e1, e2, blend(f2d, candidates).transpose(1, 0, 2))
    boxes(ax, p, main_plane)
    setup(ax, e1, e2, main_plane)
    ax.set_xlabel("x [cm]")
    ax.set_ylabel(f"{across[main_plane]} [cm]")
    title = ax.set_title("", loc="left", fontsize=10)
    fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    def frame(i):
        f, _, _ = slice_of(fracs[i], p, main_plane)
        mesh.set_array(blend(f, candidates).transpose(1, 0, 2))
        title.set_text(f"{head}, {labels[i]}: R x{gain[i]:.1f}")
        return mesh, title

    frames = acc + [last] * 8
    FuncAnimation(fig, frame, frames=frames, blit=False).save(
        out / f"mix-{main_plane}.gif", writer=PillowWriter(fps=4), dpi=110
    )
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
