"""Material maps of BNCT designs on a section through the axis (r mirrored).

python plot.py DESIGN_DIR [DESIGN_DIR ...] --titles "start" "final" --out FILE.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import standard as look  # noqa: E402  (materials' names and colours)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("designs", type=Path, nargs="+")
    p.add_argument("--titles", nargs="+", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True, help="a loop's candidates.json")
    a = p.parse_args()
    cands = json.loads(a.candidates.read_text())
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#cccccc"})
    fig, axes = plt.subplots(1, len(a.designs), figsize=(7 * len(a.designs), 7.4), squeeze=False)
    used = set()
    for i, (ax, d) in enumerate(zip(axes.flat, a.designs, strict=True)):
        n, f = np.load(d / "nodes.npz"), np.load(d / "frac.npy")
        r, x, rgb = n["r"], n["x"], look.blend(f, cands)
        used |= {c for k, c in enumerate(cands) if f[..., k].max() > 0.3}
        for ir in range(len(r) - 1):
            for ix in range(len(x) - 1):
                for lo in (r[ir], -r[ir + 1]):
                    ax.add_patch(
                        Rectangle(
                            (x[ix], lo), x[ix + 1] - x[ix], r[ir + 1] - r[ir], fc=rgb[ir, ix], lw=0
                        )
                    )
        ax.axvline(100.4, color="#ec4647", lw=1, ls=":")
        ax.set(xlim=(x[0], x[-1]), ylim=(-r[-1], r[-1]), aspect="equal")
        ax.set(xlabel="x (cm)", ylabel="r (cm), mirrored")
        ax.set_title(a.titles[i] if i < len(a.titles) else d.name)
    handles = [
        Patch(fc="white" if c == 0 else look.colour(c), ec="#999", label=look.NAMES.get(c, str(c)))
        for c in sorted(used)
    ]
    handles = [h for h in handles if h.get_label() != "99"]
    if 99 in used:
        handles.append(Patch(fc=look.OTHER, ec="#999", label="concrete (fixed)"))
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 9), frameon=False)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
