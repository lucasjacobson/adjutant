"""Plot the shield problem's geometry: an r-z section through the axis, mirrored about r = 0,
with the Sn mesh. Writes runs/geometry.png.

Usage: python plot_geometry.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import model
import sn_rz
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent


def main():
    r, x, _ = sn_rz.mesh()
    fig, ax = plt.subplots(figsize=(9, 6.2))
    parts = [
        (model.SHIELD, "#4a90c2", "shield (design volume): water at the start"),
        (model.SOURCE, "#d1495b", "Cf-252 source, 1e9 n/s"),
        (model.DETECTOR, "#edae49", "detector: dose rate tallied here"),
    ]
    for (r0, r1, x0, x1), color, label in parts:
        for sign in (1, -1):
            ax.add_patch(
                Rectangle(
                    (x0, sign * r0 if sign > 0 else -r1),
                    x1 - x0,
                    r1 - r0,
                    facecolor=color,
                    edgecolor="none",
                    alpha=0.85,
                    label=label if sign > 0 else None,
                )
            )
    for v in x:
        ax.plot([v, v], [-r[-1], r[-1]], color="#888", lw=0.4)
    for v in r:
        for sign in (1, -1):
            ax.plot([x[0], x[-1]], [sign * v, sign * v], color="#888", lw=0.4)
    ax.axhline(0, color="#333", lw=0.8, ls="--")
    ax.text(x[0] + 0.5, 0.6, "axis of symmetry", ha="left", va="bottom", fontsize=8)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-r[-1], r[-1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (cm), along the axis")
    ax.set_ylabel("r (cm), mirrored")
    ax.set_title(
        "Shield problem: r-z section (void elsewhere, vacuum boundary)\n"
        f"grey lines: Sn mesh, {len(r) - 1} r x {len(x) - 1} x cells"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, fontsize=8, frameon=False)
    out = HERE / "runs" / "geometry.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
