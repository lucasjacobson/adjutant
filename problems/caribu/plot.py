"""Slice plot (z = 0) of the caribu model, colored by material. Writes runs/geometry_xy.png."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import materials as mats
import matplotlib.pyplot as plt
from model import geometry

geom = geometry()
by_id = {mats.ALUMINUM: "cadetblue", mats.IRON: "mediumpurple", mats.WATER: "dodgerblue"}
colors = {m: by_id.get(mid, "gray") for mid, m in geom.get_all_materials().items()}
ax = geom.root_universe.plot(
    origin=(0, 0, 0),
    width=(40, 40),
    pixels=(800, 800),
    basis="xy",
    color_by="material",
    colors=colors,
    legend=True,
    axis_units="cm",
)
ax.set_title("caribu, z = 0 (void = white)")
out = Path(__file__).resolve().parent / "runs" / "geometry_xy.png"
out.parent.mkdir(exist_ok=True)
plt.savefig(out, dpi=120, bbox_inches="tight")
print(out)
