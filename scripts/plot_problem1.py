"""Slice plot (z = 0) of the problem-1 OpenMC model, colored by material."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openmc

ROOT = Path(__file__).resolve().parents[1]
ce = ROOT / "problem-1" / "openmc" / "ce"
model = openmc.Model.from_model_xml(ce / "model.xml")
# Same colors as the prelim's material map (keyed by MCNP material number)
by_id = {13: "cadetblue", 172: "mediumpurple", 392: "dodgerblue"}
colors = {m: by_id.get(mid, "gray") for mid, m in model.geometry.get_all_materials().items()}
ax = model.geometry.root_universe.plot(
    origin=(0, 0, 0),
    width=(40, 40),
    pixels=(800, 800),
    basis="xy",
    color_by="material",
    colors=colors,
    legend=True,
    axis_units="cm",
)
ax.set_title("Problem-1, z = 0 (void = white)")
plt.savefig(ce / "geometry_xy.png", dpi=120, bbox_inches="tight")
print(ce / "geometry_xy.png")
