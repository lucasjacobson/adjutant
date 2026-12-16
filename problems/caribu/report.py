"""Print the caribu response from a statepoint: U-235 fission rate density in the target.

Usage: python report.py runs/openmc/statepoint.10.h5
"""

import sys

import openmc
from model import TALLY_CELL, TALLY_CELL_VOLUME, u235_atom_density

sp = openmc.StatePoint(sys.argv[1])
t = sp.get_tally(name="U-235 fission (flux x sigma_f, b cm/s)")
mean, std = float(t.mean.ravel()[0]), float(t.std_dev.ravel()[0])
# Tallies are per second (source strengths in n/s); / volume -> b/cm2-s; x atoms/(b cm) -> 1/cm3-s
scale = u235_atom_density() / TALLY_CELL_VOLUME
rate, err = mean * scale, std * scale
tf = sp.get_tally(name="flux in tally cell")
phi = float(tf.mean.ravel()[0]) / TALLY_CELL_VOLUME
phi_rel = float(tf.std_dev.ravel()[0]) / float(tf.mean.ravel()[0])
print(f"U-235 fission rate density: {rate:.5e} +/- {err:.2e} 1/cm^3-s (rel {err / rate:.4f})")
print(f"Flux in cell {TALLY_CELL}: {phi:.5e} n/cm^2-s (rel {phi_rel:.4f})")
print(f"Run time: {sp.runtime['total']:.1f} s, {sp.n_particles * sp.n_batches:.3g} histories")
