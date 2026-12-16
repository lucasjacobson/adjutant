"""Print the problem-1 F204 result in MCNP units (fission/cm^3-s)."""
import sys

import openmc

from build_problem1 import FM204, TALLY_CELL_VOLUME

sp = openmc.StatePoint(sys.argv[1])
t = sp.get_tally(name="F204 U-235 fission (flux x sigma_f, b*cm per src)")
mean, std = float(t.mean.ravel()[0]), float(t.std_dev.ravel()[0])
# OpenMC flux tally = track length (cm) per source particle; / volume -> 1/cm^2
rate = mean / TALLY_CELL_VOLUME * FM204
err = std / TALLY_CELL_VOLUME * FM204
tf = sp.get_tally(name="flux in tally cell")
phi = float(tf.mean.ravel()[0]) / TALLY_CELL_VOLUME
phi_rel = float(tf.std_dev.ravel()[0]) / float(tf.mean.ravel()[0])
print(f"F204 U-235 fission rate density: {rate:.5e} +/- {err:.2e} 1/cm^3-s "
      f"(rel {err / rate:.4f})")
print(f"Flux in cell 131: {phi:.5e} per cm^2 per source neutron (rel {phi_rel:.4f})")
print(f"Run time: {sp.runtime['total']:.1f} s, {sp.n_particles * sp.n_batches:.3g} histories")
