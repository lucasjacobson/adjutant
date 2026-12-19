"""Caribu's materials, from the compendium in adjutant.materials: the base design's aluminium,
iron and water, the U-235 of the target, and the candidates for δR.

Two candidate lists:

  CANDIDATES  the default (library.py writes runs/mgxs/njoy-reflector.h5): moderators (H2O,
              polyethylene, ZrH2, TiH2), reflectors that absorb little (Be, BeO, graphite, D2O,
              Pb), dense metals for fast neutrons (Fe, Cu, W), concrete, and the base design's Al.
              Left out of PADVANTG's list: air (void already), the absorbers B, borated
              polyethylene and Gd (absorbing can only lower the fission rate), and Zircaloy
              (cladding, nearly transparent).
  PADVANTG    PADVANTG's problem-1 list (its ADVANTG input), kept so that the documented runs
              reproduce (library.py --set padvantg writes runs/mgxs/njoy.h5).

U-235 is not a candidate: δR has no fission term.
"""

from adjutant.materials import ALUMINUM, IRON, URANIUM, WATER, material  # noqa: F401
from adjutant.materials import candidates as _compendium

CANDIDATES = (13, 25, 27, 69, 109, 112, 172, 189, 275, 364, 369, 391, 392, 409)
PADVANTG = (4, 13, 25, 27, 41, 69, 109, 112, 144, 172, 274, 275, 391, 392, 406)
SETS = {"reflector": CANDIDATES, "padvantg": PADVANTG}
LIBRARIES = {"reflector": "njoy-reflector.h5", "padvantg": "njoy.h5"}


def candidates(ids=CANDIDATES):
    """Caribu's δR candidates and the target's U-235, as new objects keyed by ID."""
    return _compendium((*ids, URANIUM))
