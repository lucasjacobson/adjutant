"""Material compendium: the candidates for δR, and the materials of the test problems' base
designs.

Entries are from the PNNL Compendium of Material Composition Data for Radiation Transport Modeling
(PNNL-15870 Rev. 2), with that document's densities, and their IDs are the compendium's entry
numbers, except those that the compendium does not have: 501, the U-235 of caribu's target; 1001,
lithium-loaded polyethylene (polyethylene with 7.5 wt% LiF, its lithium 95% Li-6; made here by
weight, ``_by_weight``); and 1002-1009, the fluorides, lithium carbonate, borated polyethylene and
PTFE of the BNCT problem. Most entries are nuclide atom fractions; those added for the shield and
wall problems (42 boron carbide, 87 barite concrete, 90 colemanite-baryte concrete, 101 magnetite
concrete, 189 lead, 196 lithium hydride, 324 borated stainless steel, 331 stainless steel 304, 364
titanium hydride, 369 tungsten, 409 zirconium hydride) are the compendium's element atom fractions
expanded with natural abundances (``_nuclides``).

Each problem picks its candidates for δR from this compendium (its library.py).
"""

import openmc
import openmc.data


def _nuclides(elements: dict[str, float]) -> dict[str, float]:
    """Atom fractions of nuclides from atom fractions of elements (natural abundances), or of
    nuclides given as such (e.g. 'Li6')."""
    out = {}
    for el, n in elements.items():
        if el[-1].isdigit():
            out[el] = out.get(el, 0.0) + n
            continue
        for nuc, a in openmc.data.isotopes(el):
            out[nuc] = out.get(nuc, 0.0) + n * a
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def _by_weight(elements: dict[str, float]) -> dict[str, float]:
    """Nuclide atom fractions from weight fractions of elements or nuclides."""

    def weight(el):
        if el[-1].isdigit():
            return openmc.data.atomic_mass(el)
        return sum(a * openmc.data.atomic_mass(n) for n, a in openmc.data.isotopes(el))

    return _nuclides({el: w / weight(el) for el, w in elements.items()})


# Li in the lithium-loaded polyethylene: 95% Li-6.
_LI = {"Li6": 0.95, "Li7": 0.05}
_LI_MASS = sum(f * openmc.data.atomic_mass(n) for n, f in _LI.items())
_LIF_LI = _LI_MASS / (_LI_MASS + openmc.data.atomic_mass("F19"))  # Li weight fraction in LiF
_PE_H = 2 * 1.008 / (2 * 1.008 + 12.011)  # H weight fraction in C2H4

# id: (name, density g/cm3, {nuclide: atom fraction}, thermal scattering tables)
_DATA: dict[int, tuple[str, float, dict[str, float], tuple[str, ...]]] = {
    4: (
        "Air (dry, near sea level)",
        0.001205,
        {
            "C12": 1.48583129e-04,
            "C13": 1.60703476e-06,
            "N14": 7.81575372e-01,
            "N15": 2.85532775e-03,
            "O16": 2.10235865e-01,
            "O17": 8.00842335e-05,
            "Ar36": 1.55828794e-05,
            "Ar38": 2.93813883e-06,
            "Ar40": 4.65260590e-03,
        },
        (),
    ),
    13: (
        "Aluminum, alloy 6061-O",
        2.7,
        {
            "Mg24": 8.81692516e-03,
            "Mg25": 1.11620777e-03,
            "Mg26": 1.22894475e-03,
            "Al27": 9.77329808e-01,
            "Si28": 5.34502750e-03,
            "Si29": 2.71531547e-04,
            "Si30": 1.79205025e-04,
            "Ti46": 4.09605478e-05,
            "Ti47": 3.69389668e-05,
            "Ti48": 3.66013526e-04,
            "Ti49": 2.68601896e-05,
            "Ti50": 2.57182591e-05,
            "Cr50": 4.42073981e-05,
            "Cr52": 8.52495669e-04,
            "Cr53": 9.66661656e-05,
            "Cr54": 2.40622547e-05,
            "Mn55": 4.32586048e-04,
            "Fe54": 1.16078444e-04,
            "Fe56": 1.82218333e-03,
            "Fe57": 4.20821596e-05,
            "Fe58": 5.60036291e-06,
            "Cu63": 8.11854080e-04,
            "Cu65": 3.62193758e-04,
            "Zn64": 2.97895860e-04,
            "Zn66": 1.68001875e-04,
            "Zn67": 2.44762919e-05,
            "Zn68": 1.11779105e-04,
            "Zn70": 3.69567774e-06,
        },
        ("c_Al27",),
    ),
    25: ("Beryllium (Be)", 1.848, {"Be9": 1.0}, ("c_Be",)),
    27: (
        "Beryllium Oxide (BeO)",
        3.01,
        {"Be9": 0.5, "O16": 0.498785, "O17": 0.00019},
        ("c_Be_in_BeO", "c_O_in_BeO"),
    ),
    41: ("Boron (B)", 2.37, {"B10": 0.199, "B11": 0.801}, ()),
    69: (
        "Carbon, Graphite (reactor grade)",
        1.7,
        {
            "B10": 2.21083158e-07,
            "B11": 8.89887483e-07,
            "C12": 9.89298901e-01,
            "C13": 1.06999881e-02,
        },
        ("c_Graphite",),
    ),
    109: (
        "Concrete, Regulatory Concrete (developed for U.S. NRC)",
        2.3,
        {
            "H1": 1.68018339e-01,
            "H2": 1.93243313e-05,
            "O16": 5.61814343e-01,
            "O17": 2.14009493e-04,
            "Na23": 2.13651047e-02,
            "Al27": 2.13429206e-02,
            "Si28": 1.87425486e-01,
            "Si29": 9.52136022e-03,
            "Si30": 6.28389451e-03,
            "Ca40": 1.80258406e-02,
            "Ca42": 1.20307392e-04,
            "Ca43": 2.51027788e-05,
            "Ca44": 3.87884420e-04,
            "Ca46": 7.43786040e-07,
            "Ca48": 3.47719974e-05,
            "Fe54": 2.48181142e-04,
            "Fe56": 3.89591317e-03,
            "Fe57": 8.99736252e-05,
            "Fe58": 1.19738378e-05,
        },
        ("c_H_in_H2O",),  # hydrogen bound in the concrete's water
    ),
    112: ("Copper (Cu)", 8.96, {"Cu63": 0.6915, "Cu65": 0.3085}, ()),
    144: (
        "Gadolinium (Gd)",
        7.9004,
        {
            "Gd152": 0.002,
            "Gd154": 0.0218,
            "Gd155": 0.148,
            "Gd156": 0.2047,
            "Gd157": 0.1565,
            "Gd158": 0.2484,
            "Gd160": 0.2186,
        },
        (),
    ),
    172: (
        "Iron (Fe)",
        7.874,
        {"Fe54": 0.05845, "Fe56": 0.91754, "Fe57": 0.02119, "Fe58": 0.00282},
        ("c_Fe56",),
    ),
    274: (
        "Polyethylene, Borated",
        1.0,
        {
            "H1": 6.27686945e-01,
            "H2": 7.21923008e-05,
            "B10": 9.29121429e-03,
            "B11": 3.73983047e-02,
            "C12": 3.22067944e-01,
            "C13": 3.48339937e-03,
        },
        ("c_H_in_CH2",),
    ),
    275: (
        "Polyethylene, Non-borated (C2H4)",
        0.93,
        {
            "H1": 6.66590333e-01,
            "H2": 7.66667050e-05,
            "C12": 3.29766337e-01,
            "C13": 3.56666310e-03,
        },
        ("c_H_in_CH2",),
    ),
    391: (
        "Water, Heavy (D2O)",
        1.1044,
        {"H2": 0.666667, "O16": 3.32523001e-01, "O17": 1.26666540e-04},
        ("c_D_in_D2O",),
    ),
    392: (
        "Water, Liquid (H2O)",
        0.997,
        {
            "H1": 6.66590333e-01,
            "H2": 7.66667050e-05,
            "O16": 3.32523001e-01,
            "O17": 1.26666540e-04,
        },
        ("c_H_in_H2O",),
    ),
    406: (
        "Zircaloy-4",
        6.56,
        {
            "O16": 6.77280385e-03,
            "O17": 2.57993470e-06,
            "Cr50": 7.56679000e-05,
            "Cr52": 1.45918013e-03,
            "Cr53": 1.65459314e-04,
            "Cr54": 4.11863253e-05,
            "Fe54": 1.89454170e-04,
            "Fe56": 2.97402531e-03,
            "Fe57": 6.86832141e-05,
            "Fe58": 9.14047493e-06,
            "Zr90": 5.02950057e-01,
            "Zr91": 1.09681237e-01,
            "Zr92": 1.67650019e-01,
            "Zr94": 1.69898387e-01,
            "Zr96": 2.73714317e-02,
            "Sn112": 1.03564670e-04,
            "Sn114": 7.04666827e-05,
            "Sn115": 3.63010184e-05,
            "Sn116": 1.55240237e-03,
            "Sn117": 8.19975944e-04,
            "Sn118": 2.58591372e-03,
            "Sn119": 9.17134552e-04,
            "Sn120": 3.47849170e-03,
            "Sn122": 4.94334456e-04,
            "Sn124": 6.18184989e-04,
        },
        (),
    ),
    501: ("Uranium-235", 19.1, {"U235": 1.0}, ()),
    # Not in the PNNL compendium (see the module docstring)
    1001: (
        "Polyethylene, lithium-loaded (7.5 wt% LiF, 95% Li-6)",
        1.06,
        _by_weight(
            {
                "C": 0.925 * (1 - _PE_H),
                "H": 0.925 * _PE_H,
                "Li6": 0.075 * _LIF_LI * _LI["Li6"] * 6.015 / _LI_MASS,
                "Li7": 0.075 * _LIF_LI * _LI["Li7"] * 7.016 / _LI_MASS,
                "F19": 0.075 * (1 - _LIF_LI),
            }
        ),
        ("c_H_in_CH2",),
    ),
    # PNNL entries added for the shield and wall problems: element atom fractions from the
    # compendium, expanded with natural abundances
    42: ("Boron Carbide", 2.52, _nuclides({"B": 0.8, "C": 0.2}), ()),
    87: (
        "Concrete, Barite (Type BA)",
        3.35,
        _nuclides(
            {
                "H": 0.109599,
                "O": 0.600196,
                "Mg": 0.001515,
                "Al": 0.004777,
                "Si": 0.011474,
                "S": 0.103647,
                "Ca": 0.038594,
                "Fe": 0.026213,
                "Ba": 0.103985,
            }
        ),
        ("c_H_in_H2O",),
    ),
    90: (
        "Concrete, Colemanite-baryte",
        3.2,
        _nuclides(
            {
                "H": 0.208721,
                "B": 0.022432,
                "O": 0.539767,
                "Na": 0.001184,
                "Mg": 0.002241,
                "Al": 0.005596,
                "Si": 0.015511,
                "S": 0.074331,
                "Ca": 0.052248,
                "Mn": 0.000045,
                "Fe": 0.004565,
                "Ba": 0.073358,
            }
        ),
        ("c_H_in_H2O",),
    ),
    101: (
        "Concrete, Magnetite",
        3.53,
        _nuclides(
            {
                "H": 0.082377,
                "O": 0.551000,
                "Mg": 0.010248,
                "Al": 0.023218,
                "Si": 0.024456,
                "S": 0.001177,
                "Ca": 0.047269,
                "Ti": 0.030274,
                "V": 0.001630,
                "Cr": 0.000871,
                "Mn": 0.000962,
                "Fe": 0.226518,
            }
        ),
        ("c_H_in_H2O",),
    ),
    189: ("Lead", 11.35, _nuclides({"Pb": 1.0}), ()),
    196: ("Lithium Hydride", 0.82, _nuclides({"Li": 0.5, "H": 0.5}), ()),
    324: (
        "Steel, Boron Stainless",
        7.87,
        _nuclides(
            {
                "B": 0.056685,
                "C": 0.002181,
                "N": 0.000374,
                "Si": 0.012871,
                "P": 0.000034,
                "S": 0.000049,
                "Cr": 0.196075,
                "Mn": 0.018214,
                "Fe": 0.594355,
                "Co": 0.000267,
                "Ni": 0.118895,
            }
        ),
        (),
    ),
    331: (
        "Steel, Stainless 304",
        8.03,
        _nuclides(
            {
                "C": 0.003635,
                "Si": 0.019434,
                "P": 0.000793,
                "S": 0.000511,
                "Cr": 0.199443,
                "Mn": 0.01987,
                "Fe": 0.667971,
                "Ni": 0.088343,
            }
        ),
        (),
    ),
    # BNCT (problems/bnct): moderators, filters and liners. Lithium is 95% Li-6, as in 1001.
    7: (
        "Aluminum Oxide",
        3.97,
        _nuclides({"Al": 0.4, "O": 0.6}),
        ("c_Al_in_Al2O3", "c_O_in_Al2O3"),
    ),
    28: ("Bismuth", 9.747, {"Bi209": 1.0}, ()),
    55: ("Cadmium", 8.65, _nuclides({"Cd": 1.0}), ()),
    99: (
        "Concrete, M-1",
        4.5,
        _nuclides(
            {
                "H": 0.244687,
                "B": 0.025664,
                "O": 0.206175,
                "Mg": 0.054542,
                "Cl": 0.018261,
                "Ca": 0.008461,
                "Mn": 0.001683,
                "Fe": 0.440527,
            }
        ),
        ("c_H_in_H2O",),
    ),
    227: ("Nickel", 8.902, _nuclides({"Ni": 1.0}), ()),
    362: ("Titanium", 4.54, _nuclides({"Ti": 1.0}), ()),
    1002: ("Aluminum Fluoride (AlF3)", 3.1, _nuclides({"Al": 0.25, "F": 0.75}), ()),
    1003: (
        "Magnesium Fluoride (MgF2)",
        3.148,
        _nuclides({"Mg": 1 / 3, "F": 2 / 3}),
        ("c_Mg_in_MgF2", "c_F_in_MgF2"),
    ),
    1004: ("Calcium Fluoride (CaF2)", 3.18, _nuclides({"Ca": 1 / 3, "F": 2 / 3}), ()),
    1005: ("Titanium Fluoride (TiF3)", 3.4, _nuclides({"Ti": 0.25, "F": 0.75}), ()),
    1006: ("Lithium Fluoride (Li-6)", 2.54, _nuclides({"Li6": 0.475, "Li7": 0.025, "F": 0.5}), ()),
    1007: (
        "Lithium Carbonate (Li-6)",
        2.08,
        _nuclides({"Li6": 0.95 / 3, "Li7": 0.05 / 3, "C": 1 / 6, "O": 0.5}),
        (),
    ),
    1008: (
        "Borated Polyethylene (5 wt% B)",
        0.95,
        _by_weight({"H": 0.95 * _PE_H, "C": 0.95 * (1 - _PE_H), "B": 0.05}),
        ("c_H_in_CH2",),
    ),
    1009: ("PTFE", 2.25, _nuclides({"C": 1 / 3, "F": 2 / 3}), ("c_C_in_CF2", "c_F_in_CF2")),
    364: ("Titanium Hydride", 3.75, _nuclides({"H": 0.666667, "Ti": 0.333333}), ()),
    369: ("Tungsten", 19.3, _nuclides({"W": 1.0}), ()),
    409: (
        "Zirconium Hydride (ZrH2)",
        5.6,
        _nuclides({"H": 0.666667, "Zr": 0.333333}),
        ("c_H_in_ZrH", "c_Zr_in_ZrH"),
    ),
}

# Entries the test problems refer to by name
ALUMINUM = 13
IRON = 172
WATER = 392
URANIUM = 501


def material(mid: int) -> openmc.Material:
    """A new openmc.Material for compendium entry ``mid``."""
    name, density, nuclides, sab = _DATA[mid]
    m = openmc.Material(material_id=mid, name=name)
    m.set_density("g/cm3", density)
    for nuc, frac in nuclides.items():
        m.add_nuclide(nuc, frac, "ao")
    for table in sab:
        m.add_s_alpha_beta(table)
    return m


def candidates(ids=None) -> dict[int, openmc.Material]:
    """The materials ``ids`` (default: every entry), as new objects keyed by ID."""
    return {mid: material(mid) for mid in (_DATA if ids is None else ids)}
