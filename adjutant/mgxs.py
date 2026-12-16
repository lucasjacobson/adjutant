"""Multigroup cross sections from OpenMC continuous-energy runs, in a form OpenSn can read.

Typical use:

    lib = add_library(model, groups="SCALE-44", legendre_order=3)
    add_group_response(model, "F204", cell, energy_function_filter, lib.energy_groups)
    statepoint = model.run(...)
    names = export_opensn(lib, statepoint, "mgxs.h5")      # OpenSn: LoadFromOpenMC(file, name, 294)
    sigma = group_response(statepoint, "F204")              # group-averaged response function

Conventions
-----------
* Group order is OpenMC/OpenSn order: group 0 is the *highest* energy group.
* The library holds the total cross section and the P_N nu-scatter matrix (so (n,2n) neutrons are
  conserved). OpenSn derives absorption as total minus the P0 nu-scatter row sum, so no separate
  absorption or multiplicity data are needed.
* Cross sections are flux-weighted by the spectrum of the run they come from, so they are only as
  good as that run's spectrum is for the problem being solved.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import openmc
import openmc.mgxs

# 'consistent' matrices take the scattering rate from a tracklength tally and only the
# group-to-group shape from analog collisions, so they are less noisy and stay consistent with
# the total cross section.
MGXS_TYPES = (
    "total",
    "absorption",
    "consistent scatter matrix",
    "consistent nu-scatter matrix",
)

ROOM_TEMPERATURE = 294.0


def energy_groups(
    groups: str | Sequence[float] | openmc.mgxs.EnergyGroups, e_max: float | None = None
) -> openmc.mgxs.EnergyGroups:
    """Return EnergyGroups from a name in openmc.mgxs.GROUP_STRUCTURES, edges in eV, or as is.

    With ``e_max`` (eV), groups lying entirely above it are dropped; the group containing it is
    kept whole. Use the highest source energy, so that no group is empty: an empty group gets zero
    cross sections, which the adjoint solve would treat as vacuum.
    """
    if isinstance(groups, openmc.mgxs.EnergyGroups):
        edges = np.asarray(groups.group_edges, dtype=float)
    elif isinstance(groups, str):
        edges = np.asarray(openmc.mgxs.GROUP_STRUCTURES[groups], dtype=float)
    else:
        edges = np.asarray(groups, dtype=float)
    if e_max is not None:
        top = int(np.searchsorted(edges, e_max))  # first edge >= e_max
        if top >= len(edges):
            raise ValueError(f"e_max {e_max:g} eV is above the top group edge {edges[-1]:g} eV")
        edges = edges[: max(top, 1) + 1]
    return openmc.mgxs.EnergyGroups(edges)


def source_max_energy(model: openmc.Model) -> float:
    """Highest energy (eV) any of the model's independent sources can emit."""
    e_max = 0.0
    for src in model.settings.source:
        e = src.energy
        if isinstance(e, openmc.stats.Discrete | openmc.stats.Tabular):
            e_max = max(e_max, float(np.max(e.x)))
        elif isinstance(e, openmc.stats.Uniform):
            e_max = max(e_max, float(e.b))
        else:
            raise TypeError(f"can't find the maximum of a {type(e).__name__} energy distribution")
    return e_max


def dataset_name(material: openmc.Material) -> str:
    """Name of a material's dataset in the exported library, e.g. 'm392'."""
    return f"m{material.id}"


def add_library(
    model: openmc.Model,
    groups: str | Sequence[float] | openmc.mgxs.EnergyGroups = "SCALE-44",
    legendre_order: int = 3,
    materials: Iterable[openmc.Material] | None = None,
) -> openmc.mgxs.Library:
    """Add the tallies for a material-wise multigroup library to ``model`` and return the library.

    ``materials`` defaults to every material placed in the geometry. Each one is weighted by the
    flux inside it, so a material that is defined but not placed gets no data.
    """
    lib = openmc.mgxs.Library(model.geometry)
    lib.energy_groups = energy_groups(groups)
    lib.mgxs_types = MGXS_TYPES
    lib.domain_type = "material"
    if materials is None:
        materials = model.geometry.get_all_materials().values()
    lib.domains = sorted(materials, key=lambda m: m.id)
    lib.scatter_format = "legendre"
    lib.correction = None  # must be cleared before setting a P_N order > 0
    lib.legendre_order = legendre_order
    lib.build_library()
    if model.tallies is None:
        model.tallies = openmc.Tallies()
    lib.add_to_tallies_file(model.tallies, merge=True)
    return lib


def export_opensn(
    lib: openmc.mgxs.Library,
    statepoint: str | Path | openmc.StatePoint,
    path: str | Path,
    temperature: float = ROOM_TEMPERATURE,
) -> list[str]:
    """Load the library's tallies from ``statepoint`` and write an OpenMC MGXS HDF5 file.

    Returns the dataset names, in the order of ``lib.domains``. Each loads in OpenSn with
    ``MultiGroupXS().LoadFromOpenMC(path, name, temperature)``.
    """
    sp = statepoint if isinstance(statepoint, openmc.StatePoint) else openmc.StatePoint(statepoint)
    lib.load_from_statepoint(sp)
    names = [dataset_name(m) for m in lib.domains]
    mg = lib.create_mg_library(xs_type="macro", xsdata_names=names, temperature=temperature)
    mg.export_to_hdf5(str(path))
    return names


def relative_errors(
    lib: openmc.mgxs.Library, flux_fraction: float = 0.01, row_fraction: float = 0.01
) -> dict[str, dict[str, float]]:
    """Largest relative standard deviation per material and type. Call after load_from_statepoint.

    Only groups holding at least ``flux_fraction`` of the material's flux count; groups that see
    almost no flux are always noisy and barely affect the solution. In scatter matrices (P0) only
    entries carrying at least ``row_fraction`` of their row's scattering count, for the same reason.
    """
    out: dict[str, dict[str, float]] = {}
    for m in lib.domains:
        flux = lib.get_mgxs(m, "total").tallies["flux"].mean.ravel()[::-1]  # highest energy first
        busy = flux >= flux_fraction * flux.sum()
        row = {}
        for t in MGXS_TYPES:
            x = lib.get_mgxs(m, t)
            mean = np.asarray(x.get_xs(value="mean"))
            err = np.asarray(x.get_xs(value="std_dev"))
            if mean.ndim == 3:  # [in][out][moment]
                mean, err = mean[..., 0], err[..., 0]
                keep = (mean > 0) & (mean >= row_fraction * mean.sum(axis=1, keepdims=True))
                keep &= busy[:, None]
            else:
                keep = (mean > 0) & busy
            row[t] = float(np.max(err[keep] / mean[keep])) if keep.any() else float("nan")
        out[dataset_name(m)] = row
    return out


def absorption_balance(lib: openmc.mgxs.Library, flux_fraction: float = 0.01) -> dict[str, float]:
    """Worst relative gap between tallied absorption and total - P0 nu-scatter row sum.

    That difference is the absorption OpenSn uses. With 'consistent' matrices the scattering rate
    comes from the same track-length tally as the total, so without (n,xn) reactions the two agree
    exactly; a gap is the (n,xn) multiplication (e.g. Be above ~1.7 MeV), or a broken library.
    Only groups with at least ``flux_fraction`` of the material's flux count. Call after
    ``load_from_statepoint``.
    """
    out = {}
    for m in lib.domains:
        flux = lib.get_mgxs(m, "total").tallies["flux"].mean.ravel()[::-1]
        busy = flux >= flux_fraction * flux.sum()
        total = np.asarray(lib.get_mgxs(m, "total").get_xs())
        absorption = np.asarray(lib.get_mgxs(m, "absorption").get_xs())
        nu_scatter = np.asarray(lib.get_mgxs(m, "consistent nu-scatter matrix").get_xs())
        derived = total - nu_scatter[..., 0].sum(axis=1)
        gap = np.abs(derived - absorption) / np.maximum(absorption, 1e-300)
        out[dataset_name(m)] = float(np.max(gap[busy & (absorption > 0)]))
    return out


def add_group_response(
    model: openmc.Model,
    name: str,
    cell: openmc.Cell,
    response: openmc.EnergyFunctionFilter,
    groups: str | Sequence[float] | openmc.mgxs.EnergyGroups,
) -> None:
    """Add tallies that collapse a continuous-energy response function to groups.

    ``response`` is an EnergyFunctionFilter, e.g. a microscopic reaction cross section. The
    group value is the flux-weighted average of the response over ``cell``'s spectrum, so that
    sum_g sigma_g * phi_g over the cell reproduces the continuous-energy reaction rate.
    """
    eg = energy_groups(groups)
    efilter = openmc.EnergyFilter(eg.group_edges)
    cfilter = openmc.CellFilter([cell])
    rate = openmc.Tally(name=f"{name}: response x flux")
    rate.filters = [cfilter, efilter, response]
    rate.scores = ["flux"]
    flux = openmc.Tally(name=f"{name}: flux")
    flux.filters = [cfilter, efilter]
    flux.scores = ["flux"]
    if model.tallies is None:
        model.tallies = openmc.Tallies()
    model.tallies.extend([rate, flux])


def group_response(statepoint: str | Path | openmc.StatePoint, name: str) -> dict[str, np.ndarray]:
    """Return the group-collapsed response added by ``add_group_response``.

    Keys: ``sigma`` (response per group), ``flux`` and ``flux_std`` (cell track length per source
    particle, cm), ``rate`` and ``rate_std``. All in group order, highest energy first.
    """
    sp = statepoint if isinstance(statepoint, openmc.StatePoint) else openmc.StatePoint(statepoint)
    rate = sp.get_tally(name=f"{name}: response x flux")
    flux = sp.get_tally(name=f"{name}: flux")
    # EnergyFilter bins are ascending in energy; flip to highest-energy-first.
    r, r_sd = rate.mean.ravel()[::-1], rate.std_dev.ravel()[::-1]
    f, f_sd = flux.mean.ravel()[::-1], flux.std_dev.ravel()[::-1]
    sigma = np.divide(r, f, out=np.zeros_like(r), where=f > 0)
    return {"sigma": sigma, "flux": f, "flux_std": f_sd, "rate": r, "rate_std": r_sd}
