"""A generic, problem-independent multigroup library: built once, mixed into materials in Python.

Like the libraries ADVANTG ships, every entry is weighted by one fixed spectrum (NJOY's IWT=4:
Maxwellian, 1/E, fission; ``adjutant.mgxs.weighting_spectrum``) and stored per nuclide, so a
material's cross sections are a sum over its nuclides, Σ = Σ_i N_i σ_i, with no transport run per
problem. An entry is a nuclide (optionally bound by an S(α,β) table) or, for checks, a whole
material.

Building an entry: it fills spheres of radius 1 cm (vacuum outside) fed the weighting spectrum
from a point source at the centre. Only the flux shape *within* a group affects that group's cross
sections, so a sphere can be up to about one mean free path thick before self-shielding distorts
it, and the thicker it is, the more collisions the scatter matrices get. One density can't suit
every group of a strong absorber (Gd-157 is 10^4 times more opaque at thermal than fast) or of a
thin gas, so each entry gets a ladder of densities a factor ``step`` apart, from about one mean free
path in its most opaque group up to about one in its least, and each group's data comes from the
densest sphere that is at most ``tau`` mean free paths thick in that group.

Stored per entry, per unit density (barns for a nuclide at 1 atom/b-cm): total, absorption and the
P_L nu-scatter matrix [ℓ][from][to], highest energy group first, with the tallies' relative
standard deviations. ``collapse`` turns a fine-group library into a problem's groups using the
weighting spectrum's integral over each fine group, the flux every entry was weighted by.
"""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np
import openmc
import openmc.data

from adjutant.mgxs import ROOM_TEMPERATURE, weighting_spectrum

TEMPERATURE = f"{int(round(ROOM_TEMPERATURE))}K"


def atom_density(material: openmc.Material) -> float:
    """Total atom density, atoms/b-cm."""
    return float(sum(material.get_nuclide_atom_densities().values()))


def nuclide_entry(nuclide: str, sab: str | None = None) -> openmc.Material:
    """An entry for ``nuclide`` at 1 atom/b-cm, bound by thermal scattering table ``sab``."""
    m = openmc.Material(name=nuclide + (f" ({sab})" if sab else ""))
    m.add_nuclide(nuclide, 1.0)
    m.set_density("atom/b-cm", 1.0)
    if sab:
        m.add_s_alpha_beta(sab)
    return m


def pointwise_total(material: openmc.Material, energies: np.ndarray) -> np.ndarray:
    """Free-atom macroscopic total cross section (1/cm) of ``material`` at ``energies`` (eV).

    Reads only energy grids and non-redundant reaction cross sections from the HDF5 files, not the
    secondary distributions. S(α,β) is left out.
    """
    import h5py

    library = openmc.data.DataLibrary.from_xml(openmc.config["cross_sections"])
    total = np.zeros_like(energies, dtype=float)
    for nuclide, density in material.get_nuclide_atom_densities().items():
        with h5py.File(library.get_by_material(nuclide)["path"], "r") as f:
            g = f[nuclide]
            grid = g["energy"][TEMPERATURE][()]
            for reaction in g["reactions"].values():
                if reaction.attrs["redundant"] or TEMPERATURE not in reaction:
                    continue
                xs = reaction[TEMPERATURE]["xs"]
                start = int(xs.attrs["threshold_idx"])
                values = xs[()]
                total += density * np.interp(
                    energies, grid[start : start + values.size], values, left=0.0, right=0.0
                )
    return total


def group_flat_source(
    edges: Sequence[float], groups: np.ndarray | None = None, per_group: int = 16
) -> openmc.stats.Tabular:
    """A source spectrum with equal probability in each of ``groups`` (a mask over the groups,
    highest energy first; default all) and none elsewhere, and within each group the weighting
    spectrum's shape (``per_group`` log-spaced histogram bins).

    Only the flux shape *within* a group affects that group's cross sections, so the source need
    not follow the weighting spectrum across groups; spreading it evenly gives every group the
    same statistics, where the weighting spectrum itself leaves the 10-20 MeV and the lowest
    thermal groups almost empty.
    """
    edges = np.asarray(edges, dtype=float)
    n_groups = edges.size - 1
    on = np.ones(n_groups, bool) if groups is None else np.asarray(groups, bool)[::-1]  # ascending
    spectrum = weighting_spectrum(edges[-1])
    x, p = [], []
    for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        sub = np.logspace(np.log10(max(lo, 1e-5)), np.log10(hi), per_group + 1)
        mid = np.sqrt(sub[1:] * sub[:-1])
        shape = np.interp(mid, spectrum.x[:-1], spectrum.p[:-1])
        shape = shape / (shape * np.diff(sub)).sum()
        x.extend(sub[:-1])
        p.extend(shape / on.sum() if on[j] else np.zeros(per_group))
    x.append(edges[-1])
    p.append(0.0)
    return openmc.stats.Tabular(x, p, interpolation="histogram")


def group_weights(edges: Sequence[float]) -> np.ndarray:
    """The weighting spectrum's integral over each group (ascending ``edges``), highest first."""
    edges = np.asarray(edges, dtype=float)
    spectrum = weighting_spectrum(edges[-1])
    cdf = np.concatenate([[0.0], np.cumsum(spectrum.p[:-1] * np.diff(spectrum.x))])
    at_edges = np.interp(edges, spectrum.x, cdf, left=0.0, right=cdf[-1])
    return np.diff(at_edges)[::-1]


def group_total_estimate(
    material: openmc.Material, edges: Sequence[float], per_group: int = 200
) -> np.ndarray:
    """Weighting-spectrum average of the free-atom total cross section in each group, highest
    group first: enough to plan the density ladder. Samples ``per_group`` log-spaced points in
    every group, so narrow groups are not missed."""
    edges = np.asarray(edges, dtype=float)
    spectrum = weighting_spectrum(edges[-1])
    t = (np.arange(per_group) + 0.5) / per_group
    lo, hi = np.log(np.maximum(edges[:-1], 1e-5)), np.log(edges[1:])
    e = np.exp(lo[:, None] + t[None, :] * (hi - lo)[:, None])  # [group, point], ascending
    w = np.interp(e, spectrum.x[:-1], spectrum.p[:-1]) * e  # weight per unit lethargy
    sig = pointwise_total(material, e.ravel()).reshape(e.shape)
    return ((w * sig).sum(axis=1) / w.sum(axis=1))[::-1]


def plan_ladder(
    group_total: np.ndarray, tau: float = 1.0, step: float = 10.0, radius: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Density factors of the ladder, and the rung each group takes its data from.

    Rung k has density factor tau / (radius * max Σt) * step**k, up to the first rung at least
    tau / (radius * min Σt). A group uses the densest rung at most ``tau`` mean free paths thick.
    """
    sig = np.maximum(group_total, 1e-30)
    base = tau / (radius * sig.max())
    n_rungs = 1 + max(0, int(np.ceil(np.log(sig.max() / sig.min()) / np.log(step) - 1e-9)))
    factors = base * step ** np.arange(n_rungs)
    thickness = factors[None, :] * sig[:, None] * radius  # [group, rung]
    rung = np.where(thickness <= tau * (1 + 1e-9), np.arange(n_rungs)[None, :], -1).max(axis=1)
    return factors, rung


def build(
    entries: Mapping[str, openmc.Material],
    edges: Sequence[float],
    path: str | Path,
    order: int = 5,
    particles_per_group: int = 20_000,
    batches: int = 10,
    tau: float = 1.0,
    step: float = 10.0,
    threads: int | None = None,
    cwd: str | Path = ".",
) -> None:
    """Build ``entries`` (name -> material at its reference density) and write them to ``path``.

    Names must not contain "/" (HDF5 paths); use e.g. "H1:c_H_in_H2O" for a bound nuclide.

    ``edges`` ascend, in eV. Each sphere emits only in the groups whose data it supplies, the
    same number of neutrons in each (``particles_per_group``, spread by ``group_flat_source``):
    a dense rung emitting thermal neutrons would only waste time on collisions whose data is
    taken from a more dilute rung. Rungs that supply no group are left out.
    """
    import h5py

    if any("/" in name for name in entries):
        raise ValueError("entry names can't contain '/'")
    edges = np.asarray(edges, dtype=float)
    if edges[0] <= 0:
        raise ValueError("the lowest edge must be above 0 eV (the weighting starts at 1e-5 eV)")
    n_groups = edges.size - 1
    plans = {}
    cells, sources, cell_info = [], [], []
    for name, mat in entries.items():
        factors, rung = plan_ladder(group_total_estimate(mat, edges), tau, step)
        plans[name] = (factors, rung)
        print(f"{name}: {factors.size} density rungs, x{factors[0]:.3g} to x{factors[-1]:.3g}")
        for k, f in enumerate(factors):
            mine = rung == k
            if not mine.any():
                continue
            sphere_mat = mat.clone()
            sphere_mat.set_density("atom/b-cm", atom_density(mat) * f)
            centre = (4.0 * len(cells), 0.0, 0.0)
            sphere = openmc.Sphere(*centre, r=1.0, boundary_type="vacuum")
            cells.append(openmc.Cell(fill=sphere_mat, region=-sphere))
            cell_info.append((name, k))
            sources.append(
                openmc.IndependentSource(
                    space=openmc.stats.Point(centre),
                    angle=openmc.stats.Isotropic(),
                    energy=group_flat_source(edges, mine),
                    strength=float(mine.sum()),
                )
            )
    outside = openmc.Cell(region=~openmc.Union([c.region for c in cells]))
    model = openmc.Model()
    model.geometry = openmc.Geometry(cells + [outside])
    model.settings = openmc.Settings()
    model.settings.run_mode = "fixed source"
    model.settings.particles = (
        particles_per_group * sum(len(r) for _, r in plans.values()) // batches
    )
    model.settings.batches = batches
    model.settings.source = sources
    model.settings.temperature = {"default": ROOM_TEMPERATURE, "method": "interpolation"}
    model.settings.output = {"tallies": False}  # tallies.out would be gigabytes
    # No fission secondaries: they would add fission-spectrum flux to fissile entries' fast
    # groups (and a dense fissile sphere could multiply). Fission counts as absorption.
    model.settings.create_fission_neutrons = False

    cell_filter = openmc.CellFilter(cells)
    e_filter = openmc.EnergyFilter(edges)
    track = openmc.Tally(name="track")
    track.filters = [cell_filter, e_filter]
    track.scores = ["flux", "total", "absorption", "scatter"]
    track.estimator = "tracklength"
    analog = openmc.Tally(name="analog")
    analog.filters = [
        cell_filter,
        e_filter,
        openmc.EnergyoutFilter(edges),
        openmc.LegendreFilter(order),
    ]
    analog.scores = ["scatter", "nu-scatter"]
    model.tallies = openmc.Tallies([track, analog])
    print(f"{len(cells)} spheres, {model.settings.particles * batches:.3g} histories", flush=True)
    sp = openmc.StatePoint(model.run(cwd=str(cwd), threads=threads))

    print("processing tallies...", flush=True)
    n_cells, n_mom = len(cells), order + 1
    t = sp.get_tally(name="track")
    t_mean = t.mean.reshape(n_cells, n_groups, 4)[:, ::-1]  # highest group first
    t_sd = t.std_dev.reshape(n_cells, n_groups, 4)[:, ::-1]
    a = sp.get_tally(name="analog")
    a_mean = a.mean.reshape(n_cells, n_groups, n_groups, n_mom, 2)[:, ::-1, ::-1]
    a_sd = a.std_dev.reshape(n_cells, n_groups, n_groups, n_mom, 2)[:, ::-1, ::-1]

    with h5py.File(path, "w") as out:
        out.attrs["group_edges"] = edges
        out.attrs["order"] = order
        out.attrs["weights"] = group_weights(edges)
        out.attrs["temperature"] = ROOM_TEMPERATURE
        for name in entries:
            factors, rung = plans[name]
            total = np.zeros(n_groups)
            absorption = np.zeros(n_groups)
            scatter = np.zeros((n_mom, n_groups, n_groups))
            rel = {"total": np.zeros(n_groups), "scatter": np.zeros((n_groups, n_groups))}
            for g in range(n_groups):
                k = max(rung[g], 0)
                c = cell_info.index((name, k))
                flux, tot, ab, sc = t_mean[c, g]
                if flux <= 0:
                    continue
                f = factors[k]
                total[g] = tot / flux / f
                absorption[g] = ab / flux / f
                analog_scatter = a_mean[c, g, :, 0, 0].sum()
                if analog_scatter > 0:
                    # Shape from analog collisions, size from the track-length scattering rate.
                    norm = sc / flux / f / analog_scatter
                    scatter[:, g, :] = a_mean[c, g, :, :, 1].T * norm
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rel["scatter"][g] = a_sd[c, g, :, 0, 1] / a_mean[c, g, :, 0, 1]
                rel["total"][g] = t_sd[c, g, 1] / tot if tot > 0 else 0.0
            grp = out.create_group(name)
            grp.attrs["density_factors"] = factors
            grp.attrs["reference_atom_density"] = atom_density(entries[name])
            grp.create_dataset("rung", data=rung)
            grp.create_dataset("total", data=total)
            grp.create_dataset("absorption", data=absorption)
            packed = {"compression": "gzip", "shuffle": True}
            grp.create_dataset("scatter", data=scatter, **packed)  # [ℓ][from][to]
            grp.create_dataset("rel_std_total", data=rel["total"])
            grp.create_dataset(
                "rel_std_scatter", data=np.nan_to_num(rel["scatter"]).astype(np.float32), **packed
            )


def load(path: str | Path, names: Iterable[str] | None = None) -> dict:
    """Read a library: {'edges', 'weights', 'order', entries: {name: {total, absorption,
    scatter [ℓ][from][to], ...}}}."""
    import h5py

    with h5py.File(path, "r") as f:
        lib = {k: f.attrs[k][()] for k in ("group_edges", "weights", "order")}
        if "sigma0" in f.attrs:
            lib["sigma0"] = f.attrs["sigma0"][()]
        lib["entries"] = {
            n: {k: f[n][k][()] for k in f[n]} for n in (names if names is not None else f)
        }
    edges = np.asarray(lib["group_edges"], dtype=float)[::-1]  # descending
    for e in lib["entries"].values():
        balance_thermal(e, edges)
    return lib


def balance_thermal(entry: dict, edges_descending: np.ndarray) -> None:
    """Scale each thermal group's scatter row (all orders) so scatter + absorption = total.

    NJOY's thermal matrices (THERMR, then GROUPR on its MT 221+) fall short of the thermal
    total by 0.1-0.3% a group. A thermal neutron in water scatters dozens of times before it
    is absorbed, so the shortfall compounds: unbalanced, 5% of thermal neutrons in water were
    simply lost, which made Sn's thermal flux 6% low (docs/standard-log.md). The totals match
    OpenMC to 0.1%, so the rows are scaled to the totals, not the other way round."""
    cutoff = float(entry.get("thermal_cutoff", 0.0))
    thermal = edges_descending[:-1] <= cutoff * (1 + 1e-9)  # groups wholly below the cutoff
    if not thermal.any():
        return
    row = entry["scatter"][0].sum(axis=1)
    want = entry["total"] - entry["absorption"]
    ok = thermal & (row > 0)
    scale = np.ones_like(row)
    scale[ok] = want[ok] / row[ok]
    entry["scatter"] = entry["scatter"] * scale[None, :, None]


def mix(lib: Mapping, composition: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Macroscopic cross sections of a mixture: ``composition`` maps entry name -> density
    relative to the entry's reference (atoms/b-cm for a nuclide entry)."""
    out = None
    for name, n in composition.items():
        e = lib["entries"][name]
        if out is None:
            out = {k: n * e[k] for k in ("total", "absorption", "scatter")}
        else:
            for k in out:
                out[k] = out[k] + n * e[k]
    return out


def default_library() -> Path:
    """The generic library to use: $ADJUTANT_XSLIB, else ~/adjutant-data/njoy81/xslib.h5 (the
    NJOY library, scripts/build_njoylib.py)."""
    import os

    return Path(os.environ.get("ADJUTANT_XSLIB", Path.home() / "adjutant-data/njoy81/xslib.h5"))


def collapse_vector(
    values: np.ndarray, fine_edges: Sequence[float], weights: np.ndarray, coarse_edges
) -> np.ndarray:
    """Collapse one fine-group quantity (highest group first), e.g. a response cross section,
    as ``collapse`` does the cross sections."""
    n = len(values)
    xs = {"total": values, "absorption": values, "scatter": np.zeros((1, n, n))}
    return collapse(xs, fine_edges, weights, coarse_edges)["total"]


def collapse(
    xs: Mapping[str, np.ndarray], fine_edges: Sequence[float], weights: np.ndarray, coarse_edges
) -> dict[str, np.ndarray]:
    """Collapse fine-group cross sections (highest group first) to ``coarse_edges`` (ascending,
    each one a fine edge), weighting by ``weights``, the flux of each fine group."""
    fine = np.asarray(fine_edges, dtype=float)
    coarse = np.asarray(coarse_edges, dtype=float)
    idx = [int(np.argmin(np.abs(fine - c))) for c in coarse]
    if not np.allclose(fine[idx], coarse, rtol=1e-6):
        raise ValueError("every coarse edge must be a fine edge")
    n_fine = fine.size - 1
    # fine group (ascending index j) -> coarse group (ascending), then flip to highest first
    asc = np.searchsorted(np.asarray(idx), np.arange(n_fine), side="right") - 1
    inside = (asc >= 0) & (asc < coarse.size - 1)
    n_c = coarse.size - 1
    to_coarse = np.zeros((n_c, n_fine))  # highest first on both axes
    for j in np.flatnonzero(inside):
        to_coarse[n_c - 1 - asc[j], n_fine - 1 - j] = 1.0
    w = to_coarse * weights[None, :]
    flux = w.sum(axis=1)
    out = {k: (w @ xs[k]) / flux for k in ("total", "absorption")}
    # scatter [ℓ][from][to]: weight by the 'from' flux, sum over 'to'
    out["scatter"] = np.einsum("cf,lft,dt->lcd", w, xs["scatter"], to_coarse) / flux[None, :, None]
    return out


def bound_entry_name(nuclide: str, tables: Iterable[str]) -> tuple[str, str | None]:
    """The entry for ``nuclide`` in a material with thermal scattering ``tables``: the nuclide
    bound by whichever table applies to it, else free. Returns (entry name, table or None)."""
    import h5py

    library = openmc.data.DataLibrary.from_xml(openmc.config["cross_sections"])
    for table in tables:
        with h5py.File(library.get_by_material(table, data_type="thermal")["path"], "r") as f:
            applies = [
                n.decode() if isinstance(n, bytes) else n for n in f[table].attrs["nuclides"]
            ]
        if nuclide in applies:
            return f"{nuclide}:{table}", table
    return nuclide, None


def entries_for(materials: Iterable[openmc.Material]) -> dict[str, openmc.Material]:
    """Library entries (``nuclide_entry``) for every nuclide of ``materials``."""
    out = {}
    for m in materials:
        tables = [t[0] for t in m._sab]
        for nuc in m.get_nuclide_atom_densities():
            name, table = bound_entry_name(nuc, tables)
            out.setdefault(name, nuclide_entry(nuc, table))
    return out


def material_xs(
    lib: Mapping, material: openmc.Material, shield: bool = False, escape: float = 0.0
) -> dict[str, np.ndarray]:
    """``material``'s macroscopic cross sections, mixed from ``lib``'s nuclide entries;
    self-shielded (``shielded``) if ``shield``, which needs a library with Bondarenko data."""
    tables = [t[0] for t in material._sab]
    comp = {}
    for nuc, n in material.get_nuclide_atom_densities().items():
        name = bound_entry_name(nuc, tables)[0]
        comp[name] = comp.get(name, 0.0) + n
    if shield:
        return mix({**lib, "entries": shielded(lib, comp, escape)}, comp)
    return mix(lib, comp)


def shielded(
    lib: Mapping, composition: Mapping[str, float], escape: float = 0.0, iterations: int = 20
) -> dict[str, dict[str, np.ndarray]]:
    """Bondarenko self-shielding: each entry of ``composition`` (name -> atoms/b-cm) with its
    cross sections at its background cross section in the mixture.

    A nuclide's background in a group is everything else's macroscopic total, plus ``escape``
    (1/cm; a Wigner-type escape term, 1/mean chord, for a lump), per atom of that nuclide:
    σ0_i = (Σ_j≠i N_j σt_j + escape) / N_i, iterated because the others' totals depend on their
    own backgrounds. Total and elastic are interpolated in log σ0 from the entry's tables. The
    change in elastic scales that group's scatter-matrix row (all orders); the rest of the change
    in total goes to absorption. Below the entry's thermal cutoff, where the thermal matrices
    replace elastic, the whole change goes to absorption. Returns entries like ``lib``'s.
    """
    s0 = np.asarray(lib["sigma0"], dtype=float)
    order = np.argsort(s0)
    logs = np.log10(s0[order])
    names = list(composition)
    dens = np.array([composition[n] for n in names])
    ents = [lib["entries"][n] for n in names]
    if any("total_sigma0" not in e for e in ents):
        raise ValueError("the library has no Bondarenko data (total_sigma0)")
    tables = [e["total_sigma0"][order] for e in ents]  # [σ0 ascending][group]
    elastic = [e["elastic_sigma0"][order] for e in ents]

    def at(table, sig0):
        x = np.log10(np.clip(sig0, s0.min(), s0.max()))
        return np.array([np.interp(x[g], logs, table[:, g]) for g in range(table.shape[1])])

    sig_t = [e["total"].copy() for e in ents]
    for _ in range(iterations):
        macro = sum(n * t for n, t in zip(dens, sig_t, strict=True)) + escape
        new = [at(tab, (macro - n * t) / n) for tab, n, t in zip(tables, dens, sig_t, strict=True)]
        change = max(np.max(np.abs(a / b - 1)) for a, b in zip(new, sig_t, strict=True))
        sig_t = new
        if change < 1e-6:
            break
    macro = sum(n * t for n, t in zip(dens, sig_t, strict=True)) + escape
    edges = np.asarray(lib["group_edges"], dtype=float)[::-1]  # descending
    out = {}
    for name, e, n, t, el in zip(names, ents, dens, sig_t, elastic, strict=True):
        sig0 = (macro - n * t) / n
        cutoff = float(e.get("thermal_cutoff", 0.0))
        thermal = edges[:-1] <= cutoff * (1 + 1e-9)  # groups wholly below the cutoff
        d_total = t - e["total"]
        d_elastic = np.where(thermal, 0.0, at(el, sig0) - e["elastic_sigma0"][np.argmax(s0)])
        row = e["scatter"][0].sum(axis=1)
        scale = np.where(row > 0, (row + d_elastic) / np.where(row > 0, row, 1.0), 1.0)
        out[name] = {
            **e,
            "total": t,
            "absorption": e["absorption"] + d_total - d_elastic,
            "scatter": e["scatter"] * scale[None, :, None],
            "sigma0": sig0,
        }
    return out


def write_openmc(
    path: str | Path,
    xs: Mapping[str, Mapping[str, np.ndarray]],
    edges: Sequence[float],
    order: int,
    temperature: str = TEMPERATURE,
) -> None:
    """Write macroscopic cross sections (name -> ``mix``/``collapse`` output, highest group
    first) as an OpenMC MGXS library, the format OpenSn's LoadFromOpenMC reads. Scatter
    matrices are truncated to P_order and stored per incoming group over the outgoing groups
    with any nonzero moment."""
    import h5py

    edges = np.asarray(edges, dtype=float)
    n_groups = edges.size - 1
    with h5py.File(path, "w") as f:
        f.attrs["filetype"] = np.bytes_("mgxs")
        f.attrs["version"] = np.array([1, 0])
        f.attrs["energy_groups"] = n_groups
        f.attrs["delayed_groups"] = 0
        f.attrs["group structure"] = edges
        for name, d in xs.items():
            g = f.create_group(name)
            g.attrs["fissionable"] = False
            g.attrs["order"] = order
            g.attrs["representation"] = np.bytes_("isotropic")
            g.attrs["scatter_format"] = np.bytes_("legendre")
            g.attrs["scatter_shape"] = np.bytes_("[G][G'][Order]")
            g.create_dataset(
                f"kTs/{temperature}", data=openmc.data.K_BOLTZMANN * float(temperature[:-1])
            )
            t = g.create_group(temperature)
            t.create_dataset("total", data=d["total"])
            t.create_dataset("absorption", data=d["absorption"])
            sc = d["scatter"][: order + 1]  # [ℓ][from][to]
            g_min, g_max, flat = np.zeros(n_groups, int), np.zeros(n_groups, int), []
            for gi in range(n_groups):
                nz = np.flatnonzero(np.any(sc[:, gi, :] != 0, axis=0))
                lo, hi = (nz[0], nz[-1]) if nz.size else (gi, gi)
                g_min[gi], g_max[gi] = lo + 1, hi + 1
                flat.append(sc[:, gi, lo : hi + 1].T.ravel())  # outgoing-major, moments inner
            sd = t.create_group("scatter_data")
            sd.create_dataset("g_min", data=g_min)
            sd.create_dataset("g_max", data=g_max)
            sd.create_dataset("scatter_matrix", data=np.concatenate(flat))
            sd.create_dataset("multiplicity_matrix", data=np.ones(int((g_max - g_min + 1).sum())))


def all_entries() -> dict[str, openmc.Material]:
    """An entry for every neutron nuclide in the cross section library, and for every nuclide an
    S(α,β) table applies to, bound by that table ("H1:c_H_in_H2O")."""
    import h5py

    library = openmc.data.DataLibrary.from_xml(openmc.config["cross_sections"])
    nuclides = sorted(
        n for d in library.libraries if d["type"] == "neutron" for n in d["materials"]
    )
    out = {n: nuclide_entry(n) for n in nuclides}
    for d in library.libraries:
        if d["type"] != "thermal":
            continue
        for table in d["materials"]:
            with h5py.File(d["path"], "r") as f:
                applies = [
                    n.decode() if isinstance(n, bytes) else n for n in f[table].attrs["nuclides"]
                ]
            for nuc in applies:
                if nuc in out:
                    out[f"{nuc}:{table}"] = nuclide_entry(nuc, table)
    return out


def build_all(
    out_dir: str | Path,
    edges: Sequence[float],
    entries: Mapping[str, openmc.Material] | None = None,
    batch: int = 25,
    **kwargs,
) -> Path:
    """Build ``entries`` (default ``all_entries()``) in batches of ``batch``, each written to
    ``out_dir/parts/part-NNN.h5``; batches whose part exists are skipped, so an interrupted build
    resumes. Then merges the parts into ``out_dir/xslib.h5``. ``kwargs`` go to ``build``."""
    import shutil
    import time

    import h5py

    out_dir = Path(out_dir)
    parts = out_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    entries = dict(all_entries() if entries is None else entries)
    names = list(entries)
    chunks = [names[i : i + batch] for i in range(0, len(names), batch)]
    t_start, done_here, failed = time.time(), 0, []
    for i, chunk in enumerate(chunks):
        part = parts / f"part-{i:03d}.h5"
        if part.exists():
            continue
        print(f"=== batch {i + 1}/{len(chunks)}: {chunk[0]} .. {chunk[-1]}", flush=True)
        work = out_dir / "work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            build({n: entries[n] for n in chunk}, edges, work / "part.h5", cwd=work, **kwargs)
        except Exception as err:  # noqa: BLE001 - keep going; report at the end
            print(f"batch {i + 1} FAILED: {err!r}", flush=True)
            failed.append(i)
            continue
        shutil.move(str(work / "part.h5"), part)
        shutil.rmtree(work, ignore_errors=True)
        done_here += 1
        left = sum(not (parts / f"part-{j:03d}.h5").exists() for j in range(len(chunks)))
        per = (time.time() - t_start) / done_here
        print(
            f"=== batch {i + 1} done; {left} left, about {left * per / 3600:.1f} h to go",
            flush=True,
        )
    if failed:
        raise RuntimeError(f"batches {[f + 1 for f in failed]} failed; rerun to retry them")
    merged = out_dir / "xslib.h5"
    with h5py.File(merged, "w") as out:
        for i in range(len(chunks)):
            with h5py.File(parts / f"part-{i:03d}.h5", "r") as f:
                if i == 0:
                    for k, v in f.attrs.items():
                        out.attrs[k] = v
                for name in f:
                    f.copy(f[name], out, name=name)
    print(f"merged {len(names)} entries into {merged}", flush=True)
    return merged
