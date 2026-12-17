"""A generic per-nuclide multigroup library made with NJOY from ENDF evaluations.

The same library as ``adjutant.xslib`` (one entry per nuclide or bound nuclide, mixed into
materials in Python and collapsed to a problem's groups), but made the way SCALE's, ADVANTG's and
the BUGLE/VITAMIN libraries are: NJOY integrates the evaluated data over each group with a fixed
weighting spectrum, so there is no statistical noise, and GROUPR's Bondarenko factors (cross
sections at several background cross sections σ0) allow resonance self-shielding when mixing.

Per entry: RECONR (pointwise cross sections) -> BROADR (Doppler broadening to 293.6 K) ->
THERMR (free-gas thermal scattering, MT 221; for a bound entry also the S(α,β) table, MT 222
inelastic and MT 223 elastic) -> GROUPR (IWT=4: Maxwellian, 1/E, fission spectrum; P_L
matrices). Below the thermal cutoff, the thermal matrices replace the static elastic one (MT 2),
as TRANSX does.

Entries are written in ``adjutant.xslib``'s layout (per unit atom density, barns; highest group
first; ``scatter`` [ℓ][from][to] is the nu-scatter matrix, (n,2n) counting twice), with the
Bondarenko data in ``total_sigma0`` and ``elastic_sigma0`` [σ0][group].
"""

import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

TEMPERATURE = 293.6  # K, NJOY's room temperature
THERMAL_CUTOFF = 4.75  # eV: a group edge (SCALE-44), lowered for tables that end below it


def thermal_cutoff(edges: Sequence[float], tsl: dict | None) -> float:
    """The thermal cutoff: the highest group edge at most THERMAL_CUTOFF and, for a bound entry,
    at most the S(α,β) table's upper energy (H in ZrH ends at 1.97 eV)."""
    limit = min(THERMAL_CUTOFF, tsl["emax"]) if tsl else THERMAL_CUTOFF
    edges = np.asarray(edges, dtype=float)
    return float(edges[edges <= limit * (1 + 1e-9)].max())


SIGMA0 = (1e10, 1e5, 1e4, 1e3, 3e2, 1e2, 3e1, 1e1, 1.0)  # barns, infinite dilution first
FISSION_MTS = {18, 19, 20, 21, 38}
THERMAL_MTS = {221, 222, 223}


# ----------------------------------------------------------------------------------------------
# ENDF/GENDF text


def _float(s: str) -> float:
    s = s.strip()
    if not s:
        return 0.0
    m = re.match(r"^([+-]?[0-9.]+)([+-][0-9]+)$", s)
    return float(f"{m.group(1)}e{m.group(2)}") if m else float(s)


def endf_mat(path: str | Path) -> int:
    """The MAT number of the (first) material in an ENDF file."""
    with open(path) as f:
        f.readline()
        return int(f.readline()[66:70])


def tsl_info(path: str | Path) -> dict:
    """From an ENDF thermal scattering file: MAT, whether it has thermal elastic (MF7 MT2),
    the number of principal atoms, the table's upper energy and its temperature nearest
    ``TEMPERATURE`` (NJOY needs one the table holds; graphite's lowest is 296 K)."""
    from io import StringIO

    from openmc.data import endf as endf_mod

    info = {"mat": endf_mat(path), "elastic": False}
    lines = Path(path).read_text().splitlines()
    mt4 = [ln for ln in lines if ln[70:72].strip() == "7" and ln[72:75].strip() == "4"]
    info["elastic"] = any(ln[70:72].strip() == "7" and ln[72:75].strip() == "2" for ln in lines)
    values = [_float(mt4[2][11 * i : 11 * i + 11]) for i in range(6)]  # first LIST: B(1..6)
    info["emax"], info["natom"] = values[3], int(values[5])
    ev = endf_mod.Evaluation(str(path))
    f = StringIO(ev.section[7, 4])
    endf_mod.get_head_record(f)
    endf_mod.get_list_record(f)
    endf_mod.get_tab2_record(f)
    params = endf_mod.get_tab1_record(f)[0]
    temps = [params[0]] + [endf_mod.get_list_record(f)[0][0] for _ in range(params[2])]
    info["temperature"] = min(temps, key=lambda t: abs(t - TEMPERATURE))
    return info


def read_gendf(path: str | Path) -> dict[tuple[int, int], dict]:
    """Read an ASCII GENDF tape: {(mf, mt): {"nl", "nz", "records": [(ig, ig2lo, ng2, values)]}}.

    NJOY numbers groups from 1 at the lowest energy."""
    sections: dict[tuple[int, int], dict] = {}
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        try:
            mf, mt = int(ln[70:72]), int(ln[72:75])
        except ValueError:
            i += 1
            continue
        if mf in (3, 6) and mt > 0 and (mf, mt) not in sections:
            head = [ln[11 * k : 11 * k + 11] for k in range(6)]
            sec = {"nl": int(head[2]), "nz": int(head[3]), "records": []}
            i += 1
            while i < len(lines) and int(lines[i][72:75] or 0) == mt:
                c = lines[i]
                f = [c[11 * k : 11 * k + 11] for k in range(6)]
                ng2, ig2lo, nw, ig = int(f[2]), int(f[3]), int(f[4]), int(f[5])
                values = []
                i += 1
                while len(values) < nw:
                    row = lines[i]
                    values.extend(_float(row[11 * k : 11 * k + 11]) for k in range(6))
                    i += 1
                sec["records"].append((ig, ig2lo, ng2, np.array(values[:nw])))
            sections[(mf, mt)] = sec
            continue
        i += 1
    return sections


# ----------------------------------------------------------------------------------------------
# NJOY


def njoy_input(
    mat: int,
    edges: Sequence[float],
    order: int,
    sigma0: Sequence[float],
    tsl: dict | None,
    title: str,
    error: float = 0.001,
) -> str:
    """NJOY input: ENDF on tape 20, TSL on tape 30, GENDF written to tape 29 (ASCII)."""
    edges = np.asarray(edges, dtype=float)
    t = tsl["temperature"] if tsl else TEMPERATURE
    cutoff = thermal_cutoff(edges, tsl)
    cards = [
        "reconr",
        "20 21",
        f"'{title}'/",
        f"{mat} 0/",
        f"{error}/",
        "0/",
        "broadr",
        "20 21 22",
        f"{mat} 1 0 0 0./",
        f"{error}/",
        f"{t}/",
        "0/",
        "thermr",
        "0 22 23",
        f"0 {mat} 16 1 1 0 0 1 221 0/",
        f"{t}/",
        f"{error} {cutoff}/",
    ]
    last = 23
    if tsl:
        cards += [
            "thermr",
            "30 23 24",
            f"{tsl['mat']} {mat} 16 1 2 {int(tsl['elastic'])} 0 {tsl['natom']} 222 0/",
            f"{t}/",
            f"{error} {cutoff}/",
        ]
        last = 24
    n = edges.size - 1
    edge_lines = [" ".join(f"{e:.8e}" for e in edges[k : k + 5]) for k in range(0, n + 1, 5)]
    cards += [
        "groupr",
        f"20 {last} 0 29",
        f"{mat} 1 0 4 {order} 1 {len(sigma0)} 0/",
        f"'{title}'/",
        f"{t}/",
        " ".join(f"{s:.4e}" for s in sigma0) + "/",
        f"{n}/",
        *edge_lines[:-1],
        edge_lines[-1] + "/",
        "0.125 0.0253 820.3e3 1.4e6/",
        "3/",
        "3 221/",
        "6/",
        "6 221/",
    ]
    if tsl:
        cards += ["3 222/", "6 222/"]
        if tsl["elastic"]:
            cards += ["3 223/", "6 223/"]
    cards += ["0/", "0/", "stop"]
    return "\n".join(cards) + "\n"


def run_njoy(
    endf: str | Path,
    gendf: str | Path,
    edges: Sequence[float],
    order: int = 5,
    sigma0: Sequence[float] = SIGMA0,
    tsl: str | Path | None = None,
    njoy: str = "njoy",
    keep: str | Path | None = None,
) -> None:
    """Process one evaluation (and S(α,β) table ``tsl``) into the GENDF file ``gendf``."""
    info = tsl_info(tsl) if tsl else None
    mat = endf_mat(endf)
    text = njoy_input(mat, edges, order, sigma0, info, Path(endf).stem[:60])
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(endf, tmp / "tape20")
        if tsl:
            shutil.copy(tsl, tmp / "tape30")
        (tmp / "input").write_text(text)
        with open(tmp / "input") as stdin:
            proc = subprocess.run(
                [njoy], stdin=stdin, cwd=tmp, capture_output=True, text=True, check=False
            )
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            for name in ("input", "output"):
                if (tmp / name).exists():
                    shutil.copy(tmp / name, Path(keep) / name)
        if proc.returncode != 0 or not (tmp / "tape29").exists():
            tail = (tmp / "output").read_text()[-2000:] if (tmp / "output").exists() else ""
            raise RuntimeError(f"NJOY failed for {endf}:\n{proc.stdout[-2000:]}\n{tail}")
        shutil.move(tmp / "tape29", gendf)


# ----------------------------------------------------------------------------------------------
# GENDF -> library entry


def _mf3(sec: dict, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Group flux (P0) and cross section [σ0][group], ascending groups."""
    nl, nz = sec["nl"], sec["nz"]
    flux, xs = np.zeros((nz, n)), np.zeros((nz, n))
    for ig, _, _, v in sec["records"]:
        if ig < 1:
            continue
        a = v.reshape(2, nz, nl)  # flux block then cross-section block; ℓ fastest
        flux[:, ig - 1], xs[:, ig - 1] = a[0, :, 0], a[1, :, 0]
    return flux, xs


def _mf6(sec: dict, n: int, order: int) -> np.ndarray:
    """Infinite-dilution transfer matrix [ℓ][from][to], ascending groups."""
    nl, nz = sec["nl"], sec["nz"]
    m = np.zeros((order + 1, n, n))
    for ig, ig2lo, ng2, v in sec["records"]:
        if ig < 1 or ig2lo < 1:  # ig2lo = 0: fission spectrum records
            continue
        a = v.reshape(ng2, nz, nl)[1:, 0, : order + 1]  # skip the flux position; σ0 = inf
        m[: a.shape[1], ig - 1, ig2lo - 1 : ig2lo - 1 + a.shape[0]] = a.T
    return m


def entry_from_gendf(
    gendf: str | Path, edges: Sequence[float], order: int = 5, cutoff: float = THERMAL_CUTOFF
) -> dict:
    """An ``adjutant.xslib``-style entry (highest group first) from a GENDF file."""
    edges = np.asarray(edges, dtype=float)
    n = edges.size - 1
    s = read_gendf(gendf)
    thermal = edges[1:] <= cutoff * (1 + 1e-9)  # ascending: groups wholly below the cutoff
    bound = (3, 222) in s
    _, total = _mf3(s[(3, 1)], n)
    _, elastic = _mf3(s[(3, 2)], n)
    total0 = total[0].copy()
    scatter = np.zeros((order + 1, n, n))
    nonabsorbing = np.zeros(n)
    for (mf, mt), sec in s.items():
        if mf != 6 or mt in FISSION_MTS or mt in THERMAL_MTS:
            continue
        m = _mf6(sec, n, order)
        if mt == 2:
            m[:, thermal, :] = 0.0
        scatter += m
        if (3, mt) in s and mt != 2:
            nonabsorbing += _mf3(s[(3, mt)], n)[1][0]
    nonabsorbing += np.where(thermal, 0.0, elastic[0])
    thermal_mts = (222, 223) if bound else (221,)
    thermal_xs = np.zeros(n)
    for mt in thermal_mts:
        if (6, mt) in s:
            m = _mf6(s[(6, mt)], n, order)
            scatter[:, thermal, :] += m[:, thermal, :]
        if (3, mt) in s:
            thermal_xs += _mf3(s[(3, mt)], n)[1][0]
    nonabsorbing += np.where(thermal, thermal_xs, 0.0)
    total0 = np.where(thermal, total0 - elastic[0] + thermal_xs, total0)
    absorption = total0 - nonabsorbing
    total_s0 = np.where(thermal[None, :], total - elastic + thermal_xs[None, :], total)
    fission = np.zeros(n)  # MT18, else its partials (first, second, third chance, ...)
    if (3, 18) in s:
        fission = _mf3(s[(3, 18)], n)[1][0]
    else:
        for mt in (19, 20, 21, 38):
            if (3, mt) in s:
                fission = fission + _mf3(s[(3, mt)], n)[1][0]
    flip = slice(None, None, -1)
    return {
        "fission": fission[flip],
        "total": total0[flip],
        "absorption": absorption[flip],
        "scatter": scatter[:, flip, :][:, :, flip],
        "total_sigma0": total_s0[:, flip],
        "elastic_sigma0": elastic[:, flip],
        "rel_std_total": np.zeros(n),
        "rel_std_scatter": np.zeros((n, n), dtype=np.float32),
        "rung": np.zeros(n, dtype=int),
    }


def write_entries(path: str | Path, entries: Mapping[str, dict], edges, order: int = 5) -> None:
    """Write entries in ``adjutant.xslib``'s file layout (``xslib.load`` reads it)."""
    import h5py

    from adjutant.xslib import group_weights

    edges = np.asarray(edges, dtype=float)
    with h5py.File(path, "a") as out:
        out.attrs["group_edges"] = edges
        out.attrs["order"] = order
        out.attrs["weights"] = group_weights(edges)
        out.attrs["temperature"] = TEMPERATURE
        out.attrs["sigma0"] = np.array(SIGMA0)
        for name, e in entries.items():
            if name in out:
                del out[name]
            g = out.create_group(name)
            for k, v in e.items():
                packed = {"compression": "gzip", "shuffle": True} if np.ndim(v) >= 2 else {}
                g.create_dataset(k, data=v, **packed)


# ----------------------------------------------------------------------------------------------
# Whole library


def nuclide_name(endf: str | Path) -> str | None:
    """OpenMC's name for an ENDF neutron file named like n-026_Fe_056.endf or
    n-047_Ag_110m1.endf; None for the free neutron (n-000)."""
    m = re.match(r"n-(\d+)_([A-Za-z]+)_(\d+)(m\d)?\.endf$", Path(endf).name)
    if not m or int(m.group(1)) == 0:
        return None
    name = f"{m.group(2)}{int(m.group(3))}"
    return name + (f"_{m.group(4)}" if m.group(4) else "")


def thermal_bindings(tsl_dir: str | Path, nuclides: Sequence[str]) -> dict[str, tuple[str, Path]]:
    """{entry name ("H1:c_H_in_H2O"): (nuclide, TSL file)} for every ENDF thermal scattering file
    in ``tsl_dir``, named as OpenMC names the table, over the nuclides it applies to."""
    import warnings

    import openmc.data
    from openmc.data import endf as endf_mod
    from openmc.data.njoy import _THERMAL_DATA

    out = {}
    for path in sorted(Path(tsl_dir).glob("*.endf")):
        ev = endf_mod.Evaluation(str(path))
        with warnings.catch_warnings(record=True):
            table = openmc.data.get_thermal_name(ev.target["zsymam"].strip())
        if table not in _THERMAL_DATA:
            print(f"skipping {path.name}: no OpenMC name for {ev.target['zsymam']!r}")
            continue
        for zaid in _THERMAL_DATA[table].zaids:
            z, a = divmod(zaid, 1000)
            if a == 0:
                continue
            nuc = openmc.data.gnds_name(z, a)
            if nuc in nuclides:
                out[f"{nuc}:{table}"] = (nuc, path)
    return out


def _process(job):
    name, endf, tsl, gendf_dir, entry_dir, edges, order = job
    import time

    entry_file = Path(entry_dir) / f"{name.replace(':', '@')}.h5"
    if entry_file.exists():
        return name, "skipped", 0.0
    t0 = time.time()
    gendf = Path(gendf_dir) / f"{name.replace(':', '@')}.gendf"
    try:
        if not gendf.exists():
            run_njoy(endf, gendf, edges, order=order, tsl=tsl)
        cutoff = thermal_cutoff(edges, tsl_info(tsl) if tsl else None)
        e = entry_from_gendf(gendf, edges, order, cutoff)
        e["thermal_cutoff"] = np.array(cutoff)
        tmp = entry_file.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        write_entries(tmp, {name: e}, edges, order)
        tmp.rename(entry_file)
    except Exception as err:  # noqa: BLE001 - reported by build_all
        return name, f"FAILED: {str(err).splitlines()[0][:300]}", time.time() - t0
    return name, "ok", time.time() - t0


def build_all(
    endf_dir: str | Path,
    out_dir: str | Path,
    edges: Sequence[float],
    order: int = 5,
    processes: int = 20,
    only: Sequence[str] | None = None,
) -> Path:
    """Process every evaluation in ``endf_dir``/neutrons, and every nuclide bound by a table in
    ``endf_dir``/thermal_scatt, in parallel; then merge into ``out_dir``/xslib.h5. Resumable:
    finished entries are skipped. Failures are listed and left out of the merge."""
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed

    import h5py

    endf_dir, out_dir = Path(endf_dir), Path(out_dir)
    gendf_dir, entry_dir = out_dir / "gendf", out_dir / "entries"
    gendf_dir.mkdir(parents=True, exist_ok=True)
    entry_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for p in sorted((endf_dir / "neutrons").glob("n-*.endf")):
        name = nuclide_name(p)
        if name:
            files[name] = p
    jobs = {n: (n, p, None) for n, p in files.items()}
    for entry, (nuc, tsl) in thermal_bindings(endf_dir / "thermal_scatt", list(files)).items():
        jobs[entry] = (entry, files[nuc], tsl)
    if only:
        jobs = {k: v for k, v in jobs.items() if k in set(only)}
    # Slowest first (bound entries, then heavy nuclides), so the pool ends evenly.
    order_key = sorted(jobs, key=lambda n: (":" not in n, -Path(jobs[n][1]).stat().st_size))
    args = [(*jobs[n], gendf_dir, entry_dir, np.asarray(edges), order) for n in order_key]
    print(f"{len(args)} entries ({sum(':' in n for n in jobs)} bound), {processes} processes")
    t0, done, failed = time.time(), 0, {}
    with ProcessPoolExecutor(processes) as pool:
        for fut in as_completed([pool.submit(_process, a) for a in args]):
            name, status, dt = fut.result()
            done += 1
            if status.startswith("FAILED"):
                failed[name] = status
            print(
                f"[{done}/{len(args)} {time.time() - t0:6.0f} s] {name}: {status}"
                + (f" ({dt:.0f} s)" if status == "ok" else ""),
                flush=True,
            )
    merged = out_dir / "xslib.h5"
    merged.unlink(missing_ok=True)
    with h5py.File(merged, "w") as out:
        for i, f in enumerate(sorted(entry_dir.glob("*.h5"))):
            with h5py.File(f, "r") as src:
                if i == 0:
                    for k, v in src.attrs.items():
                        out.attrs[k] = v
                for name in src:
                    src.copy(src[name], out, name=name)
        n_merged = len(out)
    print(f"merged {n_merged} entries into {merged}; {len(failed)} failed", flush=True)
    for name, status in failed.items():
        print(f"  {name}: {status}")
    return merged
