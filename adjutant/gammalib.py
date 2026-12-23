"""Gammas for the NJOY library: neutron-to-photon production and photon interaction, made with
NJOY from ENDF-6 evaluations, for coupled neutron-gamma transport.

- Production, per nuclide: RECONR -> BROADR -> GROUPR with a gamma group structure (IGG=1) and
  MFD=16 (photon production matrices, from MF12-15 or MF6; NJOY picks), on the same fine neutron
  groups and weighting (IWT=4) as ``adjutant.njoylib``, at infinite dilution and P0 (production
  is taken as isotropic). One matrix per nuclide, [from neutron group][to gamma group], photons
  per neutron reaction x cross section (barns), summed over reactions.
- Interaction, per element: RECONR -> GAMINR on the photo-atomic evaluation (IWT=3, 1/E with
  roll-offs): total (MT 501), and the coherent (502), incoherent (504) and pair production (516)
  transfer matrices at P_order; photoelectric absorption is the rest. GAMINR's pair matrix
  carries the two 511 keV photons.

Groups: ``GAMMA_EDGES``, 24 groups from 10 keV to 20 MeV, are used as they are: they are not
collapsed further. Everything is highest group first, like ``adjutant.xslib``.

``build`` processes the nuclides and elements given, in parallel and resumably, into
OUT_DIR/gamma/{production,photon}/<name>.h5; ``load`` reads them back; ``coupled`` builds a
material's coupled cross sections from its neutron cross sections (already collapsed) and these.
"""

import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from adjutant.njoylib import TEMPERATURE, _float, endf_mat

# Gamma group edges (eV, ascending): 24 groups from 10 keV to 20 MeV.
GAMMA_EDGES = 1e6 * np.array(
    [
        0.01,
        0.02,
        0.03,
        0.045,
        0.06,
        0.08,
        0.1,
        0.15,
        0.2,
        0.3,
        0.4,
        0.6,
        0.8,
        1.0,
        1.33,
        1.66,
        2.0,
        2.5,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        20.0,
    ]  # fmt: skip
)
PHOTON_MTS = (502, 504, 516)  # coherent, incoherent, pair production


def read_gendf(path: str | Path, mfs=(3, 6, 16, 23, 26)) -> dict[tuple[int, int], dict]:
    """Read the given files of an ASCII GENDF tape: {(mf, mt): {"nl", "nz", "records":
    [(ig, ig2lo, ng2, values)]}}. NJOY numbers groups from 1 at the lowest energy."""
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
        if mf in mfs and mt > 0 and (mf, mt) not in sections:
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


def _vector(sec: dict, n: int) -> np.ndarray:
    """Cross section per group (ascending), P0, first σ0."""
    nl, nz = sec["nl"], sec["nz"]
    out = np.zeros(n)
    for ig, _, _, v in sec["records"]:
        if ig >= 1:
            out[ig - 1] = v.reshape(2, nz, nl)[1, 0, 0]
    return out


def _matrix(sec: dict, n_from: int, n_to: int, order: int) -> np.ndarray:
    """Transfer matrix [ℓ][from][to] (ascending groups), first σ0; the record's first position
    is the flux."""
    nl, nz = sec["nl"], sec["nz"]
    m = np.zeros((order + 1, n_from, n_to))
    for ig, ig2lo, ng2, v in sec["records"]:
        if ig < 1 or ig2lo < 1:
            continue
        a = v.reshape(ng2, nz, nl)[1:, 0, : order + 1]  # [to][ℓ]
        m[: a.shape[1], ig - 1, ig2lo - 1 : ig2lo - 1 + a.shape[0]] = a.T
    return m


def _edge_cards(edges) -> list[str]:
    n = len(edges) - 1
    rows = [" ".join(f"{e:.8e}" for e in edges[k : k + 5]) for k in range(0, n + 1, 5)]
    return [f"{n}/", *rows[:-1], rows[-1] + "/"]


def production_input(mat: int, n_edges, title: str, error: float = 0.001) -> str:
    """NJOY input: neutron ENDF on tape 20, GENDF with MF16 to tape 29 (ASCII)."""
    return (
        "\n".join(
            [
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
                f"{TEMPERATURE}/",
                "0/",
                "groupr",
                "20 22 0 29",
                f"{mat} 1 1 4 0 1 1 0/",
                f"'{title}'/",
                f"{TEMPERATURE}/",
                "1.0e10/",
                *_edge_cards(n_edges),
                *_edge_cards(GAMMA_EDGES),
                "0.125 0.0253 820.3e3 1.4e6/",
                "3/",
                "16/",
                "0/",
                "0/",
                "stop",
            ]
        )
        + "\n"
    )


def photon_input(mat: int, order: int, title: str, error: float = 0.001) -> str:
    """NJOY input: photo-atomic ENDF on tape 20, GAMINR's GENDF to tape 29 (ASCII)."""
    return (
        "\n".join(
            [
                "reconr",
                "20 21",
                f"'{title}'/",
                f"{mat} 0/",
                f"{error}/",
                "0/",
                "gaminr",
                "20 21 0 29",
                f"{mat} 1 3 {order} 0/",
                f"'{title}'/",
                *_edge_cards(GAMMA_EDGES),
                "-1/",
                "0/",
                "stop",
            ]
        )
        + "\n"
    )


def _run(text: str, endf: Path, gendf: Path, njoy: str = "njoy") -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(endf, tmp / "tape20")
        (tmp / "input").write_text(text)
        with open(tmp / "input") as stdin:
            proc = subprocess.run(
                [njoy], stdin=stdin, cwd=tmp, capture_output=True, text=True, check=False
            )
        if proc.returncode != 0 or not (tmp / "tape29").exists():
            tail = (tmp / "output").read_text()[-2000:] if (tmp / "output").exists() else ""
            raise RuntimeError(f"NJOY failed for {endf}:\n{proc.stdout[-2000:]}\n{tail}")
        shutil.move(tmp / "tape29", gendf)


def production_entry(gendf: Path, n_edges) -> dict:
    """{'production' [from neutron][to gamma]} (barns, highest groups first) from GROUPR's MF16
    sections, summed over reactions; and 'mts', the reactions found."""
    n, ng = len(n_edges) - 1, len(GAMMA_EDGES) - 1
    s = read_gendf(gendf, mfs=(16,))
    total = np.zeros((n, ng))
    for (_, _mt), sec in s.items():
        total += _matrix(sec, n, ng, 0)[0]
    return {"production": total[::-1, ::-1].copy(), "mts": np.array(sorted(mt for _, mt in s))}


def photon_entry(gendf: Path, order: int) -> dict:
    """{'total', 'absorption', 'scatter' [ℓ][from][to]} (barns per atom, highest group first)
    from GAMINR's MF23 and MF26."""
    ng = len(GAMMA_EDGES) - 1
    s = read_gendf(gendf, mfs=(23, 26))
    total = _vector(s[(23, 501)], ng)
    scatter = np.zeros((order + 1, ng, ng))
    for mt in PHOTON_MTS:
        if (26, mt) in s:
            scatter += _matrix(s[(26, mt)], ng, ng, order)
    scattered = sum(_vector(s[(23, mt)], ng) for mt in PHOTON_MTS if (23, mt) in s)
    flip = slice(None, None, -1)
    return {
        "total": total[flip].copy(),
        "absorption": (total - scattered)[flip].copy(),
        "scatter": scatter[:, flip, :][:, :, flip].copy(),
    }


def _save(path: Path, d: Mapping) -> None:
    import h5py

    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        for k, v in d.items():
            f.create_dataset(k, data=v)
    tmp.rename(path)


def _photon_order(path: Path) -> int:
    """The scattering order of a saved photon entry."""
    import h5py

    with h5py.File(path, "r") as f:
        return f["scatter"].shape[0] - 1


def _job(job):
    kind, name, endf, out, n_edges, order = job
    import time

    path = Path(out) / f"{name}.h5"
    gendf = path.with_suffix(".gendf")
    if path.exists():
        if kind == "production" or _photon_order(path) >= order:
            return kind, name, "skipped", 0.0
        gendf.unlink(missing_ok=True)  # made at a lower scattering order
    t0 = time.time()
    try:
        mat = endf_mat(endf)
        if kind == "production":
            if not gendf.exists():
                _run(production_input(mat, n_edges, Path(endf).stem[:60]), endf, gendf)
            _save(path, production_entry(gendf, n_edges))
        else:
            if not gendf.exists():
                _run(photon_input(mat, order, Path(endf).stem[:60]), endf, gendf)
            _save(path, photon_entry(gendf, order))
    except Exception as err:  # noqa: BLE001 - reported by build
        return kind, name, f"FAILED: {str(err).splitlines()[0][:300]}", time.time() - t0
    return kind, name, "ok", time.time() - t0


def neutron_file(endf_dir: Path, nuclide: str) -> Path:
    """The neutron evaluation for an OpenMC nuclide name (Fe56, Ag110_m1)."""
    import re

    import openmc.data

    m = re.match(r"([A-Z][a-z]?)(\d+)(_m(\d))?$", nuclide)
    z = openmc.data.ATOMIC_NUMBER[m.group(1)]
    meta = f"m{m.group(4)}" if m.group(3) else ""
    return endf_dir / "neutrons" / f"n-{z:03d}_{m.group(1)}_{int(m.group(2)):03d}{meta}.endf"


def photon_file(endf_dir: Path, element: str) -> Path:
    import openmc.data

    z = openmc.data.ATOMIC_NUMBER[element]
    return endf_dir / "photoat" / f"photoat-{z:03d}_{element}_000.endf"


def build(
    endf_dir: str | Path,
    out_dir: str | Path,
    nuclides: Sequence[str],
    elements: Sequence[str],
    n_edges,
    order: int = 3,
    processes: int = 20,
) -> None:
    """Process the nuclides' production and the elements' interaction data into
    ``out_dir``/gamma/. Resumable: finished entries are skipped, except
    photon entries of a lower scattering order, which are made again."""
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed

    endf_dir, out = Path(endf_dir), Path(out_dir) / "gamma"
    jobs = []
    for kind, names, find in (
        ("production", nuclides, neutron_file),
        ("photon", elements, photon_file),
    ):
        (out / kind).mkdir(parents=True, exist_ok=True)
        for n in names:
            jobs.append((kind, n, find(endf_dir, n), out / kind, np.asarray(n_edges), order))
    t0, failed = time.time(), []
    with ProcessPoolExecutor(processes) as pool:
        futs = [pool.submit(_job, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), 1):
            kind, name, status, dt = fut.result()
            if status.startswith("FAILED"):
                failed.append(f"{kind} {name}: {status}")
            print(f"[{k}/{len(jobs)} {time.time() - t0:5.0f} s] {kind} {name}: {status}"
                  + (f" ({dt:.0f} s)" if status == "ok" else ""), flush=True)  # fmt: skip
    for f in failed:
        print("  " + f)
    if failed:
        raise RuntimeError(f"{len(failed)} gamma entries failed")


def gamma_dir(xslib_path: str | Path) -> Path:
    """Where the gamma data of a per-nuclide NJOY library live: beside it, in gamma/."""
    return Path(xslib_path).parent / "gamma"


def load(
    xslib_path: str | Path, nuclides: Sequence[str], elements: Sequence[str], order: int
) -> dict:
    """{'production': {nuclide: [from][to]}, 'photon': {element: {...}}}, the photon scattering
    at ``order`` (entries saved at a higher one are cut to it)."""
    import h5py

    d = gamma_dir(xslib_path)
    out = {"production": {}, "photon": {}}
    for kind, names in (("production", nuclides), ("photon", elements)):
        for n in names:
            with h5py.File(d / kind / f"{n}.h5", "r") as f:
                out[kind][n] = {k: f[k][()] for k in f}
    for n, e in out["photon"].items():
        if e["scatter"].shape[0] <= order:
            raise ValueError(f"photon entry {n} is below P{order}: run build at that order")
        e["scatter"] = e["scatter"][: order + 1]
    return out


def element_of(nuclide: str) -> str:
    import re

    return re.match(r"[A-Z][a-z]?", nuclide).group(0)


def material_gamma(gam: Mapping, material) -> tuple[np.ndarray, dict]:
    """A material's macroscopic production [from fine neutron][to gamma] (1/cm, infinite
    dilution) and photon cross sections (total, absorption, scatter)."""
    prod, elems = None, {}
    for nuc, n in material.get_nuclide_atom_densities().items():
        p = n * gam["production"][nuc]["production"]
        prod = p if prod is None else prod + p
        el = element_of(nuc)
        elems[el] = elems.get(el, 0.0) + n
    photon = None
    for el, n in elems.items():
        e = gam["photon"][el]
        part = {k: n * e[k] for k in ("total", "absorption", "scatter")}
        photon = part if photon is None else {k: photon[k] + part[k] for k in photon}
    return prod, photon


def collapse_rows(m: np.ndarray, fine_edges, weights: np.ndarray, coarse_edges) -> np.ndarray:
    """Collapse the neutron (row) index of [from fine neutron][...] to coarse groups, weighting
    by the fine-group flux ``weights`` (highest group first, like the matrices)."""
    fine = np.asarray(fine_edges, dtype=float)[::-1]  # descending, like the rows
    coarse = np.asarray(coarse_edges, dtype=float)[::-1]
    idx = [int(np.argmin(np.abs(fine - c))) for c in coarse]
    out = np.zeros((len(coarse) - 1, m.shape[1]))
    for g, (a, b) in enumerate(zip(idx[:-1], idx[1:], strict=True)):
        w = weights[a:b]
        out[g] = (w[:, None] * m[a:b]).sum(axis=0) / w.sum()
    return out


def coupled(neutron: Mapping, production: np.ndarray, photon: Mapping) -> dict:
    """Coupled cross sections, neutron groups then gamma groups: the neutron block, the
    production block [neutron from][gamma to] (P0) and the photon block."""
    nn, ng = len(neutron["total"]), len(photon["total"])
    order = max(neutron["scatter"].shape[0], photon["scatter"].shape[0]) - 1
    sc = np.zeros((order + 1, nn + ng, nn + ng))
    sc[: neutron["scatter"].shape[0], :nn, :nn] = neutron["scatter"]
    sc[0, :nn, nn:] = production
    sc[: photon["scatter"].shape[0], nn:, nn:] = photon["scatter"]
    return {
        "total": np.concatenate([neutron["total"], photon["total"]]),
        "absorption": np.concatenate([neutron["absorption"], photon["absorption"]]),
        "scatter": sc,
    }
