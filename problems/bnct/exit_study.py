"""Shapes and liners of the beam exit in Sn: which reach J/phi >= 0.7 at what cost in flux.

The cone ends ``depth`` cm before the aperture; from there a straight duct of the aperture's radius
runs through a plate of the liner material, 7.5 < r < ``outer``. Every mesh cell holds one material
(blended cells along the cone narrow the view from the aperture: J/phi 0.05 too high).

    python exit_study.py [--only NAME ...]    # results in runs/exit/results.json
"""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model as bnct  # noqa: E402
import sn_rz as rzs  # noqa: E402

OUT = bnct.RUNS / "exit"
FLUXES = Path.home() / "adjutant-scratch" / "bnct"
CASES = {"start-c4": (0, 189, 25, 4.0), "start-c2.5": (0, 189, 25, 2.5)}
for _d in (5, 10, 15):
    for _name, _m in (("Pb", 189), ("LiPE", 1001), ("LiF", 1006)):
        CASES[f"{_name}-{_d}"] = (_d, _m, 25, 2.5)
CASES["Li2CO3-10"] = (10, 1007, 25, 2.5)
MIX = ((1006, 0.5), (1001, 0.5))  # LiF in lithiated polyethylene
CASES.update({
    "LiPE-2": (2, 1001, 25, 2.5), "LiPE-3.5": (3.5, 1001, 25, 2.5),
    "LiF-2": (2, 1006, 25, 2.5), "LiF-3": (3, 1006, 25, 2.5),
    "mix-2": (2, MIX, 25, 2.5), "mix-3": (3, MIX, 25, 2.5),
})  # fmt: skip


def parts(rho, x, L, depth, liner, outer):
    end = L.front - depth
    cone = L.aperture + (35.0 - L.aperture) * (end - x) / (end - 50.3)
    base = rzs.start_ids(rho, x, L)
    base[3] = ((x >= 50.3) & (x < end) & (rho < cone), [(0, 1.0)])
    duct = (x >= end) & (x < L.front)
    base += [
        (duct & (rho < outer), list(liner) if isinstance(liner, tuple) else [(liner, 1.0)]),
        (duct & (rho < L.aperture), [(0, 1.0)]),
    ]
    return base


def pure(f):
    """Each cell its largest component; the AlF3-Al moderator and the liners stay mixtures."""
    one = np.eye(f.shape[-1])[f.argmax(axis=-1)]
    c = rzs.library()[2]
    mod = f[..., c.index(1002)] + f[..., c.index(13)] > 0.99
    mod |= (f[..., c.index(1006)] + f[..., c.index(1001)]) > 0.99
    return np.where(mod[..., None], f, one)


def run(name, ranks):
    depth, liner, outer, cell = CASES[name]
    L, d = bnct.Layout(), OUT / name
    r, x = rzs.nodes(L, cell, planes_r=(outer,), planes_x=(L.front - depth,))
    lib = rzs.library()
    f = rzs.fractions(r, x, lambda a, b: parts(a, b, L, depth, liner, outer), lib[2])
    rzs.write_design(d, r, x, pure(f), 0.0, lib)
    cmd = ["mpiexec", "-n", str(ranks), sys.executable, "sn_rz.py", "forward", "--design", str(d)]
    cmd += ["--fluxes", str(FLUXES / f"exit-{name}")]
    env = dict(os.environ, OMPI_MCA_hwloc_base_use_hwthreads_as_cpus="1")
    # Several mpiexec at once each bind their ranks from the first core on: leave them unbound.
    cmd[1:1] = ["--bind-to", "none"]
    p = subprocess.run(cmd, cwd=bnct.HERE, env=env, capture_output=True, text=True)
    (d / "forward.log").write_text(p.stdout + p.stderr)
    t = re.search(r"solve ([\d.]+) s", p.stdout)
    if p.returncode or not t:
        raise RuntimeError(f"{name} failed: {d / 'forward.log'}")
    m = json.loads((d / "metrics.json").read_text())
    print(f"{name:12s} {bnct.show(m)}  [{f.shape[0]}x{f.shape[1]}, {t.group(1)} s]", flush=True)
    return name, m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="+", default=list(CASES))
    p.add_argument("--ranks", type=int, default=8)
    p.add_argument("--at-once", type=int, default=3)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.at_once) as pool:
        res = dict(pool.map(lambda n: run(n, a.ranks), a.only))
    f = OUT / "results.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    f.write_text(json.dumps({**old, **res}, indent=1))


if __name__ == "__main__":
    main()
