"""Load runs/mgxs/mgxs.h5 into OpenSn and check what OpenSn ends up with.

Per material: OpenSn loads it, with no zero total cross section in any group, and no negative
total or absorption. (OpenSn derives absorption as total - P0 nu-scatter row sum; mgxs.py checks
that against OpenMC's raw absorption tally.)
"""

import os
import sys

import h5py
import numpy as np
from pyopensn.xs import MultiGroupXS

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "mgxs", "mgxs.h5")
ok = True
with h5py.File(path, "r") as f:
    names = [k for k in f if isinstance(f[k], h5py.Group)]
    edges = f.attrs["group structure"]
    print(f"{path}: {len(edges) - 1} groups, datasets {names}")
    for name in names:
        xs = MultiGroupXS()
        xs.LoadFromOpenMC(path, name, 294.0)
        st, sa = np.array(xs.sigma_t), np.array(xs.sigma_a)
        print(
            f"  {name}: G={xs.num_groups} P{xs.scattering_order} "
            f"sigma_t {st.min():.3g}..{st.max():.3g} /cm, "
            f"sigma_a {sa.min():.3g}..{sa.max():.3g} /cm"
        )
        if (st <= 0).any():
            print(f"    ZERO total cross section in groups {np.flatnonzero(st <= 0).tolist()}")
            ok = False
        if (sa < -1e-12 * st.max()).any():
            print(f"    NEGATIVE absorption in groups {np.flatnonzero(sa < 0).tolist()}")
            ok = False
sys.exit(0 if ok else 1)
