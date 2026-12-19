"""CADIS weight windows for OpenMC from an OpenSn r-z adjoint, as ADVANTG makes them for MCNP.

The adjoint scalar flux φ⁺(r, x, E) is the importance of a particle to the response. CADIS sets
the target weight in each mesh cell and energy group inversely to it,

    w(r, x, E) = φ⁺_src / φ⁺(r, x, E),

normalized here by φ⁺_src, the source-weighted mean importance over the source, so that source
particles start (unbiased, weight 1) inside their window: no source biasing is needed. A
particle moving toward the tally meets ever lower windows and splits; one moving away meets
higher ones and plays roulette. Window lower bounds are 2 w / (1 + ratio), upper bounds ratio
times that, as in ADVANTG.

The r-z importance goes on a 3D rectilinear OpenMC mesh (the geometry's axis is x): x planes are
the Sn mesh's, y and z planes the Sn radii mirrored, and each voxel takes the ring its centre
lies in. With coupled neutron-gamma cross sections the gamma groups give photon windows.
"""

from pathlib import Path

import numpy as np

from adjutant import dr_rz, sn

RATIO = 5.0  # upper / lower bound, ADVANTG's default


def adjoint_scalar(prefix: str | Path, ranks: int, r: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cell-mean adjoint scalar flux [ir, ix, g] (highest group first) from a saved r-z adjoint
    solve (``rz.solve`` with save_fluxes: groups reversed, which leaves scalar fluxes as they
    are)."""
    cr, cx = sn.cell_centres(r), sn.cell_centres(x)
    out, seen = None, np.zeros((cr.size, cx.size), dtype=bool)
    for rank in range(ranks):
        nodes, _, e = dr_rz._read_rank(str(prefix), rank)
        n_mom = e["ell"].size
        phi = e["phi"].reshape(nodes.shape[0], 4, n_mom, -1)[:, :, 0, :].mean(axis=1)
        if bool(e["reversed"]):
            phi = phi[:, ::-1]
        c = nodes.mean(axis=1)
        idx = (
            np.abs(cr[None, :] - c[:, 0, None]).argmin(axis=1),
            np.abs(cx[None, :] - c[:, 1, None]).argmin(axis=1),
        )
        if out is None:
            out = np.zeros((cr.size, cx.size, phi.shape[1]))
        out[idx], seen[idx] = phi, True
    if not seen.all():
        raise ValueError(f"{(~seen).sum()} cells missing from the adjoint flux files")
    return out


def target_weights(
    importance: np.ndarray, source_density: np.ndarray, source_mask: np.ndarray, vol: np.ndarray
) -> np.ndarray:
    """CADIS target weights [ir, ix, g]; infinite where the importance is zero."""
    q = vol[source_mask][:, None] * source_density[None, :]  # emission per source cell and group
    mean_importance = (q * importance[source_mask]).sum() / q.sum()
    with np.errstate(divide="ignore"):
        return np.where(importance > 0, mean_importance / importance, np.inf)


def weight_windows(
    r: np.ndarray,
    x: np.ndarray,
    target: np.ndarray,
    neutron_edges: np.ndarray,
    gamma_edges: np.ndarray | None = None,
    ratio: float = RATIO,
    max_split: int = 100,
):
    """openmc.WeightWindows (neutron, and photon if ``gamma_edges``) from target weights
    [ir, ix, g] on the r-z mesh (neutron groups first; edges ascending, eV)."""
    import openmc

    yz = np.concatenate([-r[:0:-1], r])
    mesh = openmc.RectilinearMesh()
    mesh.x_grid, mesh.y_grid, mesh.z_grid = x, yz, yz
    c = sn.cell_centres(yz)
    radius = np.hypot(c[:, None], c[None, :])  # [iy, iz]
    ring = np.clip(np.searchsorted(r, radius) - 1, 0, len(r) - 2)
    lower = 2.0 * target / (1.0 + ratio)  # [ir, ix, g]
    lower = np.where(np.isfinite(lower), lower, -1.0)  # -1: no window
    vox = lower[ring]  # [iy, iz, ix, g]
    vox = np.moveaxis(vox, 2, 0)  # [ix, iy, iz, g]
    nn = len(neutron_edges) - 1
    out = []
    for particle, groups, edges in (
        ("neutron", slice(0, nn), neutron_edges),
        ("photon", slice(nn, None), gamma_edges),
    ):
        if edges is None:
            continue
        bounds = vox[..., groups][..., ::-1]  # energy ascending
        out.append(
            openmc.WeightWindows(
                mesh,
                lower_ww_bounds=bounds,
                upper_bound_ratio=ratio,
                energy_bounds=edges,
                particle_type=particle,
                max_split=max_split,
            )
        )
    return out
