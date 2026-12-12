"""Grown-matrix geometry: the structure is built by the organism, not drawn.

In the `grown` geometry mode the printed part is only a sparse feeding
scaffold. The rest of the structure is grown from it by supply-limited
interfacial growth, one thin layer at a time:

* medium wicks up through the solid from the source pads on the base, so the
  supply at a growth front falls with the geodesic path back to a pad;
* oxygen diffuses in from the open air and is consumed by the biomass already
  there, so a front that sticks out into open space breathes better than one
  in a crevice.

Growth rate is the product of the two, raised to a branchiness exponent. That
product is what makes the form: where oxygen is plentiful the front advances
evenly and fills out, and where it is scarce the faster-breathing tips run
away from their neighbours and the structure branches. Nothing in here draws a
branch; branching is the Mullins-Sekerka instability of a diffusion-limited
front, the same mechanism behind dense-branching morphology in real colonies.

The printability check still applies to the scaffold alone, since that is the
only part that goes on the printer.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .aggregation import _oxygen_steady, air_connected_pores


def scaffold_genome(g, min_radius_um: float):
    """The printed part of a grown design: the same growth genes, but sparse and
    at the printer's minimum strut, because it only has to feed the matrix."""
    from dataclasses import replace
    return replace(g, attractor_density=float(g.scaffold_density), tip_radius_um=min_radius_um,
                   radius_cap_um=max(min_radius_um * 1.5, 180.0), node_bulb=1.0,
                   hollow_trunks=0.0, flow_adapt=0.0).clipped()


def medium_supply(solid: np.ndarray, pads: np.ndarray, voxel_um: float, length_mm: float) -> np.ndarray:
    """Medium wicked up through the solid from the pads: exp(-geodesic / L).

    Zero where no path back to a pad exists, so a detached clump cannot grow.
    """
    from skimage.graph import MCP_Geometric

    starts = np.argwhere(pads & solid[:, :, 0])
    if len(starts) == 0:
        return np.zeros(solid.shape, np.float32)
    cost = np.where(solid, 1.0, np.inf)
    dist, _ = MCP_Geometric(cost, fully_connected=True).find_costs(
        [(int(i), int(j), 0) for i, j in starts])
    mm = dist * voxel_um / 1000.0
    return np.where(np.isfinite(mm), np.exp(-mm / max(length_mm, 1e-6)), 0.0).astype(np.float32)


def _interface(solid: np.ndarray) -> np.ndarray:
    """Empty voxels touching the solid on a face."""
    nb = ndimage.binary_dilation(solid, ndimage.generate_binary_structure(3, 1))
    return nb & ~solid


def grow(scaffold: np.ndarray, pads: np.ndarray, voxel_um: float, p: dict, g, rng=None):
    """Grow the matrix out from the scaffold. Returns (solid, matrix, fields)."""
    cfg = p.get("aggregation", {})
    gm = cfg.get("grown", {})
    rng = rng or np.random.default_rng(getattr(g, "seed", 0))
    steps = int(round(getattr(g, "grow_steps", 24)))
    eta = float(getattr(g, "grow_oxygen_exp", 1.5))       # branchiness: the DLA exponent
    noise = float(getattr(g, "grow_noise", 0.3))
    frac = float(getattr(g, "grow_fraction", 0.08))
    Ls = float(getattr(g, "grow_supply_mm", 1.2))
    o_sat = float(cfg.get("O2_saturation_mg_L", 7.51))
    n_cells = float(cfg.get("inoculum_cells_per_cm3", 1.0e7)) * float(gm.get("front_density_factor", 40.0))
    o_min = float(cfg.get("O2_threshold_mg_L", 0.06))
    sup_min = float(cfg.get("supply_threshold", 0.05))
    max_fill = float(gm.get("max_solid_fraction", 0.55))

    solid = scaffold.copy()
    matrix = np.zeros_like(solid)
    o2 = None
    o2_cfg = {**cfg, "o2_iterations": int(gm.get("o2_iterations", 60))}
    for _ in range(steps):
        if solid.mean() >= max_fill:
            break
        face = _interface(solid)
        if not face.any():
            break
        void = ~solid
        air = air_connected_pores(solid)
        bc = np.zeros(solid.shape, bool)
        bc[0], bc[-1] = air[0], air[-1]
        bc[:, 0], bc[:, -1] = air[:, 0], air[:, -1]
        bc[:, :, -1] = air[:, :, -1]
        # Biomass sits in the solid, so oxygen is drawn down at its surface. In a
        # voxel grid that is a sink in the one void layer against the solid, at the
        # active layer's density scaled to the voxel (front_density_factor).
        sink = np.where(face, n_cells, 0.0).astype(np.float32)
        o2 = _oxygen_steady(void, bc, sink, np.full(solid.shape, 0.8, np.float32), o2_cfg,
                            voxel_um / 1000.0, o_prev=o2)
        sup = medium_supply(solid, pads, voxel_um, Ls)
        # supply reaching a candidate voxel comes from the solid neighbour it grows off
        sup_face = ndimage.maximum_filter(sup * solid, footprint=ndimage.generate_binary_structure(3, 1))
        rate = (np.clip(o2 / o_sat, 0, 1) ** eta) * sup_face
        rate = rate * (1.0 + noise * rng.standard_normal(solid.shape).astype(np.float32))
        # a front that cannot breathe or cannot be fed does not advance at all, so
        # the form stops growing on its own instead of filling the block
        rate = np.where((o2 >= o_min) & (sup_face >= sup_min), rate, 0.0)
        cand = rate[face]
        if cand.max() <= 0:
            break
        k = max(1, int(round(frac * face.sum())))
        cut = np.partition(cand, -k)[-k] if k < cand.size else cand.min()
        add = face & (rate >= cut) & (rate > 0)
        if not add.any():
            break
        solid |= add
        matrix |= add
    fields = {"grown_oxygen": np.where(~solid, o2, np.nan).astype(np.float32) if o2 is not None else None,
              "grown_supply": medium_supply(solid, pads, voxel_um, Ls)}
    return solid, matrix, {k: v for k, v in fields.items() if v is not None}


def grown_metrics(scaffold: np.ndarray, matrix: np.ndarray, solid: np.ndarray,
                  supply: np.ndarray, voxel_um: float, aerobic_mm: float = 1.0) -> dict:
    """What the grown form is: how much of it the organism built, how open it
    stayed, and how far the medium had to travel to the last voxel grown."""
    n = solid.size
    vox_mm3 = (voxel_um / 1000.0) ** 3
    face = _interface(solid)
    specific_surface = float(face.sum() * (voxel_um / 1000.0) ** 2 / max(solid.sum() * vox_mm3, 1e-12))
    lab, nlab = ndimage.label(solid)
    largest = float(np.bincount(lab.ravel())[1:].max() / max(solid.sum(), 1)) if nlab else 0.0
    sup_m = supply[matrix]
    # matrix the organism built that can still breathe: the part worth growing
    air = air_connected_pores(solid)
    d_air = (ndimage.distance_transform_edt(~air) * voxel_um / 1000.0) if air.any() else np.full(solid.shape, np.inf)
    live = matrix & (d_air <= aerobic_mm)
    return {
        "grown_live_fraction": float(live.sum() / n),
        "scaffold_volume_fraction": float(scaffold.sum() / n),
        "grown_volume_fraction": float(matrix.sum() / n),
        "grown_share_of_solid": float(matrix.sum() / max(solid.sum(), 1)),
        "grown_specific_surface_mm2_per_mm3": specific_surface,
        "grown_connected_fraction": largest,
        "grown_min_supply": float(sup_m.min()) if sup_m.size else 0.0,
        "grown_mean_supply": float(sup_m.mean()) if sup_m.size else 0.0,
    }
