"""Self-aggregating material mode: a microbial matrix that grows in the pore
space of a printed lattice instead of being printed with it.

One scalar biomass field and one oxygen field on the same voxel grid as the
hydration sim. Cells colonise pores that are fed by the hydration sources,
consume oxygen, and secrete matrix; the matrix lowers the local diffusivity, so
colonisation throttles its own supply.

Rate constants come from the agent-based bacterial-nanocellulose cultivation
study (Cellulose 2026, doi 10.1007/s10570-026-07284-w), which is the only
self-aggregating system with a complete published parameter set. Bacterial
cellulose is the calibration organism here, not necessarily the printed one:
every metric below is a property of the fields, so swapping the organism
changes the constants and not the scores.

Tags in config/defaults.yaml: PUB = published, DERIVED = computed from
published values, GUESS = estimate waiting for a measurement.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

AXES = (0, 1, 2)


def _shift_edge(a, axis, step):
    """Neighbour value along axis; outside the grid repeats the edge (no flux)."""
    out = np.empty_like(a)
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    if step > 0:
        src[axis] = slice(1, None); dst[axis] = slice(None, -1)
        edge = [slice(None)] * 3; edge[axis] = slice(-1, None)
    else:
        src[axis] = slice(None, -1); dst[axis] = slice(1, None)
        edge = [slice(None)] * 3; edge[axis] = slice(None, 1)
    out[tuple(dst)] = a[tuple(src)]
    out[tuple(edge)] = a[tuple(edge)]
    return out


def coarse_need(value: np.ndarray, weight: np.ndarray, shape: tuple[int, int, int], cell: int) -> np.ndarray:
    """Average `value` over 1 mm cells, weighted by `weight`, filling empty
    cells from the nearest filled one. Same convention as the hydration need
    maps in physics.py, so the agents can read both the same way."""
    sl = tuple(slice(0, cs * cell) for cs in shape)
    block = lambda a: a[sl].reshape(shape[0], cell, shape[1], cell, shape[2], cell).sum((1, 3, 5))
    num, den = block(value * weight), block(weight)
    has = den > 0
    out = np.where(has, num / np.maximum(den, 1e-9), 0.0)
    if has.any() and not has.all():
        _, near = ndimage.distance_transform_edt(~has, return_indices=True)
        out = np.where(has, out, out[tuple(near)])
    return out


def tortuosity(w: np.ndarray | float, cfg: dict) -> np.ndarray | float:
    """Diffusivity multiplier as matrix accumulates (PUB, BNC study):
    chi = chi_medium * (1 - f * w / (w + w_half)), w = matrix weight fraction."""
    chi0 = float(cfg.get("chi_medium", 0.8))
    f = float(cfg.get("chi_drop", 0.4))
    wh = float(cfg.get("chi_half_w", 4.0e-4))
    return chi0 * (1.0 - f * np.asarray(w, float) / (np.asarray(w, float) + wh))


def aerobic_depth_mm(p: dict) -> float:
    """DERIVED: 1/e penetration depth of oxygen into a colonised pore,
    sqrt(D / (c_resp * N)) at the inoculum density. With the published
    constants this is about 1 mm, the depth the BNC study reports."""
    a = p.get("aggregation", {})
    D = float(a.get("D_O2_um2_s", 2260.0)) * 1e-6 * 3600.0          # mm2/h
    c = float(a.get("resp_L_per_cell_h", 4.85e-10))                  # L/cell/h
    n0 = float(a.get("inoculum_cells_per_cm3", 1.0e7)) * 1000.0      # cells/L
    k = c * n0                                                       # 1/h
    return float(np.sqrt(D / k)) if k > 0 else float("inf")


def air_connected_pores(gel: np.ndarray) -> np.ndarray:
    """Open voxels that reach the outside of the block (the plate is at z = 0)."""
    void = ~gel
    lab, n = ndimage.label(void)
    if n == 0:
        return void
    edge = np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(),
                           lab[:, -1].ravel(), lab[:, :, -1].ravel()])
    return np.isin(lab, np.unique(edge[edge > 0]))


def dead_core_fraction(gel: np.ndarray, voxel_um: float, depth_mm: float) -> float:
    """Share of gel that sits deeper than `depth_mm` from the nearest open pore
    that reaches air. Pure geometry: no fields, no new parameters."""
    if not gel.any():
        return 1.0
    air = air_connected_pores(gel)
    if not air.any():
        return 1.0
    d = ndimage.distance_transform_edt(~air) * voxel_um / 1000.0
    return float((d[gel] > depth_mm).mean())


def _oxygen_steady(pore, bc, n_cells, chi, cfg, voxel_mm, o_prev=None):
    """Steady diffusion-consumption of oxygen in the pore space.

    D chi lap(O) = c_resp * N * O, O = O_sat on pores open to air, no flux into
    gel. Linear in O, solved by damped Jacobi warm-started from the last call.
    """
    o_sat = float(cfg.get("O2_saturation_mg_L", 7.51))
    D = float(cfg.get("D_O2_um2_s", 2260.0)) * 1e-6 * 3600.0        # mm2/h
    c = float(cfg.get("resp_L_per_cell_h", 4.85e-10))
    h2 = voxel_mm * voxel_mm
    face = []
    dchi = np.where(pore, chi, 0.0)
    for ax in AXES:
        for st in (1, -1):
            nb_pore = _shift_edge(pore, ax, st)
            nb_chi = _shift_edge(dchi, ax, st)
            # harmonic face average, zero where the neighbour is gel or outside
            dd = np.where(nb_pore & pore, 2 * dchi * nb_chi / np.maximum(dchi + nb_chi, 1e-12), 0.0)
            face.append((ax, st, D * dd / h2))
    sink = c * n_cells * 1000.0                                      # 1/h (N in cells/cm3)
    diag = sum(f for _, _, f in face) + sink
    o = np.where(pore, o_sat, 0.0).astype(np.float32) if o_prev is None else o_prev.copy()
    o = np.where(bc, o_sat, o)
    for _ in range(int(cfg.get("o2_iterations", 400))):
        num = np.zeros_like(o)
        for ax, st, f in face:
            num += f * _shift_edge(o, ax, st)
        new = np.where(diag > 0, num / np.maximum(diag, 1e-30), 0.0)
        new = np.where(bc, o_sat, new)
        new = np.where(pore, new, 0.0)
        delta = float(np.abs(new - o).max())
        o = 0.3 * o + 0.7 * new
        if delta < 1e-4 * o_sat:
            break
    return np.where(pore, o, 0.0).astype(np.float32)


def simulate_aggregation(gel: np.ndarray, voxel_um: float, p: dict, supply: np.ndarray,
                         keep_fields: bool = False) -> tuple[dict, dict]:
    """Grow a microbial matrix in the pore space and score it.

    `supply` is the hydration model's per-voxel medium supply (0..1 in open
    pores): matrix only grows where the sources keep medium coming.
    Returns (metrics, fields).
    """
    cfg = p.get("aggregation", {})
    vox_mm = voxel_um / 1000.0
    pore = ~gel
    depth_mm = float(cfg.get("aerobic_depth_mm", 0) or aerobic_depth_mm(p))
    metrics = {"aerobic_depth_mm": depth_mm,
               "dead_core_fraction": dead_core_fraction(gel, voxel_um, depth_mm)}
    if not cfg.get("enabled", False):
        return metrics, {}
    if not pore.any():
        metrics.update({k: 0.0 for k in ("aerobic_pore_fraction", "colonisation_reach",
                                         "viable_matrix_density_g_cm3", "bridging_fraction",
                                         "pore_closure_fraction", "depth_uniformity_cv")})
        metrics["self_choking_ratio"] = 1.0
        return metrics, {}

    air = air_connected_pores(gel)
    bc = np.zeros(gel.shape, bool)
    bc[0], bc[-1] = air[0], air[-1]
    bc[:, 0], bc[:, -1] = air[:, 0], air[:, -1]
    bc[:, :, -1] = air[:, :, -1]                     # top open, base on the plate

    o_thresh = float(cfg.get("O2_threshold_mg_L", 0.06))
    supply_min = float(cfg.get("supply_threshold", 0.05))
    sup = np.asarray(supply, np.float32)
    # immersion mode carries no per-voxel supply field: every pore open to air is in medium
    fed = pore & (air if sup.max() <= 0 else sup >= supply_min)
    mu = float(cfg.get("mu_max_per_h", 0.192))
    lag_h = float(cfg.get("lag_hours", 12.0))
    lag_factor = float(cfg.get("lag_factor", 0.65))
    n0 = float(cfg.get("inoculum_cells_per_cm3", 1.0e7))
    n_max = float(cfg.get("max_cells_per_cm3", 1.0e9))
    b_max = float(cfg.get("matrix_g_per_cell_h", 9.1e-13))
    w_dense = float(cfg.get("dense_matrix_w", 0.02))
    days = float(cfg.get("days", 6.0))
    dt = float(cfg.get("step_hours", 1.0))
    o2_every = max(1, int(cfg.get("o2_every_steps", 12)))

    n_cells = np.where(fed, n0, 0.0).astype(np.float32)
    w = np.zeros(gel.shape, np.float32)
    o2 = _oxygen_steady(pore, bc, n_cells, tortuosity(w, cfg), cfg, vox_mm)
    o2_start = o2.copy()

    steps = int(round(days * 24 / dt))
    for s in range(steps):
        t = s * dt
        if s % o2_every == 0 and s > 0:
            o2 = _oxygen_steady(pore, bc, n_cells, tortuosity(w, cfg), cfg, vox_mm, o_prev=o2)
        active = fed & (o2 >= o_thresh)
        rate = mu * (lag_factor if t < lag_h else 1.0)
        n_cells = np.where(active, np.minimum(n_cells * np.exp(rate * dt), n_max), n_cells)
        # matrix mass per cm3 of pore, expressed as a weight fraction of water
        w = w + np.where(active, b_max * n_cells * dt, 0.0)
    o2 = _oxygen_steady(pore, bc, n_cells, tortuosity(w, cfg), cfg, vox_mm, o_prev=o2)
    occupancy = np.clip(w / max(w_dense, 1e-9), 0, 1) * pore
    aerobic_pore_fraction = float((o2[pore] >= o_thresh).mean())

    # ---------------------------------------------------------------- metrics
    pore_n = max(int(pore.sum()), 1)
    reach_min = float(cfg.get("reach_threshold", 0.05))
    colonised = pore & (occupancy >= reach_min)
    colonisation = float(colonised[pore].mean())
    closure = float(occupancy[pore].mean())
    chi_end = tortuosity(w, cfg)
    choking = float(chi_end[pore].mean() / tortuosity(0.0, cfg))

    vox_cm3 = (voxel_um / 10000.0) ** 3
    viable = pore & fed & (o2 >= o_thresh)
    matrix_g = float((w[viable]).sum()) * vox_cm3            # w is g per cm3 of pore (rho_water = 1)
    density = matrix_g / max(gel.size * vox_cm3, 1e-12)

    # bridging: pores narrow enough to be bridged, that the matrix actually fills
    pore_d_um = 2 * ndimage.distance_transform_edt(np.pad(pore, 1, constant_values=False))[1:-1, 1:-1, 1:-1] * voxel_um
    gap_max = float(cfg.get("bridge_gap_um", 2.0 * voxel_um))
    gap = pore & (pore_d_um <= gap_max)
    bridging = float((occupancy[gap] >= float(cfg.get("bridge_threshold", 0.5))).mean()) if gap.any() else 0.0

    # depth uniformity: spread of matrix with distance from the air boundary,
    # measured over the fed pores, so it reports the gradient and does not steer it
    cv = 0.0
    if fed.any():
        dist = ndimage.distance_transform_edt(~bc) * voxel_um / 1000.0
        edges = np.linspace(0, max(float(dist[fed].max()), 1e-6), 6)
        bins = [occupancy[fed & (dist >= a) & (dist < b)] for a, b in zip(edges[:-1], edges[1:])]
        vals = np.array([float(v.mean()) for v in bins if v.size])
        if vals.size > 1 and vals.mean() > 1e-9:
            cv = float(vals.std() / vals.mean())

    starved = pore & ~fed
    suffocated = pore & fed & (o2 < o_thresh)

    # ---------- need maps: where the matrix failed, so the next growth can act ----------
    # These are the only route from this simulation back into the geometry: the
    # lattice generator scatters attractors by them, so the matrix gets a say in
    # where the next generation puts material.
    from .lattice import NEED_CELL_MM
    cell = max(1, int(round(NEED_CELL_MM * 1000 / voxel_um)))
    cshape = tuple(max(1, n // cell) for n in gel.shape)
    pw = pore.astype(np.float32)
    # pore the matrix never reached: pull struts in, to shorten the supply path
    unreached = coarse_need((1.0 - occupancy).astype(np.float32), pw, cshape, cell)
    # pore that has medium but no air: material here should come out, not go in
    suffocated_c = coarse_need(suffocated.astype(np.float32), pw, cshape, cell)
    metrics.update({
        "_need_unreached": np.round(unreached, 3).ravel().tolist(),
        "_need_suffocated": np.round(suffocated_c, 3).ravel().tolist(),
    })

    metrics.update({
        "aerobic_pore_fraction": aerobic_pore_fraction,
        "colonisation_reach": colonisation,
        "colonised_volume_fraction": float(colonised.sum() / gel.size),
        "viable_matrix_density_g_cm3": density,
        "bridging_fraction": bridging,
        "self_choking_ratio": choking,
        "pore_closure_fraction": closure,
        "depth_uniformity_cv": cv,
        "limited_by_medium_fraction": float(starved.sum() / pore_n),
        "limited_by_oxygen_fraction": float(suffocated.sum() / pore_n),
        "matrix_mass_mg": 1000.0 * matrix_g,
    })
    fields = {}
    if keep_fields:
        fields = {"matrix": np.where(pore, occupancy, np.nan).astype(np.float32),
                  "oxygen": np.where(pore, o2, np.nan).astype(np.float32),
                  "oxygen_start": np.where(pore, o2_start, np.nan).astype(np.float32)}
    return metrics, fields
