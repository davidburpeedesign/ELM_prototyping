"""Tier-1 voxel physics: rewetting uptake, swelling, drying and livability.

Explicit finite differences on the gel mask. Open pores are treated as
instantly flooded during immersion (capillary filling is minutes, gel
diffusion is hours). During drying, gel surfaces lose water to air through a
mass-transfer coefficient shaded by the vapour path length through the open pores.
All of this is a prototype model with provisional parameters.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .params import RHO_WATER, Material, saturation_vapour_density

AXES = (0, 1, 2)


def _shift(a, axis, step):
    """Neighbour value along axis; outside the grid counts as 'not gel'."""
    out = np.zeros_like(a)
    sl_src = [slice(None)] * 3
    sl_dst = [slice(None)] * 3
    if step > 0:
        sl_src[axis] = slice(1, None); sl_dst[axis] = slice(None, -1)
    else:
        sl_src[axis] = slice(None, -1); sl_dst[axis] = slice(1, None)
    out[tuple(sl_dst)] = a[tuple(sl_src)]
    return out


def _shift_fill(a, axis, step, fill):
    out = np.full_like(a, fill, dtype=np.float32)
    sl_src = [slice(None)] * 3
    sl_dst = [slice(None)] * 3
    if step > 0:
        sl_src[axis] = slice(1, None); sl_dst[axis] = slice(None, -1)
    else:
        sl_src[axis] = slice(None, -1); sl_dst[axis] = slice(1, None)
    out[tuple(sl_dst)] = a[tuple(sl_src)]
    return out


def vapour_path_mm(gel: np.ndarray, voxel_um: float) -> np.ndarray:
    """Geodesic distance (mm) from every open voxel to the outside air, moving
    only through open space. Gel voxels and sealed pockets get inf."""
    from skimage.graph import MCP_Geometric

    void = ~gel
    cost = np.where(void, 1.0, np.inf)
    starts = np.zeros_like(void)
    starts[0], starts[-1] = void[0], void[-1]
    starts[:, 0], starts[:, -1] = void[:, 0], void[:, -1]
    starts[:, :, -1] = void[:, :, -1]          # top open, base on a plate
    pts = np.argwhere(starts)
    if len(pts) == 0:
        return np.full(gel.shape, np.inf, np.float32)
    dist, _ = MCP_Geometric(cost, fully_connected=False).find_costs(pts)
    dist = np.where(void, dist + 0.5, np.inf) * voxel_um / 1000.0
    return dist.astype(np.float32)


@dataclass
class Result:
    metrics: dict
    curves: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)


def _neighbours(gel):
    nb = []
    for ax in AXES:
        for st in (1, -1):
            nb.append((ax, st, _shift(gel, ax, st)))
    return nb


def simulate(gel: np.ndarray, voxel_um: float, p: dict, keep_fields: bool = False) -> Result:
    mat = Material(p)
    hyd, liv = p["hydration"], p["livability"]
    h = voxel_um * 1e-6
    D = mat.D
    dt = 0.9 * h * h / (6 * D)
    gel = gel.astype(bool)
    ngel = int(gel.sum())
    if ngel == 0:
        return Result(metrics={"error": "empty"})
    g = gel.astype(np.float32)
    nbs = _neighbours(g)
    n_open = sum((1 - nb) for _, _, nb in nbs) * g          # exposed faces per voxel

    # distance from each gel voxel to the nearest gel surface (mm)
    depth = ndimage.distance_transform_edt(gel) * voxel_um / 1000.0

    # ---------- 1. rewetting by immersion ----------
    w0 = mat.water_at_activity(float(hyd["initial_water_activity"]))
    w = np.where(gel, w0, 0).astype(np.float32)
    weq = mat.w_eq
    t_end = hyd["uptake_hours"] * 3600
    t_rep = hyd["report_minutes"] * 60
    steps = int(np.ceil(t_end / dt))
    rec_every = max(1, steps // 60)
    lam = D * dt / (h * h)
    t_hist, up_hist = [], []
    strain_lin_max_sd = 0.0
    w_rep = None
    for s in range(steps + 1):
        t = s * dt
        if s % rec_every == 0 or s == steps:
            prog = float((w[gel].mean() - w0) / (weq - w0))
            t_hist.append(t / 60); up_hist.append(prog)
            ev = mat.volumetric_strain(w[gel])
            el = np.cbrt(1 + ev) - 1
            strain_lin_max_sd = max(strain_lin_max_sd, float(np.percentile(np.abs(el - el.mean()), 95)))
        if w_rep is None and t >= t_rep:
            w_rep = w.copy()
        if s == steps:
            break
        lap = np.zeros_like(w)
        for ax, st, nb in nbs:
            lap += nb * (_shift(w, ax, st) - w)
        # wetted faces sit half a voxel from the centre (factor 2), treated
        # implicitly so single-voxel struts stay stable
        w = np.where(gel, (w + lam * lap + 2 * lam * n_open * weq) / (1 + 2 * lam * n_open), 0)
    if w_rep is None:
        w_rep = w.copy()
    t_arr, u_arr = np.array(t_hist), np.array(up_hist)
    t90 = float(np.interp(0.9, u_arr, t_arr)) if u_arr.max() >= 0.9 else float("inf")
    uptake_rep = float(np.interp(t_rep / 60, t_arr, u_arr))
    prog_rep = np.where(gel, (w_rep - w0) / (weq - w0), 0)
    # penetration depth: deepest depth band whose mean progress is still >= 50%
    bins = np.arange(0, depth.max() + voxel_um / 1000, voxel_um / 1000)
    pen = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = gel & (depth > b0) & (depth <= b1)
        if m.any() and prog_rep[m].mean() >= 0.5:
            pen = b1
    final_ev = mat.volumetric_strain(w[gel])
    final_lin = float(np.mean(np.cbrt(1 + final_ev) - 1))
    sigma = mat.E / (1 - mat.nu) * strain_lin_max_sd / 1e6  # MPa, mismatch stress proxy

    lin0 = float(np.cbrt(1 + mat.volumetric_strain(np.float32(w0))) - 1)
    mismatch_ratio = strain_lin_max_sd / max(abs(final_lin - lin0), 1e-9)
    water_mass_mg = float(((weq - w0) * ngel * h**3 * RHO_WATER) * 1e6)

    # ---------- 2. drying in air ----------
    csat = saturation_vapour_density(22.0)
    rh = float(hyd["relative_humidity"])
    # Evaporation is shaded by the vapour path: each exposed gel face loses water
    # according to the geodesic distance, through open pores, to the outside air
    # (sides and top; the base sits on a plate). Dense skins and tortuous pores
    # therefore keep the interior humid; sealed pockets do not evaporate at all.
    geo = vapour_path_mm(gel, voxel_um)
    L = float(hyd["vent_length_mm"])
    face_open = np.zeros(gel.shape, np.float32)
    for ax in AXES:
        for st in (1, -1):
            nb_geo = _shift_fill(geo, ax, st, fill=np.inf if (ax == 2 and st == -1) else 0.0)
            nb_gel = _shift_fill(g, ax, st, fill=0.0)
            face_open += (1 - nb_gel) * np.exp(-nb_geo / L)
    face_open *= g
    hm = float(hyd["h_mass_m_s"])
    evap_coeff = np.float32(hm * csat / (RHO_WATER * h))  # 1/s per fully open face
    t_dry = hyd["drying_hours"] * 3600
    steps_d = int(np.ceil(t_dry / dt))
    aw_g = float(liv["aw_growth"])
    above = np.zeros_like(w)
    wd = np.where(gel, weq, 0).astype(np.float32)
    dry_t, dry_aw, dry_live = [], [], []
    rec_d = max(1, steps_d // 60)
    for s in range(steps_d):
        aw = mat.water_activity(wd)
        if s % rec_d == 0:
            dry_t.append(s * dt / 3600); dry_aw.append(float(aw[gel].mean()))
            dry_live.append(float((aw[gel] >= aw_g).mean()))
        above += (aw >= aw_g) * g * dt
        lap = np.zeros_like(wd)
        for ax, st, nb in nbs:
            lap += nb * (_shift(wd, ax, st) - wd)
        evap = evap_coeff * face_open * np.clip(aw - rh, 0, None)
        wd = np.clip(wd + (lam * lap - evap * dt) * g, 0.02, 1.0)
    target = liv["target_hours"] * 3600
    live_score = np.clip(above / target, 0, 1)
    if liv.get("oxygen_limit"):
        o2 = np.exp(-np.maximum(depth - voxel_um / 2000, 0) / (liv["oxygen_depth_um"] / 1000))
        live_score = live_score * o2
    livability = float(live_score[gel].mean())
    viable_fraction = float((live_score[gel] >= 0.999).mean())

    from .lattice import N_REGIONS, region_index
    reg = region_index(gel.shape, voxel_um)
    oct_up, oct_live, oct_gel = [], [], []
    for i in range(N_REGIONS):
        mk = gel & (reg == i)
        oct_gel.append(float(mk.sum() / max((reg == i).sum(), 1)))
        oct_up.append(float(prog_rep[mk].mean()) if mk.any() else 1.0)
        oct_live.append(float(live_score[mk].mean()) if mk.any() else 0.0)

    metrics = {
        "_oct_uptake": oct_up, "_oct_live": oct_live, "_oct_gel": oct_gel,
        "gel_volume_fraction": ngel / gel.size,
        "uptake_at_report": uptake_rep,
        "t90_min": t90,
        "penetration_mm": float(pen),
        "water_taken_up_mg": water_mass_mg,
        "final_linear_swelling_pct": 100 * final_lin,
        "swelling_mismatch_stress_MPa": sigma,
        "livability_score": livability,
        "viable_volume_fraction": viable_fraction,
        "swelling_mismatch_ratio": float(mismatch_ratio),
        "start_linear_strain_pct": 100 * lin0,
        "tier1_valid": max(abs(final_lin), abs(lin0)) < 0.05,
        "dt_s": dt,
    }
    curves = {"uptake_t_min": t_arr.tolist(), "uptake": u_arr.tolist(),
              "dry_t_h": dry_t, "dry_mean_aw": dry_aw, "dry_frac_above_growth": dry_live}
    fields = {}
    if keep_fields:
        fields = {"progress_report": prog_rep.astype(np.float32),
                  "livability": np.where(gel, live_score, np.nan).astype(np.float32),
                  "depth_mm": depth.astype(np.float32),
                  "vapour_path_mm": np.where(np.isfinite(geo), geo, np.nan).astype(np.float32)}
    return Result(metrics=metrics, curves=curves, fields=fields)
