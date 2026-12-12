"""Tier-1 voxel physics: hydration from point sources, nutrient delivery,
swelling, drying, livability and growth volume.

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

from .aggregation import simulate_aggregation
from .params import (RHO_WATER, Material, aggregating, grown_geometry, hydration_sources,
                     organism, saturation_vapour_density)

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


def wetting_masks(gel: np.ndarray, voxel_um: float, p: dict):
    """Where the medium is: source pads on the base, plus (with wicking) the open
    pores connected to a pad through pores small enough to hold a capillary bridge.
    Returns (pad mask on the base layer, wet void mask, capillary path length mm)."""
    src = p["hydration"].get("sources", {})
    pts = hydration_sources(p)
    nx, ny, nz = gel.shape
    h = voxel_um / 1000
    cx = (np.arange(nx) + 0.5) * h
    cy = (np.arange(ny) + 0.5) * h
    X, Y = np.meshgrid(cx, cy, indexing="ij")
    pad = np.zeros((nx, ny), bool)
    rad = max(float(src.get("radius_um", 300)) / 1000, 0.6 * h)
    for x, y in pts:
        pad |= (X - x) ** 2 + (Y - y) ** 2 <= rad**2
    wet_void = np.zeros(gel.shape, bool)
    if src.get("wicking", True) and pad.any():
        void = ~gel
        pore = 2 * ndimage.distance_transform_edt(np.pad(void, 1, constant_values=False))[1:-1, 1:-1, 1:-1] * voxel_um
        wick = void & (pore <= float(src.get("wicking_pore_um", 400)))
        lab, n = ndimage.label(wick)
        seeds = np.unique(lab[:, :, 0][pad & wick[:, :, 0]])
        # pores that touch a pad-wetted gel voxel also start wicking
        seeds = seeds[seeds > 0]
        if len(seeds):
            wet_void = np.isin(lab, seeds)
    # capillary path length (mm) from the pads through wicked pores
    path = np.full(gel.shape, np.inf, np.float32)
    if wet_void.any():
        from skimage.graph import MCP_Geometric
        # Poiseuille: a pore's hydraulic resistance per length ~ 1/r^2, so wide
        # capillaries (designed channels) carry water further than tight gaps
        r_ref = 0.5 * float(src.get("wicking_pore_um", 400)) / 2
        cost = np.where(wet_void, np.clip((r_ref / np.maximum(pore / 2, 1.0)) ** 2, 0.25, 6.0), np.inf)
        starts = np.argwhere(wet_void[:, :, 0] & pad)
        starts = [(int(i), int(j), 0) for i, j in starts]
        if starts:
            cum, _ = MCP_Geometric(cost, fully_connected=True).find_costs(starts)
            path = np.where(np.isfinite(cum), cum * voxel_um / 1000, np.inf).astype(np.float32)
    return pad, wet_void, path


def simulate(gel: np.ndarray, voxel_um: float, p: dict, keep_fields: bool = False) -> Result:
    mat = Material(p)
    org = organism(p)
    hyd, liv, nut = p["hydration"], p["livability"], p.get("nutrient", {})
    h = voxel_um * 1e-6
    D = mat.D
    Dn = float(nut.get("D_m2_s", 3e-10))
    dt = 0.9 * h * h / (6 * max(D, Dn))
    gel = gel.astype(bool)
    ngel = int(gel.sum())
    if ngel == 0:
        return Result(metrics={"error": "empty"})
    g = gel.astype(np.float32)
    nbs = _neighbours(g)
    depth = ndimage.distance_transform_edt(gel) * voxel_um / 1000.0

    # ---------- wetted boundary faces from the point sources ----------
    pad, wet_void, cap_path = wetting_masks(gel, voxel_um, p)
    wv = wet_void.astype(np.float32)
    # Long-term supply through a wicked pore falls off with its capillary path
    # from a source (viscous resistance vs. evaporation from the menisci).
    Ls = float(p["hydration"].get("sources", {}).get("supply_length_mm", 1.5))
    supply = np.where(wet_void, np.exp(-np.nan_to_num(cap_path, posinf=1e9) / Ls), 0).astype(np.float32)
    n_wet = np.zeros_like(g)
    n_feed = np.zeros_like(g)
    n_wick_dry = np.zeros_like(g)
    for ax in AXES:
        for st in (1, -1):
            n_wet += _shift_fill(wv, ax, st, fill=0.0)
            sf = _shift_fill(supply, ax, st, fill=0.0)
            n_feed += sf
            n_wick_dry += _shift_fill(wv, ax, st, fill=0.0) - sf
    base = np.zeros_like(g)
    base[:, :, 0] = pad.astype(np.float32)      # pad underneath the bottom layer
    n_wet = (n_wet + base) * g
    n_feed = (n_feed + base) * g
    n_wick_dry *= g
    if hyd.get("mode", "sources") == "immersion":
        # bench soak: every open face sits in medium, then the part is lifted out to dry
        n_wet = sum((1 - nb) for _, _, nb in nbs) * g
        n_feed = np.zeros_like(g)
        base = np.zeros_like(g)
        supply = np.zeros_like(supply)
        wet_void = np.zeros_like(wet_void)
        wv = np.zeros_like(wv)
    wetted_surface = float((n_wet > 0).sum() / max(((sum((1 - nb) for _, _, nb in nbs)) * g > 0).sum(), 1))

    # ---------- 1. hydration phase: water and nutrient enter from the sources ----------
    w0 = mat.water_at_activity(float(hyd["initial_water_activity"]))
    weq = mat.w_eq
    w = np.where(gel, w0, 0).astype(np.float32)
    C0 = float(nut.get("C0_mol_m3", 5.0))
    C = np.zeros_like(w)
    q_vol = float(org.get("uptake_mol_per_cell_s", 0)) * float(org.get("cell_loading_per_mL", 1e10)) * 1e6
    Kh = float(org.get("K_half_mol_m3", 0.05))
    aw_g = float(org.get("aw_growth", 0.95))
    t_end = hyd["uptake_hours"] * 3600
    t_rep = hyd["report_minutes"] * 60
    steps = int(np.ceil(t_end / dt))
    rec_every = max(1, steps // 60)
    lam, lamn = D * dt / (h * h), Dn * dt / (h * h)
    t_hist, up_hist, nut_hist = [], [], []
    strain_lin_max_sd = 0.0
    w_rep = None
    # compact solver: only gel voxels, 6-neighbour table (pad index = ng for non-gel)
    G = np.flatnonzero(gel.ravel())
    ng = len(G)
    pos = np.full(gel.size, ng, np.int64)
    pos[G] = np.arange(ng)
    coords = np.unravel_index(G, gel.shape)
    NB = np.empty((ng, 6), np.int64)
    c = 0
    for ax in AXES:
        for st in (1, -1):
            cc = [x.copy() for x in coords]
            cc[ax] = cc[ax] + st
            inside = (cc[ax] >= 0) & (cc[ax] < gel.shape[ax])
            cc[ax] = np.clip(cc[ax], 0, gel.shape[ax] - 1)
            NB[:, c] = np.where(inside, pos[np.ravel_multi_index(cc, gel.shape)], ng)
            c += 1
    nn = (NB < ng).sum(1).astype(np.float32)

    def lap(v):
        return np.append(v, np.float32(0))[NB].sum(1) - nn * v

    def full(v, fill=0.0):
        out = np.full(gel.size, fill, np.float32)
        out[G] = v
        return out.reshape(gel.shape)

    nw = n_wet.ravel()[G].astype(np.float32)
    wv_ = np.full(ng, w0, np.float32)
    Cv = np.zeros(ng, np.float32)
    w_rep_v = None
    for s in range(steps + 1):
        t = s * dt
        if s % rec_every == 0 or s == steps:
            t_hist.append(t / 60)
            up_hist.append(float((wv_.mean() - w0) / (weq - w0)))
            nut_hist.append(float((Cv >= Kh).mean()))
            el = np.cbrt(1 + mat.volumetric_strain(wv_)) - 1
            strain_lin_max_sd = max(strain_lin_max_sd, float(np.percentile(np.abs(el - el.mean()), 95)))
        if w_rep_v is None and t >= t_rep:
            w_rep_v = wv_.copy()
        if s == steps:
            break
        lw, lc = lap(wv_), lap(Cv)
        wv_ = (wv_ + lam * lw + 2 * lam * nw * weq) / (1 + 2 * lam * nw)
        active = mat.water_activity(wv_) >= aw_g
        uptake = q_vol * Cv / (Kh + Cv + 1e-12) * active
        Cv = np.clip((Cv + lamn * lc + 2 * lamn * nw * C0 - uptake * dt) / (1 + 2 * lamn * nw), 0, None).astype(np.float32)
    w = full(wv_)
    C = full(Cv)
    w_rep = full(w_rep_v) if w_rep_v is not None else None
    if w_rep is None:
        w_rep = w.copy()
    t_arr, u_arr = np.array(t_hist), np.array(up_hist)
    hydrated_end = float(u_arr[-1])
    t50 = float(np.interp(0.5, u_arr, t_arr)) if u_arr.max() >= 0.5 else float("inf")
    uptake_rep = float(np.interp(t_rep / 60, t_arr, u_arr))
    prog_end = np.where(gel, (w - w0) / (weq - w0), 0)
    aw_end = mat.water_activity(w)
    nutrient_ok = gel & (C >= Kh)
    if q_vol == 0:           # autotroph: carbon not limiting in this model
        nutrient_ok = gel.copy()
    nutrient_frac = float(nutrient_ok[gel].mean())
    final_ev = mat.volumetric_strain(w[gel])
    final_lin = float(np.mean(np.cbrt(1 + final_ev) - 1))
    sigma = mat.E / (1 - mat.nu) * strain_lin_max_sd / 1e6
    lin0 = float(np.cbrt(1 + mat.volumetric_strain(np.float32(w0))) - 1)
    mismatch_ratio = strain_lin_max_sd / max(abs(float(np.cbrt(1 + mat.volumetric_strain(np.float32(weq))) - 1) - lin0), 1e-9)
    water_mass_mg = float(((w[gel] - w0).sum() * h**3 * RHO_WATER) * 1e6)

    # oxygen: aerobes need to be near a surface open to air (not flooded)
    o2 = np.ones_like(w)
    if liv.get("oxygen_limit") or org.get("oxygen") == "aerobic":
        air_side = ndimage.distance_transform_edt(gel | wet_void) * voxel_um / 1000.0
        o2 = np.exp(-np.maximum(air_side - voxel_um / 2000, 0) / (float(org.get("oxygen_depth_um", 60)) / 1000))

    # ---------- 2. livability phase: sources keep feeding, air dries the rest ----------
    csat = saturation_vapour_density(22.0)
    rh = float(hyd["relative_humidity"])
    geo = vapour_path_mm(gel, voxel_um)
    Lv = float(hyd["vent_length_mm"])
    face_open = np.zeros(gel.shape, np.float32)
    # faces open to air: dry pores, plus the unfed share of wicked pores
    air = (~gel).astype(np.float32) - supply
    for ax in AXES:
        for st in (1, -1):
            nb_geo = _shift_fill(geo, ax, st, fill=np.inf if (ax == 2 and st == -1) else 0.0)
            nb_air = _shift_fill(air, ax, st, fill=0.0 if (ax == 2 and st == -1) else 1.0)
            face_open += nb_air * np.exp(-np.nan_to_num(nb_geo, nan=np.inf, posinf=1e9) / Lv)
    face_open *= g
    face_open = np.maximum(face_open - base, 0)   # the pad itself does not evaporate
    evap_coeff = np.float32(float(hyd["h_mass_m_s"]) * csat / (RHO_WATER * h))
    t_dry = hyd["drying_hours"] * 3600
    steps_d = int(np.ceil(t_dry / dt))
    nf = n_feed.ravel()[G].astype(np.float32)
    fo = face_open.ravel()[G].astype(np.float32)
    above = np.zeros(ng, np.float32)
    hyd_acc = np.zeros(ng, np.float32)
    wd = wv_.copy()
    Cd = Cv.copy()
    dry_t, dry_aw, dry_live = [], [], []
    rec_d = max(1, steps_d // 60)
    for s in range(steps_d):
        aw = mat.water_activity(wd)
        if s % rec_d == 0:
            dry_t.append(s * dt / 3600); dry_aw.append(float(aw.mean()))
            dry_live.append(float((aw >= aw_g).mean()))
        ok = (aw >= aw_g).astype(np.float32)
        above += ok * dt
        hyd_acc += np.clip((wd - w0) / (weq - w0), 0, 1) * dt
        lw, lc = lap(wd), lap(Cd)
        cons = q_vol * Cd / (Kh + Cd + 1e-12) * ok
        Cd = np.clip((Cd + lamn * lc + 2 * lamn * nf * C0 - cons * dt) / (1 + 2 * lamn * nf), 0, None).astype(np.float32)
        evap = evap_coeff * fo * np.clip(aw - rh, 0, None)
        wd = np.clip((wd + lam * lw - evap * dt + 2 * lam * nf * weq) / (1 + 2 * lam * nf), 0.0, 1.0).astype(np.float32)
    hyd_field = full(hyd_acc / max(steps_d * dt, 1))
    above = full(above)
    wd = full(wd)
    Cd = full(Cd)
    hydration_retained = float(hyd_field[gel].mean())
    aw_late = mat.water_activity(wd)
    nutrient_late = gel & (Cd >= Kh)
    if q_vol == 0:
        nutrient_late = gel.copy()
    target = liv["target_hours"] * 3600
    live_score = np.clip(above / target, 0, 1) * o2
    livability = float(live_score[gel].mean())
    viable_fraction = float((live_score[gel] >= 0.999).mean())

    # ---------- growth volume: water, nutrient and oxygen all adequate ----------
    # sustained: still wet enough and fed at the end of the livability phase
    grow = gel & (aw_late >= aw_g) & nutrient_late & (o2 >= 0.5)
    nutrient_frac = 0.5 * nutrient_frac + 0.5 * float(nutrient_late[gel].mean())
    vox_mm3 = (voxel_um / 1000) ** 3
    growth_mm3 = float(grow.sum() * vox_mm3)
    domain_mm3 = gel.size * vox_mm3

    from .lattice import N_REGIONS, region_index
    reg = region_index(gel.shape, voxel_um)
    oct = {k: [] for k in ("uptake", "live", "gel", "nutrient", "growth")}
    for i in range(N_REGIONS):
        mk = gel & (reg == i)
        oct["gel"].append(float(mk.sum() / max((reg == i).sum(), 1)))
        oct["uptake"].append(float(prog_end[mk].mean()) if mk.any() else 1.0)
        oct["live"].append(float(live_score[mk].mean()) if mk.any() else 0.0)
        oct["nutrient"].append(float(nutrient_late[mk].mean()) if mk.any() else 0.0)
        oct["growth"].append(float(grow[mk].sum() * vox_mm3))

    # ---------- coarse need maps (1 mm cells) that steer the next growth ----------
    from .lattice import NEED_CELL_MM
    cell = max(1, int(round(NEED_CELL_MM * 1000 / voxel_um)))
    cshape = tuple(max(1, n // cell) for n in gel.shape)

    def coarse(v, weight):
        sl = tuple(slice(0, cs * cell) for cs in cshape)
        rs = []
        for a in (v * weight, weight):
            a = a[sl].reshape(cshape[0], cell, cshape[1], cell, cshape[2], cell).sum((1, 3, 5))
            rs.append(a)
        return rs

    gw = gel.astype(np.float32)
    live_c, n_c = coarse(np.nan_to_num(live_score).astype(np.float32), gw)
    hyd_c, _ = coarse(np.nan_to_num(hyd_field).astype(np.float32), gw)
    nut_c, _ = coarse(nutrient_late.astype(np.float32), gw)
    has = n_c > 0
    if has.any():
        _, near = ndimage.distance_transform_edt(~has, return_indices=True)
        fill = lambda a: np.where(has, a / np.maximum(n_c, 1), (a / np.maximum(n_c, 1))[tuple(near)])
        live_c, hyd_c, nut_c = fill(live_c), fill(hyd_c), fill(nut_c)
    room_c = 1 - n_c / cell**3

    # ---------- self-aggregating mode: matrix grown in the pore space ----------
    agg_cfg = dict(p.get("aggregation", {}))
    # in the grown geometry mode the matrix is already the solid, so there is
    # no pore colonisation to simulate on top of it
    agg_cfg["enabled"] = aggregating(p) and not grown_geometry(p)
    agg_metrics, agg_fields = simulate_aggregation(gel, voxel_um, {**p, "aggregation": agg_cfg},
                                                   supply, keep_fields=keep_fields)

    metrics = {
        "_need_shape": list(cshape),
        "_need_dry": (1 - hyd_c).ravel().round(3).tolist(),
        "_need_dead": (1 - live_c).ravel().round(3).tolist(),
        "_need_starved": (1 - nut_c).ravel().round(3).tolist(),
        "_need_room": (room_c * live_c).ravel().round(3).tolist(),
        "_oct_uptake": oct["uptake"], "_oct_live": oct["live"], "_oct_gel": oct["gel"],
        "_oct_nutrient": oct["nutrient"], "_oct_growth": oct["growth"],
        "gel_volume_fraction": ngel / gel.size,
        "hydrated_fraction": hydrated_end,
        "uptake_at_report": uptake_rep,
        "t50_min": t50,
        "wetted_surface_fraction": wetted_surface,
        "wicked_pore_fraction": float(wet_void.sum() / max((~gel).sum(), 1)),
        "fed_surface_fraction": float(n_feed.sum() / max((sum((1 - nb) for _, _, nb in nbs) * g).sum(), 1)),
        "water_taken_up_mg": water_mass_mg,
        "hydration_retained": hydration_retained,
        "nutrient_delivered_fraction": nutrient_frac,
        "growth_volume_mm3": growth_mm3,
        "growth_volume_fraction": growth_mm3 / domain_mm3,
        "final_linear_swelling_pct": 100 * final_lin,
        "swelling_mismatch_stress_MPa": sigma,
        "swelling_mismatch_ratio": float(min(mismatch_ratio, 5.0)),
        "start_linear_strain_pct": 100 * lin0,
        "livability_score": livability,
        "viable_volume_fraction": viable_fraction,
        "tier1_valid": max(abs(final_lin), abs(lin0)) < 0.05,
        "dt_s": dt,
        **agg_metrics,
    }
    curves = {"uptake_t_min": t_arr.tolist(), "uptake": u_arr.tolist(), "nutrient": nut_hist,
              "dry_t_h": dry_t, "dry_mean_aw": dry_aw, "dry_frac_above_growth": dry_live}
    fields = {}
    if keep_fields:
        fields = {"progress_report": prog_end.astype(np.float32),
                  "livability": np.where(gel, live_score, np.nan).astype(np.float32),
                  "nutrient": np.where(gel, Cd / C0, np.nan).astype(np.float32),
                  "hydration": np.where(gel, hyd_field, np.nan).astype(np.float32),
                  "growth": np.where(gel, grow.astype(np.float32), np.nan).astype(np.float32),
                  "wet_void": wet_void,
                  "supply": supply,
                  "pad": pad,
                  "depth_mm": depth.astype(np.float32),
                  "vapour_path_mm": np.where(np.isfinite(geo), geo, np.nan).astype(np.float32),
                  **agg_fields}
    return Result(metrics=metrics, curves=curves, fields=fields)
