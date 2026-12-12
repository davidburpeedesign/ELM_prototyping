"""ELM Lattice Lab: one interface for the multi-agent lattice optimizer.

Run:  uv run streamlit run app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))
from elm_proto.aggregation import aerobic_depth_mm  # noqa: E402
from elm_proto.export import gel_to_stl  # noqa: E402
from elm_proto.agents import OBJECTIVES_AGGREGATING, evaluate, objective_names  # noqa: E402
from elm_proto.lattice import Genome, generate, voxelize  # noqa: E402
from elm_proto.params import (aggregating, domain_size, grown_geometry, hydration_sources,  # noqa: E402
                              load_params, organism)

# ---------------------------------------------------------------- MORPHXGEN tokens
BG, BG_DEEP, RAISE = "#f2f1ed", "#e7e6e1", "#fafaf8"
INK, EMPH, MUTED = "#222222", "#000000", "rgba(34,34,34,0.65)"
ACCENT, ACCENT_TEXT, FOCUS = "#e48484", "#a84d4f", "#b76a6a"
LINE, LINE_SOFT = "rgba(34,34,34,0.16)", "rgba(34,34,34,0.08)"
VOID = "#222222"
RAMP = ["#c6e0d9", "#6b95c2", "#4c58ad", "#312f4a", "#1e1d1e", "#472b31", "#8d3e46", "#d37269", "#ebdcdb"]
RAMP_SCALE = [[i / 8, c] for i, c in enumerate(RAMP)]
HOT_SCALE = [[i / 4, c] for i, c in enumerate(RAMP[4:])]   # void -> blush, for 0..1 quantities
COOL = RAMP[1]
STRUT_COLORS = [RAMP[1], RAMP[2], RAMP[6], RAMP[7], RAMP[8]]  # thin (cool) -> thick (hot)
METRIC_SCALE = [[0, RAMP[2]], [0.35, RAMP[6]], [0.7, RAMP[7]], [1, RAMP[8]]]  # low indigo -> high blush, visible on void
CHANNEL_COLOR = RAMP[0]
OBJ_COLORS = dict(zip(OBJECTIVES_AGGREGATING, [RAMP[1], RAMP[0], RAMP[7], RAMP[8], RAMP[6], RAMP[2], RAMP[5]]))
OBJ_LABEL = {"hydration": "Hydration", "nutrient": "Nutrient", "livability": "Livability", "growth": "Growth",
             "swelling": "Swelling", "colonisation": "Colonisation", "bridging": "Bridging", "yield": "Yield"}
OBJ_COLORS["yield"] = RAMP[5]

st.set_page_config(page_title="ELM Lattice Lab", layout="wide")
st.markdown(f"""
<link href="https://fonts.googleapis.com/css2?family=Intel+One+Mono:wght@400&family=Space+Mono&family=Montserrat:wght@500&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"], .stMarkdown, .stText, label, input, textarea, button, select, p, li, td, th {{
  font-family: 'Intel One Mono', ui-monospace, monospace !important; color: {INK};
}}
.stApp {{ background: {BG}; }}
[data-testid="stSidebar"] {{ background: {BG_DEEP}; border-right: 1px solid {LINE}; }}
h1, h2, h3 {{ font-family: 'Intel One Mono', monospace !important; font-weight: 400 !important; color: {EMPH}; letter-spacing: 0; }}
.mx-wordmark {{ font-family: 'Montserrat', sans-serif; font-weight: 500; font-size: 36px; letter-spacing: 0.10em; color: {EMPH}; line-height: 1; }}
.mx-sub {{ font-size: 16px; letter-spacing: 0.04em; color: {MUTED}; margin-top: 8px; }}
.mx-rule {{ border-top: 1px solid {INK}; margin: 16px 0 24px 0; }}
.mx-label {{ font-size: 14px; letter-spacing: 0.04em; color: {MUTED}; text-transform: uppercase; }}
.mx-value {{ font-family: 'Space Mono', monospace; font-size: 48px; line-height: 1; color: {EMPH}; }}
.mx-cell {{ border-left: 1px solid {LINE}; padding: 8px 16px 12px 16px; }}
.mx-dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 999px; background: {ACCENT}; margin-right: 8px; }}
.mx-off {{ display: inline-block; width: 10px; height: 10px; border-radius: 999px; border: 1px solid {INK}; margin-right: 8px; }}
.mx-log {{ background: {RAISE}; border: 1px solid {LINE}; padding: 16px; font-size: 14px; line-height: 1.45; white-space: pre-wrap; }}
.mx-accent-text {{ color: {ACCENT_TEXT}; }}
button, .stButton>button, .stDownloadButton>button {{ border-radius: 2px !important; box-shadow: none !important; }}
.stButton>button[kind="primary"] {{ background: {ACCENT}; border: 1px solid {ACCENT}; color: {EMPH}; }}
.stButton>button[kind="primary"]:active {{ background: {FOCUS}; }}
*:focus-visible {{ outline: 2px solid {FOCUS} !important; }}
[data-testid="stExpander"] {{ border-radius: 0; border: 1px solid {LINE}; box-shadow: none; }}
.stTabs [data-baseweb="tab"] {{ font-size: 16px; letter-spacing: 0.04em; }}
.stTabs [aria-selected="true"] {{ color: {EMPH}; }}
.stTabs [data-baseweb="tab-highlight"] {{ background: {ACCENT}; }}
[data-testid="stMetric"], div[data-baseweb="input"], div[data-baseweb="select"] > div {{ border-radius: 2px !important; }}
</style>
""", unsafe_allow_html=True)


def void_layout(fig, height=520, title=None):
    fig.update_layout(
        height=height, paper_bgcolor=VOID, plot_bgcolor=VOID, margin=dict(l=56, r=24, t=56 if title else 24, b=72),
        font=dict(family="Intel One Mono, monospace", color=BG, size=13),
        title=dict(text=title, font=dict(size=16, color=BG), x=0.02) if title else None,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=BG), orientation="h", yanchor="top", y=-0.12, x=0),
    )
    fig.update_xaxes(gridcolor="rgba(242,241,237,0.10)", zerolinecolor="rgba(242,241,237,0.20)", linecolor="rgba(242,241,237,0.30)")
    fig.update_yaxes(gridcolor="rgba(242,241,237,0.10)", zerolinecolor="rgba(242,241,237,0.20)", linecolor="rgba(242,241,237,0.30)")
    return fig


def _lines(P, e, axes=(0, 1, 2)):
    return [np.column_stack([P[e[:, 0], a], P[e[:, 1], a], np.full(len(e), np.nan)]).ravel() for a in axes]


METRIC_FIELDS = {"radius": None, "hydration": "hydration", "nutrient": "nutrient",
                 "livability": "livability", "growth": "growth", "matrix": "matrix", "oxygen": "oxygen"}
METRIC_TITLES = {"radius": "strut radius (µm)", "hydration": "water held while drying (share of full)",
                 "nutrient": "nutrient at the end (C / C at source)", "livability": "livability (share of target time)",
                 "growth": "growth zone share", "matrix": "self-aggregated matrix (share of a full pore)",
                 "oxygen": "oxygen in the pores at day 6 (mg/L)"}


def strut_values(lat, field, voxel_um):
    """Average a voxel field along each strut (5 samples, gel voxels only)."""
    from scipy import ndimage
    h = voxel_um / 1000
    mask = np.isfinite(field).astype(np.float32)
    num = ndimage.uniform_filter(np.nan_to_num(field).astype(np.float32) * mask, 5)
    den = ndimage.uniform_filter(mask, 5)
    field = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)   # hollow bores read their wall
    a, b = lat.nodes[lat.edges[:, 0]], lat.nodes[lat.edges[:, 1]]
    vals = []
    for t in (0.1, 0.3, 0.5, 0.7, 0.9):
        P = a + t * (b - a)
        idx = [np.clip((P[:, k] / h).astype(int), 0, field.shape[k] - 1) for k in range(3)]
        vals.append(field[idx[0], idx[1], idx[2]])
    v = np.nanmean(np.stack(vals), axis=0)
    return np.nan_to_num(v, nan=0.0)


def lattice_figure(lat, height=640, title=None, values=None, metric="radius"):
    """3D view. Struts banded by radius (width); colour = radius, or a simulated metric."""
    fig = go.Figure()
    kind = lat.kind if lat.kind is not None else np.zeros(len(lat.edges), int)
    r = lat.radii
    bins = np.linspace(r.min(), r.max() + 1e-6, 4)
    for i in range(3):
        sel = (r >= bins[i]) & (r <= bins[i + 1]) if i == 2 else (r >= bins[i]) & (r < bins[i + 1])
        sel &= kind == 0
        if not sel.any():
            continue
        xs, ys, zs = _lines(lat.nodes, lat.edges[sel])
        if values is None:
            line = dict(color=STRUT_COLORS[[0, 2, 4][i]], width=2 + 3 * i)
        else:
            c = np.repeat(values[sel], 3)
            line = dict(color=c, colorscale=METRIC_SCALE, cmin=0, cmax=1, width=2 + 3 * i,
                        showscale=i == 0, colorbar=dict(title=dict(text=metric, font=dict(color=BG)),
                                                        tickfont=dict(color=BG)))
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=line, hoverinfo="skip",
                                   name=f"r {bins[i]:.0f}–{bins[i+1]:.0f} µm"))
    if (kind == 1).any():
        xs, ys, zs = _lines(lat.nodes, lat.edges[kind == 1])
        line = dict(color=CHANNEL_COLOR, width=9) if values is None else \
            dict(color=np.repeat(values[kind == 1], 3), colorscale=METRIC_SCALE, cmin=0, cmax=1, width=9)
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=line,
                                   name="hollow capillary trunks", hoverinfo="skip"))
    if lat.sources is not None and len(lat.sources):
        fig.add_trace(go.Scatter3d(x=lat.sources[:, 0], y=lat.sources[:, 1], z=np.zeros(len(lat.sources)),
                                   mode="markers", marker=dict(size=7, color=ACCENT, symbol="diamond"),
                                   name="hydration sources"))
    ax = dict(backgroundcolor=VOID, gridcolor="rgba(242,241,237,0.08)", color=BG)
    fig.update_scenes(xaxis=dict(ax, title="x mm"), yaxis=dict(ax, title="y mm"), zaxis=dict(ax, title="z mm"),
                      aspectmode="data", camera=dict(eye=dict(x=1.6, y=0.9, z=0.7)))
    return void_layout(fig, height, title)


def solid_mesh(mask, voxel_um, color=RAMP[7], opacity=0.45, name="grown matrix"):
    """Isosurface of a voxel mask, for the grown geometry mode."""
    from scipy import ndimage
    from skimage import measure
    if mask is None or not mask.any():
        return None
    v, fc, _, _ = measure.marching_cubes(ndimage.gaussian_filter(np.pad(mask.astype(np.float32), 2), 0.6),
                                         0.5, spacing=(voxel_um / 1000,) * 3)
    v -= 2 * voxel_um / 1000
    return go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=fc[:, 0], j=fc[:, 1], k=fc[:, 2],
                     color=color, opacity=opacity, name=name, showlegend=True, hoverinfo="skip")


def metric_keys(p):
    """Strut colour options; the matrix and oxygen fields exist only in the
    self-aggregating mode."""
    skip = () if aggregating(p) else ("matrix", "oxygen")
    return [k for k in METRIC_FIELDS if k not in skip]


def metric_picker(key, p):
    return st.radio("Colour struts by", metric_keys(p), horizontal=True, key=key,
                    format_func=lambda k: k.capitalize())


def metric_values(design, lat, metric, voxel_um):
    field = design.fields.get(METRIC_FIELDS[metric]) if design.fields else None
    if metric == "radius" or field is None:
        return None
    return strut_values(lat, field, voxel_um)


def thumb_figure(lat):
    """Small side view (x–z projection) for the gallery."""
    fig = go.Figure()
    kind = lat.kind if lat.kind is not None else np.zeros(len(lat.edges), int)
    for sel, color, w in [(kind == 0, RAMP[1], 1.0), (kind == 1, CHANNEL_COLOR, 2.4)]:
        if sel.any():
            xs, zs = _lines(lat.nodes, lat.edges[sel], axes=(1, 2))
            fig.add_trace(go.Scatter(x=xs, y=zs, mode="lines", line=dict(color=color, width=w), hoverinfo="skip"))
    if lat.sources is not None and len(lat.sources):
        fig.add_trace(go.Scatter(x=lat.sources[:, 1], y=np.zeros(len(lat.sources)), mode="markers",
                                 marker=dict(size=8, color=ACCENT, symbol="diamond"), hoverinfo="skip"))
    S = np.broadcast_to(np.asarray(lat.size_mm, float), (3,))
    fig.update_layout(height=170, paper_bgcolor=VOID, plot_bgcolor=VOID, margin=dict(l=6, r=6, t=6, b=6), showlegend=False)
    fig.update_xaxes(visible=False, range=[-0.1, S[1] + 0.1])
    fig.update_yaxes(visible=False, range=[-0.2, S[2] + 0.1])
    return fig


@st.cache_data(show_spinner=False, max_entries=400)
def regen(genome_json: str, size_json: str, min_r: float, sources_json: str, max_pore: float):
    g = Genome(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in json.loads(genome_json).items()})
    return generate(g, json.loads(size_json), min_r, sources=np.asarray(json.loads(sources_json)), max_pore_um=max_pore)


def regen_design(d, p_run):
    return regen(json.dumps(d.genome.as_dict()), json.dumps(domain_size(p_run).tolist()),
                 float(p_run["printer"]["min_strut_diameter_um"]) / 2,
                 json.dumps(hydration_sources(p_run).tolist()), float(p_run["printer"]["max_wicking_pore_um"]))


def run_in_subprocess(p, workers, progress):
    """Run the optimizer in a separate Python process so its worker pool can
    start on Windows; stream progress lines back into the interface."""
    import os
    import pickle
    import subprocess
    import tempfile

    src = str(Path(__file__).parent / "src")
    env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUNBUFFERED="1")
    with tempfile.TemporaryDirectory() as tmp:
        params_path, out_path = os.path.join(tmp, "params.json"), os.path.join(tmp, "result.pkl")
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(p, f)
        proc = subprocess.Popen([sys.executable, "-m", "elm_proto.worker", params_path, out_path, str(workers)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        tail = []
        for line in proc.stdout:
            line = line.rstrip()
            if line.startswith("PROGRESS "):
                _, frac, msg = line.split(" ", 2)
                progress(float(frac), msg)
            elif line:
                tail = (tail + [line])[-30:]
        proc.wait()
        if proc.returncode != 0 or not os.path.exists(out_path):
            st.error("The optimizer process failed:\n\n" + "\n".join(tail))
            st.stop()
        with open(out_path, "rb") as f:
            return pickle.load(f)


# ---------------------------------------------------------------- header
st.markdown('<div class="mx-wordmark">ELM LATTICE LAB</div>'
            '<div class="mx-sub">Multi-agent design of stochastic lattices for BSA-PEGDA living materials · prototype</div>'
            '<div class="mx-rule"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- parameters
base = load_params()
p = json.loads(json.dumps(base))
sb = st.sidebar
sb.markdown('<div class="mx-label">Parameters · provisional defaults from the research</div>', unsafe_allow_html=True)
up = sb.file_uploader("Load a parameter YAML", type=["yaml", "yml"])
if up:
    p = yaml.safe_load(up)

with sb.expander("Material · BSA-PEGDA", expanded=False):
    m = p["material"]
    m["q_equilibrium"] = st.number_input("Equilibrium swelling q (dry ref.)", 0.2, 10.0, float(m["q_equilibrium"]), 0.01)
    m["phi_as_printed"] = st.number_input("Polymer fraction as printed", 0.05, 0.9, float(m["phi_as_printed"]), 0.01)
    m["D_water_m2_s"] = st.select_slider("Water diffusivity (m²/s)", [1e-11, 3e-11, 1e-10, 3e-10, 1e-9], value=float(m["D_water_m2_s"]))
    m["E_Pa"] = st.number_input("Modulus E (MPa)", 0.01, 50.0, float(m["E_Pa"]) / 1e6, 0.1) * 1e6
    m["poisson"] = st.number_input("Poisson ratio", 0.0, 0.49, float(m["poisson"]), 0.01)

with sb.expander("Hydration sources", expanded=True):
    h = p["hydration"]
    hs = h.setdefault("sources", {})
    modes = {"Point sources on the base": "sources", "Bench soak (fully immersed)": "immersion"}
    h["mode"] = modes[st.radio("Wetting", list(modes), index=0 if h.get("mode", "sources") == "sources" else 1)]
    hs["count"] = st.slider("Point sources on the base", 1, 20, int(hs.get("count", 5)))
    hs["seed"] = st.number_input("Source layout seed", 0, 10_000, int(hs.get("seed", 3)))
    hs["radius_um"] = st.number_input("Wetted spot radius (µm)", 100, 2000, int(hs.get("radius_um", 500)), 50)
    hs["wicking"] = st.toggle("Medium wicks through fine pores", bool(hs.get("wicking", True)))
    hs["wicking_pore_um"] = st.number_input("Largest wicking pore (µm)", 100, 1500, int(hs.get("wicking_pore_um", 400)), 25)
    hs["supply_length_mm"] = st.number_input("Capillary supply length (mm)", 0.1, 10.0, float(hs.get("supply_length_mm", 0.7)), 0.1)

with sb.expander("Hydration and drying", expanded=False):
    h["initial_water_activity"] = st.slider("Water activity before rewetting", 0.70, 0.99, float(h["initial_water_activity"]), 0.01)
    h["report_minutes"] = st.number_input("Report uptake at (min)", 1, 240, int(h["report_minutes"]))
    h["uptake_hours"] = st.number_input("Wetting time from the sources (h)", 0.25, 12.0, float(h["uptake_hours"]), 0.25)
    h["relative_humidity"] = st.slider("Air RH while the sources keep feeding", 0.0, 0.98, float(h["relative_humidity"]), 0.01)
    h["drying_hours"] = st.number_input("Livability period (h)", 0.5, 48.0, float(h["drying_hours"]), 0.5)
    h["h_mass_m_s"] = st.select_slider("Evaporation coefficient (m/s)", [1e-3, 2e-3, 5e-3, 1e-2, 2e-2], value=float(h["h_mass_m_s"]))
    h["vent_length_mm"] = st.number_input("Evaporation shading length (mm)", 0.1, 10.0, float(h["vent_length_mm"]), 0.1)

with sb.expander("Material mode", expanded=True):
    modes_m = {"Top-down · cells printed in the gel": "top_down",
               "Self-aggregating · matrix grown in the pores": "self_aggregating"}
    cur_m = p.get("material_mode", "top_down")
    p["material_mode"] = modes_m[st.radio("Where the matrix comes from", list(modes_m),
                                          index=0 if cur_m == "top_down" else 1)]
    ag = p.setdefault("aggregation", {})
    if aggregating(p):
        ag["days"] = st.number_input("Growth window (days)", 0.5, 30.0, float(ag.get("days", 6.0)), 0.5)
        ag["inoculum_cells_per_cm3"] = st.select_slider(
            "Inoculum (cells/cm³)", [1e5, 1e6, 1e7, 1e8, 1e9], value=float(ag.get("inoculum_cells_per_cm3", 1e7)),
            format_func=lambda v: f"{v:.0e}")
        ag["max_dead_core_fraction"] = st.slider("Guardrail · max dead core", 0.0, 1.0,
                                                 float(ag.get("max_dead_core_fraction", 0.35)), 0.05)
        ag["max_pore_closure"] = st.slider("Guardrail · max pore closure", 0.1, 1.0,
                                           float(ag.get("max_pore_closure", 0.60)), 0.05)
        geos = {"Lattice · struts drawn by space colonization": "lattice",
                "Grown · the matrix builds the structure": "grown"}
        cur_g = p.get("geometry_mode", "lattice")
        p["geometry_mode"] = geos[st.radio("Where the geometry comes from", list(geos),
                                           index=0 if cur_g == "lattice" else 1)]
        st.caption(f"Oxygen reaches about {aerobic_depth_mm(p):.2f} mm into a colonised pore at this inoculum. "
                   "Rates are the published bacterial-cellulose constants; the metrics do not depend on the organism.")
    else:
        st.caption("Dead-core fraction is reported in both modes: gel deeper than the aerobic depth cannot breathe.")

with sb.expander("Organism and nutrient", expanded=True):
    lv = p["livability"]
    names = list(p["organisms"])
    lv["organism"] = st.selectbox("Organism", names, index=names.index(lv["organism"]) if lv["organism"] in names else 0)
    org = organism(p)
    on = lv["organism"]
    lv["aw_growth"] = st.slider("Growth threshold a_w", 0.80, 0.99, float(org["aw_growth"]), 0.01, key=f"awg_{on}")
    lv["cell_loading_per_mL"] = st.select_slider("Cell loading (cells/mL)", [1e7, 1e8, 1e9, 1e10, 1e11],
                                                 value=float(org["cell_loading_per_mL"]), key=f"load_{on}")
    lv["uptake_mol_per_cell_s"] = st.number_input("Nutrient uptake (mol/cell/s)", 0.0, 1e-15, float(org["uptake_mol_per_cell_s"]),
                                                  format="%.1e", key=f"upt_{on}")
    lv["oxygen_depth_um"] = st.number_input("O₂ penetration depth (µm)", 10, 5000, int(org["oxygen_depth_um"]), key=f"o2_{on}")
    lv["target_hours"] = st.number_input("Hours above threshold = fully livable", 0.5, 48.0, float(lv["target_hours"]), 0.5)
    lv["oxygen_limit"] = st.toggle("Limit by oxygen penetration", bool(lv["oxygen_limit"]) or org["oxygen"] == "aerobic")
    nu = p.setdefault("nutrient", {})
    nu["C0_mol_m3"] = st.number_input("Nutrient at the sources (mM)", 0.1, 100.0, float(nu.get("C0_mol_m3", 5.0)), 0.5)
    nu["D_m2_s"] = st.select_slider("Nutrient diffusivity in gel (m²/s)", [1e-11, 3e-11, 1e-10, 3e-10, 6e-10],
                                    value=float(nu.get("D_m2_s", 3e-10)))
    st.caption(f"{org['oxygen']} · preset values are estimates; replace with your measurements")

with sb.expander("Printer", expanded=False):
    pr = p["printer"]
    pr["min_strut_diameter_um"] = st.number_input("Min strut diameter (µm)", 50, 1000, int(pr["min_strut_diameter_um"]))
    pr["min_gap_um"] = st.number_input("Min open gap (µm)", 50, 1000, int(pr["min_gap_um"]))
    pr["max_wicking_pore_um"] = st.number_input("Max wicking pore (µm)", 200, 5000, int(pr["max_wicking_pore_um"]))

with sb.expander("Domain and optimizer", expanded=True):
    d, o = p["domain"], p["optimizer"]
    S0 = domain_size(p)
    cx, cy, cz = st.columns(3)
    d["size_mm"] = [cx.number_input("x (mm)", 2.0, 20.0, float(S0[0]), 0.5),
                    cy.number_input("y (mm)", 2.0, 20.0, float(S0[1]), 0.5),
                    cz.number_input("z (mm)", 2.0, 20.0, float(S0[2]), 0.5)]
    d["voxel_um"] = st.select_slider("Voxel (µm)", [100, 125, 150, 200], value=int(d["voxel_um"]))
    o["generations"] = st.slider("Generations", 1, 20, int(o["generations"]))
    o["elite"] = st.slider("Designs kept per generation", 2, 8, int(o["elite"]))
    o["seed"] = st.number_input("Random seed", 0, 10_000, int(o["seed"]))
    st.markdown('<div class="mx-label">Objective weights</div>', unsafe_allow_html=True)
    for k in objective_names(p):
        o["weights"][k] = st.slider(OBJ_LABEL[k], 0.0, 3.0, float(o["weights"].get(k, 1.0)), 0.1)
    workers = st.slider("CPU workers", 1, 8, 3)

sb.download_button("Download these parameters (YAML)", yaml.safe_dump(p, sort_keys=False), "elm_params.yaml")

n_xyz = [int(round(L * 1000 / p["domain"]["voxel_um"])) for L in domain_size(p)]
n_vox = float(np.prod(n_xyz)) ** (1 / 3)
evals = int(p["optimizer"]["elite"] * (3 + 6.5 * p["optimizer"]["generations"]))
c1, c2 = st.columns([1, 3])
go_btn = c1.button("Run agents", type="primary", width="stretch")
c2.markdown(f'<div class="mx-sub">{n_xyz[0]}×{n_xyz[1]}×{n_xyz[2]} voxels · about {evals} lattice evaluations · '
            f'rough time {evals * (n_vox / 40) ** 3 * 4.5 / max(workers, 1) / 60:.1f} min</div>', unsafe_allow_html=True)

if go_btn:
    bar = st.progress(0.0, text="Starting agents")
    res = run_in_subprocess(p, workers, lambda f, msg: bar.progress(min(f, 1.0), text=msg))
    bar.empty()
    st.session_state["res"], st.session_state["p"] = res, p

res = st.session_state.get("res")
if res is None:
    st.markdown('<div class="mx-log">Set parameters on the left, then run the agents. Every lattice is grown from the '
                'hydration point sources on the base: branches reach for attractors placed where the design needs '
                'material, fuse into loops, and thicken along the water paths. Each generation the Hydration, Nutrient, '
                'Livability, Growth, Swelling, Explorer (and, in the self-aggregating mode, Aggregation) agents read the '
                'simulated fields of every lead design and '
                'rewrite where the next growth should go; the Printability agent repairs proposals; the coordinator '
                'keeps the best printable balance.</div>', unsafe_allow_html=True)
    st.stop()

p_run = st.session_state["p"]
OBJECTIVES = objective_names(p_run)
best = res.best
m = best.metrics

# ---------------------------------------------------------------- spec row
cells = [("Hydration", f"{best.scores['hydration']:.2f}", f"{100*m['hydration_retained']:.0f}% water held while drying"),
         ("Nutrient", f"{best.scores['nutrient']:.2f}", "share of gel fed"),
         ("Livability", f"{best.scores['livability']:.2f}", f"{100*m['viable_volume_fraction']:.0f}% fully viable"),
         ("Growth", f"{m['growth_volume_mm3']:.0f}", f"mm³ · {100*m['gel_volume_fraction']:.0f}% gel"),
         ("Swelling", f"{best.scores['swelling']:.2f}", f"{m['swelling_mismatch_stress_MPa']:.2f} MPa mismatch")]
if grown_geometry(p_run):
    cells = cells[:3] + [
        ("Yield", f"{best.scores['yield']:.2f}",
         f"{100*m['grown_live_fraction']:.0f}% of the block grown and breathing"),
        ("Grown", f"{100*m['grown_share_of_solid']:.0f}%",
         f"of the solid · scaffold {100*m['scaffold_volume_fraction']:.0f}%"),
        ("Dead core", f"{100*m['dead_core_fraction']:.0f}%",
         f"deeper than {m['aerobic_depth_mm']:.2f} mm")]
elif aggregating(p_run):
    cells = cells[:3] + [
        ("Colonisation", f"{best.scores['colonisation']:.2f}",
         f"{100*m['colonisation_reach']:.0f}% of pores reached"),
        ("Bridging", f"{best.scores['bridging']:.2f}",
         f"{100*m['pore_closure_fraction']:.0f}% of pore volume filled"),
        ("Dead core", f"{100*m['dead_core_fraction']:.0f}%",
         f"gel deeper than {m['aerobic_depth_mm']:.2f} mm")]
cols = st.columns(len(cells) + 1)
for col, (lab, val, sub) in zip(cols, cells):
    col.markdown(f'<div class="mx-cell"><div class="mx-label">{lab}</div><div class="mx-value">{val}</div>'
                 f'<div class="mx-sub">{sub}</div></div>', unsafe_allow_html=True)
dot = '<span class="mx-dot"></span>' if best.feasible else '<span class="mx-off"></span>'
cols[len(cells)].markdown(f'<div class="mx-cell"><div class="mx-label">Printable</div><div class="mx-value">{"YES" if best.feasible else "NO"}</div>'
                 f'<div class="mx-sub">{dot}largest pore {m["max_pore_um"]:.0f} µm</div></div>', unsafe_allow_html=True)
st.markdown('<div class="mx-rule"></div>', unsafe_allow_html=True)

tab_lat, tab_gal, tab_fields, tab_curves, tab_agents, tab_front, tab_export = st.tabs(
    ["LATTICE", "GALLERY", "FIELDS", "CURVES", "AGENTS", "TRADE-OFFS", "EXPORT"])

with tab_lat:
    lat = best.lattice
    vox_b = p_run["domain"]["voxel_um"]
    if grown_geometry(p_run):
        show = st.radio("Show", ["Grown solid", "Printed scaffold only", "Both"], horizontal=True, index=2)
        fig = lattice_figure(lat, 680, "Winning design · blue = printed feeding scaffold, blush = grown matrix")
        if show != "Printed scaffold only":
            mesh = solid_mesh(best.fields.get("grown_matrix"), vox_b,
                              opacity=1.0 if show == "Grown solid" else 0.45)
            if mesh is not None:
                fig.add_trace(mesh)
        st.plotly_chart(fig, width="stretch", theme=None)
        st.markdown(f'<div class="mx-sub">Nothing here draws a branch. The front advances where medium wicked up '
                    f'from the sources meets oxygen from the open air, raised to the branchiness exponent '
                    f'({best.genome.grow_oxygen_exp:.2f}), over {best.genome.grow_steps:.0f} layers. '
                    f'Printed scaffold {100*m["scaffold_volume_fraction"]:.0f}% of the block, grown matrix '
                    f'{100*m["grown_volume_fraction"]:.0f}%, surface '
                    f'{m["grown_specific_surface_mm2_per_mm3"]:.1f} mm²/mm³.</div>', unsafe_allow_html=True)
    else:
        met = metric_picker("met_best", p_run)
        vals = metric_values(best, lat, met, vox_b)
        st.plotly_chart(lattice_figure(lat, 680, f"Winning lattice · width = radius, colour = {METRIC_TITLES[met]}, "
                                       "sources coral", vals, met), width="stretch", theme=None)
    g = best.genome
    st.markdown(f'<div class="mx-sub">Growth genome · attractors {g.attractor_density:.1f}/mm³ (influence {g.influence_mm:.2f} mm, '
                f'kill {g.kill_mm:.2f} mm) · step {g.step_mm:.2f} mm · tropism {g.tropism:+.2f} · height bias {g.height_bias:+.2f} · '
                f'fusion within {g.link_mm:.2f} mm (x{g.link_per_node:.1f}) · tip radius {g.tip_radius_um:.0f} µm, branching exponent '
                f'{g.pipe_exp:.2f}, cap {g.radius_cap_um:.0f} µm · hollow trunks {g.hollow_trunks:.2f} · flow growth {g.flow_adapt:.2f} · '
                f'node bulbs x{g.node_bulb:.2f} · need-map weight {g.need_gain:.2f} · seed {g.seed} · from the {best.origin} agent<br>'
                f'Regional demand (8 octants) {" ".join(f"{x:.2f}" for x in g.demand_field)}</div>', unsafe_allow_html=True)

with tab_fields:
    F = best.fields
    n = F["livability"].shape[2]
    k = st.slider("Slice height (voxel layer)", 0, n - 1, min(2, n - 1))
    wick = np.where(best.gel, 0.5, np.where(F["wet_void"], 1.0, 0.0)).astype(float)
    panels = [("progress_report", "Water at the end of wetting (share of full)", HOT_SCALE),
              ("nutrient", "Nutrient at the end (C / C at source)", HOT_SCALE),
              ("livability", "Livability (share of target time)", HOT_SCALE),
              ("growth", "Growth zones (wet, fed, oxygenated)", HOT_SCALE),
              ("wick", "Medium in pores (pale) · gel (mid) · air (dark)", [[0, RAMP[4]], [0.5, RAMP[2]], [1, RAMP[0]]]),
              ("vapour_path_mm", "Vapour path to open air (mm)", [[0, RAMP[8]], [0.5, RAMP[6]], [1, RAMP[3]]])]
    for row in (panels[:3], panels[3:]):
        for col, (key, title, cs) in zip(st.columns(3), row):
            arr = (wick if key == "wick" else F[key])[:, :, k].T.astype(float)
            if key == "progress_report":
                arr = np.where(best.gel[:, :, k].T, arr, np.nan)
            zmax = float(np.nanmax(arr)) if key == "vapour_path_mm" and np.isfinite(np.nanmax(arr)) else 1
            fig = go.Figure(go.Heatmap(z=arr, colorscale=cs, zmin=0, zmax=zmax, showscale=key != "wick",
                                       colorbar=dict(tickfont=dict(color=BG))))
            if k <= 1 and F.get("pad") is not None:
                py, px = np.nonzero(F["pad"].T)
                fig.add_trace(go.Scatter(x=px, y=py, mode="markers", marker=dict(size=3, color=ACCENT), showlegend=False,
                                         hoverinfo="skip"))
            fig.update_yaxes(scaleanchor="x")
            col.plotly_chart(void_layout(fig, 420, title), width="stretch", theme=None)
    st.markdown('<div class="mx-sub">Coral dots on the lowest layers mark the wetted spots under the hydration sources.</div>',
                unsafe_allow_html=True)

with tab_curves:
    a, b = st.columns(2)
    cv = best.curves
    fig = go.Figure([go.Scatter(x=cv["uptake_t_min"], y=cv["uptake"], mode="lines", name="water (share of full)",
                                line=dict(color=RAMP[7], width=2)),
                     go.Scatter(x=cv["uptake_t_min"], y=cv["nutrient"], mode="lines", name="gel fed with nutrient",
                                line=dict(color=RAMP[0], width=2))])
    fig.update_xaxes(title="minutes since the sources were wetted"); fig.update_yaxes(range=[0, 1.02])
    a.plotly_chart(void_layout(fig, 420, "Wetting from the sources"), width="stretch", theme=None)
    fig = go.Figure([go.Scatter(x=cv["dry_t_h"], y=cv["dry_frac_above_growth"], mode="lines", name="gel above growth a_w",
                                line=dict(color=RAMP[7], width=2)),
                     go.Scatter(x=cv["dry_t_h"], y=cv["dry_mean_aw"], mode="lines", name="mean a_w",
                                line=dict(color=COOL, width=2))])
    fig.update_xaxes(title="hours drying"); fig.update_yaxes(range=[0, 1.02])
    b.plotly_chart(void_layout(fig, 420, "Drying and livability"), width="stretch", theme=None)
    st.dataframe(pd.DataFrame([{k: v for k, v in m.items() if not k.startswith("_")}]).T.rename(columns={0: "value"}),
                 width="stretch")

with tab_agents:
    a, b = st.columns([3, 2])
    a.markdown('<div class="mx-label">Agent dialogue</div>', unsafe_allow_html=True)
    a.markdown(f'<div class="mx-log">{"<br>".join(res.log)}</div>', unsafe_allow_html=True)
    hist = pd.DataFrame(res.history)
    fig = go.Figure([go.Scatter(x=hist.generation, y=hist[k], mode="lines+markers", name=k,
                                line=dict(color=OBJ_COLORS[k], width=2)) for k in OBJECTIVES])
    fig.update_xaxes(title="generation", dtick=1); fig.update_yaxes(title="lead design score")
    void_layout(fig, 360, "Lead design by generation")
    fig.update_layout(legend=dict(y=-0.3), margin=dict(b=110))
    b.plotly_chart(fig, width="stretch", theme=None)
    con = {k: v for k, v in res.contributions.items() if k != "Seed"}
    fig = go.Figure(go.Bar(x=list(con), y=list(con.values()), marker_color=RAMP[6]))
    fig.update_yaxes(title="proposals kept")
    b.plotly_chart(void_layout(fig, 280, "Which agents moved the design"), width="stretch", theme=None)

with tab_front:
    D = res.all_designs
    df = pd.DataFrame([{"uid": x.uid, "origin": x.origin, "gen": x.generation, "printable": x.feasible, **x.scores} for x in D])
    pf = {x.uid for x in res.pareto}
    df["front"] = df.uid.isin(pf)
    c1, c2, c3 = st.columns(3)
    xk = c1.selectbox("Horizontal", OBJECTIVES, index=0)
    yk = c2.selectbox("Vertical", OBJECTIVES, index=2)
    ck = c3.selectbox("Colour", OBJECTIVES, index=3)
    fig = go.Figure()
    for feas, sym, op in [(False, "x", 0.45), (True, "circle", 0.95)]:
        s_ = df[df.printable == feas]
        fig.add_trace(go.Scatter(x=s_[xk], y=s_[yk], mode="markers", name="printable" if feas else "not printable",
                                 marker=dict(symbol=sym, size=9, opacity=op, color=s_[ck], colorscale=RAMP_SCALE,
                                             cmin=float(df[ck].min()), cmax=float(df[ck].max()), showscale=feas,
                                             colorbar=dict(title=ck, tickfont=dict(color=BG))),
                                 text=s_.origin, customdata=s_.uid,
                                 hovertemplate=f"#%{{customdata}} %{{text}}<br>{xk} %{{x:.2f}}<br>{yk} %{{y:.3f}}"))
    w = df[df.uid == best.uid]
    fig.add_trace(go.Scatter(x=w[xk], y=w[yk], mode="markers", name="winner",
                             marker=dict(symbol="circle-open", size=18, color=ACCENT, line=dict(width=2))))
    fig.update_xaxes(title=f"{xk} score"); fig.update_yaxes(title=f"{yk} score")
    st.plotly_chart(void_layout(fig, 560, f"Every evaluated lattice · {xk} vs {yk}, colour = {ck}"), width="stretch", theme=None)
    st.dataframe(df[df.front].sort_values("livability", ascending=False), width="stretch", hide_index=True)

with tab_gal:
    D = res.all_designs
    f1, f2, f3, f4 = st.columns([1, 2, 2, 2])
    only_ok = f1.toggle("Printable only", False)
    origins = sorted({x.origin for x in D})
    pick = f2.multiselect("From agent", origins, default=origins)
    sort_k = f3.selectbox("Sort by", ["weighted"] + list(OBJECTIVES) + ["generation"])
    gmax = max(x.generation for x in D)
    gr = f4.slider("Generations", 0, gmax, (0, gmax)) if gmax > 0 else (0, 0)
    W = p_run["optimizer"]["weights"]
    wsum = sum(W.get(k, 0) for k in OBJECTIVES) or 1.0
    sel = [x for x in D if x.origin in pick and gr[0] <= x.generation <= gr[1] and (x.feasible or not only_ok)]
    keyf = (lambda x: -sum(W.get(k, 0) * x.scores[k] for k in OBJECTIVES) / wsum) if sort_k == "weighted" else \
           (lambda x: -x.generation) if sort_k == "generation" else (lambda x: -x.scores[sort_k])
    sel.sort(key=keyf)
    per = 12
    pages = max(1, -(-len(sel) // per))
    pg = st.number_input(f"Page (of {pages}) · {len(sel)} of {len(D)} lattices", 1, pages, 1)
    chunk = sel[(pg - 1) * per: pg * per]
    for row in range(0, len(chunk), 4):
        for col, d in zip(st.columns(4), chunk[row:row + 4]):
            lat_d = regen_design(d, p_run)
            col.plotly_chart(thumb_figure(lat_d), width="stretch", theme=None, config={"staticPlot": True},
                             key=f"th_{d.uid}")
            tag = " · winner" if d.uid == best.uid else ""
            col.markdown(f'<div class="mx-sub">{"<span class=mx-dot></span>" if d.feasible else "<span class=mx-off></span>"}'
                         f'#{d.uid} · {d.origin} · gen {d.generation}{tag}<br>'
                         + " · ".join(f"{k[:4]} {d.scores[k]:.2f}" for k in OBJECTIVES) + "</div>",
                         unsafe_allow_html=True)
            if col.button("Open", key=f"open_{d.uid}"):
                st.session_state["gal_sel"] = d.uid
    sel_uid = st.session_state.get("gal_sel")
    chosen = next((x for x in D if x.uid == sel_uid), None)
    if chosen is not None:
        st.markdown('<div class="mx-rule"></div>', unsafe_allow_html=True)
        a, b = st.columns([3, 2])
        lat_c = regen_design(chosen, p_run)
        sims = st.session_state.setdefault("gal_sims", {})
        met_g = a.radio("Colour struts by", metric_keys(p_run), horizontal=True, key="met_gal",
                        format_func=lambda k: k.capitalize())
        if met_g != "radius" and chosen.uid not in sims and chosen.uid != best.uid:
            with st.spinner("Simulating this lattice for its fields"):
                sims[chosen.uid] = evaluate(chosen.genome, p_run, chosen.origin, chosen.generation, keep=True)
        full_d = best if chosen.uid == best.uid else sims.get(chosen.uid, chosen)
        vals_g = metric_values(full_d, lat_c, met_g, p_run["domain"]["voxel_um"])
        a.plotly_chart(lattice_figure(lat_c, 560, f"Lattice #{chosen.uid} · {chosen.origin} agent, generation {chosen.generation}",
                                      vals_g, met_g), width="stretch", theme=None, key="gal_big")
        mc = chosen.metrics
        b.markdown('<div class="mx-label">Scores</div>', unsafe_allow_html=True)
        b.dataframe(pd.DataFrame({"score": chosen.scores}), width="stretch")
        b.markdown(f'<div class="mx-sub">{"Printable" if chosen.feasible else "Not printable"} · gel {100*mc["gel_volume_fraction"]:.0f}% · '
                   f'growth {mc["growth_volume_mm3"]:.1f} mm³ · {100*mc["wicked_pore_fraction"]:.0f}% of pores wick · '
                   f'largest pore {mc["max_pore_um"]:.0f} µm</div>', unsafe_allow_html=True)
        if b.button("Build STL for this lattice", key="gal_stl"):
            gel_c = voxelize(lat_c, p_run["domain"]["voxel_um"])
            st.session_state["gal_stl_bytes"] = (chosen.uid, gel_to_stl(gel_c, p_run["domain"]["voxel_um"]))
        got = st.session_state.get("gal_stl_bytes")
        if got and got[0] == chosen.uid:
            b.download_button("Download STL", got[1], f"elm_lattice_{chosen.uid}.stl", key="gal_dl")
            b.download_button("Lattice graph (JSON)", json.dumps(lat_c.to_json()), f"elm_lattice_{chosen.uid}.json", key="gal_json")

with tab_export:
    vox = p_run["domain"]["voxel_um"]
    st.download_button("STL mesh of the winner", gel_to_stl(best.gel, vox), f"elm_lattice_{best.uid}.stl")
    if grown_geometry(p_run) and best.scaffold is not None:
        st.download_button("STL of the printed scaffold only", gel_to_stl(best.scaffold, vox),
                           f"elm_scaffold_{best.uid}.stl")
    st.download_button("Lattice graph (JSON: nodes, struts, radii)", json.dumps(best.lattice.to_json()), f"elm_lattice_{best.uid}.json")
    summary = {"genome": best.genome.as_dict(), "metrics": {k: v for k, v in m.items() if not k.startswith("_")},
               "scores": best.scores, "params": p_run, "log": res.log}
    st.download_button("Run summary (JSON)", json.dumps(summary, indent=2, default=float), f"elm_run_{best.uid}.json")
    st.markdown(f'<div class="mx-sub">The STL is built from the {vox} µm optimization voxels and smoothed; '
                'regenerate at print resolution before printing.</div>', unsafe_allow_html=True)
