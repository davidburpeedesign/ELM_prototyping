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
from elm_proto.export import gel_to_stl  # noqa: E402
from elm_proto.optimizer import OBJECTIVES  # noqa: E402
from elm_proto.params import load_params  # noqa: E402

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
STRUT_COLORS = [RAMP[0], RAMP[1], RAMP[6], RAMP[7], RAMP[8]]  # thin (cool) -> thick (hot)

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

with sb.expander("Hydration", expanded=False):
    h = p["hydration"]
    h["initial_water_activity"] = st.slider("Water activity before rewetting", 0.70, 0.99, float(h["initial_water_activity"]), 0.01)
    h["report_minutes"] = st.number_input("Report uptake at (min)", 1, 240, int(h["report_minutes"]))
    h["uptake_hours"] = st.number_input("Immersion time (h)", 0.25, 12.0, float(h["uptake_hours"]), 0.25)
    h["relative_humidity"] = st.slider("Drying RH", 0.0, 0.98, float(h["relative_humidity"]), 0.01)
    h["drying_hours"] = st.number_input("Drying time (h)", 0.5, 48.0, float(h["drying_hours"]), 0.5)
    h["h_mass_m_s"] = st.select_slider("Evaporation coefficient (m/s)", [1e-3, 2e-3, 5e-3, 1e-2, 2e-2], value=float(h["h_mass_m_s"]))
    h["vent_length_mm"] = st.number_input("Evaporation shading length (mm)", 0.1, 10.0, float(h["vent_length_mm"]), 0.1)

with sb.expander("Livability", expanded=False):
    lv = p["livability"]
    lv["organism"] = st.text_input("Organism", lv["organism"])
    lv["aw_growth"] = st.slider("Growth threshold a_w", 0.80, 0.99, float(lv["aw_growth"]), 0.01)
    lv["target_hours"] = st.number_input("Hours above threshold = fully livable", 0.5, 48.0, float(lv["target_hours"]), 0.5)
    lv["oxygen_limit"] = st.toggle("Limit by oxygen penetration", bool(lv["oxygen_limit"]))
    lv["oxygen_depth_um"] = st.number_input("O₂ penetration depth (µm)", 10, 2000, int(lv["oxygen_depth_um"]))

with sb.expander("Printer", expanded=False):
    pr = p["printer"]
    pr["min_strut_diameter_um"] = st.number_input("Min strut diameter (µm)", 50, 1000, int(pr["min_strut_diameter_um"]))
    pr["min_gap_um"] = st.number_input("Min open gap (µm)", 50, 1000, int(pr["min_gap_um"]))
    pr["max_wicking_pore_um"] = st.number_input("Max wicking pore (µm)", 200, 5000, int(pr["max_wicking_pore_um"]))

with sb.expander("Domain and optimizer", expanded=True):
    d, o = p["domain"], p["optimizer"]
    d["size_mm"] = st.slider("Cube size (mm)", 2.0, 10.0, float(d["size_mm"]), 0.5)
    d["voxel_um"] = st.select_slider("Voxel (µm)", [100, 125, 150, 200], value=int(d["voxel_um"]))
    o["generations"] = st.slider("Generations", 1, 20, int(o["generations"]))
    o["elite"] = st.slider("Designs kept per generation", 2, 8, int(o["elite"]))
    o["seed"] = st.number_input("Random seed", 0, 10_000, int(o["seed"]))
    st.markdown('<div class="mx-label">Objective weights</div>', unsafe_allow_html=True)
    for k in OBJECTIVES:
        o["weights"][k] = st.slider(k.capitalize(), 0.0, 3.0, float(o["weights"][k]), 0.1)
    workers = st.slider("CPU workers", 1, 8, 3)

sb.download_button("Download these parameters (YAML)", yaml.safe_dump(p, sort_keys=False), "elm_params.yaml")

n_vox = int(round(p["domain"]["size_mm"] * 1000 / p["domain"]["voxel_um"]))
evals = p["optimizer"]["elite"] * (3 + 4 * p["optimizer"]["generations"])
c1, c2 = st.columns([1, 3])
go_btn = c1.button("Run agents", type="primary", width="stretch")
c2.markdown(f'<div class="mx-sub">{n_vox}³ voxels · about {evals} lattice evaluations · '
            f'rough time {evals * (n_vox / 40) ** 3 * 3.2 / max(workers, 1) / 60:.1f} min</div>', unsafe_allow_html=True)

if go_btn:
    bar = st.progress(0.0, text="Starting agents")
    res = run_in_subprocess(p, workers, lambda f, msg: bar.progress(min(f, 1.0), text=msg))
    bar.empty()
    st.session_state["res"], st.session_state["p"] = res, p

res = st.session_state.get("res")
if res is None:
    st.markdown('<div class="mx-log">Set parameters on the left, then run the agents. Each generation the Hydration, '
                'Swelling, Livability and Explorer agents each propose a new stochastic lattice from every lead design; '
                'the Printability agent repairs proposals; the coordinator keeps the best printable balance.</div>',
                unsafe_allow_html=True)
    st.stop()

p_run = st.session_state["p"]
best = res.best
m = best.metrics

# ---------------------------------------------------------------- spec row
cells = [("Uptake", f"{best.scores['uptake']:.2f}", f"{100*m['uptake_at_report']:.0f}% at {p_run['hydration']['report_minutes']} min"),
         ("Swelling", f"{best.scores['swelling']:.2f}", f"{m['swelling_mismatch_stress_MPa']:.2f} MPa mismatch"),
         ("Livability", f"{best.scores['livability']:.2f}", f"{100*m['viable_volume_fraction']:.0f}% fully viable"),
         ("Gel fraction", f"{m['gel_volume_fraction']:.2f}", f"{m['nodes']} nodes · {m['struts']} struts")]
cols = st.columns(5)
for col, (lab, val, sub) in zip(cols, cells):
    col.markdown(f'<div class="mx-cell"><div class="mx-label">{lab}</div><div class="mx-value">{val}</div>'
                 f'<div class="mx-sub">{sub}</div></div>', unsafe_allow_html=True)
dot = '<span class="mx-dot"></span>' if best.feasible else '<span class="mx-off"></span>'
cols[4].markdown(f'<div class="mx-cell"><div class="mx-label">Printable</div><div class="mx-value">{"YES" if best.feasible else "NO"}</div>'
                 f'<div class="mx-sub">{dot}largest pore {m["max_pore_um"]:.0f} µm</div></div>', unsafe_allow_html=True)
st.markdown('<div class="mx-rule"></div>', unsafe_allow_html=True)

tab_lat, tab_fields, tab_curves, tab_agents, tab_front, tab_export = st.tabs(
    ["LATTICE", "FIELDS", "CURVES", "AGENTS", "TRADE-OFFS", "EXPORT"])

with tab_lat:
    lat = best.lattice
    fig = go.Figure()
    r = lat.radii
    bins = np.quantile(r, np.linspace(0, 1, 6))
    for i in range(5):
        sel = (r >= bins[i]) & (r <= bins[i + 1]) if i == 4 else (r >= bins[i]) & (r < bins[i + 1])
        if not sel.any():
            continue
        e = lat.edges[sel]
        P = lat.nodes
        xs = np.column_stack([P[e[:, 0], 0], P[e[:, 1], 0], np.full(len(e), np.nan)]).ravel()
        ys = np.column_stack([P[e[:, 0], 1], P[e[:, 1], 1], np.full(len(e), np.nan)]).ravel()
        zs = np.column_stack([P[e[:, 0], 2], P[e[:, 1], 2], np.full(len(e), np.nan)]).ravel()
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines",
                                   line=dict(color=STRUT_COLORS[i], width=2 + 2.2 * i),
                                   name=f"r {bins[i]:.0f}–{bins[i+1]:.0f} µm", hoverinfo="skip"))
    fig.update_scenes(xaxis=dict(backgroundcolor=VOID, gridcolor="rgba(242,241,237,0.08)", title="x mm", color=BG),
                      yaxis=dict(backgroundcolor=VOID, gridcolor="rgba(242,241,237,0.08)", title="y mm", color=BG),
                      zaxis=dict(backgroundcolor=VOID, gridcolor="rgba(242,241,237,0.08)", title="z mm", color=BG),
                      aspectmode="cube", camera=dict(eye=dict(x=1.25, y=1.25, z=0.85)))
    st.plotly_chart(void_layout(fig, 640, "Winning lattice · struts banded by radius"), width="stretch", theme=None)
    g = best.genome
    rf = " ".join(f"{x:+.2f}" for x in g.radius_field)
    sf = " ".join(f"{x:+.2f}" for x in g.spacing_field)
    st.markdown(f'<div class="mx-sub">Genome · spacing {g.spacing_mm:.2f} mm (z-grade {g.spacing_grad_z:+.2f}) · radius '
                f'{g.radius_um:.0f} µm (z-grade {g.radius_grad_z:+.2f}, core-grade {g.radius_grad_core:+.2f}) · '
                f'skin {g.skin_mm:.2f} mm at x{g.skin_density:.2f} spacing · node bulbs x{g.node_bulb:.2f} · '
                f'vertical bias {g.aniso_z:.2f} · flow growth {g.flow_adapt:.2f} · connectivity {g.connectivity:.1f} · '
                f'jitter {g.jitter:.2f} · seed {g.seed} · from the {best.origin} agent<br>'
                f'Regional radius grading (8 octants) {rf}<br>Regional spacing grading {sf}</div>',
                unsafe_allow_html=True)

with tab_fields:
    F = best.fields
    n = F["livability"].shape[2]
    k = st.slider("Slice height (voxel layer)", 0, n - 1, n // 2)
    a, b, c = st.columns(3)
    for col, key, title, cs in [(c, "vapour_path_mm", "Vapour path to open air (mm)", [[0, RAMP[8]], [0.5, RAMP[6]], [1, RAMP[3]]]),
                                (a, "progress_report", f"Rewetting progress at {p_run['hydration']['report_minutes']} min", HOT_SCALE),
                                (b, "livability", "Livability (share of target time)", HOT_SCALE)]:
        arr = F[key][:, :, k].T.astype(float)
        if key == "progress_report":
            arr = np.where(best.gel[:, :, k].T, arr, np.nan)
        zmax = float(np.nanmax(arr)) if key == "vapour_path_mm" and np.isfinite(np.nanmax(arr)) else 1
        fig = go.Figure(go.Heatmap(z=arr, colorscale=cs, zmin=0, zmax=zmax, colorbar=dict(tickfont=dict(color=BG))))
        fig.update_yaxes(scaleanchor="x")
        col.plotly_chart(void_layout(fig, 460, title), width="stretch", theme=None)

with tab_curves:
    a, b = st.columns(2)
    cv = best.curves
    fig = go.Figure(go.Scatter(x=cv["uptake_t_min"], y=cv["uptake"], mode="lines", line=dict(color=RAMP[7], width=2)))
    fig.update_xaxes(title="minutes immersed"); fig.update_yaxes(title="fraction rewetted", range=[0, 1.02])
    a.plotly_chart(void_layout(fig, 420, "Uptake"), width="stretch", theme=None)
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
                                line=dict(color=c, width=2)) for k, c in zip(OBJECTIVES, [RAMP[1], RAMP[0], RAMP[7]])])
    fig.update_xaxes(title="generation", dtick=1); fig.update_yaxes(title="lead design score")
    b.plotly_chart(void_layout(fig, 300, "Lead design by generation"), width="stretch", theme=None)
    con = {k: v for k, v in res.contributions.items() if k != "Seed"}
    fig = go.Figure(go.Bar(x=list(con), y=list(con.values()), marker_color=RAMP[6]))
    fig.update_yaxes(title="proposals kept")
    b.plotly_chart(void_layout(fig, 280, "Which agents moved the design"), width="stretch", theme=None)

with tab_front:
    D = res.all_designs
    df = pd.DataFrame([{"uid": x.uid, "origin": x.origin, "gen": x.generation, "printable": x.feasible, **x.scores} for x in D])
    pf = {x.uid for x in res.pareto}
    df["front"] = df.uid.isin(pf)
    fig = go.Figure()
    for feas, sym, op in [(False, "x", 0.45), (True, "circle", 0.95)]:
        s = df[df.printable == feas]
        fig.add_trace(go.Scatter(x=s.uptake, y=s.livability, mode="markers", name="printable" if feas else "not printable",
                                 marker=dict(symbol=sym, size=9, opacity=op, color=s.swelling, colorscale=RAMP_SCALE,
                                             cmin=float(df.swelling.min()), cmax=float(df.swelling.max()), showscale=feas, colorbar=dict(title="swelling", tickfont=dict(color=BG))),
                                 text=s.origin, hovertemplate="#%{customdata} %{text}<br>uptake %{x:.2f}<br>livability %{y:.3f}",
                                 customdata=s.uid))
    w = df[df.uid == best.uid]
    fig.add_trace(go.Scatter(x=w.uptake, y=w.livability, mode="markers", name="winner",
                             marker=dict(symbol="circle-open", size=18, color=ACCENT, line=dict(width=2))))
    fig.update_xaxes(title="uptake score"); fig.update_yaxes(title="livability score")
    st.plotly_chart(void_layout(fig, 560, "Every evaluated lattice · uptake vs livability, colour = swelling"), width="stretch", theme=None)
    st.dataframe(df[df.front].sort_values("livability", ascending=False), width="stretch", hide_index=True)

with tab_export:
    vox = p_run["domain"]["voxel_um"]
    st.download_button("STL mesh of the winner", gel_to_stl(best.gel, vox), f"elm_lattice_{best.uid}.stl")
    st.download_button("Lattice graph (JSON: nodes, struts, radii)", json.dumps(best.lattice.to_json()), f"elm_lattice_{best.uid}.json")
    summary = {"genome": best.genome.as_dict(), "metrics": {k: v for k, v in m.items() if not k.startswith("_")},
               "scores": best.scores, "params": p_run, "log": res.log}
    st.download_button("Run summary (JSON)", json.dumps(summary, indent=2, default=float), f"elm_run_{best.uid}.json")
    st.markdown(f'<div class="mx-sub">The STL is built from the {vox} µm optimization voxels and smoothed; '
                'regenerate at print resolution before printing.</div>', unsafe_allow_html=True)
