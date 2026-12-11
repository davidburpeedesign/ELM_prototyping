"""Agents. Each one owns a piece of domain knowledge from the research and
proposes lattice changes in its own interest. The coordinator (optimizer.py)
evaluates every proposal and keeps the designs that balance all objectives.

These are rule-based numerical agents. An LLM-backed agent can be added later
by implementing the same two methods: `assess(design)` and `propose(...)`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage

from .lattice import BOUNDS, Genome, Lattice, generate, voxelize
from .params import Material
from .physics import simulate


@dataclass
class Design:
    genome: Genome
    origin: str
    generation: int
    metrics: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    feasible: bool = True
    lattice: Lattice | None = None
    gel: np.ndarray | None = None
    curves: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)
    uid: int = 0


def _nudge(g: Genome, rng, **rel) -> Genome:
    """Move genes by relative amounts (fraction of their range) plus a little noise."""
    vals = {}
    for k, d in rel.items():
        lo, hi = BOUNDS[k]
        vals[k] = getattr(g, k) + (d + rng.normal(0, 0.03)) * (hi - lo)
    return replace(g, **vals).clipped()


def _maybe_reseed(g: Genome, rng, p=0.5) -> Genome:
    return replace(g, seed=int(rng.integers(1, 2**31 - 1))) if rng.random() < p else g


# ---------------------------------------------------------------- evaluation
def evaluate(genome: Genome, p: dict, origin: str = "", generation: int = 0, keep: bool = False) -> Design:
    dom, pr = p["domain"], p["printer"]
    lat = generate(genome, dom["size_mm"], pr["min_strut_diameter_um"] / 2)
    gel = voxelize(lat, dom["voxel_um"])
    sim = simulate(gel, dom["voxel_um"], p, keep_fields=keep)
    m = dict(sim.metrics)
    m.update(PrintabilityAgent.measure(lat, gel, p))
    m["nodes"], m["struts"] = len(lat.nodes), len(lat.edges)
    m["_max_pore_limit"] = pr["max_wicking_pore_um"]
    m["_allow_MPa"] = p["hydration"]["allowable_swelling_stress_MPa"]
    d = Design(genome=genome, origin=origin, generation=generation, metrics=m, curves=sim.curves,
               fields=sim.fields if keep else {}, lattice=lat if keep else None, gel=gel if keep else None)
    d.feasible = PrintabilityAgent.is_feasible(m, p)
    d.scores = objective_scores(m, p)
    return d


def objective_scores(m: dict, p: dict) -> dict:
    """Absolute, interpretable objective scores in 0..1 (higher is better)."""
    if "error" in m:
        return {"uptake": 0.0, "swelling": 0.0, "livability": 0.0}
    mat = Material(p)
    w0 = mat.water_at_activity(p["hydration"]["initial_water_activity"])
    h = p["domain"]["voxel_um"] * 1e-6
    n = round(p["domain"]["size_mm"] / (p["domain"]["voxel_um"] / 1000))
    ref_mg = (mat.w_eq - w0) * 0.5 * n**3 * h**3 * 1000 * 1e6  # water a half-solid block would take up
    uptake = 0.7 * m["uptake_at_report"] + 0.3 * min(1.0, m["water_taken_up_mg"] / ref_mg)
    # share of the free swelling that is NOT fighting itself (uneven fronts cause stress)
    swelling = 1.0 - min(1.0, m["swelling_mismatch_ratio"])
    return {"uptake": float(uptake), "swelling": float(max(swelling, 0.0)), "livability": float(m["livability_score"])}


# ---------------------------------------------------------------- agents
class MaterialAgent:
    name = "Material"

    def __init__(self, p):
        self.mat = Material(p)

    def briefing(self, p) -> str:
        m = self.mat
        w0 = m.water_at_activity(p["hydration"]["initial_water_activity"])
        wg = m.water_at_activity(p["livability"]["aw_growth"])
        return (f"BSA-PEGDA: equilibrium water fraction {m.w_eq:.2f} (q={m.q}), as-printed polymer fraction "
                f"{m.phi_print:.2f}, D={m.D:.1e} m2/s. Rewetting starts at water fraction {w0:.2f}; "
                f"growth needs water fraction above {wg:.2f} (a_w {p['livability']['aw_growth']}).")

    def assess(self, d: Design) -> str:
        if not d.metrics.get("tier1_valid", True):
            return (f"Rewetting spans {d.metrics['start_linear_strain_pct']:+.1f}% to {d.metrics['final_linear_swelling_pct']:+.1f}% "
                    "linear strain vs as-printed: beyond the 5% tier-1 range, so treat swelling numbers as relative only.")
        return f"Swelling vs as-printed {d.metrics['final_linear_swelling_pct']:+.1f}% linear: inside tier-1 range."


class HydrationAgent:
    name = "Hydration"
    objective = "uptake"

    def assess(self, d: Design) -> str:
        m = d.metrics
        return (f"{100*m['uptake_at_report']:.0f}% rewetted by the report time, t90 {m['t90_min']:.0f} min, "
                f"front {m['penetration_mm']:.2f} mm deep, {m['water_taken_up_mg']:.1f} mg taken up.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        if d.metrics["uptake_at_report"] < 0.9:      # slow: thinner struts, more surface
            g = _nudge(g, rng, radius_um=-0.08, spacing_mm=-0.05)
        else:                                          # fast already: take up more water
            g = _nudge(g, rng, radius_um=+0.04, connectivity=+0.08)
        return _maybe_reseed(g, rng)


class SwellingAgent:
    name = "Swelling"
    objective = "swelling"

    def assess(self, d: Design) -> str:
        m = d.metrics
        flag = " ABOVE allowable" if m["swelling_mismatch_stress_MPa"] > 0 and m["swelling_mismatch_stress_MPa"] > m.get("_allow_MPa", 1e9) else ""
        return (f"Uneven swelling peaks at {100*m['swelling_mismatch_ratio']:.0f}% of the free swelling, "
                f"stress proxy {m['swelling_mismatch_stress_MPa']:.3f} MPa{flag}.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        # uneven swelling comes from thick sections and strong thickness gradients
        return _maybe_reseed(_nudge(g, rng, radius_um=-0.05,
                                    radius_grad_z=-0.3 * np.sign(g.radius_grad_z) * min(1, abs(g.radius_grad_z) * 3),
                                    radius_grad_core=-0.3 * np.sign(g.radius_grad_core) * min(1, abs(g.radius_grad_core) * 3)), rng)


class LivabilityAgent:
    name = "Livability"
    objective = "livability"

    def __init__(self, p):
        self.p = p

    def assess(self, d: Design) -> str:
        m = d.metrics
        o2 = " with oxygen limit" if self.p["livability"].get("oxygen_limit") else ""
        return (f"Livability score {m['livability_score']:.3f}{o2}; {100*m['viable_volume_fraction']:.1f}% of gel stays "
                f"above a_w {self.p['livability']['aw_growth']} for the full target.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        if self.p["livability"].get("oxygen_limit"):
            # oxygen-limited: water reservoirs in the core, thin aerobic struts at the skin
            g = _nudge(g, rng, radius_grad_core=+0.08, spacing_mm=-0.04)
        else:
            # drying-limited: thicker, denser core holds water longer
            g = _nudge(g, rng, radius_um=+0.07, radius_grad_core=+0.08, spacing_grad_z=+0.05)
        return _maybe_reseed(g, rng)


class ExplorerAgent:
    """Stochastic exploration: random gene jumps and fresh random seeds."""
    name = "Explorer"

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        keys = rng.choice(list(BOUNDS), size=2, replace=False)
        return _maybe_reseed(_nudge(g, rng, **{k: rng.normal(0, 0.15) for k in keys}), rng, p=1.0)


class PrintabilityAgent:
    name = "Printability"

    @staticmethod
    def measure(lat: Lattice, gel: np.ndarray, p: dict) -> dict:
        """Voxel-level print checks: open space too narrow to drain uncured resin,
        resin trapped in sealed voids, disconnected gel, and over-size pores."""
        pr, dom = p["printer"], p["domain"]
        vox = dom["voxel_um"]
        void = ~gel
        # narrow void: space removed by an opening with a ball of the minimum gap
        r = max(1, int(round(pr["min_gap_um"] / 2 / vox)))
        ball = ndimage.generate_binary_structure(3, 1)
        ball = ndimage.iterate_structure(ball, r) if r > 1 else ball
        opened = ndimage.binary_opening(np.pad(void, r + 1, constant_values=True), ball)[r+1:-r-1, r+1:-r-1, r+1:-r-1]
        narrow = float((void & ~opened).sum() / max(void.sum(), 1))
        # sealed voids: void components that never reach the outside of the block
        vlab, vn = ndimage.label(void)
        border = np.unique(np.concatenate([vlab[0].ravel(), vlab[-1].ravel(), vlab[:, 0].ravel(),
                                           vlab[:, -1].ravel(), vlab[:, :, 0].ravel(), vlab[:, :, -1].ravel()]))
        sealed = float(np.isin(vlab, border, invert=True)[void].mean()) if vn else 0.0
        lab, n = ndimage.label(gel)
        largest = np.bincount(lab.ravel())[1:].max() / max(gel.sum(), 1) if n else 0.0
        pore = 2 * ndimage.distance_transform_edt(np.pad(void, 1, constant_values=False))[1:-1, 1:-1, 1:-1]
        return {"narrow_void_fraction": narrow, "sealed_void_fraction": sealed,
                "connected_fraction": float(largest), "max_pore_um": float(pore.max() * vox),
                "min_strut_diameter_um": float(2 * lat.radii.min())}

    @staticmethod
    def is_feasible(m: dict, p: dict) -> bool:
        pr = p["printer"]
        return (m.get("narrow_void_fraction", 1) <= 0.15 and m.get("sealed_void_fraction", 1) <= 0.005
                and m.get("connected_fraction", 0) >= 0.98
                and m.get("max_pore_um", 1e9) <= pr["max_wicking_pore_um"] * 1.05
                and m.get("min_strut_diameter_um", 0) >= pr["min_strut_diameter_um"] - 1e-6)

    def assess(self, d: Design, p: dict) -> str:
        m = d.metrics
        return (f"{'Printable' if d.feasible else 'NOT printable'}: {100*m['narrow_void_fraction']:.1f}% of open space "
                f"narrower than {p['printer']['min_gap_um']:.0f} um, {100*m['sealed_void_fraction']:.2f}% sealed, "
                f"largest pore {m['max_pore_um']:.0f} um, {100*m['connected_fraction']:.1f}% connected.")

    def repair(self, g: Genome, d: Design | None, rng) -> Genome:
        if d is None:
            return g.clipped()
        m = d.metrics
        if m.get("max_pore_um", 0) > d_max(d):
            g = _nudge(g, rng, spacing_mm=-0.06, radius_um=+0.03)
        if m.get("narrow_void_fraction", 0) > 0.15 or m.get("sealed_void_fraction", 0) > 0.005:
            g = _nudge(g, rng, jitter=-0.1, spacing_mm=+0.03)
        if m.get("connected_fraction", 1) < 0.98:
            g = _nudge(g, rng, connectivity=+0.15)
        return g.clipped()


def d_max(d: Design) -> float:
    return d.metrics.get("_max_pore_limit", 1000.0)
