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

from .lattice import BOUNDS, FIELD_BOUNDS, N_REGIONS, Genome, Lattice, generate, voxelize
from .params import Material, hydration_sources, organism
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


# Mutation size multiplier. The coordinator raises it when the search stalls
# and lowers it again after an improvement (simple step-size adaptation).
HEAT = {"value": 1.0}


def _nudge(g: Genome, rng, **rel) -> Genome:
    """Move genes by relative amounts (fraction of their range) plus a little noise."""
    vals = {}
    h = HEAT["value"]
    for k, d in rel.items():
        lo, hi = BOUNDS[k]
        vals[k] = getattr(g, k) + (h * d + rng.normal(0, 0.03 * h)) * (hi - lo)
    return replace(g, **vals).clipped()


def _nudge_field(g: Genome, name: str, deltas, rng) -> Genome:
    """Move per-region grading coefficients (one per octant)."""
    lo, hi = FIELD_BOUNDS[name]
    h = HEAT["value"]
    cur = np.asarray(getattr(g, name), float)
    new = cur + (h * np.asarray(deltas, float) + rng.normal(0, 0.02 * h, N_REGIONS)) * (hi - lo)
    return replace(g, **{name: tuple(new)}).clipped()


def _worst_regions(values, k=2, low=True):
    v = np.asarray(values, float)
    order = np.argsort(v if low else -v)
    mask = np.zeros(N_REGIONS)
    mask[order[:k]] = 1.0
    return mask


def _maybe_reseed(g: Genome, rng, p=0.5) -> Genome:
    return replace(g, seed=int(rng.integers(1, 2**31 - 1))) if rng.random() < p else g


# ---------------------------------------------------------------- evaluation
def evaluate(genome: Genome, p: dict, origin: str = "", generation: int = 0, keep: bool = False) -> Design:
    dom, pr = p["domain"], p["printer"]
    lat = generate(genome, dom["size_mm"], pr["min_strut_diameter_um"] / 2, sources=hydration_sources(p))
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
        return {k: 0.0 for k in ("hydration", "nutrient", "livability", "growth", "swelling")}
    # hydration: how fast the sources rewet the part, and how wet it stays while the air dries it
    hydration = 0.3 * m["uptake_at_report"] + 0.7 * m["hydration_retained"]
    # growth volume: gel that stays wet, fed and oxygenated; half the block is treated as full marks
    growth = min(1.0, m["growth_volume_fraction"] / 0.5)
    # share of the free swelling that is NOT fighting itself (uneven fronts cause stress)
    swelling = 1.0 - min(1.0, m["swelling_mismatch_ratio"])
    return {"hydration": float(hydration), "nutrient": float(m["nutrient_delivered_fraction"]),
            "livability": float(m["livability_score"]), "growth": float(growth),
            "swelling": float(max(swelling, 0.0))}


def _demand(g: Genome, need, rng, gain=0.25) -> Genome:
    """Stigmergy: write where the colony needs water or food into the demand field
    that steers the space-colonization channels, and switch channels on."""
    need = np.asarray(need, float)
    need = (need - need.min()) / (np.ptp(need) + 1e-9)
    g = _nudge_field(g, "demand_field", gain * (need - 0.5), rng)
    if g.sc_strength < 0.15 or rng.random() < 0.5:
        g = _nudge(g, rng, sc_strength=+0.12)
    return g


# ---------------------------------------------------------------- agents
class MaterialAgent:
    """Briefs the others on the hydrogel and the organism living in it."""
    name = "Material"

    def __init__(self, p):
        self.mat = Material(p)
        self.org = organism(p)

    def briefing(self, p) -> str:
        m, o = self.mat, self.org
        w0 = m.water_at_activity(p["hydration"]["initial_water_activity"])
        wg = m.water_at_activity(o["aw_growth"])
        nut = p.get("nutrient", {})
        q = float(o["uptake_mol_per_cell_s"]) * float(o["cell_loading_per_mL"]) * 1e6
        reach = (np.sqrt(2 * float(nut.get("D_m2_s", 3e-10)) * float(nut.get("C0_mol_m3", 5)) / q) * 1000
                 if q > 0 else float("inf"))
        src = p["hydration"].get("sources", {})
        return (f"BSA-PEGDA: equilibrium water fraction {m.w_eq:.2f} (q={m.q}), as-printed polymer fraction "
                f"{m.phi_print:.2f}, D={m.D:.1e} m2/s. {o['name']}: grows above a_w {o['aw_growth']} "
                f"(water fraction {wg:.2f}, rewetting starts at {w0:.2f}), {o['oxygen']}, "
                f"{float(o['cell_loading_per_mL']):.0e} cells/mL. Nutrient reaches about "
                f"{reach:.2f} mm into gel before the cells eat it. Water comes from "
                f"{src.get('count', 0)} point sources on the base"
                f"{' and wicks through fine pores' if src.get('wicking', True) else ''}.")

    def assess(self, d: Design) -> str:
        if not d.metrics.get("tier1_valid", True):
            return (f"Rewetting spans {d.metrics['start_linear_strain_pct']:+.1f}% to {d.metrics['final_linear_swelling_pct']:+.1f}% "
                    "linear strain vs as-printed: beyond the 5% tier-1 range, so treat swelling numbers as relative only.")
        return f"Swelling vs as-printed {d.metrics['final_linear_swelling_pct']:+.1f}% linear: inside tier-1 range."


class HydrationAgent:
    """Gets water from the point sources into, and kept in, the gel."""
    name = "Hydration"
    objective = "hydration"

    def assess(self, d: Design) -> str:
        m = d.metrics
        return (f"{100*m['uptake_at_report']:.0f}% rewetted by the report time; {100*m['wicked_pore_fraction']:.0f}% of "
                f"pores wick from the sources; gel holds {100*m['hydration_retained']:.0f}% of its water on average "
                f"while drying.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        m = d.metrics
        dry = 1 - np.asarray(m["_oct_uptake"])
        choice = rng.integers(4)
        if m["wicked_pore_fraction"] < 0.4 or choice == 0:
            # pores too big to wick: tighten spacing where water does not arrive
            g = _nudge_field(g, "spacing_field", -0.12 * _worst_regions(m["_oct_uptake"], k=3), rng)
            g = _nudge(g, rng, aniso_z=+0.05)
        elif choice == 1:
            # route capillary channels from the sources to the driest regions
            g = _demand(g, 1 - np.asarray(m["_oct_live"]), rng)
        elif choice == 2:
            # Physarum: thicken the struts that carry water away from the sources
            g = _nudge(g, rng, flow_adapt=+0.12)
        else:
            # wider channel bores carry water further (Poiseuille)
            g = _nudge(g, rng, sc_radius_um=+0.12, sc_pipe_exp=-0.1)
        return _maybe_reseed(g, rng)


class NutrientAgent:
    """Keeps every cell within reach of the medium. Cells eat the nutrient as it
    diffuses in, so thick gel starves at its core."""
    name = "Nutrient"
    objective = "nutrient"

    def __init__(self, p):
        self.p = p

    def assess(self, d: Design) -> str:
        m = d.metrics
        return f"{100*m['nutrient_delivered_fraction']:.0f}% of gel gets nutrient above the half-saturation level."

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        m = d.metrics
        starved = _worst_regions(m["_oct_nutrient"], k=3)
        if m["nutrient_delivered_fraction"] < 0.95:
            # starving cores: thinner struts there, more of them
            g = _nudge_field(g, "radius_field", -0.12 * starved, rng)
            g = _nudge_field(g, "spacing_field", -0.08 * starved, rng)
            g = _nudge(g, rng, node_bulb=-0.06)
        if rng.random() < 0.5:
            g = _demand(g, 1 - np.asarray(m["_oct_nutrient"]) + 0.5 * (1 - np.asarray(m["_oct_live"])), rng)
        return _maybe_reseed(g, rng)


class SwellingAgent:
    name = "Swelling"
    objective = "swelling"

    def assess(self, d: Design) -> str:
        m = d.metrics
        flag = " ABOVE allowable" if m["swelling_mismatch_stress_MPa"] > m.get("_allow_MPa", 1e9) else ""
        return (f"Uneven swelling peaks at {100*m['swelling_mismatch_ratio']:.0f}% of the free swelling, "
                f"stress proxy {m['swelling_mismatch_stress_MPa']:.3f} MPa{flag}.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        # uneven swelling comes from thick-thin contrast: smooth the grading fields
        # toward their mean and soften the global gradients and node bulbs
        rf = np.asarray(g.radius_field); sf = np.asarray(g.spacing_field)
        g = _nudge_field(g, "radius_field", -0.5 * (rf - rf.mean()), rng)
        g = _nudge_field(g, "spacing_field", -0.5 * (sf - sf.mean()), rng)
        g = _nudge(g, rng, radius_um=-0.03, node_bulb=-0.05,
                   radius_grad_z=-0.3 * np.sign(g.radius_grad_z) * min(1, abs(g.radius_grad_z) * 3),
                   radius_grad_core=-0.3 * np.sign(g.radius_grad_core) * min(1, abs(g.radius_grad_core) * 3))
        return _maybe_reseed(g, rng)


class LivabilityAgent:
    """Keeps the gel above the organism's growth water activity for the target time."""
    name = "Livability"
    objective = "livability"

    def __init__(self, p):
        self.p = p
        self.org = organism(p)

    def assess(self, d: Design) -> str:
        m = d.metrics
        o2 = " with oxygen limit" if (self.p["livability"].get("oxygen_limit") or self.org["oxygen"] == "aerobic") else ""
        return (f"Livability score {m['livability_score']:.3f}{o2}; {100*m['viable_volume_fraction']:.1f}% of gel stays "
                f"above a_w {self.org['aw_growth']} for the full target.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        m = d.metrics
        dry = _worst_regions(m["_oct_live"], k=3, low=True)
        if self.p["livability"].get("oxygen_limit") or self.org["oxygen"] == "aerobic":
            # oxygen-limited: keep struts thin, shelter the interior with a denser skin
            g = _nudge_field(g, "spacing_field", -0.10 * dry, rng)
            g = _nudge(g, rng, skin_mm=+0.06, skin_density=-0.06)
            return _maybe_reseed(g, rng)
        choice = rng.integers(4)
        if choice == 0:
            # feed the dry regions directly with capillary channels
            g = _demand(g, 1 - np.asarray(m["_oct_live"]), rng, gain=0.35)
        elif choice == 1:
            # slow evaporation: denser skin lengthens the vapour path
            g = _nudge(g, rng, skin_mm=+0.08, skin_density=-0.08)
        elif choice == 2:
            # tighter pores in dry regions so the medium wicks there
            g = _nudge_field(g, "spacing_field", -0.10 * dry, rng)
        else:
            g = _nudge(g, rng, node_bulb=+0.10)
        return _maybe_reseed(g, rng)


class GrowthAgent:
    """Wants room for the colony: more gel volume, as long as it stays wet and fed."""
    name = "Growth"
    objective = "growth"

    def assess(self, d: Design) -> str:
        m = d.metrics
        return (f"Growth volume {m['growth_volume_mm3']:.1f} mm3 ({100*m['growth_volume_fraction']:.0f}% of the block) "
                f"out of {100*m['gel_volume_fraction']:.0f}% gel.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        m = d.metrics
        gel = np.asarray(m["_oct_gel"]); grow = np.asarray(m["_oct_growth"])
        vol = max(gel.mean(), 1e-6)
        live = np.asarray(m["_oct_live"])
        # add gel where it would live (wet, fed) but is sparse; trim it where it dies
        add = (live > np.median(live)) & (gel < np.median(gel))
        cut = live < 0.3
        g = _nudge_field(g, "radius_field", 0.10 * add - 0.08 * cut, rng)
        if m["growth_volume_fraction"] > 0.8 * m["gel_volume_fraction"]:
            # nearly all gel is alive: grow the colony's home
            g = _nudge(g, rng, radius_um=+0.05, spacing_mm=-0.03)
        else:
            g = _nudge(g, rng, spacing_mm=+0.02)
        del vol, grow
        return _maybe_reseed(g, rng)


class ExplorerAgent:
    """Stochastic exploration: random gene jumps, random regional grading, fresh seeds."""
    name = "Explorer"

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        keys = rng.choice(list(BOUNDS), size=2, replace=False)
        g = _nudge(g, rng, **{k: rng.normal(0, 0.15) for k in keys})
        if rng.random() < 0.5:
            g = _nudge_field(g, str(rng.choice(list(FIELD_BOUNDS))), rng.normal(0, 0.15, N_REGIONS), rng)
        return _maybe_reseed(g, rng, p=1.0)


class BreederAgent:
    """Crossover: mixes the genes of two lead designs, region by region."""
    name = "Breeder"

    def cross(self, a: Genome, b: Genome, rng) -> Genome:
        vals = {k: (getattr(a, k) if rng.random() < 0.5 else getattr(b, k)) for k in BOUNDS}
        for k in FIELD_BOUNDS:
            take = rng.random(N_REGIONS) < 0.5
            vals[k] = tuple(np.where(take, getattr(a, k), getattr(b, k)))
        vals["seed"] = int(rng.integers(1, 2**31 - 1))
        return replace(a, **vals).clipped()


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
                "min_strut_diameter_um": float(2 * lat.radii[(lat.kind == 0) if lat.kind is not None else slice(None)].min())}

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
            # too-tight space: loosen the skin first, then the whole lattice
            if g.skin_mm > 0.05 and g.skin_density < 0.9:
                g = _nudge(g, rng, skin_density=+0.10)
            else:
                g = _nudge(g, rng, jitter=-0.1, spacing_mm=+0.03)
        if m.get("connected_fraction", 1) < 0.98:
            g = _nudge(g, rng, connectivity=+0.15)
        return g.clipped()


def d_max(d: Design) -> float:
    return d.metrics.get("_max_pore_limit", 1000.0)
