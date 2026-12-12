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
from .grown import grow, grown_metrics, scaffold_genome
from .params import Material, aggregating, grown_geometry, hydration_sources, organism
from .physics import simulate, wetting_masks

OBJECTIVES_TOP_DOWN = ("hydration", "nutrient", "livability", "growth", "swelling")
OBJECTIVES_AGGREGATING = OBJECTIVES_TOP_DOWN + ("colonisation", "bridging")
OBJECTIVES_GROWN = OBJECTIVES_TOP_DOWN + ("yield",)


def objective_names(p: dict) -> tuple[str, ...]:
    """The objective set for the material and geometry modes in use."""
    if grown_geometry(p):
        return OBJECTIVES_GROWN
    return OBJECTIVES_AGGREGATING if aggregating(p) else OBJECTIVES_TOP_DOWN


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
    scaffold: np.ndarray | None = None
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


def _worst_regions(values, k=2, low=True):  # noqa: unused helper kept for LLM agents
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
    vox, min_r = dom["voxel_um"], pr["min_strut_diameter_um"] / 2
    grown_fields = {}
    if grown_geometry(p):
        # the printed part is a sparse feeding scaffold; the organism grows the rest
        lat = generate(scaffold_genome(genome, min_r), dom["size_mm"], min_r,
                       sources=hydration_sources(p), max_pore_um=pr["max_wicking_pore_um"])
        scaffold = voxelize(lat, vox)
        pads, _, _ = wetting_masks(scaffold, vox, p)
        gel, matrix, grown_fields = grow(scaffold, pads, vox, p, genome)
    else:
        lat = generate(genome, dom["size_mm"], min_r, sources=hydration_sources(p),
                       max_pore_um=pr["max_wicking_pore_um"])
        gel = scaffold = voxelize(lat, vox)
        matrix = None
    sim = simulate(gel, vox, p, keep_fields=keep)
    m = dict(sim.metrics)
    # printability is a property of the printed part alone
    m.update(PrintabilityAgent.measure(lat, scaffold, p))
    if matrix is not None:
        from .aggregation import aerobic_depth_mm
        m.update(grown_metrics(scaffold, matrix, gel, grown_fields["grown_supply"], vox,
                               aerobic_mm=aerobic_depth_mm(p)))
    m["nodes"], m["struts"] = len(lat.nodes), len(lat.edges)
    m["_max_pore_limit"] = pr["max_wicking_pore_um"]
    m["_allow_MPa"] = p["hydration"]["allowable_swelling_stress_MPa"]
    fields = dict(sim.fields) if keep else {}
    if keep and matrix is not None:
        fields["grown_matrix"] = matrix
        fields.update(grown_fields)
    d = Design(genome=genome, origin=origin, generation=generation, metrics=m, curves=sim.curves,
               fields=fields, lattice=lat if keep else None, gel=gel if keep else None,
               scaffold=scaffold if keep else None)
    d.feasible = PrintabilityAgent.is_feasible(m, p)
    d.scores = objective_scores(m, p)
    return d


def objective_scores(m: dict, p: dict) -> dict:
    """Absolute, interpretable objective scores in 0..1 (higher is better)."""
    if "error" in m:
        return {k: 0.0 for k in objective_names(p)}
    # hydration: how fast the sources rewet the part, and how wet it stays while the air dries it
    hydration = 0.3 * m["uptake_at_report"] + 0.7 * m["hydration_retained"]
    # growth volume: gel that stays wet, fed and oxygenated; half the block is treated as full marks
    growth = min(1.0, m["growth_volume_fraction"] / 0.5)
    # share of the free swelling that is NOT fighting itself (uneven fronts cause stress)
    swelling = 1.0 - min(1.0, m["swelling_mismatch_ratio"])
    scores = {"hydration": float(hydration), "nutrient": float(m["nutrient_delivered_fraction"]),
              "livability": float(m["livability_score"]), "growth": float(growth),
              "swelling": float(max(swelling, 0.0))}
    if grown_geometry(p):
        target = float(p.get("aggregation", {}).get("grown", {}).get("yield_target", 0.25))
        # matrix the organism built that can still breathe, not matrix for its own sake
        scores["yield"] = float(min(1.0, m.get("grown_live_fraction", 0.0) / max(target, 1e-9)))
    elif aggregating(p):
        # how much of the pore space the matrix reaches, discounted when there is
        # barely any pore space to reach (a solid block with one wet pore must
        # not score full marks), and how much of the bridgeable gap it closes
        floor = float(p.get("aggregation", {}).get("min_pore_fraction", 0.2))
        room = min(1.0, (1.0 - float(m.get("gel_volume_fraction", 1.0))) / max(floor, 1e-9))
        scores["colonisation"] = float(m.get("colonisation_reach", 0.0) * room)
        scores["bridging"] = float(m.get("bridging_fraction", 0.0))
    return scores


def _need(g: Genome, d: Design, key: str, rng, mix=0.5) -> Genome:
    """Stigmergy: blend a simulated need map (1 mm cells) into the genome so the
    next growth sends attractors, and so branches, where they are needed.
    Also nudges the coarse per-region demand field the same way."""
    m = d.metrics
    new = np.asarray(m[key], float)
    if np.ptp(new) > 1e-9:
        new = (new - new.min()) / np.ptp(new)
    shape = tuple(m["_need_shape"])
    old = np.asarray(g.need_map, float) if g.need_map and tuple(g.need_shape) == shape else new
    blended = (1 - mix) * old + mix * new
    reg = _regional(new, shape)
    g = replace(g, need_map=tuple(np.round(blended, 3)), need_shape=shape)
    g = _nudge_field(g, "demand_field", 0.3 * (reg - reg.mean()), rng)
    return _nudge(g, rng, need_gain=+0.12)


def _regional(v, shape):
    M = np.asarray(v, float).reshape(shape)
    out = []
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                sl = tuple(slice(0, n // 2) if b == 0 else slice(n // 2, n) for n, b in zip(shape, (i, j, k)))
                part = M[sl]
                out.append(float(part.mean()) if part.size else 0.0)
    return np.asarray(out)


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
        g = _need(g, d, "_need_dry", rng)        # grow toward the gel that dries out
        choice = rng.integers(4)
        if m["wicked_pore_fraction"] < 0.4 or choice == 0:
            # pores too open to wick: denser growth and more fusions
            g = _nudge(g, rng, attractor_density=+0.08, link_mm=+0.06)
        elif choice == 1:
            g = _nudge(g, rng, hollow_trunks=+0.10)   # hollow capillary trunks from the sources
        elif choice == 2:
            g = _nudge(g, rng, flow_adapt=+0.12)      # Physarum: thicken what carries water
        else:
            g = _nudge(g, rng, tropism=+0.08)         # climb: vertical wicking paths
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
        g = _need(g, d, "_need_starved", rng)
        if m["nutrient_delivered_fraction"] < 0.95:
            # starving cores: thinner trunks and twigs, smaller bulbs
            g = _nudge(g, rng, radius_cap_um=-0.08, tip_radius_um=-0.06, pipe_exp=+0.08, node_bulb=-0.06)
        else:
            g = _nudge(g, rng, hollow_trunks=+0.06, link_mm=+0.04)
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
        # uneven swelling comes from thick-thin contrast: even out the radii
        g = _nudge(g, rng, pipe_exp=+0.10, radius_cap_um=-0.08, node_bulb=-0.06, flow_adapt=-0.10)
        dem = np.asarray(g.demand_field)
        g = _nudge_field(g, "demand_field", -0.4 * (dem - dem.mean()), rng)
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
        g = _need(g, d, "_need_dead", rng, mix=0.6)
        if self.p["livability"].get("oxygen_limit") or self.org["oxygen"] == "aerobic":
            # oxygen-limited: thin, open growth
            g = _nudge(g, rng, tip_radius_um=-0.06, radius_cap_um=-0.06, node_bulb=-0.05)
            return _maybe_reseed(g, rng)
        choice = rng.integers(3)
        if choice == 0:
            g = _nudge(g, rng, link_mm=+0.08, link_per_node=+0.08)   # more loops = more water paths
        elif choice == 1:
            g = _nudge(g, rng, node_bulb=+0.10)                       # water-holding joints
        else:
            g = _nudge(g, rng, height_bias=-0.10)                     # keep material near the sources
        return _maybe_reseed(g, rng)


class GrowthAgent:
    """Wants room for the colony: more gel, placed where it would stay wet and fed."""
    name = "Growth"
    objective = "growth"

    def assess(self, d: Design) -> str:
        m = d.metrics
        return (f"Growth volume {m['growth_volume_mm3']:.1f} mm3 ({100*m['growth_volume_fraction']:.0f}% of the block) "
                f"out of {100*m['gel_volume_fraction']:.0f}% gel.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        m = d.metrics
        g = _need(g, d, "_need_room", rng)       # open space where gel would live
        if m["growth_volume_fraction"] > 0.8 * m["gel_volume_fraction"]:
            # nearly all gel is alive: grow the colony's home
            g = _nudge(g, rng, attractor_density=+0.08, tip_radius_um=+0.05, kill_mm=-0.04)
        else:
            g = _nudge(g, rng, attractor_density=-0.04)
        return _maybe_reseed(g, rng)


def aggregation_guardrails_ok(m: dict, p: dict) -> bool:
    """Guardrails for the self-aggregating mode. Dead core is the one that also
    applies top-down, because gel deeper than the aerobic depth cannot breathe
    whoever built the matrix; it is checked in both modes."""
    a = p.get("aggregation", {})
    if m.get("dead_core_fraction", 0.0) > float(a.get("max_dead_core_fraction", 1.0)):
        return False
    if not aggregating(p):
        return True
    return (m.get("pore_closure_fraction", 0.0) <= float(a.get("max_pore_closure", 1.0))
            and m.get("self_choking_ratio", 1.0) >= float(a.get("min_self_choking_ratio", 0.0)))


class AggregationAgent:
    """Wants the matrix to reach and bridge the pore space: open, shallow gel
    near the feeding sources, with gaps narrow enough to close."""
    name = "Aggregation"
    objective = "colonisation"

    def __init__(self, p):
        self.p = p

    def assess(self, d: Design) -> str:
        m = d.metrics
        return (f"Matrix reaches {100*m.get('colonisation_reach', 0):.0f}% of the pore space and bridges "
                f"{100*m.get('bridging_fraction', 0):.0f}% of the closable gaps; {100*m.get('pore_closure_fraction', 0):.0f}% "
                f"of pore volume filled, supply down to {100*m.get('self_choking_ratio', 1):.0f}% of its start, "
                f"{100*m.get('dead_core_fraction', 0):.0f}% of gel deeper than {m.get('aerobic_depth_mm', 1):.2f} mm.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        m = d.metrics
        a = self.p.get("aggregation", {})
        # stigmergy: pull the next growth toward the pore the matrix never
        # reached, and push material out of the pore that has medium but no air
        if "_need_unreached" in m:
            g = _need(g, d, "_need_unreached", rng, mix=0.6)
            suff = _regional(np.asarray(m["_need_suffocated"], float), tuple(m["_need_shape"]))
            g = _nudge_field(g, "demand_field", -0.5 * suff, rng)
        if m.get("dead_core_fraction", 0) > 0.5 * float(a.get("max_dead_core_fraction", 1.0)):
            # thick gel cannot breathe: thinner struts and smaller joints
            g = _nudge(g, rng, radius_cap_um=-0.09, tip_radius_um=-0.07, node_bulb=-0.07)
        elif m.get("limited_by_medium_fraction", 0) > m.get("limited_by_oxygen_fraction", 0):
            # the matrix is starved of medium, not air: wick further in
            g = _nudge(g, rng, attractor_density=+0.07, link_mm=+0.05)
        elif m.get("bridging_fraction", 0) < 0.5:
            # gaps too wide to close: pack the growth a little tighter
            g = _nudge(g, rng, attractor_density=+0.06, kill_mm=-0.05, link_per_node=+0.06)
        else:
            # room to spread without filling up
            g = _nudge(g, rng, kill_mm=+0.05, hollow_trunks=+0.06)
        return _maybe_reseed(g, rng)


class GrownFormAgent:
    """Owns the grown geometry: how sparse the printed scaffold is, and how the
    front advances. It trades yield against the dead core, because growing more
    matrix than the structure can ventilate is the easy way to score badly."""
    name = "Grown form"
    objective = "yield"

    def __init__(self, p):
        self.p = p

    def assess(self, d: Design) -> str:
        m = d.metrics
        return (f"Printed scaffold {100*m.get('scaffold_volume_fraction', 0):.0f}% of the block, grown matrix "
                f"{100*m.get('grown_volume_fraction', 0):.0f}% ({100*m.get('grown_share_of_solid', 0):.0f}% of the solid), "
                f"of which {100*m.get('grown_live_fraction', 0):.0f}% of the block still breathes; surface "
                f"{m.get('grown_specific_surface_mm2_per_mm3', 0):.1f} mm2/mm3, medium reaches the last voxel at "
                f"{m.get('grown_min_supply', 0):.2f} of source strength.")

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        m = d.metrics
        a = self.p.get("aggregation", {})
        dead = m.get("dead_core_fraction", 0.0)
        if dead > 0.5 * float(a.get("max_dead_core_fraction", 1.0)):
            # growing itself shut: fewer layers, a sparser scaffold, sharper oxygen following
            g = _nudge(g, rng, grow_steps=-0.10, scaffold_density=-0.08, grow_oxygen_exp=+0.10)
        elif m.get("grown_min_supply", 1.0) < 0.1:
            # the far matrix is barely fed: wick further, or stop reaching so far
            g = _nudge(g, rng, grow_supply_mm=+0.12, grow_steps=-0.05)
        elif m.get("grown_live_fraction", 0.0) < float(a.get("grown", {}).get("yield_target", 0.35)):
            # room to build more and still breathe
            g = _nudge(g, rng, grow_steps=+0.10, grow_fraction=+0.06)
        else:
            g = _nudge(g, rng, grow_noise=+0.10, grow_oxygen_exp=rng.normal(0, 0.12))
        g = _need(g, d, "_need_dead", rng, mix=0.5)
        return _maybe_reseed(g, rng)


class ExplorerAgent:
    """Stochastic exploration: random gene jumps, a random demand field, fresh seeds."""
    name = "Explorer"

    def propose(self, g: Genome, d: Design, rng) -> Genome:
        keys = rng.choice(list(BOUNDS), size=3, replace=False)
        g = _nudge(g, rng, **{k: rng.normal(0, 0.15) for k in keys})
        if rng.random() < 0.5:
            g = _nudge_field(g, "demand_field", rng.normal(0, 0.2, N_REGIONS), rng)
        return _maybe_reseed(g, rng, p=1.0)


class BreederAgent:
    """Crossover: mixes the genes of two lead designs, region by region."""
    name = "Breeder"

    def cross(self, a: Genome, b: Genome, rng) -> Genome:
        vals = {k: (getattr(a, k) if rng.random() < 0.5 else getattr(b, k)) for k in BOUNDS}
        for k in FIELD_BOUNDS:
            take = rng.random(N_REGIONS) < 0.5
            vals[k] = tuple(np.where(take, getattr(a, k), getattr(b, k)))
        if a.need_map and b.need_map and tuple(a.need_shape) == tuple(b.need_shape):
            t = rng.random()
            vals["need_map"] = tuple(np.round(t * np.asarray(a.need_map) + (1 - t) * np.asarray(b.need_map), 3))
            vals["need_shape"] = a.need_shape
        else:
            src = a if a.need_map else b
            vals["need_map"], vals["need_shape"] = src.need_map, src.need_shape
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
                and m.get("min_strut_diameter_um", 0) >= pr["min_strut_diameter_um"] - 1e-6
                and aggregation_guardrails_ok(m, p))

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
            g = _nudge(g, rng, attractor_density=+0.06, kill_mm=-0.04, link_mm=+0.04)
        if m.get("narrow_void_fraction", 0) > 0.15 or m.get("sealed_void_fraction", 0) > 0.005:
            # too-tight space: fewer fusions, sparser growth, smaller joints
            g = _nudge(g, rng, kill_mm=+0.06, link_per_node=-0.08, node_bulb=-0.06)
        return g.clipped()


def d_max(d: Design) -> float:
    return d.metrics.get("_max_pore_limit", 1000.0)
