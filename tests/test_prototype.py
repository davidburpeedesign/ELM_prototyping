import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from elm_proto.agents import evaluate  # noqa: E402
from elm_proto.lattice import Genome, generate, voxelize  # noqa: E402
from elm_proto.params import Material, hydration_sources, load_params, organism  # noqa: E402
from elm_proto.physics import simulate  # noqa: E402


def test_isotherm_is_one_at_published_equilibrium():
    m = Material(load_params())
    assert abs(float(m.water_activity(m.w_eq)) - 1.0) < 1e-6
    assert float(m.water_activity(0.3)) < 0.95


def _slab_unfinished(t, L, D):
    n = np.arange(0, 200)
    k = (2 * n + 1) ** 2
    return np.sum(8 / (k * np.pi**2) * np.exp(-D * k * np.pi**2 * t / L**2))


def test_box_uptake_matches_crank_series():
    """Uptake into a gel box with every face immersed equals the product of
    three 1D slab solutions (Crank 1975). Checked within 6 percentage points (explicit scheme, 125 um voxels)."""
    p = load_params()
    p["hydration"]["mode"] = "immersion"
    p["hydration"]["uptake_hours"] = 1.0
    p["hydration"]["drying_hours"] = 0.1
    dims = (8, 12, 20)
    gel = np.ones(dims, bool)
    r = simulate(gel, 125, p)
    t = np.array(r.curves["uptake_t_min"]) * 60
    u = np.array(r.curves["uptake"])
    D, h = p["material"]["D_water_m2_s"], 125e-6
    for i in range(3, len(t), 8):
        unfinished = np.prod([_slab_unfinished(t[i], n * h, D) for n in dims])
        assert abs(u[i] - (1 - unfinished)) < 0.06, (t[i], u[i], 1 - unfinished)


def test_full_evaluation_runs_and_scores_in_range():
    d = evaluate(Genome(seed=3), load_params())
    for k in ("hydration", "nutrient", "livability", "growth", "swelling"):
        assert 0.0 <= d.scores[k] <= 1.0


def test_grown_lattice_is_one_piece_rooted_on_the_sources():
    p = load_params()
    src = hydration_sources(p)
    lat = generate(Genome(seed=5), p["domain"]["size_mm"], 103, sources=src)
    assert np.allclose(lat.nodes[: len(src), :2], src)          # roots sit on the sources
    gel = voxelize(lat, 125)
    assert gel.shape == (40, 80, 40)
    from scipy import ndimage
    lab, n = ndimage.label(gel)
    sizes = np.bincount(lab.ravel())[1:]
    assert sizes.max() / sizes.sum() > 0.98
    loops = len(lat.edges) - len(lat.nodes) + 1
    assert loops > 100                                          # fusion turns trees into a lattice


def test_growth_follows_the_demand_field():
    p = load_params()
    S = p["domain"]["size_mm"]
    lo = tuple([1.0, 0.0] * 4)   # octants with iz = 0 (low) wanted
    hi = tuple([0.0, 1.0] * 4)
    kw = dict(seed=1, attractor_density=14, kill_mm=0.3)
    a = voxelize(generate(Genome(demand_field=lo, **kw), S, 103, sources=hydration_sources(p)), 125)
    b = voxelize(generate(Genome(demand_field=hi, **kw), S, 103, sources=hydration_sources(p)), 125)
    top = slice(a.shape[2] // 2, None)
    assert b[:, :, top].mean() > a[:, :, top].mean() + 0.03


def test_physarum_conserves_strut_volume_and_thickens_trunks():
    from elm_proto.lattice import physarum_radii
    g = Genome(seed=2)
    lat = generate(g, 4.0, 103)
    L = np.linalg.norm(lat.nodes[lat.edges[:, 0]] - lat.nodes[lat.edges[:, 1]], axis=1)
    r0 = np.full(len(lat.edges), 150.0)
    r = physarum_radii(lat.nodes, lat.edges, r0, 4.0, 0.6, 103, src_idx=np.arange(4))
    assert r.min() >= 103 - 1e-6
    assert r.max() > 1.5 * r0.max()
    v0, v1 = (r0**2 * L).sum(), (r**2 * L).sum()
    assert abs(v1 - v0) / v0 < 0.25   # clamping at the minimum adds a little


def test_sources_are_on_the_base_and_reproducible():
    p = load_params()
    a, b = hydration_sources(p), hydration_sources(p)
    assert a.shape == (p["hydration"]["sources"]["count"], 2)
    assert np.allclose(a, b)
    from elm_proto.params import domain_size
    assert (a > 0).all() and (a < domain_size(p)[:2]).all()


def test_wicking_from_sources_beats_dry_pads_alone():
    p = load_params()
    p["domain"]["size_mm"] = 4.0
    lat = generate(Genome(seed=3), 4.0, 103, sources=hydration_sources(p))
    gel = voxelize(lat, 125)
    wet = simulate(gel, 125, p).metrics
    p["hydration"]["sources"]["wicking"] = False
    pads = simulate(gel, 125, p).metrics
    assert wet["hydrated_fraction"] > 2 * pads["hydrated_fraction"]
    assert wet["livability_score"] > pads["livability_score"]


def test_hungrier_organism_starves_thick_gel():
    p = load_params()
    p["domain"]["size_mm"] = 4.0
    g = Genome(seed=3, tip_radius_um=260, radius_cap_um=450, node_bulb=2.0)
    gel = voxelize(generate(g, 4.0, 103, sources=hydration_sources(p)), 125)
    p["livability"]["organism"] = "E. coli"
    light = simulate(gel, 125, p).metrics["nutrient_delivered_fraction"]
    p["livability"]["organism"] = "S. cerevisiae"
    assert organism(p)["name"] == "S. cerevisiae"
    heavy = simulate(gel, 125, p).metrics["nutrient_delivered_fraction"]
    assert heavy < light


def test_hollow_trunks_have_open_bores():
    p = load_params()
    lat = generate(Genome(seed=4, hollow_trunks=0.4), p["domain"]["size_mm"], 103, sources=hydration_sources(p))
    ch = lat.kind == 1
    assert ch.sum() > 5
    gel = voxelize(lat, 125)
    e = lat.edges[ch][len(lat.edges[ch]) // 2]
    mid = 0.5 * (lat.nodes[e[0]] + lat.nodes[e[1]])
    i, j, k = (mid / 0.125).astype(int)
    assert not gel[i, j, k]                                    # the bore is open


def test_need_maps_come_back_from_simulation():
    from elm_proto.agents import evaluate
    p = load_params()
    p["domain"]["size_mm"] = [4.0, 4.0, 4.0]
    d = evaluate(Genome(seed=2), p)
    shape = tuple(d.metrics["_need_shape"])
    assert shape == (4, 4, 4)
    for k in ("_need_dry", "_need_dead", "_need_starved", "_need_room"):
        v = np.asarray(d.metrics[k])
        assert v.size == 64 and np.isfinite(v).all()


# ---------------------------------------------------------------- self-aggregating mode
def test_aerobic_depth_matches_the_published_one_millimetre():
    """sqrt(D / (c_resp * N)) at the published inoculum reproduces the ~1 mm
    active depth the bacterial-nanocellulose study reports."""
    from elm_proto.aggregation import aerobic_depth_mm
    assert 0.8 < aerobic_depth_mm(load_params()) < 2.0


def test_tortuosity_law_falls_with_matrix():
    from elm_proto.aggregation import tortuosity
    cfg = load_params()["aggregation"]
    assert abs(float(tortuosity(0.0, cfg)) - 0.8) < 1e-9
    w = np.array([0.0, 1e-4, 1e-3, 1e-2])
    chi = np.asarray(tortuosity(w, cfg))
    assert np.all(np.diff(chi) < 0) and chi[-1] > 0.45


def test_dead_core_fraction_is_geometry_only():
    from elm_proto.aggregation import dead_core_fraction
    thin = np.zeros((20, 20, 20), bool)
    thin[9:11, :, 9:11] = True                      # a 250 um strut, all of it near air
    assert dead_core_fraction(thin, 125, 1.0) == 0.0
    solid = np.ones((20, 20, 20), bool)             # no open pore at all
    assert dead_core_fraction(solid, 125, 1.0) == 1.0


def test_self_aggregating_mode_adds_objectives_and_metrics():
    from elm_proto.agents import objective_names
    p = load_params()
    p["domain"]["size_mm"] = 4.0
    p["aggregation"]["days"] = 1.0
    assert "colonisation" not in objective_names(p)
    plain = evaluate(Genome(seed=3), p)
    assert "colonisation_reach" not in plain.metrics      # not simulated in top-down mode
    assert 0.0 <= plain.metrics["dead_core_fraction"] <= 1.0   # but the geometry guardrail always is

    p["material_mode"] = "self_aggregating"
    assert objective_names(p)[-2:] == ("colonisation", "bridging")
    d = evaluate(Genome(seed=3), p)
    for k in ("colonisation", "bridging"):
        assert 0.0 <= d.scores[k] <= 1.0
    for k in ("aerobic_pore_fraction", "colonisation_reach", "bridging_fraction",
              "self_choking_ratio", "pore_closure_fraction", "viable_matrix_density_g_cm3"):
        assert np.isfinite(d.metrics[k])
    assert d.metrics["self_choking_ratio"] <= 1.0        # matrix only ever lowers diffusivity


def test_a_denser_inoculum_suffocates_the_pores_sooner():
    """More cells consume more oxygen, so the aerobic share of the pore space
    falls: this is the mechanism behind the 1 mm active depth."""
    p = load_params()
    p["domain"]["size_mm"] = 4.0
    p["material_mode"] = "self_aggregating"
    p["aggregation"]["days"] = 1.0
    gel = voxelize(generate(Genome(seed=3), 4.0, 103, sources=hydration_sources(p)), 125)
    p["aggregation"]["inoculum_cells_per_cm3"] = 1.0e6
    light = simulate(gel, 125, p).metrics["aerobic_pore_fraction"]
    p["aggregation"]["inoculum_cells_per_cm3"] = 1.0e9
    heavy = simulate(gel, 125, p).metrics["aerobic_pore_fraction"]
    assert heavy < light


def test_thick_gel_fails_the_dead_core_guardrail():
    from elm_proto.agents import aggregation_guardrails_ok
    p = load_params()
    a = p["aggregation"]
    assert aggregation_guardrails_ok({"dead_core_fraction": 0.0}, p)
    assert not aggregation_guardrails_ok({"dead_core_fraction": a["max_dead_core_fraction"] + 0.01}, p)
    p["material_mode"] = "self_aggregating"
    assert not aggregation_guardrails_ok(
        {"dead_core_fraction": 0.0, "pore_closure_fraction": a["max_pore_closure"] + 0.01,
         "self_choking_ratio": 1.0}, p)
    assert not aggregation_guardrails_ok(
        {"dead_core_fraction": 0.0, "pore_closure_fraction": 0.0,
         "self_choking_ratio": a["min_self_choking_ratio"] - 0.01}, p)


def test_aggregation_writes_need_maps_that_steer_the_next_growth():
    """The matrix has to be able to change the geometry, not only score it: it
    writes 1 mm need maps that the next generation's attractors read."""
    from elm_proto.agents import AggregationAgent
    p = load_params()
    p["domain"]["size_mm"] = 4.0
    p["material_mode"] = "self_aggregating"
    p["aggregation"]["days"] = 1.0
    d = evaluate(Genome(seed=3), p)
    shape = tuple(d.metrics["_need_shape"])
    assert shape == (4, 4, 4)
    for k in ("_need_unreached", "_need_suffocated"):
        v = np.asarray(d.metrics[k])
        assert v.size == 64 and np.isfinite(v).all() and 0.0 <= v.min() and v.max() <= 1.0

    child = AggregationAgent(p).propose(d.genome, d, np.random.default_rng(0))
    assert len(child.need_map) == 64                       # the map rode into the genome
    assert child.need_gain > d.genome.need_gain            # and is actually weighted
    assert not np.allclose(child.demand_field, d.genome.demand_field)

    # the map alone, with every other gene held fixed, moves the geometry
    from dataclasses import replace
    from elm_proto.lattice import generate
    src = hydration_sources(p)
    off = replace(d.genome, need_map=child.need_map, need_shape=child.need_shape, need_gain=0.0)
    on = replace(off, need_gain=0.6)
    a = voxelize(generate(off, 4.0, 103, sources=src), 125)
    b = voxelize(generate(on, 4.0, 103, sources=src), 125)
    assert not np.array_equal(a, b)


# ---------------------------------------------------------------- grown geometry
def _grown_params(size=4.0):
    p = load_params()
    p["domain"]["size_mm"] = size
    p["material_mode"] = "self_aggregating"
    p["geometry_mode"] = "grown"
    p["aggregation"]["days"] = 1.0
    return p


def test_grown_mode_builds_most_of_the_solid_and_prints_only_the_scaffold():
    from elm_proto.agents import objective_names
    p = _grown_params()
    assert objective_names(p)[-1] == "yield"
    d = evaluate(Genome(seed=3), p, keep=True)
    m = d.metrics
    assert m["scaffold_volume_fraction"] < m["grown_volume_fraction"]      # the organism builds most of it
    assert m["grown_connected_fraction"] > 0.98                            # and it is one piece
    assert 0.0 <= d.scores["yield"] <= 1.0
    assert "colonisation_reach" not in m          # no pore colonisation on top: the matrix IS the solid
    assert d.fields["grown_matrix"].sum() > 0
    assert d.scaffold is not None and d.gel.sum() > d.scaffold.sum()


def test_growth_needs_both_medium_and_air():
    """The front only advances where medium wicked from a source meets oxygen,
    so cutting either one off stops it."""
    from elm_proto.grown import grow, scaffold_genome
    from elm_proto.lattice import generate
    from elm_proto.physics import wetting_masks
    p = _grown_params()
    g = Genome(seed=3)
    lat = generate(scaffold_genome(g, 103), 4.0, 103, sources=hydration_sources(p))
    scaf = voxelize(lat, 125)
    pads, _, _ = wetting_masks(scaf, 125, p)
    _, matrix, _ = grow(scaf, pads, 125, p, g)
    assert matrix.sum() > 0

    _, no_medium, _ = grow(scaf, np.zeros_like(pads), 125, p, g)   # no source pads
    assert no_medium.sum() == 0

    p_dark = _grown_params()
    p_dark["aggregation"]["O2_threshold_mg_L"] = 100.0             # more oxygen than air can supply
    _, no_air, _ = grow(scaf, pads, 125, p_dark, g)
    assert no_air.sum() == 0


def test_medium_supply_falls_with_the_path_back_to_a_pad():
    from elm_proto.grown import medium_supply
    solid = np.zeros((6, 6, 20), bool)
    solid[3, 3, :] = True                                  # one upright column on a pad
    pads = np.zeros((6, 6), bool)
    pads[3, 3] = True
    sup = medium_supply(solid, pads, 125, 1.0)
    col = sup[3, 3, :]
    assert col[0] > col[5] > col[-1] > 0                   # falls with height
    assert sup[0, 0, 0] == 0.0                             # no path, no supply


def test_a_sharper_oxygen_exponent_makes_a_more_open_form():
    """The branchiness exponent is the only thing separating these two runs, so
    it has to change the form: following oxygen harder screens the crevices."""
    from elm_proto.grown import grow, grown_metrics, scaffold_genome
    from elm_proto.lattice import generate
    from elm_proto.physics import wetting_masks
    from dataclasses import replace
    p = _grown_params()
    g = Genome(seed=3, grow_steps=30, grow_fraction=0.06, grow_noise=0.1)
    lat = generate(scaffold_genome(g, 103), 4.0, 103, sources=hydration_sources(p))
    scaf = voxelize(lat, 125)
    pads, _, _ = wetting_masks(scaf, 125, p)
    out = {}
    for eta in (0.8, 3.5):
        solid, matrix, fl = grow(scaf, pads, 125, p, replace(g, grow_oxygen_exp=eta))
        out[eta] = grown_metrics(scaf, matrix, solid, fl["grown_supply"], 125)
        out[eta]["solid"] = float(solid.mean())
    assert out[3.5]["solid"] < out[0.8]["solid"]
    assert out[3.5]["grown_specific_surface_mm2_per_mm3"] > out[0.8]["grown_specific_surface_mm2_per_mm3"]
