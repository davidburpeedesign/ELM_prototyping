import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from elm_proto.agents import evaluate  # noqa: E402
from elm_proto.lattice import Genome, generate, voxelize  # noqa: E402
from elm_proto.params import Material, load_params  # noqa: E402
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
    for k in ("uptake", "swelling", "livability"):
        assert 0.0 <= d.scores[k] <= 1.0


def test_lattice_is_connected_after_repair():
    lat = generate(Genome(connectivity=3, seed=5), 4.0, 103)
    gel = voxelize(lat, 125)
    from scipy import ndimage
    lab, n = ndimage.label(gel)
    sizes = np.bincount(lab.ravel())[1:]
    assert sizes.max() / sizes.sum() > 0.95
