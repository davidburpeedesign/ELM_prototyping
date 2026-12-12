"""Parameter loading and derived material constants."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml

DEFAULTS_PATH = Path(__file__).resolve().parents[2] / "config" / "defaults.yaml"

RHO_WATER = 1000.0  # kg/m3


def load_params(path: str | Path | None = None) -> dict:
    with open(path or DEFAULTS_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merged(base: dict, overrides: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merged(out[k], v)
        else:
            out[k] = v
    return out


def saturation_vapour_density(temp_c: float = 22.0) -> float:
    """kg/m3 of water vapour at saturation (Tetens formula + ideal gas)."""
    p = 610.78 * math.exp(17.27 * temp_c / (temp_c + 237.3))
    return p * 0.018015 / (8.314 * (temp_c + 273.15))


class Material:
    """BSA-PEGDA derived constants and a Flory-Huggins style sorption isotherm.

    The isotherm is normalised so that water activity is 1 at the published
    equilibrium swelling; chi is fitted to that single point. Replace with a
    measured isotherm when the lab data exists.
    """

    def __init__(self, p: dict):
        m = p["material"]
        self.q = float(m["q_equilibrium"])
        self.phi_eq = 1.0 / (1.0 + self.q)
        self.phi_print = float(m["phi_as_printed"])
        self.w_eq = 1.0 - self.phi_eq
        self.D = float(m["D_water_m2_s"])
        self.E = float(m["E_Pa"])
        self.nu = float(m["poisson"])
        pe = self.phi_eq
        self.chi = -(math.log(1 - pe) + pe) / pe**2

    def water_activity(self, w):
        import numpy as np

        phi = np.clip(1.0 - w, 1e-4, 0.9999)
        a = (1 - phi) * np.exp(phi + self.chi * phi**2)
        return np.clip(np.where(phi <= self.phi_eq, 1.0, a), 0.0, 1.0)

    def water_at_activity(self, a_target: float) -> float:
        lo, hi = 0.0, self.w_eq
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if float(self.water_activity(mid)) < a_target:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def volumetric_strain(self, w):
        """Strain relative to the as-printed state: polymer volume is conserved."""
        import numpy as np

        phi = np.clip(1.0 - w, 1e-4, 1.0)
        return self.phi_print / phi - 1.0


def aggregating(p: dict) -> bool:
    """True when the self-aggregating material mode is on: a microbial matrix
    grows in the pore space instead of the cells riding along inside the gel."""
    return (str(p.get("material_mode", "top_down")) == "self_aggregating"
            or bool(p.get("aggregation", {}).get("enabled", False)))


def grown_geometry(p: dict) -> bool:
    """True when the structure itself is grown: the printed part is only a
    feeding scaffold and the matrix builds the rest."""
    return aggregating(p) and str(p.get("geometry_mode", "lattice")) == "grown"


def organism(p: dict) -> dict:
    """The selected organism's parameters (preset, with any overrides in p['livability'])."""
    name = p["livability"]["organism"]
    base = dict(p.get("organisms", {}).get(name, next(iter(p.get("organisms", {}).values()), {})))
    for k in ("aw_growth", "aw_survival", "oxygen_depth_um", "cell_loading_per_mL", "uptake_mol_per_cell_s", "K_half_mol_m3", "oxygen"):
        if k in p["livability"]:
            base[k] = p["livability"][k]
    base["name"] = name
    return base


def hydration_sources(p: dict):
    """Random hydration point sources on the base: (n, 2) array of x, y in mm."""
    import numpy as np

    src = p["hydration"].get("sources", {})
    n = int(src.get("count", 0))
    if n <= 0:
        return np.zeros((0, 2))
    S = domain_size(p)
    rng = np.random.default_rng(int(src.get("seed", 0)))
    return rng.uniform(0.1, 0.9, size=(n, 2)) * S[:2]


def domain_size(p: dict):
    """Domain (x, y, z) in mm; a single number means a cube."""
    import numpy as np

    return np.broadcast_to(np.asarray(p["domain"]["size_mm"], float), (3,)).copy()
