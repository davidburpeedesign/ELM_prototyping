"""Command line: python -m elm_proto.cli --config config/defaults.yaml --out runs/demo"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .export import gel_to_stl
from .optimizer import run
from .params import load_params


def main():
    ap = argparse.ArgumentParser(description="Run the ELM lattice agents without the interface")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--generations", type=int)
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    p = load_params(a.config)
    if a.generations:
        p["optimizer"]["generations"] = a.generations
    res = run(p, progress=lambda f, m: print(f"[{100*f:5.1f}%] {m}"), workers=a.workers)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    b = res.best
    (out / "lattice.json").write_text(json.dumps(b.lattice.to_json()))
    (out / "lattice.stl").write_bytes(gel_to_stl(b.gel, p["domain"]["voxel_um"]))
    (out / "summary.json").write_text(json.dumps({"genome": b.genome.as_dict(), "scores": b.scores,
        "metrics": {k: v for k, v in b.metrics.items() if not k.startswith("_")}, "log": res.log, "params": p},
        indent=2, default=float))
    print("\n".join(res.log)); print(f"Saved to {out.resolve()}")


if __name__ == "__main__":
    main()
