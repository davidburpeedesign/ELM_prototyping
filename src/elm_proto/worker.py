"""Runs one optimization in its own Python process.

The interface launches this as `python -m elm_proto.worker params.json result.pkl workers`.
Running here (with a proper __main__ guard) lets the process pool work on Windows,
where worker processes cannot be spawned from inside Streamlit's script runner.
Progress is printed as lines: PROGRESS <fraction> <message>
"""
from __future__ import annotations

import json
import pickle
import sys

from .optimizer import run


def main():
    params_path, out_path, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(params_path, "r", encoding="utf-8") as f:
        p = json.load(f)
    res = run(p, progress=lambda f, m: print(f"PROGRESS {f:.4f} {m}", flush=True), workers=workers)
    with open(out_path, "wb") as f:
        pickle.dump(res, f)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
