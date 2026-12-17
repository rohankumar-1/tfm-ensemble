"""Time one forward pass per model at several context sizes, save results/bench.json,
then project the total runtime of a config.

    python scripts/bench.py --config configs/pilot.yaml
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tfmens.models import build_model  # noqa: E402
from tfmens.run import dry_run, load_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--sizes", default="100,500,1000,3000")
ap.add_argument("--d", type=int, default=32)
ap.add_argument("--n-query", type=int, default=500)
ap.add_argument("--classes", type=int, default=10)
a = ap.parse_args()
cfg = load_cfg(a.config)
out = {}
rng = np.random.default_rng(0)
for mspec in cfg["models"]:
    m = build_model(mspec, 1e-4, cfg.get("device", "auto"))
    lab = mspec.get("label", mspec["name"])
    out[lab] = {}
    for n in [int(s) for s in a.sizes.split(",")]:
        X = rng.standard_normal((n + a.n_query, a.d)).astype(np.float32)
        y = rng.integers(0, a.classes, n)
        m.predict_proba(X[:n], y, X[n:], a.classes)            # warm-up (model load, kernels)
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            m.predict_proba(X[:n], y, X[n:], a.classes)
            ts.append(time.perf_counter() - t0)
        out[lab][str(n)] = float(np.median(ts))
        print(f"{lab:>8} n={n:>5}: {out[lab][str(n)]:.3f} s / pass (device={getattr(m, 'device', 'cpu')})")
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/bench.json", "w"), indent=2)
print("\nProjected cost for", a.config)
dry_run(cfg)
