"""Check that TabICLv2 and TabPFN install, load and run on this machine; report versions/devices."""
import os
import platform
import sys
import time

import numpy as np


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, x):
        for s in self.streams:
            s.write(x)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


os.makedirs("results", exist_ok=True)
sys.stdout = _Tee(sys.__stdout__, open("results/smoke.log", "w"))

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
print("python", platform.python_version(), platform.platform())
try:
    import torch
    print("torch", torch.__version__, "| mps:", torch.backends.mps.is_available(), "| cuda:", torch.cuda.is_available())
    if torch.backends.mps.is_available():
        from tfmens.models import mps_works  # probe runs in a subprocess, so an MPS abort can't kill this script
        ok = mps_works()
        print("MPS probe:", "OK -> using mps" if ok else "FAILED -> falling back to cpu (see results/device_probe.json)")
except ImportError:
    print("torch NOT installed")

rng = np.random.default_rng(0)
X = rng.standard_normal((300, 16)).astype(np.float32)
y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)

for name in ["tabicl", "tabpfn"]:
    print(f"\n== {name} ==")
    try:
        mod = __import__(name)
        print("version:", getattr(mod, "__version__", "?"))
        from tfmens.models import build_model
        m = build_model({"name": name}, 1e-4, "auto")
        t0 = time.perf_counter()
        P = m.predict_proba(X[:200], y[:200], X[200:], 2)
        t1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        P = m.predict_proba(X[:150], y[:150], X[200:], 2, seed=1)
        t2 = time.perf_counter() - t0
        print(f"device={m.device}  acc={(P.argmax(1) == y[200:]).mean():.3f}  first call {t1:.1f}s, "
              f"second call {t2:.2f}s (should be much faster: weights reused)")
        if name == "tabpfn":
            try:
                from tabpfn.constants import ModelVersion
                print("available ModelVersion values:", [v.name for v in ModelVersion])
            except Exception as e:
                print("could not list ModelVersion:", e)
            clf = m._make(0)
            clf.fit(X[:200], y[:200])
            for attr in ("model_path", "model_path_", "models_", "model_version"):
                if hasattr(clf, attr):
                    print(f"{attr}: {str(getattr(clf, attr))[:200]}")
    except Exception as e:
        import traceback

        print(f"FAILED: {type(e).__name__}: {e}")
        print(traceback.format_exc())
