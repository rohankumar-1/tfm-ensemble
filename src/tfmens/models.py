"""Uniform interface over in-context tabular models.

    model.predict_proba(x_ctx, y_ctx, x_query, n_classes, seed) -> (n_query, n_classes)

Labels are integers 0..C-1. If a sub-context lacks some classes (possible in K-fold / prequential
blocks), those columns get probability `eps` and rows are renormalized, so every member is scored
on the same full label set. Every call counts as one "forward pass" for timing / cost accounting.
"""
from __future__ import annotations

import os
import time
import types

import numpy as np


_PROBE_CODE = (
    "import torch, torch.nn.functional as F\n"
    "x = torch.randn(64, 32, 16, device='mps'); w = torch.randn(8, 16, device='mps')\n"
    "y = F.linear(x, w); a = torch.randn(64, 64, device='mps') @ torch.randn(64, 64, device='mps')\n"
    "torch.mps.synchronize(); print('ok', float(y.sum().cpu()) * 0 + float(a.sum().cpu()) * 0)\n"
)


def mps_works(cache_path: str = "results/device_probe.json") -> bool:
    """Run a tiny MPS workload in a SUBPROCESS. Some PyTorch builds abort the whole process at the
    Objective-C level on older macOS (e.g. '-[MPSNDArray initWithBuffer:offset:descriptor:]: unrecognized
    selector'), which Python cannot catch. Result is cached per torch/macOS version."""
    import json
    import platform
    import subprocess
    import sys

    try:
        import torch

        if not torch.backends.mps.is_available():
            return False
        key = f"torch={torch.__version__}|macos={platform.mac_ver()[0]}"
    except Exception:
        return False
    try:
        cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    except Exception:
        cache = {}
    if key in cache:
        return bool(cache[key]["ok"])
    try:
        r = subprocess.run([sys.executable, "-c", _PROBE_CODE], capture_output=True, text=True, timeout=120)
        ok = r.returncode == 0 and "ok" in r.stdout
        detail = (r.stderr or r.stdout)[-600:]
    except Exception as e:
        ok, detail = False, f"{type(e).__name__}: {e}"
    cache[key] = {"ok": ok, "detail": "" if ok else detail}
    try:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        json.dump(cache, open(cache_path, "w"), indent=2)
    except Exception:
        pass
    if not ok:
        print(f"WARNING: MPS probe failed ({key}); falling back to CPU. Details in {cache_path}")
    return ok


def resolve_device(device: str = "auto") -> str:
    """auto -> cuda if available, else mps if a subprocess probe succeeds, else cpu.
    An explicit 'mps' is also probed first, so a broken MPS build degrades to CPU instead of aborting."""
    try:
        import torch
    except Exception:
        return "cpu"
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "mps" if mps_works() else "cpu"
    if device == "mps" and not mps_works():
        return "cpu"
    return device


def _expand(p_seen, classes_seen, n_classes, eps):
    out = np.full((p_seen.shape[0], n_classes), eps, dtype=np.float64)
    out[:, np.asarray(classes_seen, dtype=int)] = p_seen
    return out / out.sum(1, keepdims=True)


class BaseModel:
    name = "base"
    max_classes = None  # e.g. TabPFN: 10 (inference_config.MAX_NUMBER_OF_CLASSES)

    def __init__(self, eps: float = 1e-4):
        self.eps = eps
        self.n_calls = 0
        self.seconds = 0.0

    def _predict(self, x_ctx, y_ctx, x_q, seed):  # -> (probs over classes_seen, classes_seen)
        raise NotImplementedError

    def predict_proba(self, x_ctx, y_ctx, x_q, n_classes, seed=0):
        t0 = time.perf_counter()
        p, cls = self._predict(np.asarray(x_ctx, np.float32), np.asarray(y_ctx), np.asarray(x_q, np.float32), seed)
        self.seconds += time.perf_counter() - t0
        self.n_calls += 1
        return _expand(np.asarray(p, np.float64), cls, n_classes, self.eps)


class CentroidModel(BaseModel):
    """Numpy-only stand-in (softmax over negative squared distance to class means, pooled variance).
    Used for tests and for exercising the pipeline without a GPU."""

    name = "centroid"

    def _predict(self, x_ctx, y_ctx, x_q, seed):
        cls = np.unique(y_ctx)
        mus = np.stack([x_ctx[y_ctx == c].mean(0) for c in cls])
        var = x_ctx.var(0).mean() + 1e-6
        d2 = ((x_q[:, None, :] - mus[None]) ** 2).sum(-1)
        logits = -d2 / (2 * var)
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(1, keepdims=True), cls


class GaussianNBModel(BaseModel):
    """Numpy Gaussian naive Bayes: axis-aligned (diagonal) class-conditional Gaussians.
    Unlike CentroidModel it is NOT rotation-invariant, so it exercises view selection in tests."""

    name = "gnb"

    def _predict(self, x_ctx, y_ctx, x_q, seed):
        cls = np.unique(y_ctx)
        pooled = x_ctx.var(0) + 1e-6
        logp = []
        for c in cls:
            xc = x_ctx[y_ctx == c]
            n = len(xc)
            var = (xc.var(0) * n + pooled * 2) / (n + 2)          # shrink toward pooled variance
            mu = xc.mean(0)
            logp.append(np.log(n / len(y_ctx)) - 0.5 * (np.log(var) + (x_q - mu) ** 2 / var).sum(1))
        logp = np.stack(logp, 1)
        logp -= logp.max(1, keepdims=True)
        p = np.exp(logp)
        return p / p.sum(1, keepdims=True), cls


class TabICLModel(BaseModel):
    """TabICLv2 via `tabicl`. n_estimators=1 by default so OUR ensemble is the only aggregation."""

    name = "tabicl"

    def __init__(self, eps=1e-4, device="auto", n_estimators=1, **kwargs):
        super().__init__(eps)
        from tabicl import TabICLClassifier  # noqa: F401  (fail fast if not installed)

        self.device = resolve_device(device)
        self.n_estimators = n_estimators
        self.kwargs = kwargs
        self._weights = None  # (model_path_, model_, model_config_) shared across calls

    def _predict(self, x_ctx, y_ctx, x_q, seed):
        from tabicl import TabICLClassifier

        kw = dict(device=self.device, random_state=seed, **self.kwargs)
        if self.n_estimators is not None:
            kw["n_estimators"] = self.n_estimators
        clf = TabICLClassifier(**kw)
        # tabicl's fit() re-reads the checkpoint from disk on every call (tabicl 2.2 `_load_model`).
        # Load once, then hand the same (eval-mode, on-device) weights to every later classifier.
        if self._weights is not None:
            mp, model, cfg = self._weights

            def _reuse(self_):
                self_.model_path_, self_.model_, self_.model_config_ = mp, model, cfg

            clf._load_model = types.MethodType(_reuse, clf)
        clf.fit(x_ctx, y_ctx)
        if self._weights is None and all(hasattr(clf, a) for a in ("model_path_", "model_", "model_config_")):
            self._weights = (clf.model_path_, clf.model_, clf.model_config_)
        return clf.predict_proba(x_q), clf.classes_


class TabPFNModel(BaseModel):
    """TabPFN via the `tabpfn` package; pin TabPFN-3.5 with `version: V3_5` in the config
    (see docs/MODELS.md). Classification is limited to 10 classes (runs with more are skipped)."""

    name = "tabpfn"
    max_classes = 10

    def __init__(self, eps=1e-4, device="auto", n_estimators=1, version=None, **kwargs):
        super().__init__(eps)
        # tabpfn rebuilds the model (and moves it to the device) on every fit unless its built-model
        # cache is enabled; the checkpoint itself is already cached in RAM.
        os.environ.setdefault("TABPFN_MODEL_CACHE_SIZE", "2")
        import tabpfn  # noqa: F401

        self.device = resolve_device(device)
        self.n_estimators = n_estimators
        self.version = version
        self.kwargs = kwargs

    def _make(self, seed):
        from tabpfn import TabPFNClassifier

        kw = dict(device=self.device, random_state=seed, **self.kwargs)
        if self.n_estimators is not None:
            kw["n_estimators"] = self.n_estimators
        if self.version is not None:
            # e.g. version: V3_5  -> TabPFNClassifier.create_default_for_version(ModelVersion.V3_5, **kw)
            from tabpfn.constants import ModelVersion

            if not hasattr(ModelVersion, self.version):
                raise ValueError(f"tabpfn ModelVersion has no '{self.version}'. Available: "
                                 f"{[v.name for v in ModelVersion]}. Fix `version:` in the config.")
            if not hasattr(TabPFNClassifier, "create_default_for_version"):
                raise ValueError("this tabpfn version lacks create_default_for_version; "
                                 "use `model_path:` in the config instead (docs/MODELS.md).")
            return TabPFNClassifier.create_default_for_version(getattr(ModelVersion, self.version), **kw)
        return TabPFNClassifier(**kw)

    def _predict(self, x_ctx, y_ctx, x_q, seed):
        clf = self._make(seed)
        clf.fit(x_ctx, y_ctx)
        return clf.predict_proba(x_q), clf.classes_


REGISTRY = {"centroid": CentroidModel, "gnb": GaussianNBModel, "tabicl": TabICLModel, "tabpfn": TabPFNModel}


def build_model(spec: dict, eps: float, device: str = "auto") -> BaseModel:
    spec = dict(spec)
    name = spec.pop("name")
    label = spec.pop("label", name)
    cls = REGISTRY[name]
    if name in ("centroid", "gnb"):
        m = cls(eps=eps)
    else:
        m = cls(eps=eps, device=device, **spec)
    m.label = label
    return m
