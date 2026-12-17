"""Download everything a config needs (datasets, encoder weights, TFM checkpoints) WITHOUT a GPU,
e.g. on a cluster login node that has internet, so compute nodes can run offline.

    export HF_HOME=/shared/cache/hf TABPFN_MODEL_CACHE_DIR=/shared/cache/tabpfn   # optional shared caches
    export TABPFN_TOKEN=...      # only needed if TabPFN-3.5 weights are not cached yet (docs/GPU.md)
    python scripts/prefetch.py --config configs/gpu_hard.yaml
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from tfmens.embed import IMAGE_ENCODERS, TEXT_ENCODERS, load_dataset  # noqa: E402
from tfmens.run import load_cfg  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
a = ap.parse_args()
cfg = load_cfg(a.config)

datasets = sorted({ds for ds, _ in cfg["pairs"]})
encoders = sorted({enc for _, enc in cfg["pairs"]})
for ds in datasets:
    print(f"[data] {ds}")
    load_dataset(ds)
for enc in encoders:
    print(f"[encoder] {enc}")
    if enc in IMAGE_ENCODERS:
        name = IMAGE_ENCODERS[enc]
        if enc.startswith("clip"):
            from transformers import CLIPModel, CLIPProcessor
            CLIPModel.from_pretrained(name); CLIPProcessor.from_pretrained(name)
        else:
            from transformers import AutoImageProcessor, AutoModel
            AutoModel.from_pretrained(name); AutoImageProcessor.from_pretrained(name)
    elif enc in TEXT_ENCODERS:
        from sentence_transformers import SentenceTransformer
        SentenceTransformer(TEXT_ENCODERS[enc], device="cpu")
from tfmens.models import build_model  # noqa: E402

rng = np.random.default_rng(0)
X = rng.standard_normal((60, 4)).astype(np.float32); y = (X[:, 0] > 0).astype(int)
for mspec in cfg["models"]:
    print(f"[tfm] {mspec}")
    build_model(mspec, 1e-4, "cpu").predict_proba(X[:40], y[:40], X[40:], 2)   # tiny CPU fit downloads weights
print("prefetch complete")
