"""Extract and cache frozen embeddings.  Output: data/emb/{dataset}__{encoder}.npz with
X_train, y_train (subsampled pool), X_test, y_test (capped), class_names.

    python -m tfmens.embed --config configs/pilot.yaml          # all pairs in a config
    python -m tfmens.embed --dataset cifar10 --encoder clip_b16  # one pair
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import yaml

from .logutil import get_logger
from .models import resolve_device

RAW = "data/raw"
MEDMNIST = {"dermamnist", "retinamnist", "bloodmnist", "pathmnist", "breastmnist", "octmnist", "pneumoniamnist"}
MEDMNIST_SIZE = 64
CIFAR100_FINE10 = ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree",
                   "orchid", "poppy", "rose", "sunflower", "tulip"]
IMAGE_ENCODERS = {"dinov2_base": "facebook/dinov2-base", "clip_b16": "openai/clip-vit-base-patch16"}
TEXT_ENCODERS = {"mpnet": "sentence-transformers/all-mpnet-base-v2"}


# ----------------------------------------------------------------------------- datasets
def load_dataset(name):
    """Returns (train_items, train_labels, test_items, test_labels, class_names, kind)."""
    import torchvision.datasets as tvd

    if name in ("cifar10", "cifar100", "fashion_mnist"):
        cls = {"cifar10": tvd.CIFAR10, "cifar100": tvd.CIFAR100, "fashion_mnist": tvd.FashionMNIST}[name]
        tr, te = cls(RAW, train=True, download=True), cls(RAW, train=False, download=True)
        return tr, np.array(tr.targets), te, np.array(te.targets), list(tr.classes), "image"
    if name == "dtd":
        parts = [tvd.DTD(RAW, split=s, partition=1, download=True) for s in ("train", "val", "test")]
        pool = _ConcatImages(parts[:2])
        test = parts[2]
        return pool, np.array(pool.labels), test, np.array(test._labels), list(parts[0].classes), "image"
    if name in MEDMNIST:
        try:
            import medmnist
            from medmnist import INFO
        except ImportError as e:
            raise ImportError("MedMNIST datasets need `uv pip install medmnist`") from e
        info = INFO[name]
        cls = getattr(medmnist, info["python_class"])
        os.makedirs(RAW, exist_ok=True)

        def make(split):
            try:  # MedMNIST+ larger images (medmnist >= 3); DINOv2/CLIP resize to 224 anyway
                return cls(split=split, download=True, root=RAW, size=MEDMNIST_SIZE, as_rgb=True)
            except TypeError:
                return cls(split=split, download=True, root=RAW, as_rgb=True)

        tr, te = make("train"), make("test")
        names = [info["label"][str(i)] for i in range(len(info["label"]))]
        return tr, np.asarray(tr.labels).ravel(), te, np.asarray(te.labels).ravel(), names, "image"
    if name == "cifar100_fine10":
        tr, te = tvd.CIFAR100(RAW, train=True, download=True), tvd.CIFAR100(RAW, train=False, download=True)
        ids = [tr.classes.index(c) for c in CIFAR100_FINE10]
        remap = {c: i for i, c in enumerate(ids)}

        def sub(ds):
            idx = [i for i, t in enumerate(ds.targets) if t in remap]
            return _Subset(ds, idx), np.array([remap[ds.targets[i]] for i in idx])

        (trs, ytr), (tes, yte) = sub(tr), sub(te)
        return trs, ytr, tes, yte, list(CIFAR100_FINE10), "image"
    if name == "sst5":
        from datasets import load_dataset as hf_load

        ds = hf_load("SetFit/sst5")
        names = ["very negative", "negative", "neutral", "positive", "very positive"]
        return (list(ds["train"]["text"]), np.array(ds["train"]["label"]),
                list(ds["test"]["text"]), np.array(ds["test"]["label"]), names, "text")
    if name == "ag_news":
        from datasets import load_dataset as hf_load

        try:
            ds = hf_load("fancyzhx/ag_news")
        except Exception:
            ds = hf_load("ag_news")
        names = ds["train"].features["label"].names
        return (list(ds["train"]["text"]), np.array(ds["train"]["label"]),
                list(ds["test"]["text"]), np.array(ds["test"]["label"]), names, "text")
    raise ValueError(f"unknown dataset {name}")


class _Subset:
    def __init__(self, ds, idx):
        self.ds, self.idx = ds, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        return self.ds[self.idx[i]]


class _ConcatImages:
    def __init__(self, parts):
        self.parts = parts
        self.labels = sum([list(p._labels) for p in parts], [])
        self.offsets = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        j = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return self.parts[j][i - self.offsets[j]]


def _subsample(labels, cap, seed):
    if cap is None or len(labels) <= cap:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(len(labels), cap, replace=False))


def _subsample_keep_rare(labels, cap, seed):
    """Training-pool cap that keeps rare classes: up to ceil(cap/C) rows per class, then fill the rest
    at random. (The pool is only used to draw balanced k-shot contexts, so its class mix doesn't matter.)"""
    if cap is None or len(labels) <= cap:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per = int(np.ceil(cap / len(classes)))
    keep = np.concatenate([rng.permutation(np.where(labels == c)[0])[:per] for c in classes])
    if len(keep) < cap:
        rest = np.setdiff1d(np.arange(len(labels)), keep)
        keep = np.concatenate([keep, rng.choice(rest, cap - len(keep), replace=False)])
    return np.sort(keep[:max(cap, len(keep))])


# ----------------------------------------------------------------------------- encoders
def _image_batches(ds, idx, bs):
    for s in range(0, len(idx), bs):
        imgs = []
        for i in idx[s:s + bs]:
            img = ds[int(i)][0]
            imgs.append(img.convert("RGB"))
        yield imgs


def _as_tensor(out):
    """transformers v4 returns tensors from get_image_features; v5 may return model-output objects."""
    import torch

    if isinstance(out, torch.Tensor):
        return out
    for attr in ("image_embeds", "pooler_output"):
        v = getattr(out, attr, None)
        if v is not None:
            return v
    return out[0][:, 0] if out[0].dim() == 3 else out[0]


def embed_images(ds, idx, encoder, device, bs=64):
    import torch
    from tqdm import tqdm

    name = IMAGE_ENCODERS[encoder]
    if encoder.startswith("clip"):
        from transformers import CLIPModel, CLIPProcessor

        model, proc = CLIPModel.from_pretrained(name).to(device).eval(), CLIPProcessor.from_pretrained(name)
        fwd = lambda inp: _as_tensor(model.get_image_features(**inp))
    else:
        from transformers import AutoImageProcessor, AutoModel

        model, proc = AutoModel.from_pretrained(name).to(device).eval(), AutoImageProcessor.from_pretrained(name)
        fwd = lambda inp: _as_tensor(model(**inp))
    feats = []
    with torch.no_grad():
        for imgs in tqdm(_image_batches(ds, idx, bs), total=(len(idx) + bs - 1) // bs, desc=encoder):
            inp = proc(images=imgs, return_tensors="pt").to(device)
            feats.append(fwd(inp).float().cpu().numpy())
    return np.concatenate(feats)


def embed_texts(texts, encoder, device, bs=128):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(TEXT_ENCODERS[encoder], device=device)
    return model.encode(texts, batch_size=bs, show_progress_bar=True, convert_to_numpy=True)


# ----------------------------------------------------------------------------- main
def build(dataset, encoder, out_dir="data/emb", train_cap=10000, test_cap=5000, device="auto"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{dataset}__{encoder}.npz")
    log = get_logger("results/embed")
    if os.path.exists(path):
        log.info(f"exists: {path}")
        return path
    log.info(f"building {dataset} x {encoder}")
    device = resolve_device(device)
    tr, ytr, te, yte, names, kind = load_dataset(dataset)
    itr, ite = _subsample_keep_rare(ytr, train_cap, 0), _subsample(yte, test_cap, 1)   # test keeps natural class mix
    if kind == "image":
        assert encoder in IMAGE_ENCODERS, f"{encoder} is not an image encoder"
        Xtr, Xte = embed_images(tr, itr, encoder, device), embed_images(te, ite, encoder, device)
    else:
        assert encoder in TEXT_ENCODERS, f"{encoder} is not a text encoder"
        Xtr = embed_texts([tr[i] for i in itr], encoder, device)
        Xte = embed_texts([te[i] for i in ite], encoder, device)
    # float16 halves disk use; loaders cast back to float32
    np.savez_compressed(path, X_train=Xtr.astype(np.float16), y_train=ytr[itr], X_test=Xte.astype(np.float16),
                        y_test=yte[ite], class_names=np.array(names))
    log.info(f"class counts: train pool {np.bincount(ytr[itr]).tolist()}, test {np.bincount(yte[ite]).tolist()}")
    log.info(f"saved {path}: train {Xtr.shape}, test {Xte.shape}, classes {len(names)}, "
             f"{os.path.getsize(path) / 1e6:.1f} MB")
    return path


def cleanup_archives(raw=RAW, log=None):
    """Delete downloaded archives whose contents torchvision has already extracted (saves ~50% of raw/)."""
    if not os.path.isdir(raw):
        return
    for f in os.listdir(raw):
        if f.endswith((".tar.gz", ".tgz", ".zip", ".tar")):
            p = os.path.join(raw, f)
            size = os.path.getsize(p) / 1e6
            os.remove(p)
            if log:
                log.info(f"removed archive {p} ({size:.0f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--dataset")
    ap.add_argument("--encoder")
    ap.add_argument("--train-cap", type=int, default=10000)
    ap.add_argument("--test-cap", type=int, default=5000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--keep-archives", action="store_true", help="keep downloaded .tar.gz/.zip files")
    a = ap.parse_args()
    if a.config:
        cfg = yaml.safe_load(open(a.config))
        pairs = cfg["pairs"]
        out = cfg.get("data_dir", "data/emb")
        a.train_cap = cfg.get("train_cap", a.train_cap)
        a.test_cap = cfg.get("test_cap", a.test_cap)
    else:
        pairs, out = [[a.dataset, a.encoder]], "data/emb"
    log = get_logger("results/embed")
    for ds, enc in pairs:
        try:
            build(ds, enc, out, a.train_cap, a.test_cap, a.device)
        except Exception as e:
            import traceback

            log.error(f"{ds} x {enc} failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    if not a.keep_archives:
        cleanup_archives(log=log)


if __name__ == "__main__":
    main()
