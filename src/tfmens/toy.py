"""H4 toy: does code-length weighting find the view that undoes a hidden rotation?

    python -m tfmens.toy --config configs/toy.yaml

Latent z ~ N(0, diag(i^-alpha)), observed x = Q z (rows: X = Z Q^T), y = 1[beta^T z + noise > 0]
with beta `sparsity`-sparse. Members are linear maps applied to x: the oracle Q (recovers z),
the identity, and random Haar rotations.
"""
from __future__ import annotations

import argparse
import os
import traceback

import numpy as np

from . import aggregate as agg
from .logutil import get_logger
from .metrics import all_metrics
from .models import build_model
from .run import CsvAppender, load_cfg
from .scoring import score_member
from .views import haar_rotation


def make_task(d, alpha, sparsity, noise, seed):
    rng = np.random.default_rng([seed, 99])
    lam = np.arange(1, d + 1) ** (-alpha)
    Q = haar_rotation(d, [seed, 98])
    beta = np.zeros(d)
    support = rng.choice(d, sparsity, replace=False)
    beta[support] = rng.choice([-1, 1], sparsity) / np.sqrt(lam[support])  # equalize signal per coordinate

    def sample(n, s):
        r = np.random.default_rng([seed, s])
        z = r.standard_normal((n, d)) * np.sqrt(lam)
        y = ((z @ beta) / np.sqrt(sparsity) + noise * r.standard_normal(n) > 0).astype(int)
        return z @ Q.T, y

    return Q, sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    R = CsvAppender(os.path.join(cfg["out_dir"], "results.csv"),
                    ["model", "seed", "n_ctx", "method", "acc", "nll", "ece", "brier", "w_oracle", "w_identity", "w_entropy"])
    log = get_logger(cfg["out_dir"])
    models = []
    for m in cfg["models"]:
        try:
            models.append(build_model(m, float(cfg.get("eps", 1e-4)), cfg.get("device", "auto")))
            log.info(f"model ready: {m}")
        except Exception as e:
            log.error(f"could not build {m}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    d = cfg["d"]
    for seed in cfg["seeds"]:
        Q, sample = make_task(d, cfg["alpha"], cfg["sparsity"], cfg["noise"], seed)
        maps = [Q, np.eye(d)] + [haar_rotation(d, [seed, 500 + j]) for j in range(cfg["n_random_rotations"])]
        Xte, yte = sample(cfg["n_test"], 1)
        for n in cfg["n_contexts"]:
            Xc, yc = sample(n, 2 + n)
            for model in models:
              try:
                Ps, scores = [], []
                for M in maps:
                    xc, xq = (Xc @ M).astype(np.float32), (Xte @ M).astype(np.float32)
                    scores.append(score_member(model, xc, yc, 2, cfg["scoring"], seed))
                    Ps.append(model.predict_proba(xc, yc, xq, 2, seed=seed))
                P = np.stack(Ps)
                W = agg.all_weights(scores, yc, cfg.get("aggregation", {}), seed)
                W["oracle_only"] = np.eye(len(maps))[0]
                W["identity_only"] = np.eye(len(maps))[1]
                for rule, w in W.items():
                    R.write(dict(model=model.label, seed=seed, n_ctx=n, method=rule, **all_metrics(agg.combine(P, w), yte),
                                 w_oracle=float(w[0]), w_identity=float(w[1]), w_entropy=agg.entropy(w)))
                log.info(f"seed {seed} n {n} {model.label}: w_oracle(pbma_preq_tau1)={W.get('pbma_preq_tau1', [np.nan])[0]:.2f}, "
                         f"w_oracle(stacking)={W['stacking'][0]:.2f}")
              except Exception as e:
                log.error(f"seed {seed} n {n} {model.label} failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")


if __name__ == "__main__":
    main()
