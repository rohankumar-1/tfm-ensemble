"""Geometry statistics of a labeled context (computed on the context only), used to ask WHEN
code-length weighting helps (brief, plot d):

  eff_rank       exp(entropy of normalized eigenvalues) of the standardized covariance (Roy & Vetterli)
  anisotropy     mean pairwise cosine similarity of the raw embeddings (the "cone" effect)
  top8_var_frac  share of variance in the top-8 principal components
  top8_probe_frac share of a ridge linear probe's weight energy lying in the top-8 PCs
  alignment      top8_probe_frac / top8_var_frac  (>1: label signal concentrated in high-variance
                 directions; <1: label signal lives in the low-variance tail)
"""
from __future__ import annotations

import numpy as np


def context_stats(x, y, n_top=8, ridge=1.0, max_pairs=2000, seed=0):
    x = np.asarray(x, np.float64)
    n = len(y)
    z = (x - x.mean(0)) / (x.std(0) + 1e-8)
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    lam = s ** 2
    p = lam / lam.sum()
    eff_rank = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, max_pairs), rng.integers(0, n, max_pairs)
    keep = i != j
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    anis = float((xn[i[keep]] * xn[j[keep]]).sum(1).mean())
    C = int(y.max()) + 1
    Y = np.eye(C)[y]
    Y = Y - Y.mean(0)
    alpha = np.linalg.solve(z @ z.T + ridge * n * np.eye(n), Y)   # dual ridge: W = Z^T alpha
    W = z.T @ alpha
    k = min(n_top, vt.shape[0])
    probe = float((np.linalg.norm(vt[:k] @ W) ** 2) / (np.linalg.norm(W) ** 2 + 1e-12))
    var = float(lam[:k].sum() / lam.sum())
    return dict(eff_rank=eff_rank, anisotropy=anis, top8_var_frac=var, top8_probe_frac=probe,
                alignment=probe / max(var, 1e-12))
