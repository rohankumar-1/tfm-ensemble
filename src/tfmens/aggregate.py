"""Turn context-only member scores into ensemble weights.

Inputs (K members, n context rows, C classes):
  L_preq[K], n_preq       block-prequential code lengths
  ll_kfold[K, n]          per-row out-of-fold log-likelihood of the true label
  oof[K, n, C]            out-of-fold probabilities (for stacking / greedy)
Every rule returns a weight vector on the simplex.
"""
from __future__ import annotations

import numpy as np


def _softmax(a):
    a = a - a.max()
    e = np.exp(a)
    return e / e.sum()


def uniform(K):
    return np.full(K, 1.0 / K)


def best_single(L):
    w = np.zeros(len(L))
    w[int(np.argmin(L))] = 1.0
    return w


def tau_value(tau, n):
    if tau == "1":
        return 1.0
    if tau == "sqrt":
        return float(np.sqrt(n))
    if tau == "n":
        return float(n)
    return float(tau)


def pseudo_bma(L, tau):
    """w_k ∝ exp(-L_k / tau). tau=1 is BMA over members given code lengths L (in nats)."""
    return _softmax(-np.asarray(L, float) / tau)


def pseudo_bma_plus(ll, draws=1000, seed=0):
    """Yao et al. (2018) pseudo-BMA+: Bayesian bootstrap over rows of per-row log-likelihoods."""
    K, n = ll.shape
    rng = np.random.default_rng(seed)
    alpha = rng.dirichlet(np.ones(n), size=draws)            # (B, n)
    elpd = n * alpha @ ll.T                                     # (B, K)
    elpd -= elpd.max(1, keepdims=True)
    w = np.exp(elpd)
    w /= w.sum(1, keepdims=True)
    return w.mean(0)


def stacking(p_true, iters=500, tol=1e-10, alpha=1.0):
    """Maximize sum_i log sum_k w_k p_true[k,i] (+ log Dirichlet(alpha) prior) over the simplex, by EM.
    p_true: (K, n) out-of-fold probabilities of the true label.
    alpha = 1: plain stacking (Yao et al. 2018). alpha > 1: MAP with a symmetric Dirichlet prior that
    shrinks toward uniform; total pseudo-count K*(alpha-1) competes with n real rows, so the shrinkage
    fades automatically as n grows."""
    K, n = p_true.shape
    p = np.clip(p_true, 1e-12, None)
    w = np.full(K, 1.0 / K)
    prev = -np.inf
    for _ in range(iters):
        mix = w @ p
        obj = np.log(mix).sum() + (alpha - 1) * np.log(np.clip(w, 1e-300, None)).sum()
        if obj - prev < tol:
            break
        prev = obj
        resp = (w[:, None] * p / mix).sum(1)                 # expected counts
        w = (resp + alpha - 1) / (n + K * (alpha - 1))
        w = np.clip(w, 0, None)
        w /= w.sum()
    return w


def greedy(p_true, rounds=40):
    """Caruana et al. (2004) ensemble selection with replacement, minimizing OOF NLL."""
    K, n = p_true.shape
    p = np.clip(p_true, 1e-12, None)
    counts = np.zeros(K)
    cur = np.zeros(n)
    for t in range(rounds):
        cand = (cur[None, :] * t + p) / (t + 1)               # (K, n)
        losses = -np.log(cand).sum(1)
        tied = np.where(losses <= losses.min() + 1e-9 * max(1.0, abs(losses.min())))[0]
        k = int(tied[np.argmin(counts[tied])])               # break ties toward the least-selected member
        counts[k] += 1
        cur = cand[k]
    return counts / counts.sum()


def all_weights(scores, y, agg_cfg, seed=0) -> dict:
    """scores: list over members of dicts from scoring.score_member. Returns {rule_name: w}."""
    K = len(scores)
    W = {"uniform": uniform(K)}
    if "L_preq" in scores[0]:
        L = np.array([s["L_preq"] for s in scores])
        n = scores[0]["n_preq"]
        W["best_preq"] = best_single(L)
        for t in agg_cfg.get("taus", ["1", "sqrt", "n"]):
            W[f"pbma_preq_tau{t}"] = pseudo_bma(L, tau_value(t, n))
    if "oof" in scores[0]:
        ll = np.stack([s["ll_kfold"] for s in scores])
        p_true = np.exp(ll)
        Lk = -ll.sum(1)
        n = ll.shape[1]
        W["best_kfold"] = best_single(Lk)
        for t in agg_cfg.get("taus", ["1", "sqrt", "n"]):
            W[f"pbma_kfold_tau{t}"] = pseudo_bma(Lk, tau_value(t, n))
        W["pbma_plus"] = pseudo_bma_plus(ll, agg_cfg.get("bb_draws", 1000), seed)
        W["stacking"] = stacking(p_true)
        # Dirichlet-regularized stacking, parameterized by TOTAL pseudo-count c (alpha - 1 = c / K):
        # behaves like uniform when n << c and like plain stacking when n >> c.
        K = p_true.shape[0]
        for c in agg_cfg.get("stacking_pseudocounts", [4, 16]):
            W[f"stacking_pc{c:g}"] = stacking(p_true, alpha=1.0 + float(c) / K)
        W["greedy"] = greedy(p_true, agg_cfg.get("greedy_rounds", 40))
    return W


def combine(P, w):
    """P: (K, nq, C) member test probabilities; w: (K,) -> (nq, C)."""
    return np.tensordot(w, P, axes=1)


def entropy(w):
    w = w[w > 0]
    return float(-(w * np.log(w)).sum())
