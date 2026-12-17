"""Context-only scores for one member (a model + a view).

* Block-prequential code length: order the context (first block stratified so every class appears
  when possible), predict each block from all previous rows; context sizes double from n0.
  L_preq = sum over scored rows of -log q(y_true)   [averaged over orderings].
  The first n0 rows are not scored; this offset is identical for every member, so it cancels in weights.
* K-fold: stratified folds, out-of-fold probabilities for EVERY context row (used by stacking,
  greedy selection and pseudo-BMA+). L_kfold = sum_i -log q_oof(y_i).

Scored rows are always on the QUERY side, never in the context they are predicted from.
"""
from __future__ import annotations

import numpy as np


def stratified_order(y, rng):
    """Permutation whose first C entries contain one row of each class (in random order)."""
    idx = rng.permutation(len(y))
    first, rest, seen = [], [], set()
    for i in idx:
        if y[i] not in seen:
            seen.add(y[i])
            first.append(i)
        else:
            rest.append(i)
    rng.shuffle(first)
    return np.array(first + rest, dtype=int)


def prequential_blocks(n: int, n0: int):
    bounds, b = [], min(n0, n)
    while b < n:
        e = min(2 * b, n)
        bounds.append((b, e))
        b = e
    return bounds


def stratified_folds(y, k, rng):
    folds = np.empty(len(y), dtype=int)
    offset = 0
    for c in np.unique(y):
        ids = rng.permutation(np.where(y == c)[0])
        folds[ids] = (np.arange(len(ids)) + offset) % k
        offset += len(ids)
    return folds


def _true_ll(p, y):
    return np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))


def score_member(model, x, y, n_classes, cfg, seed):
    """x: context features already transformed by the view. Returns dict with
    L_preq, n_preq, oof (n, C), ll_kfold (n,), L_kfold."""
    out = {}
    pq = cfg.get("prequential")
    if pq:
        n0 = max(int(pq.get("n0", 16)), n_classes)
        Ls, ns, curves = [], [], []
        blocks = prequential_blocks(len(y), n0)
        for o in range(int(pq.get("orderings", 1))):
            rng = np.random.default_rng([seed, 1000 + o])
            order = stratified_order(y, rng)
            L, cnt, curve = 0.0, 0, []
            for b, e in blocks:
                ctx, q = order[:b], order[b:e]
                p = model.predict_proba(x[ctx], y[ctx], x[q], n_classes, seed=seed)
                ll = _true_ll(p, y[q])
                L -= ll.sum()
                cnt += len(q)
                curve.append(-ll.mean())
            Ls.append(L)
            ns.append(cnt)
            curves.append(curve)
        out["L_preq"] = float(np.mean(Ls))
        out["n_preq"] = int(np.mean(ns))
        # learning curve: mean NLL of each block, indexed by its context size (for crossing-curve checks)
        out["preq_curve"] = np.asarray(curves, np.float32).mean(0)
        out["preq_ctx_sizes"] = np.array([b for b, _ in blocks], np.int32)
    kf = cfg.get("kfold")
    if kf:
        k = int(kf.get("k", 5))
        folds = stratified_folds(y, k, np.random.default_rng([seed, 2000]))
        oof = np.zeros((len(y), n_classes))
        for f in range(k):
            te = folds == f
            if not te.any():
                continue
            oof[te] = model.predict_proba(x[~te], y[~te], x[te], n_classes, seed=seed)
        ll = _true_ll(oof, y)
        out["oof"] = oof.astype(np.float32)
        out["ll_kfold"] = ll.astype(np.float32)
        out["L_kfold"] = float(-ll.sum())
    return out


def passes_per_member(n: int, n_classes: int, cfg) -> int:
    """Number of model calls score_member + one final prediction will make (for cost projection)."""
    total = 1
    pq = cfg.get("prequential")
    if pq:
        n0 = max(int(pq.get("n0", 16)), n_classes)
        total += len(prequential_blocks(n, n0)) * int(pq.get("orderings", 1))
    kf = cfg.get("kfold")
    if kf:
        total += int(kf.get("k", 5))
    return total
