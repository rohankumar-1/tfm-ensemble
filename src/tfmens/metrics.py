import numpy as np


def _clip(p):
    return np.clip(p, 1e-12, 1.0)


def accuracy(p, y):
    return float((p.argmax(1) == y).mean())


def nll(p, y):
    return float(-np.log(_clip(p[np.arange(len(y)), y])).mean())


def brier(p, y):
    onehot = np.zeros_like(p)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((p - onehot) ** 2).sum(1).mean())


def ece(p, y, n_bins: int = 15):
    conf = p.max(1)
    pred = p.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def auroc(p, y):
    """Macro one-vs-rest AUROC (rank-based, ties averaged); binary -> AUROC of class 1."""
    try:
        from scipy.stats import rankdata
    except ImportError:  # numpy fallback (ties broken by order)
        def rankdata(a):
            r = np.empty(len(a)); r[np.argsort(a, kind="mergesort")] = np.arange(1, len(a) + 1); return r

    C = p.shape[1]
    classes = [1] if C == 2 else range(C)
    out = []
    for c in classes:
        pos = y == c
        n1, n0 = pos.sum(), (~pos).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(p[:, c])
        out.append((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(out)) if out else float("nan")


def all_metrics(p, y) -> dict:
    return {"acc": accuracy(p, y), "nll": nll(p, y), "ece": ece(p, y), "brier": brier(p, y), "auroc": auroc(p, y)}
