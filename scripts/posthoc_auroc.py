"""Post-hoc AUROC for every weighting rule, from cached member outputs + weights.csv (no model calls).
    python scripts/posthoc_auroc.py --config configs/pilot_cpu.yaml
Writes <out_dir>/auroc.csv. Baselines that are not cached (rofe_faithful, default_ensemble) are skipped.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
try:
    from tfmens.metrics import auroc
except Exception:
    auroc = None
from tfmens.run import load_cfg, load_pair, test_subset  # noqa: E402


def _auroc_np(p, y):  # numpy fallback (no ties handling beyond argsort order)
    C = p.shape[1]
    res = []
    for c in ([1] if C == 2 else range(C)):
        pos = y == c
        n1, n0 = pos.sum(), (~pos).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = np.empty(len(y)); r[np.argsort(p[:, c], kind="mergesort")] = np.arange(1, len(y) + 1)
        res.append((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(res))


ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
cfg = load_cfg(a.config)
f_auc = auroc
try:
    import scipy  # noqa: F401
except ImportError:
    f_auc = _auroc_np
W = pd.read_csv(os.path.join(cfg["out_dir"], "weights.csv"))
cache = os.path.join("results", "cache", cfg["name"])
rows, ytest = [], {}
for (run_id, model), g in W.groupby(["run_id", "model"]):
    ds, enc = run_id.split("|")[:2]
    if (ds, enc) not in ytest:
        _, _, _, yall = load_pair(cfg, ds, enc)
        ytest[(ds, enc)] = yall[test_subset(len(yall), cfg.get("n_test"))]
    y = ytest[(ds, enc)]
    d = os.path.join(cache, run_id.replace("|", "__"), model)
    members = list(dict.fromkeys(g.member))
    if not all(os.path.exists(os.path.join(d, m + ".npz")) for m in members):
        continue
    P = np.stack([np.load(os.path.join(d, m + ".npz"))["P"].astype(np.float64) for m in members])
    for method, gm in g.groupby("method"):
        w = gm.set_index("member").loc[members, "w"].values
        Pe = np.tensordot(w / w.sum(), P, axes=1)
        rows.append(dict(run_id=run_id, model=model, method=method, k=int(run_id.split("|k")[1].split("|")[0]),
                         auroc=f_auc(Pe, y), acc=float((Pe.argmax(1) == y).mean())))
    for i, m in enumerate(members):
        if "_r-1" in m:
            rows.append(dict(run_id=run_id, model=model, method=f"single_{m}", k=int(run_id.split("|k")[1].split("|")[0]),
                             auroc=f_auc(P[i], y), acc=float((P[i].argmax(1) == y).mean())))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(cfg["out_dir"], "auroc.csv"), index=False)
print(out.pivot_table(index="method", columns=["model", "k"], values="auroc", aggfunc="mean").round(4).to_string())
