"""Main experiment loop.

    python -m tfmens.run --config configs/pilot.yaml --dry-run   # count forward passes / project time
    python -m tfmens.run --config configs/pilot.yaml             # run (resumable)

For each (pair, shots k, seed): sample a k-per-class context from the train pool, fit every view on
the context X only, and for each model and view compute (a) context-only scores and (b) test-set
probabilities. Member outputs are cached (float32, compressed) under results/cache/<name>/ so that
aggregation rules never trigger recomputation; set `cache: false` in the config to save disk.
Outputs: {out_dir}/results.csv, weights.csv, curves.csv, timing.csv and run.log (incl. tracebacks).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
import traceback

import numpy as np
import yaml

from . import aggregate as agg
from .logutil import get_logger
from .metrics import all_metrics
from .models import build_model
from .scoring import passes_per_member, score_member
from .stats import context_stats
from .views import ViewFitter, ViewSpec, make_view_specs

RESULT_FIELDS = ["run_id", "pair", "dataset", "encoder", "k", "seed", "model", "method",
                 "acc", "nll", "ece", "brier", "auroc", "w_entropy", "w_max", "eff_dim", "n_members", "n_ctx", "n_classes"]


# ----------------------------------------------------------------------------- helpers
def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def sample_context(y_pool, k, seed, classes):
    rng = np.random.default_rng([seed, 7])
    idx = []
    for c in classes:
        ids = np.where(y_pool == c)[0]
        idx.extend(rng.choice(ids, size=min(k, len(ids)), replace=False))
    return np.array(rng.permutation(idx), dtype=int)


def test_subset(n_total, n_test):
    if n_test is None or n_total <= n_test:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(12345).choice(n_total, n_test, replace=False))


class CsvAppender:
    def __init__(self, path, fields):
        self.path, self.fields = path, fields
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        if not new:  # append with the EXISTING header so older files never get misaligned columns
            with open(path) as f:
                header = next(csv.reader(f), None)
            if header:
                self.fields = fields = header
        self.f = open(path, "a", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields, extrasaction="ignore")
        if new:
            self.w.writeheader()
            self.f.flush()

    def write(self, row):
        self.w.writerow(row)
        self.f.flush()


def done_keys(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    with open(path) as f:
        return {(r["run_id"], r["model"], r["method"]) for r in csv.DictReader(f)}


def completed_runs(timing_path):
    """(run_id, model) pairs whose run finished INCLUDING baselines (timing row written with status ok)."""
    if not os.path.exists(timing_path) or os.path.getsize(timing_path) == 0:
        return set()
    with open(timing_path) as f:
        return {(r["run_id"], r["model"]) for r in csv.DictReader(f) if r.get("status", "ok") == "ok"}


def drop_partial_rows(writers, run_id, label):
    """Remove rows of an interrupted (run_id, model) from results/weights/curves CSVs before redoing it."""
    for key in ("results", "weights", "curves"):
        w = writers[key]
        w.f.flush()
        with open(w.path) as f:
            rows = list(csv.DictReader(f))
        keep = [r for r in rows if not (r.get("run_id") == run_id and r.get("model") == label)]
        if len(keep) != len(rows):
            with open(w.path, "w", newline="") as f:
                dw = csv.DictWriter(f, fieldnames=w.fields, extrasaction="ignore")
                dw.writeheader()
                dw.writerows(keep)
            w.f.close()
            w.f = open(w.path, "a", newline="")
            w.w = csv.DictWriter(w.f, fieldnames=w.fields, extrasaction="ignore")


def view_specs_from_cfg(cfg):
    v = cfg["views"]
    return make_view_specs(v["dims"], v["whiten"], v["n_rotations"], v.get("mixes", [1.0]),
                           v.get("whiten_rotations", True))


def dedupe_specs(fitter, specs):
    seen, out = set(), []
    for s in specs:
        k = fitter.key(s)
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def load_pair(cfg, ds, enc):
    path = os.path.join(cfg.get("data_dir", "data/emb"), f"{ds}__{enc}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing; run: python -m tfmens.embed --dataset {ds} --encoder {enc}")
    z = np.load(path, allow_pickle=False)
    f = lambda a: np.asarray(a, np.float32)  # embeddings may be stored as float16
    return f(z["X_train"]), z["y_train"].astype(int), f(z["X_test"]), z["y_test"].astype(int)


# ----------------------------------------------------------------------------- member cache
def member_outputs(model, fitter, spec, xc_raw, yc, xq_raw, C, scfg, seed, cache_path):
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path)
        sc = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files if k != "P"}
        return z["P"].astype(np.float64), sc
    view = fitter.fit(spec)
    xc, xq = view.transform(xc_raw), view.transform(xq_raw)
    sc = score_member(model, xc, yc, C, scfg, seed)
    P = model.predict_proba(xc, yc, xq, C, seed=seed)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, P=P.astype(np.float16), **sc)   # float16 is ample for probs >= eps
    return P, sc


# ----------------------------------------------------------------------------- sklearn baselines
def sklearn_baselines(xc, yc, xq, C, seed, which):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    out = {}
    sc = StandardScaler().fit(xc)
    a, b = sc.transform(xc), sc.transform(xq)
    cv = int(max(2, min(5, np.bincount(yc).min())))
    if which.get("logreg"):
        m = LogisticRegressionCV(Cs=10, cv=cv, max_iter=2000, random_state=seed).fit(a, yc)
        P = np.full((len(b), C), 1e-6); P[:, m.classes_] = m.predict_proba(b); out["logreg"] = P / P.sum(1, keepdims=True)
    if which.get("knn"):
        k = int(max(1, min(10, len(yc) // C)))
        m = KNeighborsClassifier(n_neighbors=k, weights="distance").fit(a, yc)
        P = np.full((len(b), C), 1e-3); P[:, m.classes_] += m.predict_proba(b); out["knn"] = P / P.sum(1, keepdims=True)
    return out


def _default_ensemble_model(model, cfg, eps, device):
    m_de = getattr(model, "_default_ens", None)
    if m_de is None:
        mspec = next(m for m in cfg["models"] if m.get("label", m["name"]) == model.label)
        n_def = cfg.get("baselines", {}).get("default_n_estimators")   # None = the model's own default
        m_de = build_model({**mspec, "n_estimators": n_def}, eps, device)
        model._default_ens = m_de
    return m_de


# ----------------------------------------------------------------------------- one (run, model)
def run_model(model, cfg, meta, fitter, specs, Xc, yc, Xte, yte, C, seed, writers, cache_root, eps, device):
    R, Wf, Cf = writers["results"], writers["weights"], writers["curves"]
    base = cfg.get("baselines", {})
    run_id = meta["run_id"]
    Ps, scores = [], []
    for spec in specs:
        cp = None
        if cfg.get("cache", True):
            cp = os.path.join(cache_root, run_id.replace("|", "__"), model.label, spec.name + ".npz")
        P, sc = member_outputs(model, fitter, spec, Xc, yc, Xte, C, cfg["scoring"], seed, cp)
        Ps.append(P)
        scores.append(sc)
        if "preq_curve" in sc:
            for n_ctx, v in zip(sc["preq_ctx_sizes"], sc["preq_curve"]):
                Cf.write(dict(run_id=run_id, model=model.label, member=spec.name, ctx_size=int(n_ctx), nll=float(v)))
    P = np.stack(Ps)
    W = agg.all_weights(scores, yc, cfg.get("aggregation", {}), seed)
    dims = np.array([fitter.d_eff(s) for s in specs], float)
    common = {**meta, "model": model.label, "n_members": len(specs)}
    for rule, w in W.items():
        R.write({**common, "method": rule, **all_metrics(agg.combine(P, w), yte),
                 "w_entropy": agg.entropy(w), "w_max": float(w.max()), "eff_dim": float(w @ dims)})
        for s, wk, sc in zip(specs, w, scores):
            Wf.write(dict(run_id=run_id, model=model.label, method=rule, member=s.name, w=round(float(wk), 6),
                          L_preq=sc.get("L_preq", ""), L_kfold=sc.get("L_kfold", "")))
    # single identity views (fixed-d references) and the hindsight ceiling (uses test labels: NOT a method)
    for i, s in enumerate(specs):
        if s.rot == -1:
            R.write({**common, "method": f"single_{s.name}", **all_metrics(P[i], yte)})
    test_nll = [all_metrics(P[i], yte)["nll"] for i in range(len(specs))]
    R.write({**common, "method": "oracle_best_member_HINDSIGHT", **all_metrics(P[int(np.argmin(test_nll))], yte)})
    # RoFE-style from the member cache: uniform over the first n_rot full rotations at (dim, whiten)
    if base.get("rofe"):
        rb = base["rofe"]
        d_target = min(rb["dim"], fitter.n - 1)
        sel = [i for i, s in enumerate(specs) if fitter.d_eff(s) == d_target and s.whiten == rb.get("whiten", False)
               and 0 <= s.rot < rb["n_rot"] and s.mix >= 1]
        if sel:
            R.write({**common, "method": "rofe_uniform_members", **all_metrics(P[sel].mean(0), yte)})
    if model.name in ("centroid", "gnb"):
        return
    # faithful RoFE: d = min(n-1, dim), n_rot Haar rotations, each with the TFM's DEFAULT internal ensemble
    if base.get("rofe_faithful"):
        rf = base["rofe_faithful"]
        m_de = _default_ensemble_model(model, cfg, eps, device)
        Pr = []
        for r in range(rf.get("n_rot", 4)):
            v = fitter.fit(ViewSpec(rf.get("dim", 256), False, r))
            Pr.append(m_de.predict_proba(v.transform(Xc), yc, v.transform(Xte), C, seed=seed))
        R.write({**common, "method": "rofe_faithful", **all_metrics(np.mean(Pr, 0), yte)})
    # each TFM with its own default internal ensemble on plain PCA (CoMET-style)
    if base.get("default_ensemble"):
        de = base["default_ensemble"]
        m_de = _default_ensemble_model(model, cfg, eps, device)
        v = fitter.fit(ViewSpec(de["dim"], False, -1))
        Pd = m_de.predict_proba(v.transform(Xc), yc, v.transform(Xte), C, seed=seed)
        R.write({**common, "method": f"default_ensemble_pca{de['dim']}", **all_metrics(Pd, yte)})


# ----------------------------------------------------------------------------- main loop
def parse_shard(spec):
    """'i/N' -> (i, N) with 0 <= i < N; None -> (0, 1)."""
    if not spec:
        return 0, 1
    i, n = (int(v) for v in str(spec).split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"bad shard '{spec}': expected i/N with 0 <= i < N")
    return i, n


def run(cfg, limit=None, shard=None):
    si, sn = parse_shard(shard)
    out = cfg["out_dir"]
    if sn > 1:
        # each shard writes its own files (no concurrent appends); analyze.py merges out_dir + out_dir/shards/*
        out = os.path.join(cfg["out_dir"], "shards", f"shard{si}of{sn}")
    log = get_logger(out)
    if sn > 1:
        log.info(f"shard {si}/{sn}: processing every {sn}-th (pair, k, seed) run starting at {si}")
    cache_root = os.path.join("results", "cache", cfg["name"])
    res_path = os.path.join(out, "results.csv")
    done = done_keys(res_path) | done_keys(os.path.join(cfg["out_dir"], "results.csv"))
    completed = completed_runs(os.path.join(out, "timing.csv")) | completed_runs(os.path.join(cfg["out_dir"], "timing.csv"))
    writers = {
        "results": CsvAppender(res_path, RESULT_FIELDS),
        "weights": CsvAppender(os.path.join(out, "weights.csv"), ["run_id", "model", "method", "member", "w", "L_preq", "L_kfold"]),
        "curves": CsvAppender(os.path.join(out, "curves.csv"), ["run_id", "model", "member", "ctx_size", "nll"]),
        "stats": CsvAppender(os.path.join(out, "context_stats.csv"),
                             ["run_id", "pair", "k", "seed", "eff_rank", "anisotropy", "top8_var_frac", "top8_probe_frac", "alignment"]),
        "timing": CsvAppender(os.path.join(out, "timing.csv"), ["run_id", "model", "n_ctx", "n_classes", "n_members", "calls", "seconds", "status"]),
    }
    eps, device = float(cfg.get("eps", 1e-4)), cfg.get("device", "auto")
    models = []
    for m in cfg["models"]:
        try:
            models.append(build_model(m, eps, device))
            log.info(f"model ready: {m}")
        except Exception as e:
            log.error(f"could not build model {m}: {type(e).__name__}: {e}\n{traceback.format_exc()}")
    all_specs = view_specs_from_cfg(cfg)
    base = cfg.get("baselines", {})
    n_runs = 0
    run_index = -1

    for ds, enc in cfg["pairs"]:
        try:
            Xtr, ytr, Xte_all, yte_all = load_pair(cfg, ds, enc)
        except FileNotFoundError as e:
            log.error(str(e))
            run_index += len(cfg["shots"]) * len(cfg["seeds"])   # keep shard assignment stable
            continue
        te = test_subset(len(yte_all), cfg.get("n_test"))
        Xte, yte = Xte_all[te], yte_all[te]
        classes = np.unique(np.concatenate([ytr, yte]))
        C = int(classes.max()) + 1
        for k in cfg["shots"]:
            for seed in cfg["seeds"]:
                run_index += 1
                if run_index % sn != si:
                    continue
                run_id = f"{ds}|{enc}|k{k}|s{seed}"
                ctx = sample_context(ytr, k, seed, classes)
                Xc, yc = Xtr[ctx], ytr[ctx]
                meta = dict(run_id=run_id, pair=f"{ds}|{enc}", dataset=ds, encoder=enc, k=k, seed=seed,
                            n_ctx=len(yc), n_classes=C)
                fitter = ViewFitter(Xc, rot_seed=seed)
                specs = dedupe_specs(fitter, all_specs)
                if not any(key[0] == run_id for key in done):
                    try:
                        writers["stats"].write(dict(run_id=run_id, pair=meta["pair"], k=k, seed=seed, **context_stats(Xc, yc)))
                    except Exception as e:
                        log.warning(f"[{run_id}] context stats failed: {e}")

                todo = {b for b in ("logreg", "knn") if base.get(b) and (run_id, "sklearn", b) not in done}
                if todo:
                    try:
                        for name, P in sklearn_baselines(Xc, yc, Xte, C, seed, {b: True for b in todo}).items():
                            writers["results"].write({**meta, "model": "sklearn", "method": name, **all_metrics(P, yte)})
                    except Exception as e:
                        log.warning(f"[{run_id}] sklearn baselines skipped: {type(e).__name__}: {e}")

                for model in models:
                    if (run_id, model.label) in completed:
                        continue
                    if (run_id, model.label, "uniform") in done:
                        # interrupted mid-run (e.g. during baselines): members reload from cache; drop the
                        # partial rows of this (run, model) so it can be redone cleanly
                        drop_partial_rows(writers, run_id, model.label)
                    if model.max_classes is not None and C > model.max_classes:
                        if seed == cfg["seeds"][0] and k == cfg["shots"][0]:
                            log.warning(f"{model.label} supports <= {model.max_classes} classes; skipping {ds} ({C} classes)")
                        continue
                    c0, s0, t0 = model.n_calls, model.seconds, time.time()
                    status = "ok"
                    try:
                        run_model(model, cfg, meta, fitter, specs, Xc, yc, Xte, yte, C, seed, writers,
                                  cache_root, eps, device)
                    except Exception as e:
                        status = f"error: {type(e).__name__}"
                        log.error(f"[{run_id}] {model.label} failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
                    writers["timing"].write(dict(run_id=run_id, model=model.label, n_ctx=len(yc), n_classes=C,
                                                 n_members=len(specs), calls=model.n_calls - c0,
                                                 seconds=round(model.seconds - s0, 3), status=status))
                    log.info(f"[{run_id}] {model.label}: {status}, {len(specs)} members, "
                             f"{model.n_calls - c0} calls, {time.time() - t0:.1f}s")
                n_runs += 1
                if limit and n_runs >= limit:
                    return


# ----------------------------------------------------------------------------- cost projection
def _interp_time(bench, n):
    ns = np.array(sorted(int(k) for k in bench))
    ts = np.array([bench[str(k)] for k in ns])
    return float(np.exp(np.interp(np.log(n), np.log(ns), np.log(ts))))


def dry_run(cfg, bench_path="results/bench.json"):
    all_specs = view_specs_from_cfg(cfg)
    bench = json.load(open(bench_path)) if os.path.exists(bench_path) else None
    total_calls, total_sec = {}, {}
    rf = cfg.get("baselines", {}).get("rofe_faithful")
    de = cfg.get("baselines", {}).get("default_ensemble")
    for ds, enc in cfg["pairs"]:
        try:
            _, ytr, _, yte = load_pair(cfg, ds, enc)
            C = int(max(ytr.max(), yte.max())) + 1
        except FileNotFoundError:
            C = {"cifar100": 100, "dtd": 47, "ag_news": 4}.get(ds, 10)
        for k in cfg["shots"]:
            n = k * C
            n_members = len({(min(s.d, n - 1), s.whiten, s.rot, s.mix if s.rot >= 0 else 1.0) for s in all_specs})
            per = n_members * passes_per_member(n, C, cfg["scoring"])
            extra = (rf.get("n_rot", 4) if rf else 0) + (1 if de else 0)   # default-ensemble calls (~8x cost each)
            for m in cfg["models"]:
                lab = m.get("label", m["name"])
                if m["name"] == "tabpfn" and C > 10:
                    continue
                calls = (per + 8 * extra) * len(cfg["seeds"])
                total_calls[lab] = total_calls.get(lab, 0) + calls
                if bench and lab in bench:
                    total_sec[lab] = total_sec.get(lab, 0) + calls * _interp_time(bench[lab], max(n, 16))
    for lab, c in total_calls.items():
        line = f"{lab:>10}: ~{c:,} single-estimator forward-pass equivalents"
        if lab in total_sec:
            line += f"  ~ {total_sec[lab] / 3600:.1f} h (from {bench_path})"
        print(line)
    if not bench:
        print(f"(no {bench_path}; run `python scripts/bench.py --config <cfg>` to get time estimates)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="stop after this many (pair,k,seed) runs")
    ap.add_argument("--shard", default=None, help="i/N: run only every N-th (pair,k,seed) run, starting at i "
                                                  "(launch N processes to share a GPU; see scripts/run_sharded.sh)")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.dry_run:
        dry_run(cfg)
    else:
        run(cfg, a.limit, a.shard)


if __name__ == "__main__":
    main()
