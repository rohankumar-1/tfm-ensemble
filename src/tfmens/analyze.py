"""Summarize results: paired differences vs uniform with bootstrap CIs, win rates, plots.

    python -m tfmens.analyze --dir results/pilot
    python -m tfmens.analyze --toy results/toy
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd


def load_csv(d, name):
    """Read {d}/{name} plus {d}/shards/*/{name} (from `run --shard i/N`) and drop exact duplicates.
    Returns None if no file exists. With no shards this is just pd.read_csv({d}/{name})."""
    import glob

    paths = [p for p in [os.path.join(d, name)] + sorted(glob.glob(os.path.join(d, "shards", "*", name)))
             if os.path.exists(p) and os.path.getsize(p) > 0]
    if not paths:
        return None
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    keys = [c for c in ("run_id", "model", "method", "member", "ctx_size", "seed", "n_ctx") if c in df.columns]
    return df.drop_duplicates(subset=keys or None, keep="last").reset_index(drop=True)


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def paired_table(df, ref="uniform", metrics=("nll", "acc", "ece")):
    rows = []
    keys = ["run_id", "model"]
    base = df[df.method == ref].set_index(keys)
    for (model, method), g in df[df.method != ref].groupby(["model", "method"]):
        g = g.set_index(keys)
        common = g.index.intersection(base.index)
        if len(common) == 0:
            continue
        row = {"model": model, "method": method, "n_runs": len(common)}
        for m in metrics:
            d = g.loc[common, m].values - base.loc[common, m].values
            lo, hi = boot_ci(d)
            row[f"d_{m}"] = d.mean()
            row[f"d_{m}_lo"], row[f"d_{m}_hi"] = lo, hi
        dn = g.loc[common, "nll"].values - base.loc[common, "nll"].values
        row["win_rate_nll"] = float((dn < 0).mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["model", "d_nll"])


def analyze_dir(d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_csv(d, "results.csv")
    tfm = df[df.model != "sklearn"]
    tab = paired_table(tfm)
    tab.to_csv(os.path.join(d, "paired_vs_uniform.csv"), index=False)

    by_k = tfm.groupby(["model", "method", "k"])[["acc", "nll", "ece"]].mean().reset_index()
    by_k.to_csv(os.path.join(d, "means_by_k.csv"), index=False)
    sk = df[df.model == "sklearn"].groupby(["method", "k"])[["acc", "nll", "ece"]].mean().reset_index()
    sk.to_csv(os.path.join(d, "sklearn_baselines_by_k.csv"), index=False)

    with open(os.path.join(d, "summary.md"), "w") as f:
        f.write("# Paired differences vs uniform (negative d_nll = better)\n\n")
        try:
            f.write(tab.round(4).to_markdown(index=False))
        except ImportError:  # tabulate not installed
            f.write("```\n" + tab.round(4).to_string(index=False) + "\n```")
        f.write("\n")

    # plots: NLL gain vs k for main rules; weight entropy vs k
    main_rules = [m for m in ["best_preq", "pbma_preq_tau1", "pbma_preq_tausqrt", "pbma_kfold_taun", "pbma_plus",
                              "stacking", "greedy", "rofe_uniform_members", "rofe_faithful"] if m in tfm.method.unique()]
    for model, g in tfm.groupby("model"):
        base = g[g.method == "uniform"].set_index("run_id")["nll"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for rule in main_rules:
            gr = g[g.method == rule].set_index("run_id")
            common = gr.index.intersection(base.index)
            diff = (gr.loc[common, "nll"] - base.loc[common]).groupby(gr.loc[common, "k"]).mean()
            ax[0].plot(diff.index, diff.values, marker="o", label=rule)
            if "w_entropy" in gr and gr["w_entropy"].notna().any():
                ent = gr.groupby("k")["w_entropy"].mean()
                ax[1].plot(ent.index, ent.values, marker="o", label=rule)
        ax[0].axhline(0, color="k", lw=0.8)
        ax[0].set(xscale="log", xlabel="shots per class k", ylabel="NLL − NLL(uniform)", title=f"{model}: gain vs uniform")
        ax[1].set(xscale="log", xlabel="shots per class k", ylabel="weight entropy (nats)", title="weight entropy")
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"gain_{model}.png"), dpi=130)
        plt.close(fig)
    gain_vs_geometry(d, tfm)
    cross = curve_crossing(d)
    if cross is not None:
        with open(os.path.join(d, "summary.md"), "a") as f:
            f.write("\n# Learning-curve crossing (assumption A7)\n\n")
            f.write("rank_corr = Spearman correlation of member NLLs at the first vs last prequential block; "
                    "best_same = share of runs where the member best at the last block is also best by total code length.\n\n```\n")
            f.write(cross.round(3).to_string(index=False) + "\n```\n")
    print(tab.round(4).to_string(index=False))
    if cross is not None:
        print("\nlearning-curve crossing (A7):\n" + cross.round(3).to_string(index=False))
    print(f"\nwrote summary.md, paired_vs_uniform.csv, means_by_k.csv and plots to {d}")


def gain_vs_geometry(d, tfm, rules=("stacking_pc4", "stacking", "pbma_plus")):
    """Correlate per-run NLL gain over uniform with context geometry (context_stats.csv)."""
    st = load_csv(d, "context_stats.csv")
    if st is None:
        return
    st = st.set_index("run_id")
    rows = []
    for model, g in tfm.groupby("model"):
        base = g[g.method == "uniform"].set_index("run_id").nll
        for rule in rules:
            gr = g[g.method == rule].set_index("run_id").nll
            common = gr.index.intersection(base.index).intersection(st.index)
            if len(common) < 4:
                continue
            gain = base[common] - gr[common]                      # positive = rule better than uniform
            ks = st.loc[common, "k"]
            for col in ["eff_rank", "anisotropy", "top8_var_frac", "alignment"]:
                # within-k correlations (geometry and gain both move with context size), averaged by count
                rs, ws = [], []
                for k in ks.unique():
                    idx = ks.index[ks == k]
                    if len(idx) >= 4:
                        r = _spearman(gain[idx].values, st.loc[idx, col].values)
                        if not np.isnan(r):
                            rs.append(r); ws.append(len(idx))
                rows.append(dict(model=model, rule=rule, stat=col,
                                 spearman_within_k=float(np.average(rs, weights=ws)) if rs else np.nan,
                                 spearman_pooled=_spearman(gain.values, st.loc[common, col].values), n=len(common)))
    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(os.path.join(d, "gain_vs_geometry.csv"), index=False)
        with open(os.path.join(d, "summary.md"), "a") as f:
            f.write("\n# Gain over uniform vs context geometry (Spearman)\n\n```\n" +
                    out.round(3).to_string(index=False) + "\n```\n")


def _spearman(a, b):
    ra, rb = pd.Series(a).rank().values, pd.Series(b).rank().values
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def curve_crossing(d):
    """Do members' prequential learning curves cross? Compares member rankings at small vs large context."""
    cv = load_csv(d, "curves.csv")
    if cv is None:
        return None
    rows = []
    for (run_id, model), g in cv.groupby(["run_id", "model"]):
        sizes = sorted(g.ctx_size.unique())
        if len(sizes) < 2:
            continue
        first = g[g.ctx_size == sizes[0]].set_index("member").nll
        last = g[g.ctx_size == sizes[-1]].set_index("member").nll
        total = g.groupby("member").nll.mean()
        common = first.index.intersection(last.index)
        rows.append(dict(model=model, k=int(run_id.split("|k")[1].split("|")[0]),
                         rank_corr=_spearman(first[common], last[common]),
                         best_same=float(last[common].idxmin() == total[common].idxmin())))
    if not rows:
        return None
    return pd.DataFrame(rows).groupby(["model", "k"]).mean().reset_index()


def analyze_toy(d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(os.path.join(d, "results.csv"))
    summ = df.groupby(["model", "method", "n_ctx"])[["nll", "acc", "w_oracle"]].mean().reset_index()
    summ.to_csv(os.path.join(d, "toy_summary.csv"), index=False)
    rules = ["uniform", "pbma_preq_tau1", "pbma_preq_tausqrt", "stacking", "greedy", "oracle_only", "identity_only"]
    for model, g in summ.groupby("model"):
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for r in rules:
            gr = g[g.method == r]
            if len(gr):
                ax[0].plot(gr.n_ctx, gr.w_oracle, marker="o", label=r)
                ax[1].plot(gr.n_ctx, gr.nll, marker="o", label=r)
        ax[0].set(xscale="log", xlabel="context size n", ylabel="weight on oracle view", title=f"{model}: oracle weight")
        ax[1].set(xscale="log", xlabel="context size n", ylabel="test NLL", title="test NLL")
        ax[1].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(d, f"toy_{model}.png"), dpi=130)
        plt.close(fig)
    print(summ[summ.method.isin(rules)].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir")
    ap.add_argument("--toy")
    a = ap.parse_args()
    if a.dir:
        analyze_dir(a.dir)
    if a.toy:
        analyze_toy(a.toy)


if __name__ == "__main__":
    main()
