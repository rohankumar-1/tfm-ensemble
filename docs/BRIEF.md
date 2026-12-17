# Task: Code-length–weighted ensembles for tabular foundation models (TFMs) on frozen embeddings

## Idea (one paragraph)
TFMs (TabICLv2, TabPFN) are approximately Bayesian in-context learners. When applied to frozen
image/text embeddings, current pipelines (CoMET, RoFE) apply PCA and optionally several random
rotations, then average ensemble members UNIFORMLY. We instead weight each member (a view =
rotation × PCA dim × whitening on/off) by how well it COMPRESSES THE CONTEXT, i.e. its held-out
code length on the labeled rows, computed in-context with no refitting. This is pseudo-BMA /
stacking with prequential MDL scores; with tau=1 it approximates Bayesian model averaging over a
prior extended to include the transformations.

## Hypotheses
H1. Code-length weighting (tempered pseudo-BMA or stacking) beats uniform averaging (RoFE) on NLL
    and accuracy, especially for k >= 16 shots per class.
H2. Untempered BMA (tau=1) collapses to near one-hot weights and underperforms tempered/stacking.
H3. Including PCA dimension and whitening as members lets weighting choose dimensionality
    automatically, matching or beating the best fixed d chosen in hindsight.
H4. In a controlled rotated-sparse toy task, weights concentrate on the member that undoes the
    hidden rotation.

## Setup
- Base TFMs: TabICLv2 (primary), TabPFN v2.5 (secondary). Use n_estimators=1 per member so OUR
  ensemble is the only aggregation (also report each model's default internal ensemble as a baseline).
- Encoders: at least 2 (e.g. CLIP ViT-B/16 and DINOv2 ViT-B/14 for images; one sentence encoder for text).
- Datasets: 6–10 image and text classification datasets that are standard in few-shot linear-probe
  evaluations (mix of easy/hard, 10–100 classes). Precompute and cache embeddings.
- Shots per class k ∈ {4, 8, 16, 32, 64}; test set = held-out split; 10 seeds per (dataset, k).
- Preprocessing must be fit on the CONTEXT ONLY (standardization, PCA), never on test rows.

## Members (views)
- PCA dim d ∈ {8, 16, 32, 64} (capped at n_context − 1), whitening ∈ {off, on},
  R random Haar rotations per (d, whitening), R = 8 → 64 members total. Fixed seeds.
- Also include identity rotation (plain PCA) for each (d, whitening).

## Scoring each member on the context (no test labels!)
1. Block-prequential code length: random row order; blocks with context sizes n0=16, then doubling;
   each block predicted from all previous blocks; sum of −log q(y_true). Average over 3 orderings.
2. K-fold (K=5, stratified) out-of-fold NLL.
3. (Optional) LOO via moving each row to the query side, if cheap enough.
Log compute time for every scoring method.

## Aggregation rules (all use only context-derived scores)
- uniform (= RoFE-style baseline)
- best-single (lowest code length)
- pseudo-BMA, tau = 1 (exact BMA-style)
- tempered pseudo-BMA, tau ∈ {n_scored, tuned by inner CV}  (i.e. per-sample code length)
- pseudo-BMA+ with Bayesian bootstrap (Yao et al. 2018)
- stacking: maximize sum_i log(sum_k w_k q_k(y_i)) over the simplex using out-of-fold predictions
- Caruana greedy ensemble selection (T=40, with replacement)
Final prediction always uses the FULL context with the learned weights.

## Baselines
- Each TFM default (its own internal ensemble) on PCA-64.
- RoFE (4 rotations, uniform) at their recommended settings.
- Logistic regression (tuned C by inner CV) and kNN on the raw embeddings.
- Optional: ETF preprocessing + geometric stopping criterion (Lafrance 2026), if feasible.

## Toy experiment (H4)
- x ~ N(0, Σ) in d=32 with power-law spectrum; y = sign(β^T Q x + noise) with β 3-sparse and Q a
  random orthogonal matrix. Members: Q^T (oracle de-rotation), identity, and 30 random rotations.
- Report weight on the oracle member vs n, and NLL vs the oracle-only and uniform ensembles.

## Metrics & analysis
- Accuracy, NLL, ECE (15 bins), Brier. Paired comparisons vs uniform across seeds/datasets:
  mean difference with 95% bootstrap CI, win rate.
- Plots: (a) gain over uniform vs k; (b) weight entropy vs k for each rule; (c) chosen PCA dim
  distribution; (d) gain vs embedding statistics (effective rank, anisotropy = mean pairwise cosine,
  fraction of linear-probe weight energy in top-8 PCs).

## Deliverables
- Clean repo: data/embedding caching, members, scoring, aggregation, eval, plotting; one config file
  per experiment; fixed seeds; README with exact commands.
- results/ with CSVs (one row per dataset × encoder × k × seed × method) and the plots above.
- A short REPORT.md: tables for H1–H4, compute costs, and failure cases.

## Guardrails
- No test-label leakage anywhere (weights, PCA, standardization, tau tuning all from context only).
- Same member predictions reused across aggregation rules (compute once, cache).
- If a model cannot be downloaded/run, stop and report rather than silently substituting.


