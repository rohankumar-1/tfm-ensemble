# Research notes (running log)

## Method in one paragraph
Weight each view (PCA width × whitening × rotation) of the frozen embeddings by how well a TFM
compresses the labeled context through it. By the chain rule, the prequential code length is
−log p(y_1:n | x_1:n, view), so weights ∝ exp(−L) are Bayesian model averaging over views — exact
only if each TFM output is the PPD of "prior ∘ view" (assumption A1). Because TFMs are not
rotation-invariant, each view induces a different effective prior; averaging over views ≈ empirical
Bayes over the TFM's prior at test time. TFMs make it cheap (scoring = forward passes, no refits)
and meaningful (their prequential code approximates the Bayes mixture code).

## Assumptions (and where they are checked)
| # | Assumption | Check in this repo |
|---|---|---|
| A1 | member outputs ≈ PPDs of prior∘view (needed for exact BMA) | compare BMA (τ=1) vs tempered vs stacking |
| A2 | exchangeable rows | benchmarks are i.i.d.; matters for grouped medical data |
| A3 | context and test i.i.d. | benchmark splits |
| A4 | views fit on full context X (unsupervised) and reused for scoring | could refit per fold (ablation, not implemented) |
| A5 | unscored first n0 rows cancel across members | same ordering for all members |
| A6 | M-closed (best transformation is in the set) | false in general → stacking |
| A7 | learning curves don't cross (score at n/2 ranks views like at n) | `curves.csv`, crossing table in summary.md |
| A8 | code-length differences exceed noise | pseudo-BMA+, seeds, regularized stacking |
| A9 | log loss is the right target | also report acc, ECE, Brier |
| A10 | model randomness small vs view differences | fixed random_state; seed variance |

## RoFE recap (Qiao et al., arXiv 2611.31049)
- Problem: TFMs standardize columns; PCA scores have unequal variances; with all n−1 PCs,
  standardization collapses labeled rows to a regular simplex (Prop 3.2).
- Fix: Haar rotation equalizes column variances (Props 4.1–4.2); must mix strong and weak directions
  (4.3). Width min(n−1, 256), 4 rotations, uniform probability averaging; gains fade for n > 1000.
- Gaps we target: uniform weights over random draws (F1); fixed width (F2); possible trade-off between
  variance equalization and keeping label signal concentrated (F4) → partial rotations.
- Corollary: an unrotated, unwhitened PCA view reaches the TFM effectively whitened (the TFM
  standardizes); whitened and unwhitened identity views are near-duplicates for scale-invariant models.

## Stand-in results (numpy models; validate machinery, NOT the hypothesis)
Hidden-rotation toy (H4), Gaussian naive Bayes (axis-aligned, rotation-sensitive), 3 seeds:

| n | uniform | stacking | stacking_pc4 | pseudo-BMA+ | oracle view |
|---|---|---|---|---|---|
| 32 | **0.734** | 0.859 | 0.749 | 0.827 | 1.186 |
| 128 | 0.478 | 0.455 | **0.454** | 0.461 | 0.494 |
| 512 | 0.401 | **0.336** | 0.343 | 0.337 | 0.337 |

Weight on the oracle view (stacking): 0.09 → 0.31 → 0.56 → 0.68 → 0.84 for n = 32 … 512.
- Weighting finds the right view as n grows; uniform wins at small n (scores too noisy).
- Exact BMA (τ=1) is noisier than stacking (H2-consistent).
- Dirichlet-regularized stacking with a fixed TOTAL pseudo-count c (α−1 = c/K) interpolates:
  ≈ uniform when n ≪ c, ≈ stacking when n ≫ c. c = 4 is a good default in the toy.
- The rotation-invariant centroid model gives exactly uniform weights (sanity check).

Synthetic anisotropic "embeddings", naive Bayes: rotations (RoFE-style) hurt an axis-aligned learner
badly; weighting concentrates on unrotated PCA-32 (NLL 0.038 vs uniform 0.412 at k = 64). TFMs are far
less axis-dependent than naive Bayes, so expect much smaller effects with real models.

## Implementation notes from reading the installed libraries (tabicl 2.2.1, tabpfn 10.5.0, transformers 5.27)
- tabpfn `ModelVersion`: V2, V2_5, V2_6, V3, V3_5, V3_5_FAST. `create_default_for_version` applies our
  overrides (n_estimators=1, device, random_state). Classification limit: 10 classes.
- tabpfn license: not on Hugging Face (repo not gated). `tabpfn/browser_auth.py` checks a Prior Labs token
  (`TABPFN_TOKEN` or `~/.cache/tabpfn/auth_token`); without one and without a terminal it raises
  TabPFNLicenseError (likely cause of the first silent toy crash). Run smoke.py interactively once.
- tabpfn rebuilds the model each fit unless `TABPFN_MODEL_CACHE_SIZE` > 0 → we set it to 2.
- tabicl re-reads its checkpoint from disk in every fit() → our wrapper loads once and reuses the weights.
- transformers 5: `CLIPModel.get_image_features` returns a BaseModelOutputWithPooling (projected embedding in
  `pooler_output`), not a tensor → handled in embed.py.

## Open questions / next steps
1. Real-model pilot: does weighting beat faithful RoFE? At which n does it start to help?
2. Do partial rotations (mix 0.3) get weight with TFMs (F4)?
3. Crossing learning curves (A7) with TFMs: if frequent, prefer K-fold scores over prequential.
4. Phase 2: continuous search (learned rotation, low-rank steering) on K-fold NLL with shrinkage.

## 2026-12-16: MPS abort on macOS 14.3.1
smoke.py died with `-[MPSNDArray initWithBuffer:offset:descriptor:]: unrecognized selector` inside
`at::native::_mps_linear` (first F.linear on MPS, in TabICL). torch 2.15.0 wheel is tagged
`macosx_14_0_arm64` but calls a Metal API missing on macOS 14.3.1 → Objective-C abort (uncatchable).
Mitigation in code: `models.mps_works()` probes MPS in a subprocess (cached in results/device_probe.json);
`device: auto` / `mps` falls back to CPU if the probe fails. Real fixes: update macOS (try latest 14.7.x,
else 15+), or pin an older torch/torchvision pair.
- Smoke test (CPU fallback) passed: TabICL 0.13 s / call and TabPFN-3.5 0.30 s / call after warm-up on a
  tiny task; Prior Labs license accepted and cached. GPU access deferred → `configs/pilot_cpu.yaml`
  (~3.6k forward passes per model, 3k/1k embeddings per dataset).
