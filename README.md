# tfm-ensemble — code-length–weighted ensembles of tabular foundation models on embeddings

**Idea.** TFMs (TabICLv2, TabPFN-3.5) applied to frozen image/text embeddings are usually fed several
"views" of the data (PCA, random rotations — CoMET/RoFE) whose predictions are averaged *uniformly*.
We weight each view by how well it **compresses the labeled context** — its held-out code length
(block-prequential or K-fold NLL), computed in-context with no refitting — i.e. pseudo-BMA /
stacking with prequential-MDL scores. Full brief: [`docs/BRIEF.md`](docs/BRIEF.md). Running log of assumptions, findings and
library notes: [`docs/NOTES.md`](docs/NOTES.md).

## Setup (Apple Silicon)

```bash
./scripts/setup_mac.sh                 # creates .venv with torch, tabicl, tabpfn, transformers, ...
source .venv/bin/activate
# TabPFN-3.5 license: on the first fit, tabpfn opens a Prior Labs browser login to accept the license
# (unless already accepted); the token is then cached. No Hugging Face step needed (docs/MODELS.md).
export PYTORCH_ENABLE_MPS_FALLBACK=1
python scripts/smoke.py                # run interactively once; output also saved to results/smoke.log
python tests/test_core.py              # unit tests (numpy only)
```

See [`docs/MODELS.md`](docs/MODELS.md) for pinning the TabPFN checkpoint (3.5 vs the package default).

## Run order

One command for the whole pilot (stops at the first failing stage; restart from a stage with e.g.
`./scripts/run_pilot.sh embed`):

```bash
./scripts/run_pilot.sh
PILOT_CONFIG=configs/pilot_cpu.yaml ./scripts/run_pilot.sh embed   # CPU-sized pilot (no GPU), from the embed stage
```

Or stage by stage:

```bash
# 0) pipeline check without GPU/downloads (numpy stub model, synthetic data; ~2 s)
python scripts/make_stub_data.py && python -m tfmens.run --config configs/stub.yaml && python -m tfmens.analyze --dir results/stub
python -m tfmens.toy --config configs/toy_stub.yaml   # stub toy: all weights equal (the stub model is rotation-invariant)

# 1) embeddings for the pilot (downloads CIFAR-10, Fashion-MNIST, AG News + DINOv2 / MPNet)
python -m tfmens.embed --config configs/pilot.yaml

# 2) time a forward pass per model and project the pilot's runtime BEFORE launching
python scripts/bench.py --config configs/pilot.yaml

# 3) toy experiment (H4: does weighting find the view that undoes a hidden rotation?)
python -m tfmens.toy --config configs/toy.yaml && python -m tfmens.analyze --toy results/toy

# 4) pilot (resumable; member outputs cached under results/cache/)
python -m tfmens.run --config configs/pilot.yaml --dry-run
python -m tfmens.run --config configs/pilot.yaml
python -m tfmens.analyze --dir results/pilot

# 5) full study: same commands with configs/full.yaml (dry-run first!)
```

Use `--limit N` on `tfmens.run` to stop after N (dataset, k, seed) runs — handy for a first timing check.

**On a GPU (e.g. one L40S): run shards in parallel.** Calls are small, so one process leaves most of the GPU idle:

```bash
python scripts/bench.py --config configs/full.yaml        # measure first
./scripts/run_sharded.sh configs/full.yaml 6               # 6 processes share the GPU; analyze merges shards
GPUS="0 1" ./scripts/run_sharded.sh configs/full.yaml 8    # several GPUs: shards round-robin over devices
```

`--shard i/N` processes every N-th (dataset, k, seed) run; shards write to `<out_dir>/shards/` and are
resumable like normal runs. Verified: merged shard results are identical to an unsharded run.

## Layout

| Path | What |
|---|---|
| `src/tfmens/views.py` | standardize → PCA(d) → [whiten] → [Haar or partial rotation]; fit on context X only; duplicate views (capped d) dropped |
| `src/tfmens/models.py` | `TabICLModel`, `TabPFNModel` (n_estimators=1 per view; weights loaded once), numpy stand-ins `CentroidModel` (rotation-invariant) and `GaussianNBModel` (axis-aligned) |
| `src/tfmens/scoring.py` | block-prequential code length + stratified K-fold OOF probabilities (scored rows always on the query side) |
| `src/tfmens/aggregate.py` | uniform, best-single, pseudo-BMA (τ = 1, √n, n), pseudo-BMA+ (Bayesian bootstrap), stacking (EM), Dirichlet-regularized stacking (`stacking_pc<c>`), Caruana greedy |
| `src/tfmens/stats.py` | context geometry: effective rank, anisotropy, top-8 variance share, label–variance alignment |
| `src/tfmens/run.py` | experiment loop, member cache, baselines (RoFE-style, default ensemble, single views, logreg/kNN), `--dry-run` cost projection |
| `src/tfmens/toy.py` | hidden-rotation sparse toy (H4) |
| `src/tfmens/embed.py` | frozen-embedding extraction (DINOv2, CLIP B/16, MPNet) |
| `src/tfmens/analyze.py` | paired differences vs uniform with bootstrap CIs, win rates, plots |
| `configs/` | `stub`, `toy`, `pilot`, `full` |

## Outputs (`results/<name>/`)

- `results.csv` — one row per (dataset, encoder, k, seed, model, method): acc, NLL, ECE, Brier, weight entropy, max weight, weight-averaged PCA dim
- `weights.csv` — every member's weight and code lengths per rule
- `curves.csv` — each member's prequential learning curve (mean NLL per block vs context size)
- `context_stats.csv` — geometry of each labeled context (see `stats.py`)
- `timing.csv` — forward passes, seconds and status (ok / error) per run
- `run.log` — progress and full tracebacks of any failure (a failing model is logged and skipped)
- after `analyze`: `summary.md` (incl. learning-curve crossing check, assumption A7), `paired_vs_uniform.csv`, `means_by_k.csv`, `gain_<model>.png`

Baselines: `rofe_faithful` (RoFE as published: min(n−1,256) dims, 4 Haar rotations, the TFM's default ensemble),
`rofe_uniform_members` (uniform over cached rotated members), `default_ensemble_pca*` (CoMET-style),
`single_*` (one fixed view), `logreg`/`knn` (sklearn on raw embeddings).

## Disk use

Embeddings are stored as float16 (~10–20 MB per dataset × encoder); `tfmens.embed` deletes downloaded
archives after extraction (`--keep-archives` to keep them). Member outputs are cached as float16
(~50 MB for the pilot); set `cache: false` to skip caching (resume still works per run, but
re-aggregating with new rules then requires recomputation). Model weights live in `~/.cache`
(Hugging Face / TabPFN), outside this folder.

`oracle_best_member_HINDSIGHT` uses test labels and is a reference ceiling only — never a method.

## Notes / known limitations

- Views are fit once on the full context X (unsupervised, no labels); scoring and final prediction share them.
- The first n0 rows are not scored by the prequential code; the offset is identical across members, so it cancels in the weights.
- Classes absent from a sub-context get probability `eps` (config) and rows are renormalized.
- The pilot uses ≤10-class datasets so TabPFN needs no many-class wrapper; check TabPFN-3.5's class limit before adding CIFAR-100 / DTD for it.
- TFMs standardize columns internally, so an unrotated, unwhitened PCA view reaches the model effectively whitened; the meaningful contrast is rotated-unwhitened (Euclidean geometry, RoFE) vs whitened (Mahalanobis).
- Planned Phase 2 (not implemented): continuous search — learned orthogonal rotation and low-rank steering vectors optimized on K-fold NLL.
# tfm-ensemble
