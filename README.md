# tfm-ensemble

**Code-length–weighted ensembles of tabular foundation models (TFMs) on frozen embeddings.**

TFMs such as [TabICLv2](https://github.com/soda-inria/tabicl) and [TabPFN-3.5](https://github.com/PriorLabs/TabPFN)
can classify frozen image/text embeddings in-context. Current pipelines (CoMET, RoFE) feed them several
"views" of the embeddings — PCA, random rotations — and average the predictions **uniformly**.
This repo instead weights each view by how well the TFM **compresses the labeled context** through it:
its held-out code length (block-prequential or K-fold log loss), computed in-context with no refitting.
By the chain rule the prequential code length is −log p(y | x, view), so these weights are (approximate)
Bayesian model averaging over transformations of the TFM's prior; we also compare tempered BMA,
pseudo-BMA+, stacking and Dirichlet-regularized stacking.

Background, assumptions and findings: [`docs/NOTES.md`](docs/NOTES.md) · original brief: [`docs/BRIEF.md`](docs/BRIEF.md)

## Status (preliminary)

- **Toy with a hidden rotation (both TFMs, 3 seeds):** TFMs are strongly rotation-sensitive, and code-length
  weighting recovers the oracle view — e.g. TabPFN-3.5 at n = 128: NLL 0.366 (uniform) → 0.238 (stacking).
- **CIFAR-10 + DINOv2 (3 seeds):** saturated (≈97% acc., AUROC 0.999); no view beats the uniform average even in
  hindsight, so weighting has nothing to gain (regularized stacking ≈ uniform). The uniform average over our 18
  diverse views beats faithful RoFE at k = 32 for both TFMs.
- **Next:** harder datasets (DermaMNIST, RetinaMNIST, fine-grained CIFAR-100, SST-5) — `configs/pilot_hard.yaml`
  (CPU) and `configs/gpu_hard.yaml` (GPU).

## Install

```bash
# macOS / CPU
./scripts/setup_mac.sh && source .venv/bin/activate
# Linux + NVIDIA GPUs (details: docs/GPU.md)
./scripts/setup_linux.sh && source .venv/bin/activate
```
Core code (views, scoring, aggregation, analysis) needs only numpy/scipy/pandas/matplotlib:
`pip install -e .`; models and embedding extraction: `pip install -e ".[tfm,embed]"`.

**TabPFN-3.5 license:** weights are non-commercial (research and internal evaluation allowed). The first
download asks you to accept the license via a Prior Labs login (browser), or set `TABPFN_TOKEN` on headless
machines — see [`docs/MODELS.md`](docs/MODELS.md) and [`docs/GPU.md`](docs/GPU.md).

## Quickstart

```bash
python tests/test_core.py                       # unit tests (numpy only)
python scripts/smoke.py                         # both TFMs load and run? (device, timings)

# whole pilot, stage by stage, stopping at the first failure (logs in results/*/run.log)
PILOT_CONFIG=configs/pilot_hard.yaml STAGES="embed bench pilot analyze" ./scripts/run_pilot.sh embed

# or manually
python -m tfmens.embed --config configs/pilot_hard.yaml      # frozen embeddings -> data/emb/
python scripts/bench.py --config configs/pilot_hard.yaml     # time a forward pass, project runtime
python -m tfmens.run   --config configs/pilot_hard.yaml      # resumable; member outputs cached
python -m tfmens.analyze --dir results/pilot_hard            # summary.md, paired tests, plots

# GPU: several processes share one GPU (calls are small)
./scripts/run_sharded.sh configs/gpu_hard.yaml 6
```

No-GPU, no-download pipeline check (what CI runs):
```bash
python scripts/make_stub_data.py && PYTHONPATH=src python -m tfmens.run --config configs/stub.yaml
PYTHONPATH=src python -m tfmens.analyze --dir results/stub
```

## Configs

| Config | Purpose |
|---|---|
| `stub.yaml`, `toy_stub.yaml` | numpy stand-in models on synthetic data (tests / CI) |
| `toy.yaml` | hidden-rotation toy with the real TFMs (H4) |
| `pilot_cpu.yaml` | CIFAR-10, Fashion-MNIST, AG News — small enough for a laptop CPU |
| `pilot_hard.yaml` | DermaMNIST, RetinaMNIST, CIFAR-100 trees & flowers, SST-5 — laptop CPU |
| `pilot.yaml`, `full.yaml` | original pilot / full study on the easier datasets (GPU) |
| `gpu_hard.yaml` | full study on the harder datasets: 2 encoders, k ∈ {4…64}, 10 seeds (GPU) |

## Method components

- **Views** (`views.py`): standardize → PCA(d) → [whiten] → [Haar or partial rotation], fit on the context X only.
  d = 256 is capped at n−1 (RoFE's width); duplicate views are dropped.
- **Scores** (`scoring.py`): block-prequential code length (doubling context sizes) and stratified K-fold
  out-of-fold probabilities; scored rows are always on the query side.
- **Weights** (`aggregate.py`): uniform, best-single, pseudo-BMA (τ = 1, √n, n), pseudo-BMA+, stacking (EM),
  Dirichlet-regularized stacking (`stacking_pc<c>`, total pseudo-count c), Caruana greedy selection.
- **Baselines** (`run.py`): faithful RoFE (min(n−1,256) dims, 4 rotations, 8-estimator TFM ensemble),
  CoMET-style PCA + default ensemble, single views, logistic regression, kNN, and a hindsight-best member (reference only).
- **Diagnostics**: per-member prequential learning curves (crossing check), context geometry
  (`stats.py`: effective rank, anisotropy, label–variance alignment), post-hoc AUROC from the cache.

## Outputs (`results/<name>/`)

`results.csv` (acc, NLL, ECE, Brier, AUROC per dataset × encoder × k × seed × model × method), `weights.csv`,
`curves.csv`, `context_stats.csv`, `timing.csv`, `run.log`; after `analyze`: `summary.md`,
`paired_vs_uniform.csv`, `means_by_k.csv`, `gain_vs_geometry.csv`, plots. Shard runs write to
`results/<name>/shards/*` and are merged by `analyze`.

## Layout

```
src/tfmens/   views, models, scoring, aggregate, metrics, stats, run, toy, embed, analyze
scripts/      setup_{mac,linux}.sh, smoke, bench, prefetch, run_pilot.sh, run_sharded.sh, posthoc_auroc
slurm/        embed / single-GPU sharded / job-array templates
configs/      experiment configs (see table)
docs/         BRIEF, NOTES (assumptions + findings), MODELS, GPU
tests/        numpy-only unit tests
```
