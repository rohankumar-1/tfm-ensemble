# Running on Linux with NVIDIA GPUs

## 1. Setup
```bash
git clone <your-repo-url> tfm-ensemble && cd tfm-ensemble
./scripts/setup_linux.sh                  # uv venv + deps; prints the CUDA devices torch sees
source .venv/bin/activate
```
On Linux, PyPI's torch wheels include CUDA. If the node's driver is older, install torch from a matching
PyTorch wheel index: `TORCH_INDEX_URL=<index url> ./scripts/setup_linux.sh`.

## 2. Model weights, licenses and caches
- **TabICLv2** and the **encoders** (DINOv2, CLIP, MPNet) download from Hugging Face → cached in `$HF_HOME`.
- **TabPFN-3.5** weights are under a non-commercial license. The `tabpfn` package checks acceptance
  **only when downloading** the weights (`tabpfn/model_loading.py` → `ensure_license_accepted`); once cached
  it runs offline. On a headless machine, provide an API key instead of the browser login:
  1. log in at https://ux.priorlabs.ai/account, accept the license on the Licenses tab, copy the API key;
  2. `export TABPFN_TOKEN=<key>` (or copy `~/.cache/tabpfn/auth_token` from a machine where you accepted it).
  Set `TABPFN_NO_BROWSER=1` so an unattended job fails fast instead of waiting for a browser.
- Cache locations: `HF_HOME` (Hugging Face) and `TABPFN_MODEL_CACHE_DIR` (TabPFN). On a cluster, point both
  at a shared filesystem.

**Clusters whose compute nodes have no internet:** download everything once on a login node:
```bash
export HF_HOME=/shared/cache/hf TABPFN_MODEL_CACHE_DIR=/shared/cache/tabpfn TABPFN_TOKEN=<key>
python scripts/prefetch.py --config configs/gpu_hard.yaml   # datasets, encoders, TFM checkpoints (CPU only)
```

## 3. Run
```bash
python scripts/smoke.py                                   # both TFMs on cuda? timings
python -m tfmens.embed --config configs/gpu_hard.yaml     # frozen embeddings (GPU)
python scripts/bench.py --config configs/gpu_hard.yaml    # time per forward pass -> projected runtime
./scripts/run_sharded.sh configs/gpu_hard.yaml 6          # one GPU shared by 6 processes, then analyze
```
Forward passes here are small (contexts of tens to hundreds of rows), so one process leaves most of a
GPU idle; several shards per GPU raise throughput nearly proportionally. Increase the shard count until
`nvidia-smi` shows high utilization or memory gets tight. Multiple GPUs on one machine:
`GPUS="0 1 2 3" ./scripts/run_sharded.sh configs/gpu_hard.yaml 16`.

Shards write to `<out_dir>/shards/shard<i>of<N>/` and resume like normal runs; `tfmens.analyze` merges them.

## 4. SLURM templates (`slurm/`)
Edit partition / account / time limits for your cluster.
```bash
sbatch --export=ALL,CFG=configs/gpu_hard.yaml slurm/embed.sbatch                       # embeddings once
sbatch --export=ALL,CFG=configs/gpu_hard.yaml,NSHARDS=6 slurm/sharded_1gpu.sbatch       # 1 GPU, 6 workers
N=8; sbatch --array=0-$((N-1)) --export=ALL,CFG=configs/gpu_hard.yaml,NSHARDS=$N slurm/array.sbatch
python -m tfmens.analyze --dir results/gpu_hard                                          # after array jobs
```

## Notes
- `device: auto` picks CUDA when available (the MPS subprocess probe only matters on Apple Silicon).
- TabPFN classification supports ≤ 10 classes; runs with more classes are skipped for TabPFN and logged.
- tabpfn rebuilds its model on every fit unless `TABPFN_MODEL_CACHE_SIZE` > 0; our code sets it to 2.
