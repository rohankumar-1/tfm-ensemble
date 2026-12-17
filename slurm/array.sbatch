#!/bin/bash
# One shard per array task (one GPU each) — for many GPUs / nodes. Analyze afterwards:
#   N=8; sbatch --array=0-$((N-1)) --export=ALL,CFG=configs/gpu_hard.yaml,NSHARDS=$N slurm/array.sbatch
#   python -m tfmens.analyze --dir results/gpu_hard      # after all tasks finish
#SBATCH --job-name=tfmens-array
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%A_%a.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
CFG=${CFG:-configs/gpu_hard.yaml}; NSHARDS=${NSHARDS:?set NSHARDS to the array size}
export TABPFN_NO_BROWSER=1 PYTHONPATH=src TABPFN_MODEL_CACHE_SIZE=2
# TabPFN checks its license only when DOWNLOADING weights; run scripts/prefetch.py on a login node first
# so compute nodes need no network. Point all jobs at the same caches (shared filesystem):
#   export HF_HOME=/shared/cache/hf TABPFN_MODEL_CACHE_DIR=/shared/cache/tabpfn
source .venv/bin/activate
python -m tfmens.run --config "$CFG" --shard "${SLURM_ARRAY_TASK_ID}/${NSHARDS}"
