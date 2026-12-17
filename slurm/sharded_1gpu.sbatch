#!/bin/bash
# One GPU, N worker processes sharing it (best for this workload: many small forward passes).
#   sbatch --export=ALL,CFG=configs/gpu_hard.yaml,NSHARDS=6 slurm/sharded_1gpu.sbatch
# Adjust partition/account/time to your cluster.
#SBATCH --job-name=tfmens
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
CFG=${CFG:-configs/gpu_hard.yaml}; NSHARDS=${NSHARDS:-6}
export TABPFN_NO_BROWSER=1                 # fail fast instead of waiting for a browser login
# TabPFN checks its license only when DOWNLOADING weights; run scripts/prefetch.py on a login node first
# so compute nodes need no network. Point all jobs at the same caches (shared filesystem):
#   export HF_HOME=/shared/cache/hf TABPFN_MODEL_CACHE_DIR=/shared/cache/tabpfn
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-12} / NSHARDS > 0 ? ${SLURM_CPUS_PER_TASK:-12} / NSHARDS : 1 ))
source .venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
./scripts/run_sharded.sh "$CFG" "$NSHARDS"
