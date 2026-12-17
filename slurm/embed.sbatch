#!/bin/bash
# Extract embeddings once (GPU), before launching the experiment jobs.
#   sbatch --export=ALL,CFG=configs/gpu_hard.yaml slurm/embed.sbatch
#SBATCH --job-name=tfmens-embed
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source .venv/bin/activate
export PYTHONPATH=src
python -m tfmens.embed --config "${CFG:-configs/gpu_hard.yaml}"
