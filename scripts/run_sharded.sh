#!/usr/bin/env bash
# Run one config as N parallel shards (e.g. several processes sharing one L40S), then analyze.
#   ./scripts/run_sharded.sh configs/full.yaml 6
# Each shard writes to <out_dir>/shards/shard<i>of<N>/ (own run.log); analyze merges them.
# Multi-GPU: set GPUS="0 1" to round-robin shards over CUDA devices.
set -uo pipefail
cd "$(dirname "$0")/.."
CFG=${1:?usage: run_sharded.sh <config> <n_shards>}; N=${2:?usage: run_sharded.sh <config> <n_shards>}
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export PYTHONPATH=src TABPFN_MODEL_CACHE_SIZE=${TABPFN_MODEL_CACHE_SIZE:-2}
OUT=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['out_dir'])")
read -r -a gpus <<< "${GPUS:-}"
pids=()
for ((i=0; i<N; i++)); do
  env_gpu=()
  if (( ${#gpus[@]} > 0 )); then env_gpu=(env CUDA_VISIBLE_DEVICES=${gpus[$((i % ${#gpus[@]}))]}); fi
  mkdir -p "$OUT/shards/shard${i}of${N}"
  "${env_gpu[@]}" python -m tfmens.run --config "$CFG" --shard "$i/$N" > "$OUT/shards/shard${i}of${N}/stdout.log" 2>&1 &
  pids+=($!); echo "started shard $i/$N (pid $!)"
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
(( fail )) && echo "some shards exited with errors: check $OUT/shards/*/run.log"
python -m tfmens.analyze --dir "$OUT"
