#!/usr/bin/env bash
# Run the pilot end to end, stopping at the first failing stage. Logs: results/*/run.log, results/smoke.log
#   ./scripts/run_pilot.sh            # all stages
#   ./scripts/run_pilot.sh embed      # start from a given stage: smoke | embed | bench | toy | pilot | analyze
#   PILOT_CONFIG=configs/pilot_cpu.yaml ./scripts/run_pilot.sh embed   # CPU-sized pilot
#   STAGES="embed pilot analyze" PILOT_CONFIG=configs/pilot_hard.yaml ./scripts/run_pilot.sh embed   # skip bench/toy
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1 TABPFN_MODEL_CACHE_SIZE=${TABPFN_MODEL_CACHE_SIZE:-2}
read -r -a stages <<< "${STAGES:-smoke embed bench toy pilot analyze}"   # e.g. STAGES="embed pilot analyze"
start=${1:-smoke}; go=0
CFG=${PILOT_CONFIG:-configs/pilot.yaml}
OUT=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['out_dir'])")
echo "config: $CFG -> $OUT"
stage() { echo; echo "=== [$(date +%H:%M:%S)] $1"; }
for s in "${stages[@]}"; do
  [[ $s == "$start" ]] && go=1
  [[ $go == 1 ]] || continue
  case $s in
    smoke)   stage smoke;   python scripts/smoke.py || exit 1
             grep -q "^FAILED:" results/smoke.log && { echo "smoke test failed: see results/smoke.log"; exit 1; } ;;
    embed)   stage embed;   python -m tfmens.embed --config "$CFG" || exit 1
             ls data/emb/*.npz >/dev/null 2>&1 || { echo "no embeddings written: see results/embed/run.log"; exit 1; } ;;
    bench)   stage bench;   python scripts/bench.py --config "$CFG" || exit 1 ;;
    toy)     stage toy;     python -m tfmens.toy --config configs/toy.yaml && python -m tfmens.analyze --toy results/toy || exit 1 ;;
    pilot)   stage pilot;   python -m tfmens.run --config "$CFG" || exit 1 ;;
    analyze) stage analyze; python -m tfmens.analyze --dir "$OUT" || exit 1 ;;
  esac
done
echo; echo "done. Summary: $OUT/summary.md"
