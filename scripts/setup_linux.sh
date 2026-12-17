#!/usr/bin/env bash
# One-time environment setup on a Linux machine with NVIDIA GPUs (run from the repo root).
#   ./scripts/setup_linux.sh
# Options (environment variables):
#   PYTHON_VERSION=3.11            Python for the venv (needs uv: https://docs.astral.sh/uv/)
#   TORCH_INDEX_URL=<url>          install torch/torchvision from a specific PyTorch wheel index
#                                  (e.g. to match an older CUDA driver); default: PyPI (CUDA bundled on Linux)
set -euo pipefail
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"; exit 1; }
uv venv --python "${PYTHON_VERSION:-3.11}" .venv
source .venv/bin/activate
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  uv pip install torch torchvision --index-url "$TORCH_INDEX_URL"
fi
uv pip install -r requirements.txt
uv pip install -e ".[dev]"
python - <<'PY'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i} {p.name} {p.total_memory / 2**30:.0f} GB")
PY
cat <<'MSG'

Next steps (see docs/GPU.md):
 1) TabPFN-3.5 license on a headless machine: export TABPFN_TOKEN=<API key from https://ux.priorlabs.ai/account>
    (or copy ~/.cache/tabpfn/auth_token from a machine where you already accepted the license)
 2) python scripts/smoke.py
 3) python -m tfmens.embed --config configs/gpu_hard.yaml
 4) python scripts/bench.py --config configs/gpu_hard.yaml
 5) ./scripts/run_sharded.sh configs/gpu_hard.yaml 6
MSG
