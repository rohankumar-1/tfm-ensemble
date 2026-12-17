#!/usr/bin/env bash
# One-time environment setup on Apple Silicon (run from the repo root).
set -euo pipefail
command -v uv >/dev/null || { echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .
echo
echo "Next steps:"
echo " 1) TabPFN-3.5: the first fit opens a Prior Labs browser login to accept the license (see docs/MODELS.md)"
echo " 2) export PYTORCH_ENABLE_MPS_FALLBACK=1"
echo " 3) python scripts/smoke.py      # checks both TFMs load on MPS and times a forward pass"
