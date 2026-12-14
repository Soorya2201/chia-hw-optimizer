#!/usr/bin/env bash
# One-time Python setup. Run on the login node from the repo root:
#     bash carc/00_setup.sh          # CPU packages (baselines, gem5 validation)
#     bash carc/00_setup.sh --gpu    # also torch + transformers for the local LLM agent
set -euo pipefail
cd "$(dirname "$0")/.."
source carc/env.sh

if ! command -v uv >/dev/null 2>&1; then
    echo "installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

uv venv --python 3.12 .venv
EXTRAS="dev"
if [ "${1:-}" = "--gpu" ]; then
    EXTRAS="dev,hf"
    # PyPI's default torch wheel targets CUDA 13, which dropped V100/P100 (Volta/Pascal).
    # A CUDA 12.6 build runs on every CARC GPU (P100, V100, A40, L40S, A100).
    uv pip install --python .venv/bin/python torch \
        --index-url "https://download.pytorch.org/whl/${TORCH_CUDA:-cu126}"
fi
uv pip install --python .venv/bin/python -e ".[$EXTRAS]"

.venv/bin/python -m pytest -q
echo
echo "setup OK. CHIA_WORK=$CHIA_WORK"
echo "next: ACCOUNT=<your_carc_account> bash carc/submit_all.sh"
