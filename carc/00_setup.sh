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
[ "${1:-}" = "--gpu" ] && EXTRAS="dev,hf"
uv pip install --python .venv/bin/python -e ".[$EXTRAS]"

.venv/bin/python -m pytest -q
echo
echo "setup OK. CHIA_WORK=$CHIA_WORK"
echo "next: ACCOUNT=<your_carc_account> bash carc/submit_all.sh"
