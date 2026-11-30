#!/bin/bash
#SBATCH --job-name=chia-llm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# LLM agent and hybrid LLM+GA with a local open model (default Qwen2.5-7B-Instruct).
# Needs: bash carc/00_setup.sh --gpu. Change the model with CHIA_LLM_MODEL=...
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
need_venv
.venv/bin/python -c "import torch, transformers" 2>/dev/null \
    || die "torch/transformers missing; run: bash carc/00_setup.sh --gpu"
nvidia-smi || true
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print(torch.cuda.get_device_name(0))"

# Download the model once (resumable), so a network hiccup fails fast here.
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('$CHIA_LLM_MODEL')"

.venv/bin/python -m experiments.compare --methods llm,hybrid \
    --seeds "${SEEDS:-5}" --budget "${BUDGET:-60}" --out results_carc --resume
