#!/bin/bash
#SBATCH --job-name=chia-llm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x-%A_%a.out
# LLM agent and hybrid LLM+GA with a local open model (default Qwen2.5-7B-Instruct).
# One array task per workload, so the four workloads run on four GPUs at once.
# Each task writes results_carc/llm/<model>/<workload>/; carc/05_report.slurm merges them.
# Needs: bash carc/00_setup.sh --gpu. Change the model with CHIA_LLM_MODEL=...
# Safe to resubmit: finished (workload, method, seed) runs are skipped.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
need_venv
.venv/bin/python -c "import torch, transformers" 2>/dev/null \
    || die "torch/transformers missing; run: bash carc/00_setup.sh --gpu"

TASK="${SLURM_ARRAY_TASK_ID:-0}"
W=$(.venv/bin/python -c "from chia.workloads import SUITE; print(list(SUITE)[$TASK])") \
    || die "no workload for array index $TASK"
TAG=$(basename "$CHIA_LLM_MODEL")
OUT="results_carc/llm/$TAG/$W"
mkdir -p "$OUT"
echo "$CHIA_LLM_MODEL" > "$OUT/model.txt"
echo "workload=$W model=$CHIA_LLM_MODEL out=$OUT"

nvidia-smi || true
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; print(torch.cuda.get_device_name(0))"

# Download the model once (resumable), so a network hiccup fails fast here.
.venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('$CHIA_LLM_MODEL')"

.venv/bin/python -m experiments.compare --methods llm,hybrid --workloads "$W" \
    --seeds "${SEEDS:-5}" --budget "${BUDGET:-60}" --out "$OUT" \
    --oracle results_carc/oracle.json --resume
