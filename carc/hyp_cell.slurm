#!/bin/bash
#SBATCH --job-name=chia-hyp
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
# One hypothesis cell per array task. submit_hypotheses.sh sets the partition,
# GPU type, memory, array range and KIND (cpu | gpu | gpu_big | smoke).
# Safe to resubmit: finished (workload, method, seed) runs are skipped.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
need_venv
KIND="${KIND:?set KIND}"
if [ "$KIND" != cpu ]; then
    export HF_HUB_OFFLINE=1          # models were fetched by hyp_fetch
    .venv/bin/python -c "import torch, transformers" 2>/dev/null \
        || die "torch/transformers missing; run: bash carc/00_setup.sh --gpu"
    nvidia-smi --query-gpu=name,memory.total --format=csv || true
    .venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'"
fi
if [ "$KIND" = smoke ]; then
    .venv/bin/python -m experiments.hypotheses smoke
else
    .venv/bin/python -m experiments.hypotheses run --kind "$KIND" --index "${SLURM_ARRAY_TASK_ID:?not an array task}" \
        ${CELL_SEEDS:+--seeds "$CELL_SEEDS"}
fi
