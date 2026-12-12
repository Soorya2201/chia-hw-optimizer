#!/bin/bash
#SBATCH --job-name=chia-fetch
#SBATCH --partition=main
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Downloads every model the hypothesis cells need into $HF_HOME once, so the
# GPU tasks start instantly and run offline. Safe to rerun (resumes).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
need_venv
for m in ${FETCH_MODELS:?set FETCH_MODELS}; do
    echo "== $m"
    .venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('$m', allow_patterns=['*.json','*.safetensors','*.txt','*.model','tokenizer*'])"
done
du -sh "$HF_HOME" || true
