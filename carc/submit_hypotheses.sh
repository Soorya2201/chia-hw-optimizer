#!/usr/bin/env bash
# Submit the hypothesis study (see HYPOTHESES.md). From the repo root:
#     ACCOUNT=<your_carc_account> bash carc/submit_hypotheses.sh
#
#   fetch models (CPU) -> GPU smoke test (30-min limit, same GPU type as the cells)
#                          -> GPU cells (3B/7B, V100)     \
#                          -> big GPU cells (14B, A40)     >-> report
#   CPU baseline cells, gem5 build -> gem5 check          /
#
# Knobs (export before running):
#   SKIP_BIG=1           skip the 14B cells (H7c)
#   SKIP_GEM5=1          skip gem5 build/check (H9)
#   GPU_GRES=gpu:v100:1  GPU for 3B/7B cells (32 GB, 4 SU/min). gpu:a40:1 or gpu:l40s:1 also fine.
#   BIG_GRES=gpu:a40:1   GPU for 14B cells (needs >= 40 GB)
#   MAX_GPU=12           GPU tasks running at once (CARC allows 36 per user)
set -euo pipefail
cd "$(dirname "$0")/.."
source carc/env.sh
[ -n "${ACCOUNT:-}" ] || die "set ACCOUNT, e.g. ACCOUNT=ttrojan_123 bash carc/submit_hypotheses.sh (see: myaccount)"
need_venv
.venv/bin/python -c "import torch, transformers" 2>/dev/null \
    || die "GPU packages missing; run: bash carc/00_setup.sh --gpu"
mkdir -p logs results_carc

GPU_GRES="${GPU_GRES:-gpu:v100:1}"
BIG_GRES="${BIG_GRES:-gpu:a40:1}"
MAX_GPU="${MAX_GPU:-12}"
H=".venv/bin/python -m experiments.hypotheses"
n_cpu=$($H count --kind cpu); n_gpu=$($H count --kind gpu); n_big=$($H count --kind gpu_big)
models="$($H models --kind gpu)"
[ -z "${SKIP_BIG:-}" ] && models="$models $($H models --kind gpu_big)"

S="sbatch --parsable --account=$ACCOUNT"
fetch=$($S --export=ALL,FETCH_MODELS="$models" carc/hyp_fetch.slurm)
smoke=$($S --kill-on-invalid-dep=yes --dependency=afterok:$fetch --partition=gpu --gres="$GPU_GRES" --mem=24G \
        --time=00:30:00 --job-name=chia-smoke --output=logs/%x-%j.out \
        --export=ALL,KIND=smoke carc/hyp_cell.slurm)
# GPU arrays start only if the smoke test passed, so a broken setup cannot burn GPU hours.
gpu=$($S --kill-on-invalid-dep=yes --dependency=afterok:$smoke --partition=gpu --gres="$GPU_GRES" --mem=24G \
      --array=0-$((n_gpu - 1))%$MAX_GPU --export=ALL,KIND=gpu carc/hyp_cell.slurm)
cpu=$($S --partition=main --cpus-per-task=1 --mem=2G --time=01:00:00 \
      --array=0-$((n_cpu - 1)) --export=ALL,KIND=cpu carc/hyp_cell.slurm)
deps="$gpu:$cpu"
if [ -z "${SKIP_BIG:-}" ]; then
    big=$($S --kill-on-invalid-dep=yes --dependency=afterok:$smoke --partition=gpu --gres="$BIG_GRES" --mem=48G \
          --array=0-$((n_big - 1))%4 --export=ALL,KIND=gpu_big carc/hyp_cell.slurm)
    deps="$deps:$big"
fi
if [ -z "${SKIP_GEM5:-}" ]; then
    build=$($S carc/01_build_gem5.slurm)
    val=$($S --kill-on-invalid-dep=yes --dependency=afterok:$build carc/02_validate_gem5.slurm)
    deps="$deps:$val"
fi
report=$($S --dependency=afterany:$deps carc/hyp_report.slurm)

echo "fetch=$fetch smoke=$smoke gpu=$gpu($n_gpu) cpu=$cpu($n_cpu) big=${big:-skipped} gem5=${val:-skipped} report=$report"
echo "plan:   $H plan"
echo "watch:  bash carc/status.sh"
echo "If the smoke test fails, the GPU arrays are cancelled automatically:"
echo "read logs/chia-smoke-$smoke.out, fix, and run this script again (finished runs are kept)."
