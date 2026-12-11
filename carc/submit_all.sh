#!/usr/bin/env bash
# Submit the whole pipeline with the right dependencies. From the repo root:
#     ACCOUNT=<your_carc_account> bash carc/submit_all.sh
# Jobs:  build gem5 -> validate gem5 ----------------------------+
#        baselines (oracle + random/BO/GA) -> LLM array (4 GPUs) -+-> report
# Extra models: MODELS="Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct" (one array each).
set -euo pipefail
cd "$(dirname "$0")/.."
source carc/env.sh
[ -n "${ACCOUNT:-}" ] || die "set ACCOUNT, e.g. ACCOUNT=ttrojan_123 bash carc/submit_all.sh (see: myaccount)"
need_venv
.venv/bin/python -c "import torch, transformers" 2>/dev/null \
    || die "GPU packages missing; run: bash carc/00_setup.sh --gpu"
mkdir -p logs results_carc

S="sbatch --parsable --account=$ACCOUNT"
build=$($S carc/01_build_gem5.slurm)
val=$($S --kill-on-invalid-dep=yes --dependency=afterok:$build carc/02_validate_gem5.slurm)
base=$($S carc/03_baselines.slurm)
deps="$val:$base"
for model in ${MODELS:-$CHIA_LLM_MODEL}; do
    mem=48G
    case "$model" in *14B*|*13B*) mem=80G ;; esac
    # afterany: the LLM runs still go ahead if the baselines fail (scores then lack % of optimum).
    llm=$(CHIA_LLM_MODEL="$model" $S --mem=$mem --export=ALL,CHIA_LLM_MODEL="$model" \
          --dependency=afterany:$base carc/04_llm_search.slurm)
    echo "llm array for $model: $llm"
    deps="$deps:$llm"
done
report=$($S --dependency=afterany:$deps carc/05_report.slurm)

echo "submitted: build=$build validate=$val baselines=$base report=$report"
echo "watch:     squeue -u $USER      logs: logs/"
echo "status:    bash carc/status.sh"
