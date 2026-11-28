#!/usr/bin/env bash
# Submit the whole pipeline with the right dependencies. From the repo root:
#     ACCOUNT=<your_carc_account> bash carc/submit_all.sh
# Jobs:  build gem5 -> validate gem5
#        baselines  -> LLM search   (sequential: both write results_carc/)
set -euo pipefail
cd "$(dirname "$0")/.."
source carc/env.sh
[ -n "${ACCOUNT:-}" ] || die "set ACCOUNT, e.g. ACCOUNT=ttrojan_123 bash carc/submit_all.sh (see: myaccount)"
need_venv
mkdir -p logs results_carc

S="sbatch --parsable --account=$ACCOUNT"
build=$($S carc/01_build_gem5.slurm)
val=$($S --dependency=afterok:$build carc/02_validate_gem5.slurm)
base=$($S carc/03_baselines.slurm)
llm=$($S --dependency=afterany:$base carc/04_llm_search.slurm)

echo "submitted: build=$build validate=$val baselines=$base llm=$llm"
echo "watch:     squeue -u $USER      logs: logs/"
