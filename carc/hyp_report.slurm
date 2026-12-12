#!/bin/bash
#SBATCH --job-name=chia-hyp-report
#SBATCH --partition=main
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# Verdict per hypothesis -> results_carc/hypotheses.md, plus merged tables and plot.
# Runs after every other job has ended (even failed ones); rerun any time.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
need_venv
.venv/bin/python -m experiments.hypotheses analyze
.venv/bin/python -m experiments.report results_carc/hyp --oracle results/oracle.json --budget 60 || true
