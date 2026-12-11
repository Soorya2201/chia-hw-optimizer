#!/bin/bash
#SBATCH --job-name=chia-report
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
# Merges every result under results_carc/ into summary.csv, results.md and
# best_so_far.png. Runs after the other jobs; safe to run again any time.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
need_venv
.venv/bin/python -m experiments.report results_carc
[ -f results_carc/gem5_validation.csv ] && echo "gem5 check: results_carc/gem5_validation.csv" || true
