#!/bin/bash
#SBATCH --job-name=chia-gem5-validate
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Runs 16 designs x 2 tiny workloads in gem5 and in the analytical model,
# writes results_carc/gem5_validation.csv and prints the rank correlation.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
load_apptainer
need_venv
need_gem5

.venv/bin/python -m experiments.validate_gem5 --n "${N_DESIGNS:-16}" \
    --jobs "${SLURM_CPUS_PER_TASK:-8}" --out results_carc/gem5_validation.csv
