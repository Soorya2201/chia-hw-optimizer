#!/bin/bash
#SBATCH --job-name=chia-baselines
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Exhaustive optimum + random / Bayesian / genetic search (CPU only).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
need_venv

OUT=results_carc
.venv/bin/python -m experiments.oracle --procs "${SLURM_CPUS_PER_TASK:-8}" --out "$OUT/oracle.json"
.venv/bin/python -m experiments.compare --methods random,bayesopt,genetic \
    --seeds "${SEEDS:-10}" --budget "${BUDGET:-60}" --out "$OUT" --resume
