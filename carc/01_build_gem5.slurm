#!/bin/bash
#SBATCH --job-name=chia-gem5-build
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Builds gem5 (X86, gem5.opt) inside the official gem5 dependency container,
# compiles the static benchmark kernel, and runs a 1-design smoke test.
# Safe to resubmit: finished steps are skipped.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source carc/env.sh
load_apptainer
N="${SLURM_CPUS_PER_TASK:-8}"

echo "== 1/4 container"
if [ ! -f "$GEM5_SIF" ]; then
    apptainer pull "$GEM5_SIF" "$GEM5_IMAGE"
fi

echo "== 2/4 source ($GEM5_VERSION)"
if [ ! -d "$GEM5_SRC/.git" ]; then
    git clone --depth 1 --branch "$GEM5_VERSION" https://github.com/gem5/gem5 "$GEM5_SRC"
fi

echo "== 3/4 build gem5 with $N jobs (40-90 min the first time)"
if [ ! -x "$GEM5_BUILD" ]; then
    apptainer exec --cleanenv --bind "$CHIA_WORK" "$GEM5_SIF" \
        bash -c "cd '$GEM5_SRC' && scons build/X86/gem5.opt -j$N --ignore-style < /dev/null"
fi
[ -x "$GEM5_BUILD" ] || die "gem5 build did not produce $GEM5_BUILD"

echo "== 4/4 kernel + smoke test"
apptainer exec --cleanenv --bind "$CHIA_WORK,$CHIA_ROOT" "$GEM5_SIF" \
    gcc -O2 -static -o "$CHIA_KERNEL" "$CHIA_ROOT/kernels/llm_step.c"
"$CHIA_KERNEL" 1 256 1024 4 1 64 32 1

SMOKE="$CHIA_WORK/m5out-smoke"
rm -rf "$SMOKE"
$GEM5_CMD --outdir="$SMOKE" "$CHIA_ROOT/gem5/chia_se.py" \
    --binary "$CHIA_KERNEL" --args "1 256 1024 4 1 64 32 1" \
    --cores 1 --freq 2GHz --l1d 32KiB --l2 1MiB --mem DDR4
grep -E "^simSeconds|^simInsts|cores\.core\.ipc|l2cache\.overallMissRate::total" "$SMOKE/stats.txt" \
    || die "smoke test produced no expected stats"
echo "gem5 build + smoke test OK"
