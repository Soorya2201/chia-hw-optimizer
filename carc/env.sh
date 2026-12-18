# Shared settings for every CARC script. Source it from the repo root:
#     source carc/env.sh
# Override any variable by exporting it before sourcing.
# apptainer runs with --cleanenv: CARC modules export CC/CXX/LD_LIBRARY_PATH host
# paths that do not exist inside the container and break the gem5 build.

export CHIA_ROOT="${CHIA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export CHIA_WORK="${CHIA_WORK:-/scratch1/$USER/chia}"

# gem5: pinned release + the matching official dependency container.
export GEM5_VERSION="${GEM5_VERSION:-v25.1.0.1}"
export GEM5_IMAGE="${GEM5_IMAGE:-docker://ghcr.io/gem5/ubuntu-24.04_all-dependencies:v25-1}"
export GEM5_SIF="$CHIA_WORK/gem5-deps-v25-1.sif"
export GEM5_SRC="$CHIA_WORK/gem5-$GEM5_VERSION"
export GEM5_BUILD="$GEM5_SRC/build/X86/gem5.opt"
export CHIA_KERNEL="$CHIA_WORK/llm_step_x86"
export GEM5_CMD="apptainer exec --cleanenv --bind $CHIA_WORK,$CHIA_ROOT $GEM5_SIF $GEM5_BUILD"

# Keep big caches off the home quota.
export APPTAINER_CACHEDIR="$CHIA_WORK/.apptainer-cache"
export UV_CACHE_DIR="$CHIA_WORK/.uv-cache"
export HF_HOME="$CHIA_WORK/.hf"
export PATH="$HOME/.local/bin:$PATH"
# Login nodes cap threads per user; uv's default parallelism hits the cap and aborts.
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-4}"
export UV_CONCURRENT_INSTALLS="${UV_CONCURRENT_INSTALLS:-4}"
export UV_CONCURRENT_BUILDS="${UV_CONCURRENT_BUILDS:-2}"
# Use uv's own Python: CARC's /usr/bin/python3.12 has no C headers, and Triton
# (used by torch on the GPU) compiles a helper against Python.h at runtime.
export UV_PYTHON_PREFERENCE="${UV_PYTHON_PREFERENCE:-only-managed}"
# Same for BLAS: one thread pool per process, sized to the Slurm allocation.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-4}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"

# Local LLM for the agent (no API key): Hugging Face model on the GPU node.
export CHIA_LLM_BACKEND="${CHIA_LLM_BACKEND:-hf}"
export CHIA_LLM_MODEL="${CHIA_LLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"

mkdir -p "$CHIA_WORK" "$APPTAINER_CACHEDIR" "$UV_CACHE_DIR" "$HF_HOME" "$CHIA_ROOT/logs"

die() { echo "ERROR: $*" >&2; exit 1; }

load_apptainer() {
    if ! command -v apptainer >/dev/null 2>&1; then
        # Batch jobs start non-login shells without the module command.
        type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
        if type module >/dev/null 2>&1; then
            module load apptainer 2>/dev/null || true
        fi
    fi
    command -v apptainer >/dev/null 2>&1 || die "apptainer not found (try: module spider apptainer)"
}

need_venv() {
    [ -x "$CHIA_ROOT/.venv/bin/python" ] || die "no .venv; run: bash carc/00_setup.sh"
}

need_gem5() {
    [ -f "$GEM5_SIF" ] || die "missing $GEM5_SIF; run carc/01_build_gem5.slurm first"
    [ -x "$GEM5_BUILD" ] || die "missing $GEM5_BUILD; run carc/01_build_gem5.slurm first"
    [ -x "$CHIA_KERNEL" ] || die "missing $CHIA_KERNEL; run carc/01_build_gem5.slurm first"
}
