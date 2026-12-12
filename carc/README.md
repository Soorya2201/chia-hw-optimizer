# Running CHIA on USC CARC

Everything runs from the repo root on the Discovery cluster. No API keys: the
architecture agent uses a local open model (Qwen2.5-7B-Instruct by default) on a
GPU node, and gem5 is built inside the official gem5 dependency container, so
nothing has to be installed system-wide.

## 1. Clone and set up (login node, ~5 min)

```bash
git clone https://github.com/Soorya2201/chia-hw-optimizer.git
cd chia-hw-optimizer
bash carc/00_setup.sh --gpu        # uv + Python 3.12 venv + torch/transformers, then runs the tests
```

## 2. Submit the hypothesis study (recommended)

Tests nine hypotheses ([`HYPOTHESES.md`](../HYPOTHESES.md)) with small, short
jobs that schedule quickly: one task per experiment cell, each at most ~1.5 h on
one GPU.

```bash
myaccount                                         # your Slurm account name
ACCOUNT=<your_account> bash carc/submit_hypotheses.sh
.venv/bin/python -m experiments.hypotheses plan   # what each task runs
bash carc/status.sh                               # progress
```

Order: download models (CPU) -> 15-min GPU smoke test on the debug partition ->
GPU arrays (3B/7B on V100, 14B on A40) and CPU baselines -> gem5 build and check
-> `results_carc/hypotheses.md`. If the smoke test fails, the GPU arrays are
cancelled automatically before using any GPU time. Rerunning the script skips
every finished run, so it also works after a crash or time limit.

Knobs: `SKIP_BIG=1` (no 14B), `SKIP_GEM5=1`, `GPU_GRES=gpu:a40:1` (if V100s are
busy), `MAX_GPU=12` (parallel GPU tasks; CARC allows 36).

## 2b. Or: the smaller original pipeline

```bash
myaccount                                      # shows your Slurm account name
ACCOUNT=<your_account> bash carc/submit_all.sh
squeue -u $USER
```

| Job | Partition | What it does | Time |
|---|---|---|---|
| `01_build_gem5` | main, 16 CPU | pulls the gem5 v25.1 container, clones gem5 `v25.1.0.1`, builds `build/X86/gem5.opt`, compiles the kernel, runs a smoke test | 1-2 h |
| `02_validate_gem5` | main, 16 CPU | 16 designs x 2 tiny workloads in gem5 and in the analytical model; prints Spearman rank correlation | 1-4 h |
| `03_baselines` | main, 16 CPU | exhaustive optimum, then random / Bayesian / genetic, 10 seeds | ~30 min |
| `04_llm_search` | gpu, array of 4 (1 GPU each, one per workload) | LLM agent and hybrid LLM+GA, 5 seeds | 1-4 h per task |
| `05_report` | main, 1 CPU | merges everything into `results_carc/summary.csv`, `results.md`, `best_so_far.png` | 1 min |

`02` waits for `01`; `04` waits for `03` (it needs the optimum from `oracle.json`);
`05` runs once all others have ended, even if one failed.
Check progress any time with `bash carc/status.sh`.

To also test a bigger model, submit one array per model:

```bash
MODELS="Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct" ACCOUNT=<your_account> bash carc/submit_all.sh
```
Logs go to `logs/<job>-<id>.out`. Every job checks its inputs first and stops
with a one-line `ERROR:` saying which step to run if something is missing.

## 3. Bring results home

```bash
bash carc/status.sh                 # jobs, finished runs, latest table
git add results_carc && git commit -m "CARC results" && git push
```

Pushing from CARC needs a GitHub token or SSH key there. Without one, copy the
folder to your laptop instead:
`scp -r <user>@discovery.usc.edu:~/chia-hw-optimizer/results_carc .`

## Knobs

All set in `carc/env.sh`; export before submitting to override.

| Variable | Default | Meaning |
|---|---|---|
| `CHIA_WORK` | `/scratch1/$USER/chia` | container, gem5 build, model cache |
| `CHIA_LLM_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | any Hugging Face chat model |
| `CHIA_LLM_BACKEND` | `hf` | `hf`, `ollama`, or `anthropic` |
| `SEEDS`, `BUDGET` | 10/5, 60 | seeds per method, evaluations per run |
| `N_DESIGNS` | 16 | designs in the gem5 check |

Examples:

```bash
CHIA_LLM_MODEL=Qwen/Qwen2.5-14B-Instruct sbatch -A <acct> --mem=80G --gres=gpu:a100:1 carc/04_llm_search.slurm
sbatch -A <acct> --array=1 carc/04_llm_search.slurm     # rerun one workload (index into SUITE)
SEEDS=3 sbatch -A <acct> carc/03_baselines.slurm
```

## If something fails

- `apptainer not found`: run `module spider apptainer` and load the module it names, then resubmit.
- gem5 build runs out of memory: resubmit `01` with `--mem=64G`. Finished steps are skipped.
- `CUDA out of memory` with a 14B model: ask for a bigger GPU, e.g. `--gres=gpu:a100:1` or `--gres=gpu:a40:1` (`sinfo -o "%P %G"` lists them).
- `no CUDA GPU visible`: the job did not get a GPU; check `--gres=gpu:1` and the partition name with `sinfo -s`.
- Model download fails: run the `snapshot_download` line from `04_llm_search.slurm` on the login node once; it caches under `$CHIA_WORK/.hf`.
