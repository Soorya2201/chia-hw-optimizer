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

## 2. Submit everything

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
| `04_llm_search` | gpu, 1 GPU | LLM agent and hybrid LLM+GA, 5 seeds | 4-10 h |

`02` waits for `01`; `04` waits for `03` (both write `results_carc/`).
Logs go to `logs/<job>-<id>.out`. Every job checks its inputs first and stops
with a one-line `ERROR:` saying which step to run if something is missing.

## 3. Bring results home

```bash
git add results_carc && git commit -m "CARC results" && git push
```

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
CHIA_LLM_MODEL=Qwen/Qwen2.5-14B-Instruct sbatch -A <acct> --mem=80G carc/04_llm_search.slurm
SEEDS=3 sbatch -A <acct> carc/03_baselines.slurm
```

## If something fails

- `apptainer not found`: run `module spider apptainer` and load the module it names, then resubmit.
- gem5 build runs out of memory: resubmit `01` with `--mem=64G`. Finished steps are skipped.
- `no CUDA GPU visible`: the job did not get a GPU; check `--gres=gpu:1` and the partition name with `sinfo -s`.
- Model download fails: run the `snapshot_download` line from `04_llm_search.slurm` on the login node once; it caches under `$CHIA_WORK/.hf`.
