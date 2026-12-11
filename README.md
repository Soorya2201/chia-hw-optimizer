# CHIA: agentic hardware search for LLM inference

A closed loop that searches processor and memory configurations for transformer
inference workloads, and an experiment that asks one question:

> Can an LLM-driven architecture agent find better hardware configurations, in
> fewer simulator runs, than random search, Bayesian optimization and a genetic
> algorithm?

```
workload generator ──> architecture agent ──> simulator ──> evaluator
 (model, prefill/decode,   (random / BO / GA /     (analytical model;   (tokens/s, latency,
  batch, sequence length)   LLM / LLM+GA)           gem5 adapter)        IPC, miss rates,
        ^                                                                area, power)
        └──────────────────────── history fed back each iteration ────────┘
```

## Status (first, small-scale version)

| Piece | State |
|---|---|
| Workload generator (GPT-2 125M, Llama-style 1B; prefill and decode) | done |
| Design space: 11 knobs, 2.3M to 3.5M points per workload | done |
| Analytical simulator (roofline + cache-blocking traffic + DRAM parallelism), ~40 µs per design | done |
| Traffic model checked against a trace-driven LRU cache simulator | done (tests) |
| Exhaustive search for the true optimum of every workload | done (`results/oracle.json`) |
| Random search, Bayesian optimization (GP + EI), genetic algorithm | done, results below |
| LLM agent and hybrid LLM + GA, local open models (Ollama on a laptop, Hugging Face on a GPU) | partial run with Qwen2.5-3B (9 of 24 runs, below); full run with Qwen2.5-7B queued on USC CARC |
| gem5 backend (C kernel + gem5 stdlib config + stats parser) | written and wired into a CARC job that builds gem5 v25.1 and checks the analytical model against it; **no gem5 numbers yet** |
| USC CARC pipeline (Slurm + Apptainer, one command submits everything) | ready, [`carc/README.md`](carc/README.md) |
| ChampSim backend | not started |

## Design space

| Knob | Options | Dimension |
|---|---|---|
| `cores` | 1, 2, 4, 8, 16 | scheduling / parallelism |
| `freq_ghz` | 1.5, 2.0, 2.5, 3.0 | pipeline |
| `simd_bits` | 128, 256, 512, 1024 | SIMD / vector |
| `fma_units` | 1, 2, 4 | execution resources |
| `l1_kb`, `l2_kb`, `l3_mb` | 16–128 KB, 256 KB–4 MB, 0–64 MB | cache |
| `dram_gbps`, `prefetch` | 25–400 GB/s, on/off | memory |
| `quant`, `tile` | fp16/int8/int4, GEMM tile 16–128 | software |

Objective: maximize tokens/s with area ≤ 100 mm² and power ≤ 60 W
(`chia/space.py`). The area and power coefficients are rough, uncalibrated
numbers picked so the budget forces tradeoffs; they are knobs, not a process model.

## First results (analytical simulator, 60 evaluations, 5 seeds)

Mean best feasible design as a percentage of the exhaustive optimum:

| Workload | Random | Bayesian opt. | Genetic |
|---|---|---|---|
| chat-decode (125M, batch 1, ctx 512) | 75.7% | 71.4% | 81.8% |
| batch-decode (125M, batch 16, ctx 2048) | 35.9% | 54.3% | 52.4% |
| long-prefill (125M, 2048-token prompt) | 42.6% | 41.7% | 64.4% |
| llama1b-decode (1B, batch 4, ctx 1024) | 47.2% | 59.8% | 73.1% |

## LLM agent, first partial run (Qwen2.5-3B on a laptop)

A local 3B model (Ollama, `qwen2.5:3b`) proposing designs from the search
history. Same 60-evaluation budget. These are 3 seeds on two workloads only:
the laptop run was cut off by a disconnected drive, and the full comparison is
running on CARC with a 7B model. Too few seeds to call a winner.

| Workload | Genetic (5 seeds) | LLM agent (3 seeds) | Hybrid LLM + GA (3 seeds) |
|---|---|---|---|
| chat-decode | 81.8% | 54.0% | 86.4% |
| batch-decode | 52.4% | 48.8% | not run yet |

- The plain LLM agent is erratic: one chat-decode seed reached 274 tokens/s
  while the other two reached about 650. One batch-decode seed found the best
  design of any method on that workload (2263 tokens/s), but the mean trails.
- The hybrid (GA population seeded and periodically refreshed by the LLM)
  beat the GA on chat-decode with about half the LLM calls of the plain agent.
- All 121 LLM calls returned valid JSON. 87-91% (agent) and 97% (hybrid) of
  the LLM-proposed slots were filled by the model; the rest are random mutations used to
  fill a batch when the model repeated a design it had already proposed.

![best so far](results/best_so_far.png)

The optima differ by phase: decode wants 16 narrow cores, 200 GB/s DRAM and no
L3 (memory-level parallelism matters most), while prefill wants 4 cores with
1024-bit SIMD (compute-bound). With 60 evaluations every baseline leaves 20–60%
on the table, which is the headroom the LLM agent is meant to close.

These numbers come from a first-order model, not a cycle-accurate simulator.
The CARC pipeline runs gem5 on a few designs and reports how well the
analytical model ranks them (Spearman rho); until that finishes, treat the
absolute numbers as model estimates.

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q                       # 18 tests
.venv/bin/python -m chia --workload chat-decode --method genetic --budget 60
.venv/bin/python -m experiments.oracle              # exhaustive optimum, ~2 min on 10 cores
.venv/bin/python -m experiments.compare --methods random,bayesopt,genetic --seeds 5
```

LLM methods with a local model, no API key (`ollama pull qwen2.5:3b` first):

```bash
.venv/bin/python -m experiments.compare --methods llm,hybrid --seeds 3 --budget 60 --resume
```

`CHIA_LLM_BACKEND` picks `ollama` (default), `hf` (Hugging Face transformers,
used on CARC) or `anthropic`; `CHIA_LLM_MODEL` picks the model. Each LLM call
logs its analysis and per-design rationale to `results/llm_*.jsonl`. A
60-evaluation run makes about 15 calls. `--resume` skips runs already saved, so
an interrupted comparison picks up where it stopped.

On USC CARC (gem5 build, gem5 check, baselines with 10 seeds, LLM search on
four GPUs at once, merged report), see [`carc/README.md`](carc/README.md):

```bash
bash carc/00_setup.sh --gpu
ACCOUNT=<slurm_account> bash carc/submit_all.sh
```

## Layout

```
chia/workloads.py        workload generator and lowering to GEMM/vector ops
chia/space.py            design space, area and power model
chia/sim/analytical.py   fast analytical simulator
chia/sim/cachesim.py     trace-driven LRU cache simulator (validation)
chia/sim/gem5_adapter.py gem5 runner and stats parser
chia/evaluator.py        metrics -> score with budget penalty
chia/optimizers/         random, Bayesian, genetic, LLM agent, hybrid
chia/loop.py             the CHIA loop
experiments/             oracle, method comparison, merged report, gem5 check, plots
carc/                    Slurm jobs for USC CARC
kernels/llm_step.c       one transformer layer, tiled GEMMs (gem5 workload)
gem5/chia_se.py          gem5 standard-library config
```
