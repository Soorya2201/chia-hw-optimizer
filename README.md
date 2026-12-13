# CHIA: LLM-guided hardware search for LLM inference

**Problem.** Sizing a processor and memory system for transformer inference means searching
millions of configurations with an expensive simulator, and classical search methods (random,
Bayesian optimization, genetic algorithms) leave 20-60% of the achievable throughput on the table
within a realistic budget of 60 simulator runs. Can an LLM that reads the simulator's diagnostics
search better?

**Headline result (preliminary, 3 seeds).** With 60 simulator runs, a hybrid of a small local LLM
(Qwen2.5-3B) and a genetic algorithm reaches **78.4% of the exhaustive optimum on batched decoding,
against 54.3% for the best classical method** (Bayesian optimization). An LLM-based method has the
best mean on 3 of 4 workloads, and the genetic algorithm wins the fourth. Seed-to-seed spread is
10-25 points, so this is a signal, not yet a result; a 10-seed study with pre-registered tests is
written and ready to run ([HYPOTHESES.md](HYPOTHESES.md)).

![Best design found vs simulator runs](results/best_so_far.png)

*Best feasible design found so far, as a fraction of the exhaustive optimum, against the number of
simulator runs. Lines are means and bands are min-max over seeds (5 for the baselines, 3 for the
LLM methods). Analytical simulator.*

## Results

Best feasible design after 60 simulator runs, as % of the exhaustive optimum (mean ± standard
deviation over seeds). All rows come from the analytical simulator in `chia/sim/analytical.py`;
the optimum comes from enumerating every design (`results/oracle.json`).

| Workload | Random | Bayesian opt. | Genetic | LLM agent | Hybrid LLM + GA |
|---|---:|---:|---:|---:|---:|
| chat-decode (125M, batch 1, ctx 512) | 75.7 ± 11.5 | 71.4 ± 20.9 | 81.8 ± 10.9 | 54.0 ± 18.4 | **86.4 ± 11.4** |
| batch-decode (125M, batch 16, ctx 2048) | 35.9 ± 7.1 | 54.3 ± 12.2 | 52.4 ± 18.1 | 48.8 ± 22.8 | **78.4 ± 0.0** |
| long-prefill (125M, 2048-token prompt) | 42.6 ± 3.6 | 41.7 ± 11.1 | 64.4 ± 24.4 | **71.6 ± 2.2** | 65.6 ± 7.8 |
| llama1b-decode (1B, batch 4, ctx 1024) | 47.2 ± 7.6 | 59.8 ± 20.6 | **73.1 ± 10.1** | 59.9 ± 7.5 | 62.4 ± 11.9 |
| Seeds | 5 | 5 | 5 | 3 | 3 |

What the numbers do and do not show:

- **Part of the hybrid's win is prior knowledge, not search.** On batch-decode all three hybrid
  seeds reach the same design (2,263 tokens/s) within the first 8 runs: the model's opening
  proposal is already good. Hypothesis H6 separates the two.
- The plain agent is erratic on chat-decode (274, 644 and 667 tokens/s across seeds) but the
  steadiest method on long-prefill.
- All 293 LLM calls returned valid JSON. The model filled 86-92% (agent) and 94-99% (hybrid) of its
  proposal slots; the rest were filled with mutations of its own proposals when it repeated a
  design or returned too few.
- The optima differ by phase: decode wants 16 narrow cores, 200 GB/s DRAM and no L3 (memory-level
  parallelism matters most); prefill wants 4 cores with 1024-bit SIMD (compute-bound).

Full table: [results/summary.csv](results/summary.csv). Per-call LLM reasoning:
`results/llm_*.jsonl`.

## How it works

```
workload generator ──> search method ─────────> simulator ──────────> evaluator
 (model, prefill or     (random / BO / GA /      (analytical model;     (tokens/s, latency,
  decode, batch,         LLM agent / LLM + GA)    gem5 adapter)          bound, miss rates,
  sequence length)                                                       area, power)
        ^                                                                     │
        └──────────────── search history and diagnostics fed back ────────────┘
```

- **Workloads** are lowered to GEMM and vector ops (`chia/workloads.py`).
- **Design space**: 11 knobs, 2.3M-3.5M points per workload (`chia/space.py`). The objective is
  tokens/s under 100 mm² of area and 60 W.

  | Knob | Options |
  |---|---|
  | `cores`, `freq_ghz` | 1-16 cores, 1.5-3.0 GHz |
  | `simd_bits`, `fma_units` | 128-1024 bits, 1-4 FMA units |
  | `l1_kb`, `l2_kb`, `l3_mb` | 16-128 KB, 256 KB-4 MB, 0-64 MB |
  | `dram_gbps`, `prefetch` | 25-400 GB/s, on or off |
  | `quant`, `tile` | fp16 / int8 / int4, GEMM tile 16-128 |

- **Simulator**: roofline plus cache-blocking traffic and DRAM parallelism, about 40 µs per design,
  checked against a trace-driven LRU cache simulator in the tests. A gem5 backend (C kernel, gem5
  standard-library config, stats parser) is wired in for validation.
- **LLM agent**: sees the search history with per-design diagnostics (bound, miss rates, DRAM
  traffic) and the area and power formulas, and proposes a batch of designs as JSON with a rationale for each. The **hybrid** uses
  the LLM to seed and periodically steer a genetic algorithm.

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q                       # 22 tests
.venv/bin/python -m chia --workload chat-decode --method genetic --budget 60
.venv/bin/python -m experiments.oracle              # exhaustive optimum, about 2 min on 10 cores
.venv/bin/python -m experiments.compare --methods random,bayesopt,genetic --seeds 5
```

LLM methods with a local model and no API key (`ollama pull qwen2.5:3b` first; about 15 minutes
per run on an M4 laptop):

```bash
.venv/bin/python -m experiments.compare --methods llm,hybrid --seeds 3 --budget 60 --resume
```

`CHIA_LLM_BACKEND` selects `ollama` (default), `hf` (Hugging Face transformers, used on GPUs) or
`anthropic`; `CHIA_LLM_MODEL` selects the model.

The 10-seed hypothesis study (7B and 14B models, ablations, budget scaling, gem5 check) runs on
SLURM; see [carc/README.md](carc/README.md):

```bash
bash carc/00_setup.sh --gpu
ACCOUNT=<slurm_account> bash carc/submit_hypotheses.sh
```

## Limitations and what is not done yet

- **3 seeds for the LLM methods.** The differences above are within one or two standard
  deviations; none has been tested for significance. The pre-registered study (10 seeds,
  one-sided Mann-Whitney U, Holm-corrected) has not been run yet.
- **No cycle-accurate numbers.** Every result comes from a first-order analytical model. The gem5
  check (Spearman rank correlation with the model on 16 designs, hypothesis H9) is built but has not
  produced numbers, so absolute tokens/s are model estimates.
- **The area and power coefficients are not a process model.** They were chosen so the budget
  forces trade-offs.
- Only a 3B model has been tested; the 7B and 14B runs are set up but not run.
- Small workloads (GPT-2 125M and a Llama-style 1B); no ChampSim backend.

## Layout

```
chia/workloads.py        workload generator, lowering to GEMM/vector ops
chia/space.py            design space, area and power model
chia/sim/analytical.py   analytical simulator
chia/sim/cachesim.py     trace-driven LRU cache simulator (validation)
chia/sim/gem5_adapter.py gem5 runner and stats parser
chia/optimizers/         random, Bayesian, genetic, LLM agent, hybrid
experiments/             oracle, method comparison, hypotheses, report, plots
carc/                    SLURM jobs
kernels/llm_step.c       one transformer layer with tiled GEMMs (gem5 workload)
```

## Citation

```bibtex
@software{narayanan2026chia,
  title  = {{CHIA}: {LLM}-Guided Hardware Design-Space Exploration for {LLM} Inference},
  author = {Narayanan V, Soorya},
  year   = {2026},
  url    = {https://github.com/Soorya2201/chia-hw-optimizer}
}
```

MIT licensed; see [LICENSE](LICENSE).
