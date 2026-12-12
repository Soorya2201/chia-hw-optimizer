# Hypotheses

The laptop run (Qwen2.5-3B, 3 seeds) suggested that LLM-guided search can beat
classical search on this problem, but it was too small to tell why or how
reliably. Each hypothesis below changes one thing and keeps everything else
fixed: same workloads, same simulator, same oracle, same seeds (0-9), batch of 4.

| ID | Hypothesis | Comparison | Why it matters |
|---|---|---|---|
| H1 | The hybrid LLM+GA beats the GA at 60 evaluations | `hybrid@7b` vs `genetic` | the main claim |
| H2 | The plain LLM agent beats the GA at 60 evaluations | `llm@7b` vs `genetic` | does the LLM need the GA at all |
| H3 | Feedback matters | `llm` vs `llm-blind` (never sees results) | separates search from the model's prior knowledge |
| H4 | Simulator diagnostics help | `llm` vs `llm-nometrics` (sees tokens/s, not bound / miss rates / DRAM traffic) | is the agent reasoning about the architecture or just hill-climbing on a number |
| H5 | Knowing the cost model helps | `llm` vs `llm-nocost` (budgets given, formulas hidden); also share of in-budget designs | can the agent use domain equations |
| H6 | LLM input during the GA helps beyond the first population | `hybrid` vs `hybrid-seedonly` | the laptop run hinted the hybrid's gain is its opening guess |
| H7 | Bigger models search better | `llm`/`hybrid` 3B vs 7B, and 14B vs 7B | scaling |
| H8 | The LLM's lead over the GA shrinks as the budget grows | gap at 30, 60, 120 evaluations | is the LLM a sample-efficiency tool |
| H9 | The analytical model ranks designs like gem5 (Spearman rho >= 0.7) | gem5 vs model on 16 designs x 2 workloads | whether all of the above transfers to a real simulator |

**Test.** Per workload, one-sided Mann-Whitney U on % of the exhaustive optimum
(10 seeds per side), Holm-corrected over the 4 workloads, plus a bootstrap 95%
CI of the mean difference. *Supported* = significant on at least 3 of 4
workloads; *not supported* = no better on at least 3 of 4, or the CI lies below
zero; anything else is *inconclusive*. These rules are fixed before the runs.

**Cells.** `python -m experiments.hypotheses plan` lists all of them.

| Kind | Cells | Hardware (CARC) | Longest cell | Total |
|---|---|---|---|---|
| cpu: random / BO / GA, 10 seeds, 120 evals | 4 | 1 CPU | ~20 min | ~1.3 CPU-h |
| gpu: 7B main (120 evals), 7B ablations and 3B (60 evals), 10 seeds | 32 | 1 V100 each, 12 at once | ~1.5 h | ~22 GPU-h |
| gpu_big: 14B, 10 seeds, 60 evals | 8 | 1 A40 each, 4 at once | ~1.5 h | ~9 GPU-h |
| gem5 build + check | 2 | 16 CPUs | 1-4 h | |

Running about 12 GPU tasks in parallel, the whole study takes about 3-4 hours
once jobs start. On CARC rates (V100 4 SU/min, A40 8 SU/min) it costs about
5,300 SU for the V100 cells and 4,200 SU for the 14B cells; `SKIP_BIG=1` drops
the latter.

**Results** land in `results_carc/hypotheses.md` (verdicts and per-workload
tables), written by the last job. How to run: [`carc/README.md`](carc/README.md).
