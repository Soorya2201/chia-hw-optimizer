"""Run one CHIA loop:  .venv/bin/python -m chia --workload chat-decode --method genetic"""
import argparse
import json

from .loop import best_feasible, run
from .workloads import SUITE

from chia.optimizers import CLASSIC, LLM_METHODS

ap = argparse.ArgumentParser()
ap.add_argument("--workload", default="chat-decode", choices=list(SUITE))
ap.add_argument("--method", default="genetic",
                choices=list(CLASSIC) + list(LLM_METHODS))
ap.add_argument("--budget", type=int, default=60)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--backend", default="analytical", choices=["analytical", "gem5"])
a = ap.parse_args()
hist, usage = run(SUITE[a.workload], a.method, a.budget, a.batch, a.seed, a.backend,
                  llm_log=f"llm_{a.workload}_{a.method}.jsonl")
b = best_feasible(hist)
print(json.dumps(b.row() if b else {"best": None}, indent=2))
if usage:
    print("LLM usage:", usage)
