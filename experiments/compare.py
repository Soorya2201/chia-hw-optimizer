"""Compare search methods on the workload suite.

    .venv/bin/python -m experiments.compare --methods random,bayesopt,genetic
    .venv/bin/python -m experiments.compare --methods llm,hybrid --seeds 1   # needs Claude credentials

Writes results/runs.jsonl (every evaluation), results/summary.csv and
results/best_so_far.png. If results/oracle.json exists, scores are also
reported as a fraction of the true optimum.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import time

from chia.loop import best_so_far, run
from chia.workloads import SUITE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="random,bayesopt,genetic")
    ap.add_argument("--workloads", default=",".join(SUITE))
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    oracle = {}
    if os.path.exists(f"{a.out}/oracle.json"):
        oracle = {k: v["best_score"] for k, v in json.load(open(f"{a.out}/oracle.json")).items()}

    curves_path = f"{a.out}/curves.json"
    curves = json.load(open(curves_path)) if os.path.exists(curves_path) else {}
    rows = []
    for w in a.workloads.split(","):
        for m in a.methods.split(","):
            finals = []
            for s in range(a.seeds):
                t0 = time.time()
                hist, usage = run(SUITE[w], m, a.budget, a.batch, s,
                                  log_path=f"{a.out}/runs.jsonl",
                                  llm_log=f"{a.out}/llm_{w}_{m}_s{s}.jsonl")
                curve = best_so_far(hist)
                curves.setdefault(w, {}).setdefault(m, {})[str(s)] = curve
                finals.append(curve[-1])
                print(f"{w:15s} {m:9s} seed{s} best={curve[-1]:9.1f} "
                      f"evals={len(hist)} {time.time() - t0:5.1f}s"
                      + (f" usage={usage}" if usage else ""), flush=True)
            opt = oracle.get(w)
            rows.append({"workload": w, "method": m, "seeds": a.seeds, "budget": a.budget,
                         "mean_best": round(st.mean(finals), 2),
                         "std_best": round(st.pstdev(finals), 2),
                         "pct_of_optimum": round(100 * st.mean(finals) / opt, 1) if opt else ""})
    with open(curves_path, "w") as f:
        json.dump(curves, f)

    path = f"{a.out}/summary.csv"
    old = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    done = {(r["workload"], r["method"]) for r in rows}
    merged = [r for r in old if (r["workload"], r["method"]) not in done] + rows
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(merged)
    for r in merged:
        print(r)

    from experiments.plot import plot
    plot(curves, oracle, f"{a.out}/best_so_far.png")


if __name__ == "__main__":
    main()
