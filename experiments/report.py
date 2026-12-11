"""Merge results written by separate jobs into one summary, table and plot.

Every directory under ROOT that holds a curves.json is one part (the baselines
job, or one LLM job per workload and model). A part with a model.txt next to
its curves.json gets its LLM methods labelled with that model, so runs with
different models are kept apart.

    .venv/bin/python -m experiments.report results_carc
writes ROOT/summary.csv, ROOT/results.md and ROOT/best_so_far.png.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics as st


def collect(root):
    curves, usage = {}, {}
    for path in sorted(glob.glob(f"{root}/**/curves.json", recursive=True)):
        d = os.path.dirname(path)
        tag = ""
        if os.path.exists(f"{d}/model.txt"):
            tag = " (" + open(f"{d}/model.txt").read().strip().split("/")[-1] + ")"
        for w, methods in json.load(open(path)).items():
            for m, seeds in methods.items():
                curves.setdefault(w, {}).setdefault(m + tag, {}).update(seeds)
        if os.path.exists(f"{d}/llm_usage.json"):
            for k, v in json.load(open(f"{d}/llm_usage.json")).items():
                w, m, s = k.split("/")
                usage[f"{w}/{m}{tag}/{s}"] = v
    return curves, usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default="results_carc")
    ap.add_argument("--oracle", default=None, help="default: <root>/oracle.json")
    ap.add_argument("--budget", type=int, default=60, help="only count runs of this length")
    a = ap.parse_args()
    oracle_path = a.oracle or f"{a.root}/oracle.json"
    oracle = ({k: v["best_score"] for k, v in json.load(open(oracle_path)).items()}
              if os.path.exists(oracle_path) else {})
    curves, usage = collect(a.root)
    if not curves:
        raise SystemExit(f"no curves.json under {a.root}")

    rows = []
    for w, methods in curves.items():
        for m, seeds in methods.items():
            finals = [c[-1] for c in seeds.values() if len(c) == a.budget]
            if not finals:
                continue
            u = [usage[f"{w}/{m}/{s}"] for s in seeds if f"{w}/{m}/{s}" in usage]
            llm_cfg = sum(x.get("llm_configs", 0) for x in u)
            filled = sum(x.get("filled_configs", 0) for x in u)
            opt = oracle.get(w)
            rows.append({
                "workload": w, "method": m, "seeds": len(finals), "budget": a.budget,
                "mean_best": round(st.mean(finals), 2),
                "std_best": round(st.pstdev(finals), 2),
                "pct_of_optimum": round(100 * st.mean(finals) / opt, 1) if opt else "",
                "llm_calls": sum(x.get("calls", 0) for x in u) if u else "",
                "failed_calls": sum(x.get("failed_calls", 0) for x in u) if u else "",
                "pct_configs_from_llm": round(100 * llm_cfg / (llm_cfg + filled), 1)
                if u and llm_cfg + filled else "",
            })
    with open(f"{a.root}/summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    methods = list(dict.fromkeys(r["method"] for r in rows))
    key = "pct_of_optimum" if oracle else "mean_best"
    cell = {(r["workload"], r["method"]): f'{r[key]}{"%" if oracle else ""} (n={r["seeds"]})'
            for r in rows}
    lines = ["| Workload | " + " | ".join(methods) + " |",
             "|---" * (len(methods) + 1) + "|"]
    for w in curves:
        lines.append(f"| {w} | " + " | ".join(cell.get((w, m), "") for m in methods) + " |")
    table = "\n".join(lines)
    with open(f"{a.root}/results.md", "w") as f:
        f.write(("Mean best feasible design as % of the exhaustive optimum"
                 if oracle else "Mean best feasible tokens/s") + f", {a.budget} evaluations.\n\n")
        f.write(table + "\n")
    print(table)

    from experiments.plot import plot
    plot(curves, oracle, f"{a.root}/best_so_far.png")
    print(f"wrote {a.root}/summary.csv, results.md, best_so_far.png")


if __name__ == "__main__":
    main()
