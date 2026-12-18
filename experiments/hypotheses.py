"""Hypotheses, the experiment cells that test them, and the analysis.

Each cell is one (methods, workload, model, seeds, budget) block that runs as a
single short Slurm array task, writing results_carc/hyp/<cell>/. Cells are
independent, so they run in parallel and a failed cell can be rerun alone.

    python -m experiments.hypotheses plan                 # cells and rough cost
    python -m experiments.hypotheses count --kind gpu     # array size for a kind
    python -m experiments.hypotheses run --kind gpu --index 3
    python -m experiments.hypotheses models --kind gpu    # models a kind needs
    python -m experiments.hypotheses analyze              # verdict per hypothesis
    python -m experiments.hypotheses smoke                # 2-minute GPU check (7B)

Kinds: cpu (classical baselines), gpu (7B and 3B LLM cells, any >=24 GB GPU),
gpu_big (14B cells, needs a 40+ GB GPU). See HYPOTHESES.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics as st
import subprocess
import sys

from chia.workloads import SUITE

MODELS = {"3b": "Qwen/Qwen2.5-3B-Instruct", "7b": "Qwen/Qwen2.5-7B-Instruct",
          "14b": "Qwen/Qwen2.5-14B-Instruct"}
ROOT = "results_carc/hyp"
ORACLE = "results/oracle.json"       # exhaustive optimum, deterministic, committed
SEEDS = 10
LONG, SHORT = 120, 60                # budgets: main runs are long so H8 can read 30/60/120

# Rough minutes per run on one GPU (7B, ~16 s per LLM call); for the plan only.
CALLS = {"llm": 16, "llm-blind": 16, "llm-nometrics": 16, "llm-nocost": 16,
         "hybrid": 9, "hybrid-seedonly": 3}
SEC_PER_CALL = {"3b": 8, "7b": 16, "14b": 30}


def cells():
    out = []
    for w in SUITE:
        out.append(dict(kind="cpu", name=f"base-{w}", methods=["random", "bayesopt", "genetic"],
                        workload=w, model=None, seeds=SEEDS, budget=LONG))
    for w in SUITE:
        for m in ("llm", "hybrid"):                       # H1, H2, H8
            out.append(dict(kind="gpu", name=f"main-{m}-7b-{w}", methods=[m], workload=w,
                            model="7b", seeds=SEEDS, budget=LONG))
        for m in ("llm-blind", "llm-nometrics", "llm-nocost", "hybrid-seedonly"):  # H3-H6
            out.append(dict(kind="gpu", name=f"abl-{m}-7b-{w}", methods=[m], workload=w,
                            model="7b", seeds=SEEDS, budget=SHORT))
        for m in ("llm", "hybrid"):                       # H7
            out.append(dict(kind="gpu", name=f"scale-{m}-3b-{w}", methods=[m], workload=w,
                            model="3b", seeds=SEEDS, budget=SHORT))
            out.append(dict(kind="gpu_big", name=f"scale-{m}-14b-{w}", methods=[m], workload=w,
                            model="14b", seeds=SEEDS, budget=SHORT))
    return out


def of_kind(kind):
    return [c for c in cells() if c["kind"] == kind]


def est_minutes(c):
    if c["model"] is None:
        return 2 * c["seeds"]
    calls = sum(CALLS[m] for m in c["methods"]) * c["budget"] / 60
    return c["seeds"] * calls * SEC_PER_CALL[c["model"]] / 60 + 3


def run_cell(c, root=ROOT):
    out = f"{root}/{c['name']}"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/cell.json", "w") as f:
        json.dump(c, f, indent=1)
    env = dict(os.environ)
    if c["model"]:
        env["CHIA_LLM_MODEL"] = MODELS[c["model"]]
        with open(f"{out}/model.txt", "w") as f:
            f.write(MODELS[c["model"]] + "\n")
    cmd = [sys.executable, "-m", "experiments.compare", "--methods", ",".join(c["methods"]),
           "--workloads", c["workload"], "--seeds", str(c["seeds"]),
           "--budget", str(c["budget"]), "--out", out, "--oracle", ORACLE, "--resume"]
    print("cell", c["name"], "model", env.get("CHIA_LLM_MODEL", "-"), flush=True)
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)
    if c["model"]:
        check_llm_runs(out)


def check_llm_runs(out, max_failed=0.25):
    """Drop runs where the LLM mostly failed (they would really be random search),
    so --resume reruns them, and fail the task loudly."""
    upath, cpath = f"{out}/llm_usage.json", f"{out}/curves.json"
    usage = json.load(open(upath)) if os.path.exists(upath) else {}
    bad = [k for k, u in usage.items()
           if u["calls"] == 0 or u["failed_calls"] > max_failed * (u["calls"] + u["failed_calls"])]
    if not bad:
        print(f"LLM check OK: {len(usage)} runs, "
              f"{sum(u['calls'] for u in usage.values())} calls, "
              f"{sum(u['failed_calls'] for u in usage.values())} failed", flush=True)
        return
    curves = json.load(open(cpath))
    for k in bad:
        w, m, s = k.split("/")
        curves.get(w, {}).get(m, {}).pop(s, None)
        usage.pop(k)
    json.dump(curves, open(cpath, "w"))
    json.dump(usage, open(upath, "w"), indent=1)
    raise SystemExit(f"LLM calls failed in {len(bad)} runs ({', '.join(bad)}); removed them. "
                     "See the 'error' lines in the llm_*.jsonl logs.")


# ---------------------------------------------------------------- analysis

def load(root=ROOT):
    """{(workload, label): {seed: curve}} with label like 'llm@7b' or 'genetic'."""
    data, stats = {}, {}
    for path in glob.glob(f"{root}/*/curves.json"):
        d = os.path.dirname(path)
        cell = json.load(open(f"{d}/cell.json"))
        tag = f"@{cell['model']}" if cell["model"] else ""
        for w, ms in json.load(open(path)).items():
            for m, seeds in ms.items():
                data.setdefault((w, m + tag), {}).update(seeds)
        if os.path.exists(f"{d}/runstats.json"):
            for k, v in json.load(open(f"{d}/runstats.json")).items():
                w, m, s = k.split("/")
                stats.setdefault((w, m + tag), {})[s] = v
    return data, stats


def at(data, w, label, budget, opt):
    """% of optimum at `budget` evaluations, one value per seed that got that far."""
    return [100 * c[budget - 1] / opt for c in data.get((w, label), {}).values()
            if len(c) >= budget]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def boot_ci(diffs_by_w, n=4000, seed=0):
    """95% CI of the mean (over workloads) difference of means, resampling seeds."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        tot = 0.0
        for a, b in diffs_by_w:
            tot += st.mean(rng.choices(a, k=len(a))) - st.mean(rng.choices(b, k=len(b)))
        vals.append(tot / len(diffs_by_w))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def compare(data, oracle, a, b, budget, min_seeds=3):
    """Is method a better than method b at `budget`? One-sided Mann-Whitney per
    workload, Holm-corrected over workloads."""
    from scipy.stats import mannwhitneyu
    rows, ps, pairs = [], [], []
    for w in SUITE:
        xa, xb = at(data, w, a, budget, oracle[w]), at(data, w, b, budget, oracle[w])
        if len(xa) < min_seeds or len(xb) < min_seeds:
            continue
        p = mannwhitneyu(xa, xb, alternative="greater").pvalue
        rows.append([w, len(xa), len(xb), st.mean(xa), st.mean(xb), p])
        ps.append(p)
        pairs.append((xa, xb))
    if not rows:
        return None
    for r, p_adj in zip(rows, holm(ps)):
        r.append(p_adj)
    lo, hi = boot_ci(pairs)
    wins = sum(r[6] < 0.05 for r in rows)
    worse = sum(r[3] <= r[4] for r in rows)
    if wins >= max(1, (3 * len(rows) + 3) // 4):
        verdict = "supported"
    elif worse >= (3 * len(rows) + 3) // 4 or hi < 0:
        verdict = "not supported"
    else:
        verdict = "inconclusive"
    return {"rows": rows, "ci": (lo, hi), "verdict": verdict,
            "mean_diff": st.mean(r[3] - r[4] for r in rows)}


HYPOTHESES = [
    ("H1", "The hybrid LLM+GA beats the genetic algorithm at 60 evaluations",
     "hybrid@7b", "genetic", SHORT),
    ("H2", "The plain LLM agent beats the genetic algorithm at 60 evaluations",
     "llm@7b", "genetic", SHORT),
    ("H3", "Feedback matters: the agent does better when it sees evaluation results",
     "llm@7b", "llm-blind@7b", SHORT),
    ("H4", "Simulator diagnostics (bound, miss rates, DRAM traffic) help the agent",
     "llm@7b", "llm-nometrics@7b", SHORT),
    ("H5", "Knowing the area/power cost model helps the agent",
     "llm@7b", "llm-nocost@7b", SHORT),
    ("H6", "LLM injections during the GA help beyond seeding the first population",
     "hybrid@7b", "hybrid-seedonly@7b", SHORT),
    ("H7a", "A 7B model beats a 3B model as the agent", "llm@7b", "llm@3b", SHORT),
    ("H7b", "A 7B model beats a 3B model inside the hybrid", "hybrid@7b", "hybrid@3b", SHORT),
    ("H7c", "A 14B model beats a 7B model as the agent", "llm@14b", "llm@7b", SHORT),
]


def fmt_cmp(hid, text, a, b, budget, res):
    out = [f"### {hid}. {text}", "",
           f"`{a}` vs `{b}`, % of optimum at {budget} evaluations.", ""]
    if res is None:
        return out + ["Not enough runs yet.", ""]
    lo, hi = res["ci"]
    out += [f"**{res['verdict']}**: mean difference {res['mean_diff']:+.1f} points "
            f"(95% bootstrap CI {lo:+.1f} to {hi:+.1f}).", "",
            "| Workload | n | " + a + " | " + b + " | p (one-sided) | p (Holm) |",
            "|---|---|---|---|---|---|"]
    for w, na, nb, ma, mb, p, pa in res["rows"]:
        out.append(f"| {w} | {na}/{nb} | {ma:.1f} | {mb:.1f} | {p:.3f} | {pa:.3f} |")
    return out + [""]


def analyze(root=ROOT, out_path=None):
    oracle = {k: v["best_score"] for k, v in json.load(open(ORACLE)).items()}
    data, stats = load(root)
    if not data:
        raise SystemExit(f"no results under {root}")
    lines = ["# Hypothesis results", "",
             "Verdict rule: **supported** if the difference is significant (one-sided "
             "Mann-Whitney U, Holm-corrected over workloads, p < 0.05) on at least 3 of 4 "
             "workloads; **not supported** if the first method is no better on at least 3 of 4 "
             "or the whole CI is below zero; otherwise **inconclusive**.", ""]
    for hid, text, a, b, budget in HYPOTHESES:
        lines += fmt_cmp(hid, text, a, b, budget, compare(data, oracle, a, b, budget))

    # H5 side metric: share of feasible designs.
    lines += ["### H5 (side metric). Share of evaluated designs within budget", "",
              "| Workload | llm@7b | llm-nocost@7b |", "|---|---|---|"]
    for w in SUITE:
        cols = []
        for lab in ("llm@7b", "llm-nocost@7b"):
            v = [s["feasible_frac"] for s in stats.get((w, lab), {}).values()]
            cols.append(f"{100 * st.mean(v):.0f}%" if v else "")
        lines.append(f"| {w} | " + " | ".join(cols) + " |")
    lines.append("")

    # H8: does the hybrid's lead over the GA shrink with more evaluations?
    lines += ["### H8. The LLM's advantage over the GA shrinks as the budget grows", "",
              "Mean % of optimum (hybrid@7b minus genetic) after 30, 60 and 120 evaluations. "
              "Supported if the gap at 120 is smaller than at 30 on at least 3 of 4 workloads.",
              "", "| Workload | gap @30 | gap @60 | gap @120 |", "|---|---|---|---|"]
    shrink, n = 0, 0
    for w in SUITE:
        gaps = []
        for b in (30, 60, LONG):
            xa = at(data, w, "hybrid@7b", b, oracle[w])
            xb = at(data, w, "genetic", b, oracle[w])
            gaps.append(st.mean(xa) - st.mean(xb) if xa and xb else None)
        if None not in gaps:
            n += 1
            shrink += gaps[2] < gaps[0]
        lines.append(f"| {w} | " + " | ".join("" if g is None else f"{g:+.1f}" for g in gaps)
                     + " |")
    verdict = ("not enough runs yet" if n == 0 else
               "supported" if shrink >= (3 * n + 3) // 4 else
               "not supported" if shrink <= n // 4 else "inconclusive")
    lines += ["", f"**{verdict}** ({shrink} of {n} workloads shrink).", ""]

    # H9: gem5 check.
    lines += ["### H9. The analytical model ranks designs the way gem5 does (Spearman rho >= 0.7)",
              ""]
    gpath = "results_carc/gem5_validation.csv"
    if os.path.exists(gpath):
        import csv
        from scipy.stats import spearmanr
        rows = list(csv.DictReader(open(gpath)))
        for w in sorted({r["workload"] for r in rows}):
            rs = [r for r in rows if r["workload"] == w]
            if len(rs) >= 3:
                rho = spearmanr([float(r["gem5_latency_ms"]) for r in rs],
                                [float(r["model_latency_ms"]) for r in rs]).statistic
                lines.append(f"- {w}: {len(rs)} designs, rho = {rho:.2f} "
                             f"({'supported' if rho >= 0.7 else 'not supported'})")
    else:
        lines.append("Not run yet (carc/02_validate_gem5.slurm).")
    lines.append("")

    text = "\n".join(lines)
    out_path = out_path or os.path.join(os.path.dirname(root.rstrip("/")) or ".", "hypotheses.md")
    with open(out_path, "w") as f:
        f.write(text)
    print(text)
    print(f"wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "count", "run", "models", "analyze", "smoke", "indices"])
    ap.add_argument("--kind", default="gpu", choices=["cpu", "gpu", "gpu_big"])
    ap.add_argument("--index", type=int)
    ap.add_argument("--seeds", type=int, default=None,
                    help="run at least this many seeds in the cell (adds seeds; finished ones are kept)")
    ap.add_argument("--prefix", default="",
                    help="with count/indices: only cells whose name starts with this")
    ap.add_argument("--root", default=ROOT)
    a = ap.parse_args()
    if a.cmd == "plan":
        for kind in ("cpu", "gpu", "gpu_big"):
            cs = of_kind(kind)
            mins = [est_minutes(c) for c in cs]
            print(f"{kind:8s} {len(cs):3d} cells, longest ~{max(mins):.0f} min, "
                  f"total ~{sum(mins) / 60:.1f} h")
            for c, m in zip(cs, mins):
                print(f"   {c['name']:38s} seeds={c['seeds']:2d} budget={c['budget']:3d} ~{m:.0f} min")
    elif a.cmd == "count":
        print(len(of_kind(a.kind)))
    elif a.cmd == "indices":
        print(",".join(str(i) for i, c in enumerate(of_kind(a.kind))
                       if c["name"].startswith(a.prefix)))
    elif a.cmd == "models":
        print(" ".join(sorted({MODELS[c["model"]] for c in of_kind(a.kind) if c["model"]})))
    elif a.cmd == "run":
        cs = of_kind(a.kind)
        if a.index is None or not 0 <= a.index < len(cs):
            raise SystemExit(f"--index must be 0..{len(cs) - 1} for kind {a.kind}")
        c = dict(cs[a.index])
        if a.seeds and a.seeds > c["seeds"]:
            c["seeds"] = a.seeds
        run_cell(c)
    elif a.cmd == "smoke":
        # Tiny end-to-end check on a GPU before the arrays start: 7B model, 2 LLM calls.
        run_cell(dict(kind="smoke", name="smoke", methods=["hybrid"], workload="chat-decode",
                      model="7b", seeds=1, budget=16), root="results_carc/smoke")
    else:
        analyze(a.root)


if __name__ == "__main__":
    main()
