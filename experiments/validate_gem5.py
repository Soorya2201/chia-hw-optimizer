"""Check the analytical simulator against gem5 on a handful of designs.

For each sampled design (forced to what gem5 models: 1 core, 128-bit SIMD,
1 FMA pipe, no prefetcher, int8) run both simulators on the tiny workloads and
report the rank correlation of latency. Search only needs the analytical model
to rank designs the same way gem5 does, so Spearman rho is the headline number.

    .venv/bin/python -m experiments.validate_gem5 --n 16 --jobs 16
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from scipy.stats import spearmanr

from chia.sim import analytical, gem5_adapter
from chia.space import Space
from chia.workloads import GEM5_SUITE, lower

FIXED = {"cores": 1, "simd_bits": 128, "fma_units": 1, "prefetch": 0, "quant": "int8",
         "l2_kb": 256}


def designs(n, seed):
    rng = random.Random(seed)
    sp = Space.for_workload(GEM5_SUITE["tiny-decode"])
    out, seen = [], set()
    while len(out) < n:
        c = {**sp.sample(rng), **FIXED}
        k = sp.key(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def one(wname, i, c, workdir):
    w = GEM5_SUITE[wname]
    t0 = time.time()
    g = gem5_adapter.simulate(w, c, workdir)
    a = analytical.simulate(w, lower(w), c)
    return {"workload": wname, "design": i, **c,
            "gem5_latency_ms": g["latency_ms"], "model_latency_ms": a["latency_ms"],
            "gem5_ipc": g["ipc"], "model_ipc": a["ipc"],
            "gem5_l1_miss": g["l1_miss_rate"], "model_l1_miss": a["l1_miss_rate"],
            "gem5_insts": g["insts"], "gem5_wall_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/gem5_validation.csv")
    ap.add_argument("--workdir", default=os.environ.get("CHIA_WORK"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    cs = designs(a.n, a.seed)
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(one, w, i, c, a.workdir) for w in GEM5_SUITE for i, c in enumerate(cs)]
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # keep going; report failures at the end
                print("FAILED:", str(e)[:500], flush=True)
                continue
            rows.append(r)
            print(f"{r['workload']:13s} d{r['design']:02d} gem5={r['gem5_latency_ms']:.3f}ms "
                  f"model={r['model_latency_ms']:.3f}ms ({r['gem5_wall_s']}s)", flush=True)
    if not rows:
        raise SystemExit("no gem5 run succeeded; check logs above")
    rows.sort(key=lambda r: (r["workload"], r["design"]))
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for w in GEM5_SUITE:
        rs = [r for r in rows if r["workload"] == w]
        if len(rs) >= 3:
            rho = spearmanr([r["gem5_latency_ms"] for r in rs],
                            [r["model_latency_ms"] for r in rs]).statistic
            ratio = sum(r["model_latency_ms"] / r["gem5_latency_ms"] for r in rs) / len(rs)
            print(f"{w}: {len(rs)} designs, Spearman rho(latency) = {rho:.2f}, "
                  f"mean model/gem5 latency = {ratio:.2f}")
    print(f"wrote {a.out}  ({len(rows)} ok, {len(cs) * len(GEM5_SUITE) - len(rows)} failed)")


if __name__ == "__main__":
    main()
