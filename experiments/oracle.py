"""Exhaustively evaluate the whole design space with the analytical simulator to
get the true best feasible design per workload (the reference for regret).

    .venv/bin/python -m experiments.oracle            # all suite workloads
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool

from chia.evaluator import Evaluator
from chia.space import Space
from chia.workloads import SUITE

_EV = None
_SP = None


def _init(wname):
    global _EV, _SP
    _EV = Evaluator(SUITE[wname])
    _SP = Space.for_workload(SUITE[wname])


def _chunk(idx_list):
    best = None
    for idx in idx_list:
        r = _EV(_SP.from_index(idx))
        if r.feasible and (best is None or r.score > best[0]):
            best = (r.score, r.config, r.metrics, r.area, r.power)
    return best


def oracle(wname, procs):
    space = Space.for_workload(SUITE[wname])
    ranges = [range(len(v)) for v in space.params.values()]
    allidx = list(itertools.product(*ranges))
    n = len(allidx)
    chunks = [allidx[i:i + 20000] for i in range(0, n, 20000)]
    with Pool(procs, initializer=_init, initargs=(wname,)) as p:
        parts = [b for b in p.map(_chunk, chunks) if b]
    score, cfg, met, area, power = max(parts, key=lambda b: b[0])
    return {"workload": wname, "space_size": n, "best_score": score, "config": cfg,
            "metrics": met, "area_mm2": area, "power_w": power}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", default=",".join(SUITE))
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/oracle.json")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    res = {}
    for w in a.workloads.split(","):
        res[w] = oracle(w, a.procs)
        print(w, res[w]["space_size"], round(res[w]["best_score"], 1), res[w]["config"])
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
