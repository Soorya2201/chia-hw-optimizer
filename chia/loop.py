"""The CHIA loop: workload -> agent proposes configs -> simulate -> evaluate -> feed back."""
from __future__ import annotations

import json

from .evaluator import Evaluator
from .optimizers import make
from .space import Space


def run(workload, method: str, budget: int = 60, batch: int = 4, seed: int = 0,
        backend: str = "analytical", log_path=None, llm_log=None):
    space = Space.for_workload(workload)
    ev = Evaluator(workload, backend)
    opt = make(method, space, workload, seed, log_path=llm_log)
    history, cache = [], {}
    stalls = 0
    while len(history) < budget:
        props = opt.propose(history, min(batch, budget - len(history)))
        new = 0
        for c in props:
            k = space.key(c)
            if k in cache:          # duplicates cost nothing but also add nothing
                continue
            r = ev(c)
            r.meta = {"method": method, "seed": seed, "workload": workload.name,
                      "eval": len(history)}
            cache[k] = r
            history.append(r)
            new += 1
            if log_path:
                with open(log_path, "a") as f:
                    f.write(json.dumps(r.row()) + "\n")
            if len(history) >= budget:
                break
        stalls = 0 if new else stalls + 1
        if stalls > 50:   # optimizer converged onto already-seen points
            break
    return history, getattr(opt, "usage", None)


def best_feasible(history):
    feas = [r for r in history if r.feasible]
    return max(feas, key=lambda r: r.score) if feas else None


def best_so_far(history):
    out, best = [], 0.0
    for r in history:
        if r.feasible:
            best = max(best, r.score)
        out.append(best)
    return out
