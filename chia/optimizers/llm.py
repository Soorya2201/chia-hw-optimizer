"""LLM-driven architecture agent and a hybrid LLM + GA optimizer.

The agent sees the workload, the design space, the area/power cost model and
the evaluation history (with simulator metrics such as bound type and miss
rates), and proposes the next batch of configs with a rationale. The model runs
locally by default (Ollama); see llm_backends.py.

Small models sometimes return fewer configs than asked, repeat a config, or
emit unparseable JSON. Those slots are filled with mutations of the agent's own
picks (or of the best design so far), and every fill is counted in `usage`
so results can report how much of the search really came from the LLM.
"""
from __future__ import annotations

import json
import time

from .. import space as sp
from .classic import Genetic, Optimizer
from .llm_backends import make_backend

SYSTEM = (
    "You are a computer architect optimizing a CPU-like processor for one LLM "
    "inference workload. Each turn you get the evaluation history from a "
    "performance simulator and propose new configurations to evaluate. Goal: "
    "maximize tokens/s while staying within the area and power budgets. "
    "Over-budget designs are penalized and do not count. Reason from the "
    "metrics (compute vs memory bound, miss rates, DRAM traffic, whether weights "
    "fit in L3) and the cost model; balance exploiting the best region with "
    "testing hypotheses. Never repeat an already-evaluated config."
)


def schema_for(space):
    props = {k: {"enum": v} for k, v in space.params.items()}
    props["rationale"] = {"type": "string"}
    cfg = {"type": "object", "properties": props,
           "required": list(space.params) + ["rationale"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"analysis": {"type": "string"},
                           "configs": {"type": "array", "items": cfg}},
            "required": ["analysis", "configs"], "additionalProperties": False}


def _fmt(r):
    m = r.metrics
    return {**r.config, "tok_s": round(m["tokens_per_s"], 1), "feasible": r.feasible,
            "area": round(r.area, 1), "power": round(r.power, 1), "bound": m["bound"],
            "ipc": round(m["ipc"], 2), "l1_miss": round(m["l1_miss_rate"], 3),
            "l2_miss": round(m["l2_miss_rate"], 3), "dram_gb": round(m["dram_gb"], 3),
            "w_in_l3": m["weights_in_l3"]}


class LLMAgent(Optimizer):
    name = "llm"

    def __init__(self, space, workload, seed=0, log_path=None, top_k=10, recent=8,
                 backend=None):
        super().__init__(space, seed)
        self.backend = backend or make_backend(seed)
        self.workload = workload
        self.log_path = log_path
        self.top_k, self.recent = top_k, recent
        self.schema = schema_for(space)
        self.usage = {"calls": 0, "failed_calls": 0, "input_tokens": 0,
                      "output_tokens": 0, "llm_configs": 0, "filled_configs": 0}

    def prompt(self, history, n):
        w = self.workload
        m = w.model
        lines = [
            f"WORKLOAD: {json.dumps(w.describe())}",
            f"model weights: {m.n_params / 1e6:.0f}M params; "
            f"KV cache per token per layer: {2 * m.d_model} elements",
            "DESIGN SPACE:",
            *[f"  {k}: {v}  ({sp.DESCRIPTIONS[k]})" for k, v in self.space.params.items()],
            "COST MODEL:", sp.COST_MODEL_TEXT,
        ]
        if history:
            best = sorted(history, key=lambda r: -r.score)[: self.top_k]
            lines += [f"BEST {len(best)} SO FAR (of {len(history)} evaluated):",
                      *[json.dumps(_fmt(r)) for r in best],
                      f"MOST RECENT {min(self.recent, len(history))}:",
                      *[json.dumps(_fmt(r)) for r in history[-self.recent:]]]
        else:
            lines.append("No evaluations yet: propose a diverse, well-reasoned first batch.")
        lines.append(f"Propose exactly {n} new configurations.")
        return "\n".join(lines)

    def ask(self, history, n, retries=2):
        prompt = self.prompt(history, n)
        for attempt in range(retries + 1):
            t0 = time.time()
            try:
                data, usage, model = self.backend.complete(SYSTEM, prompt, self.schema)
                configs = data.get("configs") or []
                if not isinstance(configs, list):
                    raise ValueError("configs is not a list")
            except Exception as e:  # bad JSON, timeouts, server hiccups
                self.usage["failed_calls"] += 1
                err = repr(e)
                continue
            self.usage["calls"] += 1
            self.usage["input_tokens"] += usage["input_tokens"]
            self.usage["output_tokens"] += usage["output_tokens"]
            if self.log_path:
                with open(self.log_path, "a") as f:
                    f.write(json.dumps({"n_history": len(history), "seconds": round(time.time() - t0, 1),
                                        "model": model, "analysis": data.get("analysis", ""),
                                        "configs": configs}) + "\n")
            return [self.space.snap(c) for c in configs if isinstance(c, dict)]
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"n_history": len(history), "error": err}) + "\n")
        return []

    def propose(self, history, n):
        seen = {self.space.key(r.config) for r in history}
        out, keys = [], set()
        for c in self.ask(history, n):
            k = self.space.key(c)
            if k not in seen and k not in keys:
                out.append(c)
                keys.add(k)
        out = out[:n]
        self.usage["llm_configs"] += len(out)
        while len(out) < n:
            if out:
                base = out[0]
            elif history:
                base = max(history, key=lambda r: r.score).config
            else:
                base = self.space.sample(self.rng)
            out.append(self.space.mutate(base, self.rng))
            self.usage["filled_configs"] += 1
        return out


class HybridLLMGA(Genetic):
    """GA whose initial population comes from the LLM, and which asks the LLM
    for `inject` children every `every` generations."""
    name = "hybrid"

    def __init__(self, space, workload, seed=0, pop=12, inject=4, every=2, log_path=None,
                 backend=None):
        super().__init__(space, seed, pop=pop)
        self.agent = LLMAgent(space, workload, seed, log_path=log_path, backend=backend)
        self.inject, self.every, self.gen = inject, every, 0

    def seed_population(self, n):
        return self.agent.propose([], n)

    def propose(self, history, n):
        if len(history) < self.pop:
            return self.seed_population(n)
        self.gen += 1
        kids = super().propose(history, n)
        if self.gen % self.every == 0:
            k = min(self.inject, n)
            kids[:k] = self.agent.propose(history, k)
        return kids

    @property
    def usage(self):
        return self.agent.usage
