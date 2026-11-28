"""Performance evaluator: runs a simulator and turns its metrics into a score.

Objective: maximize tokens/s subject to the area and power budgets. Over-budget
designs keep a heavily discounted score (a soft penalty) so model-based
optimizers still get a gradient, but only feasible designs count as results.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import space as sp
from .sim import analytical
from .workloads import lower


@dataclass
class Result:
    config: dict
    metrics: dict
    area: float
    power: float
    feasible: bool
    score: float
    meta: dict = field(default_factory=dict)

    def row(self) -> dict:
        return {**self.config, **self.metrics, "area_mm2": round(self.area, 2),
                "power_w": round(self.power, 2), "feasible": self.feasible,
                "score": self.score, **self.meta}


class Evaluator:
    def __init__(self, workload, backend: str = "analytical"):
        self.workload = workload
        self.lowered = lower(workload)
        self.backend = backend
        self.calls = 0

    def __call__(self, config: dict) -> Result:
        self.calls += 1
        if self.backend == "analytical":
            metrics = analytical.simulate(self.workload, self.lowered, config)
        elif self.backend == "gem5":
            from .sim import gem5_adapter
            metrics = gem5_adapter.simulate(self.workload, config)
        else:
            raise ValueError(f"unknown backend {self.backend}")
        a, p = sp.area_mm2(config), sp.power_w(config)
        feasible = a <= sp.AREA_BUDGET_MM2 and p <= sp.POWER_BUDGET_W
        pen = min(1.0, sp.AREA_BUDGET_MM2 / a) ** 6 * min(1.0, sp.POWER_BUDGET_W / p) ** 6
        return Result(config, metrics, a, p, feasible, metrics["tokens_per_s"] * pen)
