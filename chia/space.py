"""Hardware/software design space plus a first-order area and power model.

Area and power coefficients are rough, made-up-but-plausible numbers chosen so
that the budget forces real tradeoffs (cores vs cache vs bandwidth). They are
not calibrated to any process node; treat them as knobs.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

PARAMS: dict[str, list] = {
    "cores":       [1, 2, 4, 8, 16],
    "freq_ghz":    [1.5, 2.0, 2.5, 3.0],
    "simd_bits":   [128, 256, 512, 1024],
    "fma_units":   [1, 2, 4],
    "l1_kb":       [16, 32, 64, 128],
    "l2_kb":       [256, 512, 1024, 2048, 4096],
    "l3_mb":       [0, 4, 8, 16, 32, 64],
    "dram_gbps":   [25, 50, 100, 200, 400],
    "prefetch":    [0, 1],
    "quant":       ["fp16", "int8", "int4"],
    "tile":        [16, 32, 64, 128],
}

DESCRIPTIONS = {
    "cores": "number of cores (parallel execution / scheduling)",
    "freq_ghz": "core clock in GHz (power grows ~f^2.5)",
    "simd_bits": "vector register width in bits",
    "fma_units": "vector FMA pipes per core (execution resources)",
    "l1_kb": "private L1D per core, KB",
    "l2_kb": "private L2 per core, KB",
    "l3_mb": "shared L3, MB (0 = none)",
    "dram_gbps": "peak DRAM bandwidth, GB/s",
    "prefetch": "hardware stream prefetcher on/off",
    "quant": "weight/activation precision (software)",
    "tile": "GEMM kernel tile size (software kernel config)",
}

AREA_BUDGET_MM2 = 100.0
POWER_BUDGET_W = 60.0


def area_mm2(c: dict) -> float:
    core = 1.5 + 0.6 * (c["simd_bits"] / 128) * c["fma_units"]
    l1 = 0.012 * c["l1_kb"]
    l2 = 0.0018 * c["l2_kb"]
    pf = 0.1 * c["prefetch"]
    per_core = core + l1 + l2 + pf
    return c["cores"] * per_core + 1.6 * c["l3_mb"] + 0.08 * c["dram_gbps"]


def power_w(c: dict) -> float:
    fscale = (c["freq_ghz"] / 2.0) ** 2.5
    core_dyn = (0.5 + 0.35 * (c["simd_bits"] / 128) * c["fma_units"]) * fscale
    sram_leak = 0.0004 * c["cores"] * (c["l1_kb"] + c["l2_kb"]) + 0.3 * c["l3_mb"]
    return c["cores"] * core_dyn + sram_leak + 0.1 * c["dram_gbps"]


COST_MODEL_TEXT = (
    "area_mm2 = cores*(1.5 + 0.6*(simd_bits/128)*fma_units + 0.012*l1_kb + 0.0018*l2_kb "
    "+ 0.1*prefetch) + 1.6*l3_mb + 0.08*dram_gbps\n"
    "power_w = cores*(0.5 + 0.35*(simd_bits/128)*fma_units)*(freq_ghz/2)^2.5 "
    "+ 0.0004*cores*(l1_kb+l2_kb) + 0.3*l3_mb + 0.1*dram_gbps\n"
    f"budgets: area <= {AREA_BUDGET_MM2} mm2, power <= {POWER_BUDGET_W} W"
)


@dataclass
class Space:
    params: dict

    @classmethod
    def for_workload(cls, workload) -> "Space":
        p = dict(PARAMS)
        p["quant"] = [q for q in PARAMS["quant"] if q in workload.allowed_quant]
        return cls(p)

    @property
    def names(self) -> list[str]:
        return list(self.params)

    def size(self) -> int:
        return math.prod(len(v) for v in self.params.values())

    def sample(self, rng: random.Random) -> dict:
        return {k: rng.choice(v) for k, v in self.params.items()}

    def key(self, c: dict) -> tuple:
        return tuple(c[k] for k in self.names)

    def index(self, c: dict) -> list[int]:
        return [self.params[k].index(c[k]) for k in self.names]

    def from_index(self, idx) -> dict:
        return {k: self.params[k][int(i)] for k, i in zip(self.names, idx)}

    def encode(self, c: dict) -> np.ndarray:
        """Ordinal encoding in [0, 1] per dimension (used by BO)."""
        return np.array([i / max(1, len(self.params[k]) - 1)
                         for k, i in zip(self.names, self.index(c))])

    def snap(self, raw: dict) -> dict:
        """Map arbitrary values (e.g. from an LLM) to the nearest legal option."""
        out = {}
        for k, opts in self.params.items():
            v = raw.get(k, opts[len(opts) // 2])
            if v in opts:
                out[k] = v
            elif isinstance(opts[0], str):
                out[k] = opts[0]
            else:
                try:
                    out[k] = min(opts, key=lambda o: abs(float(o) - float(v)))
                except (TypeError, ValueError):
                    out[k] = opts[len(opts) // 2]
        return out

    def mutate(self, c: dict, rng: random.Random, rate: float = 0.2) -> dict:
        idx = self.index(c)
        names = self.names
        changed = False
        for j, k in enumerate(names):
            if rng.random() < rate:
                n = len(self.params[k])
                idx[j] = min(n - 1, max(0, idx[j] + rng.choice([-2, -1, 1, 2])))
                changed = True
        if not changed:
            j = rng.randrange(len(names))
            n = len(self.params[names[j]])
            idx[j] = min(n - 1, max(0, idx[j] + rng.choice([-1, 1])))
        return self.from_index(idx)
