"""LLM workload generator.

A workload is one inference step of a decoder-only transformer: either a
prefill over a prompt or a single decode step against a KV cache. It is
lowered into a list of GEMM-like ops plus vector ops that the simulators
understand.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class ModelShape:
    name: str
    d_model: int
    n_layers: int
    n_heads: int
    d_ff: int
    vocab: int

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def n_params(self) -> int:
        per_layer = 4 * self.d_model * self.d_model + 2 * self.d_model * self.d_ff
        return self.n_layers * per_layer + self.vocab * self.d_model


MODELS = {
    "gpt2-125m": ModelShape("gpt2-125m", 768, 12, 12, 3072, 50257),
    "llama-1b": ModelShape("llama-1b", 2048, 16, 32, 8192, 32000),
    # One small layer, no LM head: sized so a gem5 O3 run takes minutes, not days.
    "tiny-gem5": ModelShape("tiny-gem5", 256, 1, 4, 1024, 1),
}


@dataclass(frozen=True)
class Workload:
    name: str
    model: ModelShape
    phase: str          # "prefill" or "decode"
    batch: int
    seq_len: int        # prompt length (prefill) or KV-cache length (decode)
    allowed_quant: tuple = ("fp16", "int8", "int4")

    def describe(self) -> dict:
        d = asdict(self)
        d["model"] = self.model.name
        d["n_params"] = self.model.n_params
        return d


@dataclass
class Op:
    """C[M,N] += A[M,K] @ B[K,N], repeated `count` times.

    B is the "weight-like" operand (model weights or the KV cache).
    """
    name: str
    M: int
    K: int
    N: int
    count: int
    b_kind: str          # "weight", "kv", or "act"


@dataclass
class VecOp:
    name: str
    elems: int           # elements touched
    flops_per_elem: float


@dataclass
class Lowered:
    ops: list = field(default_factory=list)
    vec_ops: list = field(default_factory=list)
    layers: int = 1                      # ops above are per layer
    head_ops: list = field(default_factory=list)  # run once (LM head)
    tokens: int = 1                      # tokens produced/processed by the step


def lower(w: Workload) -> Lowered:
    m = w.model
    b, s, d, h, dh, ff = w.batch, w.seq_len, m.d_model, m.n_heads, m.d_head, m.d_ff
    rows = b * s if w.phase == "prefill" else b
    L = Lowered(layers=m.n_layers)
    L.ops += [
        Op("qkv_proj", rows, d, 3 * d, 1, "weight"),
        Op("out_proj", rows, d, d, 1, "weight"),
        Op("ffn_up", rows, d, ff, 1, "weight"),
        Op("ffn_down", rows, ff, d, 1, "weight"),
    ]
    if w.phase == "prefill":
        L.ops += [
            Op("attn_scores", s, dh, s, b * h, "act"),
            Op("attn_values", s, s, dh, b * h, "act"),
        ]
        L.vec_ops += [VecOp("softmax", b * h * s * s, 5)]
        L.tokens = b * s
    else:
        L.ops += [
            Op("attn_scores", 1, dh, s, b * h, "kv"),
            Op("attn_values", 1, s, dh, b * h, "kv"),
        ]
        L.vec_ops += [VecOp("softmax", b * h * s, 5)]
        L.tokens = b
    L.vec_ops += [
        VecOp("layernorm", 2 * rows * d, 8),
        VecOp("gelu", rows * ff, 10),
        VecOp("residual", 2 * rows * d, 1),
    ]
    # LM head only for the last position of each sequence.
    L.head_ops = [Op("lm_head", b, d, m.vocab, 1, "weight")]
    return L


# A small, fixed suite used by the experiments.
SUITE = {
    "chat-decode": Workload("chat-decode", MODELS["gpt2-125m"], "decode", 1, 512),
    "batch-decode": Workload("batch-decode", MODELS["gpt2-125m"], "decode", 16, 2048,
                             ("fp16", "int8")),
    "long-prefill": Workload("long-prefill", MODELS["gpt2-125m"], "prefill", 1, 2048,
                             ("fp16", "int8")),
    "llama1b-decode": Workload("llama1b-decode", MODELS["llama-1b"], "decode", 4, 1024),
}


def generate(n: int, seed: int = 0) -> list[Workload]:
    """Random workloads: varied model, phase, batch and sequence length."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        model = rng.choice(list(MODELS.values()))
        phase = rng.choice(["prefill", "decode"])
        batch = rng.choice([1, 2, 4, 8, 16, 32] if phase == "decode" else [1, 2, 4])
        seq = rng.choice([128, 256, 512, 1024, 2048, 4096])
        quant = rng.choice([("fp16",), ("fp16", "int8"), ("fp16", "int8", "int4")])
        out.append(Workload(f"gen{i}-{model.name}-{phase}-b{batch}-s{seq}",
                            model, phase, batch, seq, quant))
    return out


# Workloads for checking the analytical model against gem5.
GEM5_SUITE = {
    "tiny-decode": Workload("tiny-decode", MODELS["tiny-gem5"], "decode", 1, 256, ("int8",)),
    "tiny-prefill": Workload("tiny-prefill", MODELS["tiny-gem5"], "prefill", 1, 32, ("int8",)),
}
