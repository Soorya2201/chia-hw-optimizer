"""Fast analytical simulator: roofline + cache-blocking traffic model.

This is the stand-in for gem5/ChampSim. It is fast enough to evaluate millions
of configurations, so we can compute the true optimum of the design space and
measure how close each search method gets. Its traffic formula for tiled GEMM
is checked against a trace-driven LRU cache simulator in tests/.

Model, per op C[M,N] += A[M,K] @ B[K,N] (x count):
  compute time = flops / (cores_used * freq * fma * lanes * 2 * utilization)
  traffic below a cache of capacity C:
      footprint F if F fits, else  B*ceil(M/t) + A*ceil(N/t) + C_out,
      where t is the largest square tile whose 3 blocks fit in C
  memory time = max over levels(traffic / level bandwidth)
  DRAM bandwidth is also capped by per-core memory-level parallelism.
"""
from __future__ import annotations

import math

LINE = 64
A_BYTES = {"fp16": 2.0, "int8": 1.0, "int4": 1.0}     # activations
W_BYTES = {"fp16": 2.0, "int8": 1.0, "int4": 0.5}     # weights
KV_BYTES = {"fp16": 2.0, "int8": 1.0, "int4": 1.0}
COMPUTE_BITS = {"fp16": 16, "int8": 8, "int4": 8}     # int4 unpacked to int8
DEQUANT = {"fp16": 1.0, "int8": 1.05, "int4": 1.25}    # extra work for dequant
DRAM_LAT_S = 80e-9


def _tile_fit(cap_bytes: float, elem: float) -> float:
    return max(1.0, math.sqrt(0.7 * cap_bytes / (3 * elem)))


def _blocked(Wb, Ab, Ob, M, N, t, F):
    return max(F, Wb * math.ceil(M / t) + Ab * math.ceil(N / t) + Ob)


def simulate(workload, lowered, c: dict, weights_resident_l3: bool | None = None) -> dict:
    q = c["quant"]
    freq = c["freq_ghz"] * 1e9
    cores = c["cores"]
    lanes = c["simd_bits"] // COMPUTE_BITS[q]
    lanes32 = c["simd_bits"] // 32
    t_k = c["tile"]
    l1 = c["l1_kb"] * 1024
    l2 = c["l2_kb"] * 1024
    l3 = c["l3_mb"] * 1024 * 1024
    ab, wb, kvb = A_BYTES[q], W_BYTES[q], KV_BYTES[q]

    bw_l2 = 32 * freq * cores
    bw_l3 = 16 * freq * cores
    mlp = 20 if c["prefetch"] else 10
    dram_eff = 0.85 if c["prefetch"] else 0.7
    per_core_dram = mlp * LINE / DRAM_LAT_S

    # Cross-token reuse: in decode, if all weights + KV fit in L3 they stay there.
    m = workload.model
    if weights_resident_l3 is None:
        total = m.n_params * wb
        if workload.phase == "decode":
            total += 2 * m.n_layers * workload.batch * workload.seq_len * m.d_model * kvb
        weights_resident_l3 = workload.phase == "decode" and l3 > 0 and total <= 0.8 * l3

    acc = dict(time=0.0, flops=0.0, instr=0.0, loads=0.0, l1_miss=0.0,
               l2_miss=0.0, l3_miss=0.0, dram_bytes=0.0, t_comp=0.0, t_mem=0.0,
               core_time=0.0)

    def run_op(op, reps):
        bb = {"weight": wb, "kv": kvb, "act": ab}[op.b_kind]
        M, K, N, cnt = op.M, op.K, op.N, op.count
        tiles = math.ceil(M / t_k) * math.ceil(N / t_k) * cnt
        cu = max(1, min(cores, tiles))
        util_vec = min(1.0, t_k / lanes) * min(1.0, N / lanes)
        util_edge = (M / (math.ceil(M / t_k) * t_k)) if M >= t_k else min(1.0, M / 4 + 0.25)
        util = max(0.05, util_vec * max(util_edge, 0.25))
        flops = 2.0 * M * K * N * cnt * DEQUANT[q]
        peak = freq * c["fma_units"] * lanes * 2
        t_comp = flops / (peak * cu * util)

        Wb, Ab, Ob = K * N * bb, M * K * ab, M * N * 2.0
        F = Wb + Ab + Ob
        Fc = Wb / cu + Ab + Ob / cu          # per-core slice (split along N)
        e = (bb + ab + 2) / 3

        t1 = min(t_k, _tile_fit(l1, e))
        thrash = 1.5 if t_k > _tile_fit(l1, e) else 1.0
        tr_l2 = F if Fc <= l1 else thrash * _blocked(Wb, Ab, Ob, M, N, t1, F)
        tr_l3 = F if Fc <= l2 else _blocked(Wb, Ab, Ob, M, N, _tile_fit(l2, e), F)
        tr_l3 = min(tr_l3, tr_l2)
        if l3 > 0:
            tr_dram = F if F <= 0.8 * l3 else _blocked(Wb, Ab, Ob, M, N, _tile_fit(l3 / cu, e), F)
            tr_dram = min(tr_dram, tr_l3)
        else:
            tr_dram = tr_l3
        if weights_resident_l3 and op.b_kind in ("weight", "kv"):
            tr_dram = max(0.0, tr_dram - Wb)
        tr_l2, tr_l3, tr_dram = tr_l2 * cnt, tr_l3 * cnt, tr_dram * cnt

        bw_dram = min(c["dram_gbps"] * 1e9 * dram_eff, cu * per_core_dram)
        t_mem = max(tr_l2 / bw_l2, (tr_l3 / bw_l3) if l3 > 0 else 0.0, tr_dram / bw_dram)
        sync = 2e-6 * math.log2(cu + 1)
        t = max(t_comp, t_mem) + 0.15 * min(t_comp, t_mem) + sync

        fma_instr = flops / (2 * lanes)
        loads = fma_instr * 2 / max(1, min(t_k, 8))
        acc["time"] += t * reps
        acc["flops"] += flops * reps
        acc["instr"] += (fma_instr + loads) * 1.1 * reps
        acc["loads"] += loads * reps
        acc["l1_miss"] += tr_l2 / LINE * reps
        acc["l2_miss"] += tr_l3 / LINE * reps
        acc["l3_miss"] += (tr_dram / LINE if l3 > 0 else 0.0) * reps
        acc["dram_bytes"] += tr_dram * reps
        acc["t_comp"] += t_comp * reps
        acc["t_mem"] += t_mem * reps
        acc["core_time"] += t * cu * reps

    for op in lowered.ops:
        run_op(op, lowered.layers)
    for op in lowered.head_ops:
        run_op(op, 1)
    for v in lowered.vec_ops:
        flops = v.elems * v.flops_per_elem
        t = flops / (freq * lanes32 * c["fma_units"] * cores) + (v.elems * 4) / bw_l2
        acc["time"] += t * lowered.layers
        acc["instr"] += flops / lanes32 * lowered.layers
        acc["core_time"] += t * cores * lowered.layers

    lat = acc["time"]
    cycles = acc["core_time"] * freq
    return {
        "latency_ms": lat * 1e3,
        "tokens_per_s": lowered.tokens / lat,
        "ipc": acc["instr"] / max(cycles, 1.0),
        "l1_miss_rate": min(1.0, acc["l1_miss"] / max(acc["loads"], 1.0)),
        "l2_miss_rate": min(1.0, acc["l2_miss"] / max(acc["l1_miss"], 1.0)),
        "l3_miss_rate": min(1.0, acc["l3_miss"] / max(acc["l2_miss"], 1.0)) if l3 > 0 else 1.0,
        "dram_gb": acc["dram_bytes"] / 1e9,
        "gflops": acc["flops"] / 1e9,
        "bound": "compute" if acc["t_comp"] >= acc["t_mem"] else "memory",
        "weights_in_l3": bool(weights_resident_l3),
    }
