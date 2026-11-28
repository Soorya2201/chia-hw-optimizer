import math
import random

import pytest

from chia.evaluator import Evaluator
from chia.loop import best_so_far, run
from chia.sim.analytical import _blocked, _tile_fit
from chia.sim.cachesim import tiled_gemm_traffic
from chia.space import Space, area_mm2
from chia.workloads import SUITE, generate, lower


@pytest.mark.parametrize("n,tile,cache_kb", [(128, 16, 8), (128, 32, 16), (192, 32, 32), (128, 64, 64)])
def test_traffic_formula_tracks_lru_sim(n, tile, cache_kb):
    """Analytical blocked-GEMM traffic is within 2.5x of a trace-driven LRU cache."""
    e = 2
    cap = cache_kb * 1024
    sim = tiled_gemm_traffic(n, n, n, tile, cap, e)
    W = A = O = n * n * e
    F = W + A + O
    t = min(tile, _tile_fit(cap, e))
    model = F if F <= cap else _blocked(W, A, O, n, n, t, F)
    assert model / 2.5 <= sim <= model * 2.5, (sim, model)


def test_cache_sim_compulsory_when_fits():
    n, e = 64, 2
    assert tiled_gemm_traffic(n, n, n, 16, 1 << 20, e) == 3 * n * n * e


def test_area_monotonic_in_cores():
    c = Space.for_workload(SUITE["chat-decode"]).sample(random.Random(0))
    a1 = area_mm2({**c, "cores": 2})
    a2 = area_mm2({**c, "cores": 4})
    assert a2 > a1


def test_quant_respected_and_snap():
    sp = Space.for_workload(SUITE["batch-decode"])
    assert "int4" not in sp.params["quant"]
    c = sp.snap({"cores": 7, "l2_kb": 900, "quant": "int4"})
    assert c["cores"] == 8 and c["l2_kb"] == 1024 and c["quant"] in sp.params["quant"]


def test_more_bandwidth_helps_decode():
    w = SUITE["chat-decode"]
    ev = Evaluator(w)
    base = dict(cores=8, freq_ghz=2.0, simd_bits=256, fma_units=2, l1_kb=32, l2_kb=512,
                l3_mb=0, dram_gbps=25, prefetch=1, quant="int8", tile=32)
    lo = ev(base).metrics["tokens_per_s"]
    hi = ev({**base, "dram_gbps": 200}).metrics["tokens_per_s"]
    assert hi > 2 * lo
    assert ev(base).metrics["bound"] == "memory"


def test_prefill_is_compute_bound_on_wide_machine():
    ev = Evaluator(SUITE["long-prefill"])
    c = dict(cores=8, freq_ghz=2.5, simd_bits=256, fma_units=2, l1_kb=64, l2_kb=1024,
             l3_mb=8, dram_gbps=100, prefetch=1, quant="int8", tile=64)
    assert ev(c).metrics["bound"] == "compute"


def test_generator_and_lowering():
    for w in generate(5, seed=1):
        L = lower(w)
        assert L.tokens >= 1 and len(L.ops) == 6


@pytest.mark.parametrize("method", ["random", "bayesopt", "genetic"])
def test_loop_runs(method):
    hist, _ = run(SUITE["chat-decode"], method, budget=16, batch=4, seed=0)
    assert len(hist) == 16
    curve = best_so_far(hist)
    assert all(b >= a for a, b in zip(curve, curve[1:]))
    assert len({tuple(r.config.values()) for r in hist}) == 16


def test_gem5_stats_parser():
    from chia.sim.gem5_adapter import parse_stats
    txt = ("simSeconds                                   0.004210\n"
           "simInsts                                     12345678\n"
           "board.processor.cores.core.ipc               1.234\n"
           "board.cache_hierarchy.l2cache.overallMissRate::total     0.25\n"
           "board.cache_hierarchy.l1dcaches.overallMissRate::total   0.05\n")
    s = parse_stats(txt)
    assert s["sim_seconds"] == 0.00421 and s["insts"] == 12345678
    assert s["ipc"] == 1.234 and s["l2_miss_rate"] == 0.25 and s["l1d_miss_rate"] == 0.05
