"""LLM agent logic with a fake backend (no model needed)."""
import json

from chia.loop import run
from chia.optimizers.llm import HybridLLMGA, LLMAgent
from chia.optimizers.llm_backends import _extract_json
from chia.space import Space
from chia.workloads import SUITE

W = SUITE["chat-decode"]


class Fake:
    """Returns one fixed config, a duplicate of it, and one illegal value."""
    def __init__(self, fail=False):
        self.fail = fail

    def complete(self, system, user, schema):
        if self.fail:
            raise ValueError("bad json")
        c = dict(cores=8, freq_ghz=2.0, simd_bits=128, fma_units=4, l1_kb=16, l2_kb=512,
                 l3_mb=0, dram_gbps=200, prefetch=1, quant="int4", tile=64, rationale="x")
        return {"analysis": "a", "configs": [c, dict(c), {**c, "cores": 6}]}, \
            {"input_tokens": 10, "output_tokens": 5}, "fake"


def test_extract_json_from_chatty_output():
    txt = 'Sure!\n```json\n{"analysis": "a {b}", "configs": [{"cores": 4}]}\n```\nDone.'
    assert _extract_json(txt) == {"analysis": "a {b}", "configs": [{"cores": 4}]}


def test_agent_dedupes_snaps_and_counts_fills():
    sp = Space.for_workload(W)
    a = LLMAgent(sp, W, backend=Fake())
    out = a.propose([], 4)
    assert len(out) == 4 and len({sp.key(c) for c in out}) == 4
    assert out[1]["cores"] in sp.params["cores"]          # 6 snapped to a legal value
    assert a.usage["llm_configs"] == 2 and a.usage["filled_configs"] == 2


def test_agent_survives_backend_failure():
    sp = Space.for_workload(W)
    a = LLMAgent(sp, W, backend=Fake(fail=True))
    assert len(a.propose([], 4)) == 4
    assert a.usage["failed_calls"] == 3 and a.usage["filled_configs"] == 4


def test_hybrid_runs_in_loop(monkeypatch):
    import chia.optimizers.llm as llm
    monkeypatch.setattr(llm, "make_backend", lambda seed=0: Fake())
    hist, usage = run(W, "hybrid", budget=24, batch=4, seed=0)
    assert len(hist) == 24 and usage["calls"] > 0
