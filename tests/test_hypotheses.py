"""Hypothesis cells and the analysis on synthetic results."""
import json
import os

from experiments import hypotheses as H


def test_cells_are_unique_and_valid():
    from chia.optimizers import CLASSIC, LLM_METHODS
    cs = H.cells()
    assert len({c["name"] for c in cs}) == len(cs)
    for c in cs:
        for m in c["methods"]:
            assert m in CLASSIC or m in LLM_METHODS
        assert (c["model"] is None) == (c["kind"] == "cpu")
    labels = {m + (f"@{c['model']}" if c["model"] else "") for c in cs for m in c["methods"]}
    for _, _, a, b, _ in H.HYPOTHESES:
        assert a in labels and b in labels


def _write(root, name, model, w, m, finals, budget, opt):
    d = os.path.join(root, name)
    os.makedirs(d)
    json.dump({"model": model}, open(f"{d}/cell.json", "w"))
    curves = {w: {m: {str(i): [0.0] * (budget - 1) + [f * opt] for i, f in enumerate(finals)}}}
    json.dump(curves, open(f"{d}/curves.json", "w"))


def test_analyze_detects_clear_win(tmp_path):
    oracle = {k: v["best_score"] for k, v in json.load(open(H.ORACLE)).items()}
    root = str(tmp_path / "hyp")
    for w in oracle:
        _write(root, f"a-{w}", "7b", w, "hybrid", [0.9, 0.92, 0.91, 0.93, 0.95], 60, oracle[w])
        _write(root, f"b-{w}", None, w, "genetic", [0.5, 0.55, 0.6, 0.52, 0.58], 60, oracle[w])
    data, _ = H.load(root)
    res = H.compare(data, oracle, "hybrid@7b", "genetic", 60)
    assert res["verdict"] == "supported" and res["ci"][0] > 0
    assert H.compare(data, oracle, "genetic", "hybrid@7b", 60)["verdict"] == "not supported"
    H.analyze(root, out_path=str(tmp_path / "h.md"))
    assert "H1" in open(tmp_path / "h.md").read()


def test_check_llm_runs_drops_failed_runs(tmp_path):
    import pytest
    d = str(tmp_path)
    json.dump({"w": {"llm": {"0": [1.0], "1": [2.0]}}}, open(f"{d}/curves.json", "w"))
    json.dump({"w/llm/0": {"calls": 15, "failed_calls": 0},
               "w/llm/1": {"calls": 0, "failed_calls": 12}}, open(f"{d}/llm_usage.json", "w"))
    with pytest.raises(SystemExit):
        H.check_llm_runs(d)
    assert list(json.load(open(f"{d}/curves.json"))["w"]["llm"]) == ["0"]
    H.check_llm_runs(d)          # only good runs left: passes
