"""gem5 backend: run one design point in gem5 SE mode and parse stats.txt.

Needs a gem5 build (set GEM5_BIN, e.g. ~/gem5/build/X86/gem5.opt) and the
kernel compiled for the same ISA (`make -C kernels`). Not run end to end yet:
gem5 is not installed on the development laptop. Intended for Linux / CARC.

The kernel simulates ONE layer; latency is scaled by n_layers. gem5 runs are
minutes each, so use it to validate the analytical model on a handful of
designs, not inside the search loop.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAT_KEYS = {
    "sim_seconds": r"^simSeconds\s+([\d.eE+-]+)",
    "insts": r"^simInsts\s+(\d+)",
    "ipc": r"^board\.processor\.cores0?\.core\.ipc\s+([\d.eE+-]+)",
    "l1d_miss_rate": r"^board\.cache_hierarchy\.l1d-cache-0\.overallMissRate::total\s+([\d.eE+-]+)",
    "l2_miss_rate": r"^board\.cache_hierarchy\.l2-cache\.overallMissRate::total\s+([\d.eE+-]+)",
}


def parse_stats(text: str) -> dict:
    out = {}
    for k, pat in STAT_KEYS.items():
        m = re.search(pat, text, re.M)
        if m:
            out[k] = float(m.group(1))
    return out


def command(workload, c: dict, outdir: str) -> list[str]:
    gem5 = os.environ.get("GEM5_BIN", "gem5.opt")
    m = workload.model
    eb = 2 if c["quant"] == "fp16" else 1
    args = [0 if workload.phase == "prefill" else 1, m.d_model, m.d_ff, m.n_heads,
            workload.batch, workload.seq_len, c["tile"], eb]
    llc = f"{c['l3_mb']}MiB" if c["l3_mb"] else f"{c['l2_kb']}KiB"
    return [gem5, f"--outdir={outdir}", os.path.join(ROOT, "gem5", "chia_se.py"),
            "--binary", os.path.join(ROOT, "kernels", "llm_step"),
            "--args", " ".join(map(str, args)),
            "--cores", str(c["cores"]), "--freq", f"{c['freq_ghz']}GHz",
            "--l1d", f"{c['l1_kb']}KiB", "--l2", llc,
            "--mem", "DDR4x2" if c["dram_gbps"] >= 50 else "DDR4"]


def simulate(workload, c: dict) -> dict:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(command(workload, c, d), check=True, capture_output=True)
        stats = parse_stats(open(os.path.join(d, "stats.txt")).read())
    lat = stats["sim_seconds"] * workload.model.n_layers
    tokens = workload.batch * (workload.seq_len if workload.phase == "prefill" else 1)
    return {"latency_ms": lat * 1e3, "tokens_per_s": tokens / lat,
            "ipc": stats.get("ipc", 0.0),
            "l1_miss_rate": stats.get("l1d_miss_rate", 0.0),
            "l2_miss_rate": stats.get("l2_miss_rate", 0.0), "l3_miss_rate": 1.0,
            "dram_gb": 0.0, "gflops": 0.0, "bound": "unknown", "weights_in_l3": False}
