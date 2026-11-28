"""gem5 backend: run one design point in gem5 SE mode and parse stats.txt.

Configured through environment variables (carc/env.sh sets all of them):
    GEM5_CMD     command that runs gem5, e.g.
                 "apptainer exec --bind /scratch1/me gem5.sif /scratch1/me/gem5/build/X86/gem5.opt"
    CHIA_KERNEL  static x86 build of kernels/llm_step.c

What gem5 models here and what it does not:
  * single core (SE mode needs one process per core; the kernel is single-threaded),
  * O3 CPU, private L1D, one shared last-level cache, DDR4 memory,
  * SIMD width, FMA units, prefetcher and quantization below int8 are not varied.
So gem5 is used to check the analytical model on a few designs
(experiments/validate_gem5.py), not inside the search loop.
"""
from __future__ import annotations

import os
import re
import shlex
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAT_KEYS = {
    "sim_seconds": r"^simSeconds\s+([\d.eE+-]+)",
    "insts": r"^simInsts\s+(\d+)",
    "ipc": r"^board\.processor\.cores\d*\.core\.ipc\s+([\d.eE+-]+)",
    "l1d_miss_rate": r"^board\.cache_hierarchy\.l1dcaches\d*\.overallMissRate::total\s+([\d.eE+-]+)",
    "l2_miss_rate": r"^board\.cache_hierarchy\.l2cache\.overallMissRate::total\s+([\d.eE+-]+)",
}


def parse_stats(text: str) -> dict:
    out = {}
    for k, pat in STAT_KEYS.items():
        m = re.search(pat, text, re.M)
        if m:
            out[k] = float(m.group(1))
    return out


def kernel_args(workload, c: dict) -> list[int]:
    m = workload.model
    eb = 2 if c["quant"] == "fp16" else 1
    return [0 if workload.phase == "prefill" else 1, m.d_model, m.d_ff, m.n_heads,
            workload.batch, workload.seq_len, c["tile"], eb]


def llc_size(c: dict) -> str:
    return f"{c['l3_mb']}MiB" if c["l3_mb"] else f"{c['l2_kb']}KiB"


def command(workload, c: dict, outdir: str) -> list[str]:
    gem5 = shlex.split(os.environ.get("GEM5_CMD", "gem5.opt"))
    kernel = os.environ.get("CHIA_KERNEL", os.path.join(ROOT, "kernels", "llm_step"))
    return gem5 + [
        f"--outdir={outdir}", os.path.join(ROOT, "gem5", "chia_se.py"),
        "--binary", kernel, "--args", " ".join(map(str, kernel_args(workload, c))),
        "--cores", "1", "--freq", f"{c['freq_ghz']}GHz",
        "--l1d", f"{c['l1_kb']}KiB", "--l2", llc_size(c),
        "--mem", "DDR4x2" if c["dram_gbps"] >= 50 else "DDR4",
    ]


def simulate(workload, c: dict, workdir: str | None = None) -> dict:
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        p = subprocess.run(command(workload, c, d), capture_output=True, text=True)
        stats_path = os.path.join(d, "stats.txt")
        if p.returncode != 0 or not os.path.exists(stats_path):
            raise RuntimeError(f"gem5 failed ({p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
        stats = parse_stats(open(stats_path).read())
    if "sim_seconds" not in stats:
        raise RuntimeError("gem5 stats.txt has no simSeconds")
    lat = stats["sim_seconds"] * workload.model.n_layers
    tokens = workload.batch * (workload.seq_len if workload.phase == "prefill" else 1)
    return {"latency_ms": lat * 1e3, "tokens_per_s": tokens / lat,
            "ipc": stats.get("ipc", 0.0),
            "l1_miss_rate": stats.get("l1d_miss_rate", 0.0),
            "l2_miss_rate": stats.get("l2_miss_rate", 0.0), "l3_miss_rate": 1.0,
            "dram_gb": 0.0, "gflops": 0.0, "bound": "unknown", "weights_in_l3": False,
            "insts": stats.get("insts", 0.0)}
