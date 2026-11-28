"""gem5 standard-library config: one CHIA design point running kernels/llm_step.

Run (from a gem5 build, on Linux):
    build/X86/gem5.opt --outdir=m5out_x gem5/chia_se.py \
        --binary kernels/llm_step --args "1 768 3072 12 1 512 32 1" \
        --cores 4 --freq 2.5GHz --l1d 32KiB --l2 1MiB --mem DDR4

Notes / limits of this first version (not yet run end to end):
  * gem5's classic stdlib hierarchies have private L1s + one shared L2, so the
    CHIA "l3_mb" maps onto the shared L2 here and "l2_kb" is unused.
  * SIMD width / FMA units / prefetcher are not changed yet (O3 defaults).
  * The kernel is single-threaded, so --cores only adds idle cores for now.
"""
import argparse

from gem5.components.boards.simple_board import SimpleBoard
from gem5.components.cachehierarchies.classic.private_l1_shared_l2_cache_hierarchy import (
    PrivateL1SharedL2CacheHierarchy,
)
from gem5.components.memory import DualChannelDDR4_2400, SingleChannelDDR4_2400
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import BinaryResource
from gem5.simulate.simulator import Simulator

p = argparse.ArgumentParser()
p.add_argument("--binary", required=True)
p.add_argument("--args", default="")
p.add_argument("--cores", type=int, default=1)
p.add_argument("--freq", default="2GHz")
p.add_argument("--l1d", default="32KiB")
p.add_argument("--l2", default="1MiB")
p.add_argument("--mem", default="DDR4", choices=["DDR4", "DDR4x2"])
a = p.parse_args()

caches = PrivateL1SharedL2CacheHierarchy(l1d_size=a.l1d, l1i_size="32KiB", l2_size=a.l2)
memory = DualChannelDDR4_2400(size="4GiB") if a.mem == "DDR4x2" else SingleChannelDDR4_2400(size="4GiB")
proc = SimpleProcessor(cpu_type=CPUTypes.O3, isa=ISA.X86, num_cores=a.cores)
board = SimpleBoard(clk_freq=a.freq, processor=proc, memory=memory, cache_hierarchy=caches)
board.set_se_binary_workload(BinaryResource(a.binary), arguments=a.args.split())
Simulator(board=board).run()
