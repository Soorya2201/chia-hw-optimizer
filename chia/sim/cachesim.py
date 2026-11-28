"""Tiny trace-driven set-associative LRU cache simulator.

Used only to sanity-check the analytical traffic formula: it replays the
cache-line access stream of a tiled GEMM and counts misses (= bytes fetched
from the next level).
"""
from __future__ import annotations

from collections import OrderedDict

LINE = 64


class LRUCache:
    def __init__(self, size_bytes: int, ways: int = 8, line: int = LINE):
        self.line = line
        self.ways = ways
        self.sets = max(1, size_bytes // (line * ways))
        self.data = [OrderedDict() for _ in range(self.sets)]
        self.misses = 0
        self.accesses = 0

    def access(self, addr: int) -> None:
        ln = addr // self.line
        s = self.data[ln % self.sets]
        self.accesses += 1
        if ln in s:
            s.move_to_end(ln)
            return
        self.misses += 1
        s[ln] = True
        if len(s) > self.ways:
            s.popitem(last=False)


def tiled_gemm_traffic(M: int, K: int, N: int, tile: int, cache_bytes: int,
                       elem: int = 2) -> int:
    """Bytes fetched into a cache of `cache_bytes` by an (i, j, k)-tiled GEMM."""
    cache = LRUCache(cache_bytes)
    a_base, b_base, c_base = 0, M * K * elem, M * K * elem + K * N * elem
    per_line = LINE // elem

    def touch(base, rows, r0, c0, ncols, width):
        for r in range(r0, min(r0 + rows, 10**9)):
            row = base + (r * width) * elem
            for cc in range(c0, c0 + ncols, per_line):
                cache.access(row + cc * elem)

    for i in range(0, M, tile):
        for j in range(0, N, tile):
            for k in range(0, K, tile):
                touch(a_base, min(tile, M - i), i, k, min(tile, K - k), K)
                touch(b_base, min(tile, K - k), k, j, min(tile, N - j), N)
                touch(c_base, min(tile, M - i), i, j, min(tile, N - j), N)
    return cache.misses * LINE
