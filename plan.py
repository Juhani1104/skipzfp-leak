"""SkipZFP's own planner, called without reading payloads, to get a query's reads fast.

usage: from plan import Planner; p = Planner("stores/t2m_120"); p.reads(lo, hi, gap)

A real query reads the zone map, runs the C planner (native().plan_chunks) to find
the MAYBE blocks, merges them with native().merge, and reads those byte ranges.
Planner runs the same three steps on the same zone map and stops before the reads,
so the ranges it returns are the ones the store would see. validate() checks this
against ranges logged from real queries by capture.py.

Block geometry: the payload of a chunk is its units one after another, each unit
its blocks in block_order, 64 bytes per block at 8 bits per value. block_coords()
maps a storage position back to (t, y, x) block indices, which is what an attacker
who knows the public format can also do.
"""

import asyncio

import numpy as np
import zarr
from skipzfp.query import get_layout, merge_ranges, native, plan_meta, range_bounds, read_meta

BLOCK = 4


class Planner:
    def __init__(self, store_dir: str, var: str = "t2m"):
        g = zarr.open_group(zarr.storage.LocalStore(store_dir), mode="r")
        self.arr = g[var]
        self.lt = get_layout(self.arr)
        meta, _, _ = asyncio.run(read_meta(self.arr, self.lt))
        self.meta = plan_meta(meta, self.lt, len(self.lt.layers) - 1)
        self.order = tuple(self.arr.metadata.codecs[0].block_order) if hasattr(
            self.arr.metadata.codecs[0], "block_order") else None
        self.n_chunks = int(np.prod(self.lt.grid_shape))
        self.block_size = int(8 * self.lt.layers[-1])
        self.keys = [str(i) for i in range(self.n_chunks)]

    def maybe(self, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        """Chunk ids and in-chunk block positions of the MAYBE blocks for lo < x <= hi."""
        lt = self.lt
        c, b, _, _ = native().plan_chunks(
            self.meta, lt.meta_size - 4 * (len(lt.layers) - 1), lt.unit_grid,
            lt.unit_grid_per_chunk, lt.blocks_per_unit, lo, 0, hi,
        )
        return np.asarray(c), np.asarray(b)

    def reads(self, lo: float, hi: float, gap: int) -> np.ndarray:
        """Merged reads as rows (chunk, start_byte, end_byte), as the store sees them."""
        c, b = self.maybe(lo, hi)
        merged, _ = merge_ranges(self.keys, c, b, self.block_size, gap)
        return np.array([(int(m.key), m.start, m.end) for m in merged], np.int64).reshape(-1, 3)

    def gt(self, t: float) -> tuple[float, float]:
        return range_bounds(t, None)

    def block_coords(self) -> np.ndarray:
        """(t, y, x) block index of every storage position in one chunk, shape (bpc, 3)."""
        lt = self.lt
        cu = tuple(c // BLOCK for c in lt.chunk_shape)  # blocks per chunk along each axis
        uu = tuple(u // BLOCK for u in lt.unit_shape)  # blocks per unit
        ng = tuple(c // u for c, u in zip(cu, uu))  # units per chunk
        order = self.order or (0, 1, 2)
        pos = np.arange(int(np.prod(cu)))
        unit, rank = np.divmod(pos, int(np.prod(uu)))
        ucoord = np.array(np.unravel_index(unit, ng))
        inner_o = np.array(np.unravel_index(rank, tuple(uu[i] for i in order)))
        inner = np.empty_like(inner_o)
        for k, ax in enumerate(order):
            inner[ax] = inner_o[k]
        return (ucoord * np.array(uu)[:, None] + inner).T
