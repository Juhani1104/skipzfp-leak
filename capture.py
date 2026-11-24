"""Record the byte ranges a storage provider sees when SkipZFP answers queries.

usage: python capture.py OUT_DIR [--order 120] [--gaps 0,16,...] [--n 400]

Writes the July 2023 ERA5 field with the real SkipZFP codec (8 bits per value,
64x128x256 objects, 64x16x32 sub-chunks), builds its zone map, then runs threshold
queries x > T through skipzfp.query_gt while a wrapped LocalStore logs every
payload range request. Only what the store can see is kept: object key, start and
end byte. The thresholds are kept too, but only for scoring; attacks never read
them unless a threat model says so.
"""

import argparse
import asyncio
import json
import os
import time

import numpy as np
import zarr
from skipzfp import QueryOptions, SkipZFPCodec, query_gt, query_range, write_meta
from zarr.abc.store import RangeByteRequest

HERE = os.path.dirname(os.path.abspath(__file__))
OBJ = (64, 128, 256)


LOG: list = []


class LoggingStore(zarr.storage.LocalStore):
    """A LocalStore that appends every ranged payload read to LOG.

    A subclass, not a patched instance, because opening read-only makes a new
    store object of the same class.
    """

    async def get(self, key, prototype=None, byte_range=None):
        if isinstance(byte_range, RangeByteRequest) and "_meta" not in key:
            LOG.append((key, byte_range.start, byte_range.end))
        return await super().get(key, prototype=prototype, byte_range=byte_range)


def logging_store(path: str, log: list):
    return LoggingStore(path)


def write(path: str, data: np.ndarray, order: tuple[int, ...]) -> None:
    """Write data with the paper's SkipZFP configuration and build its zone map."""
    codec = SkipZFPCodec(rate=8, sub_chunk=(64, 16, 32), block_order=order)
    g = zarr.open_group(zarr.storage.LocalStore(path), mode="w")
    z = g.create_array(
        "t2m",
        shape=data.shape,
        chunks=OBJ,
        dtype="float32",
        serializer=codec,
        compressors=None,
    )
    z[:] = data
    write_meta(z, data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--data", default=f"{HERE}/data/target_2023_07.npy")
    ap.add_argument("--var", default="t2m")
    ap.add_argument("--order", default="120")
    ap.add_argument("--gaps", default="0,16,64,250,1000,4000,15625")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--kind", default="gt", choices=["gt", "range"])
    args = ap.parse_args()

    a = np.load(args.data).astype("float32")
    a = a[: a.shape[0] // OBJ[0] * OBJ[0]]
    order = tuple(int(c) for c in args.order)
    store_dir = f"{HERE}/stores/{args.var}_{args.order}"
    if not os.path.exists(f"{store_dir}/zarr.json"):
        write(store_dir, a, order)

    rng = np.random.default_rng(0)
    qs = np.sort(rng.uniform(0.02, 0.98, args.n))
    rng.shuffle(qs)
    lo_t = np.quantile(a, qs)
    # two-sided queries: a band of random width 0.5-5% of the value range
    width = rng.uniform(0.005, 0.05, args.n) * float(a.max() - a.min())

    os.makedirs(args.out, exist_ok=True)
    for gap in (int(g) for g in args.gaps.split(",")):
        log = LOG
        g = zarr.open_group(LoggingStore(store_dir), mode="r")
        z = g[args.var] if args.var in g else g["t2m"]
        opts = QueryOptions(merge_gap_blocks=gap)
        rows, ranges = [], []
        t0 = time.time()
        for i, t in enumerate(lo_t):
            log.clear()
            if args.kind == "gt":
                r = query_gt(z, float(t), options=opts)
            else:
                r = query_range(z, float(t), float(t + width[i]), options=opts)
            ranges.append(sorted(log))
            rows.append(
                dict(
                    t=float(t),
                    hi=float(t + width[i]) if args.kind == "range" else None,
                    count=int(r.count),
                    maybe=int(r.maybe_blocks),
                    total=int(r.total_blocks),
                    bytes=int(r.payload_bytes_read),
                    useful=int(r.useful_payload_bytes),
                    requests=int(r.payload_requests),
                )
            )
        dt = time.time() - t0
        name = f"{args.out}/{args.kind}_{args.var}_{args.order}_gap{gap}"
        flat = [(i, int(k.split("/c/")[1].split("/")[0]), s, e) for i, rr in enumerate(ranges) for k, s, e in rr]
        np.save(f"{name}_ranges.npy", np.array(flat, dtype=np.int64).reshape(-1, 4))
        json.dump(dict(rows=rows, seconds=dt, order=order, gap=gap), open(f"{name}.json", "w"))
        b = np.mean([x["bytes"] for x in rows])
        req = np.mean([x["requests"] for x in rows])
        print(f"{args.kind} {args.var} order {args.order} gap {gap}: {len(rows)} queries in {dt:.1f}s, "
              f"mean {b / 1e6:.2f} MB, {req:.0f} requests per query", flush=True)


if __name__ == "__main__":
    asyncio.set_event_loop(asyncio.new_event_loop())
    main()
