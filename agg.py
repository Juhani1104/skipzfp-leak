"""Leakage of SkipZFP's aggregate queries (COUNT, SUM and AVG of x > T).

usage: python agg.py validate
       python agg.py run OUT.jsonl [--var t2m] [--seeds 3]

A count query reads only the MAYBE blocks, since IN blocks are counted from the
zone map. An aggregate also needs the values of the IN blocks, so it reads every
block whose stored maximum is above T (aggregate.py plans with plan_read and
reads the IN and MAYBE blocks it lists). These read sets are nested: a higher
threshold reads a subset. So a block's read count over many queries ranks its
maximum directly, without ordering the queries first.

`validate` checks AggPlanner's reads byte for byte against real aggregate_gt
calls logged by capture.LoggingStore. `run` plans aggregate queries with the
same thresholds as merge_gaps.py and scores two attacks: the count-query attack
(seriation) and the read-count attack.
"""

import argparse
import asyncio
import json
import os
import sys
import time

import numpy as np
import zarr
from skipzfp import QueryOptions, aggregate_gt
from skipzfp.query import merge_ranges, native, plan_meta, read_meta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capture  # noqa: E402
from leak import Field, attack, estimate, observe, orient, quantile_map, scores  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GAPS = (0, 16, 250, 4000, 15625)
NQ = (5, 20, 100)


class AggPlanner(Planner):
    """Planner for aggregate queries: the IN and MAYBE blocks, at layer 0."""

    def __init__(self, store_dir: str, var: str = "t2m"):
        super().__init__(store_dir, var)
        meta, _, _ = asyncio.run(read_meta(self.arr, self.lt))
        self.meta0 = plan_meta(meta, self.lt, 0)
        self.block_size0 = int(self.lt.layer_bytes[0])

    def agg_reads(self, lo: float, hi: float, gap: int) -> np.ndarray:
        lt = self.lt
        c, b, _, _, _, _ = native().plan_read(
            self.meta0, lt.meta_size - 4 * (len(lt.layers) - 1), lt.unit_grid,
            lt.unit_grid_per_chunk, lt.blocks_per_unit, lo, hi, 0, True,
        )
        merged, _ = merge_ranges(self.keys, np.asarray(c), np.asarray(b), self.block_size0, gap)
        return np.array([(int(m.key), m.start, m.end) for m in merged], np.int64).reshape(-1, 3)


def validate(var: str = "t2m") -> None:
    sd = f"{HERE}/stores/{var}_120"
    p = AggPlanner(sd)
    z = zarr.open_group(capture.LoggingStore(sd), mode="r")["t2m"]
    a = np.load(f"{HERE}/data/target_2023_07.npy").astype("float32")
    T = np.quantile(a, np.random.default_rng(7).uniform(0.02, 0.98, 5))
    same = total = nranges = 0
    for gap in (0, 16, 250, 4000):
        for t in T:
            capture.LOG.clear()
            r = aggregate_gt(z, float(t), options=QueryOptions(merge_gap_blocks=gap))
            real = sorted((int(k.split("/c/")[1].split("/")[0]), s, e) for k, s, e in capture.LOG)
            mine = sorted(map(tuple, p.agg_reads(*p.gt(float(t)), gap).tolist()))
            ok = real == mine and r.payload_requests == len(real)
            same += ok
            total += 1
            nranges += len(real)
            print(f"gap {gap} T {t:.2f}: real {len(real)} ranges, planner {len(mine)}, "
                  f"in {r.in_blocks} maybe {r.maybe_blocks} -> {'same' if ok else 'DIFFERENT'}", flush=True)
    print(f"{same}/{total} queries identical, {nranges} ranges")


def count_attack(R: np.ndarray, f: Field) -> np.ndarray:
    """Rank blocks by how many queries read them (nested read sets), oriented like attack()."""
    n = R.sum((1, 2, 3)).astype(float)  # a larger read set means a lower threshold
    rank = np.empty(len(n))
    rank[np.argsort(-n)] = np.arange(len(n))
    rank = orient(rank, R, f.clim)
    return quantile_map(estimate(R, rank) + 1e-3 * R.sum(0), f.ref)


def run(out_path: str, var: str, seeds: int) -> None:
    target = f"{HERE}/data/target_2023_07.npy" if var == "t2m" else f"{HERE}/data/target_{var}.npy"
    aux = f"{HERE}/data/aux_2022_07.npy" if var == "t2m" else f"{HERE}/data/aux_{var}.npy"
    sd = f"{HERE}/stores/{var}_120"
    a = np.load(target).astype("float32")
    nt = a.shape[0] // 64 * 64
    a = a[:nt]
    f = Field(a, np.load(aux).astype("float32"), nt)
    p = AggPlanner(sd)
    coords = p.block_coords()
    out = open(out_path, "a")
    for gap in GAPS:
        for seed in range(seeds):
            t0 = time.time()
            rng = np.random.default_rng(seed)
            T = np.quantile(a, rng.uniform(0.02, 0.98, max(NQ)))  # same thresholds as merge_gaps.py
            R = np.zeros((len(T), *f.truth.shape), bool)
            nbytes, nreq = [], []
            for i, t in enumerate(T):
                rd = p.agg_reads(*p.gt(float(t)), gap)
                R[i] = observe(rd, coords, 16, f.truth.shape)
                nbytes.append(int((rd[:, 2] - rd[:, 1]).sum()))
                nreq.append(len(rd))
            for n in NQ:
                for name, est in (("seriation", attack(R[:n], f)[0]), ("read_count", count_attack(R[:n], f))):
                    row = dict(var=var, kind="aggregate", order="120", gap=gap, seed=seed, queries=n,
                               attack=name, mb_per_query=float(np.mean(nbytes[:n]) / 1e6),
                               requests_per_query=float(np.mean(nreq[:n])), read_frac=float(R[:n].mean()),
                               **scores(est, f))
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    if n == max(NQ):
                        print(f"gap {gap} seed {seed} n {n} {name}: rmse {row['rmse']:.2f} acc {row['acc']:.2f} "
                              f"f1 {row['hot_f1']:.2f} MB {row['mb_per_query']:.1f} req {row['requests_per_query']:.0f} "
                              f"({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "run"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--var", default="t2m")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    if args.cmd == "validate":
        validate(args.var)
    else:
        run(args.out, args.var, args.seeds)


if __name__ == "__main__":
    asyncio.set_event_loop(asyncio.new_event_loop())
    main()
