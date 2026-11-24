"""Defense: coarsen the zone map to a public grid of value buckets.

usage: python bucket.py OUT.jsonl [--var t2m] [--buckets 3,5,15,51] [--seeds 2]

SkipZFP's zone map gives every 4x4x4 block a lower and upper bound, stored as two
8-bit codes on a 255-step grid between its unit's min and max. Here the writer
instead rounds every block's bounds outward to one global grid of B equal buckets
between two public constants G0 < G1, the same for the whole array. The record
format does not change: each unit stores cmin = G0, cmax = G1, error bound 0, and
codes that are multiples of 255 / B, so B must divide 255. Readers are unchanged,
and this script runs SkipZFP's own C planner on the rewritten zone map.

Why it bounds the leak: every bound is now a grid point g_0..g_B, so for x > T a
block's state (IN if its lower bound > T, OUT if its upper bound <= T, else MAYBE)
is the same for every T in one bucket (g_j, g_j+1]. A query's reads, merged or
not, are therefore a function of only two things: the bucket j of its threshold,
and the coarse zone map, which gives each block a pair of grid points (a, b). Any
number of threshold queries teaches the store nothing beyond that pair per block
and log2(B) bits per query about where the threshold lies.

The script checks this, then measures, per B and read mode (no merging, 256 KB,
whole objects):
- cost: payload MB and requests per query, and the share of blocks the query
  decodes (MAYBE), which merging does not change;
- the attacks of the earlier experiments on 100 random thresholds: "cover"
  (leak.attack) and the boundary attack (boundary.py, sigma 2);
- "oracle": an attacker that runs one query inside every bucket at gap 0. That
  reveals every block's pair (a, b) exactly, which is all any set of threshold
  queries can reveal. It estimates a block as last year's climatology clipped
  into [g_a, g_b] ("oracle_clip"), or runs leak.attack on those B read sets
  ("oracle_cover"). Neither is a proven upper bound on F1, and the cover attack
  on 100 queries can beat them; the proven part is the information bound above.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boundary import anchors, object_reads, spread  # noqa: E402
from extra import null_scores  # noqa: E402
from leak import Field, attack, observe, orient, scores, seriate  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
F32 = np.float32


def decoded_bounds(meta: np.ndarray, meta_size: int, n_block: int) -> tuple[np.ndarray, np.ndarray]:
    """Each block's bounds as the C planner uses them (query.c classify_unit), error bound included."""
    m = meta.reshape(-1, meta_size)
    if meta_size != 12 + 2 * n_block:
        raise ValueError("records with per-block error codes are not handled")
    head = m[:, :12].copy().view(F32).astype(np.float64)
    cmin, cmax, eps = head[:, :1], head[:, 1:2], head[:, 2:3]
    span = cmax - cmin
    slack = 8.0 * np.finfo(np.float64).eps * (np.abs(cmin) + np.abs(cmax))
    offs = m[:, 12:].astype(np.float64)
    lo = np.where(span == 0, cmin, cmin + offs[:, 0::2] / 255.0 * span - slack) - eps
    hi = np.where(span == 0, cmax, cmin + offs[:, 1::2] / 255.0 * span + slack) + eps
    return lo, hi


def coarsen(meta: np.ndarray, meta_size: int, n_block: int, g0: float, g1: float, B: int) -> np.ndarray:
    """The zone map with every block's bounds rounded outward to the grid of B buckets on [g0, g1]."""
    if 255 % B:
        raise ValueError("B must divide 255")
    lo, hi = decoded_bounds(meta, meta_size, n_block)
    if lo.min() < g0 or hi.max() > g1:
        raise ValueError(f"data range [{lo.min()}, {hi.max()}] is outside the grid [{g0}, {g1}]")
    step = 255 // B
    grid = F32(g0) + np.arange(B + 1) * step / 255.0 * (float(F32(g1)) - float(F32(g0)))
    a = np.clip(np.searchsorted(grid, lo, side="right") - 1, 0, B)  # largest grid point <= lo
    b = np.clip(np.searchsorted(grid, hi, side="left"), 0, B)  # smallest grid point >= hi
    m = meta.reshape(-1, meta_size).copy()
    m[:, :12] = np.repeat(np.array([[g0, g1, 0.0]], F32), len(m), 0).view(np.uint8)
    m[:, 12::2] = (a * step).astype(np.uint8)
    m[:, 13::2] = (b * step).astype(np.uint8)
    out = m.reshape(-1)
    lo2, hi2 = decoded_bounds(out, meta_size, n_block)
    assert (lo2 <= lo).all() and (hi2 >= hi).all(), "coarse bounds must contain the original ones"
    return out


def grid_points(g0: float, g1: float, B: int) -> np.ndarray:
    lo, hi = float(F32(g0)), float(F32(g1))
    return lo + np.arange(B + 1) * (255 // B) / 255.0 * (hi - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--var", default="t2m")
    ap.add_argument("--buckets", default="3,5,15,51,255,none")
    ap.add_argument("--modes", default="0,4000,object")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    tag = "2023_07" if args.var == "t2m" else args.var
    a = np.load(f"{HERE}/data/target_{tag}.npy").astype("float32")
    aux = np.load(f"{HERE}/data/aux_{'2022_07' if args.var == 't2m' else args.var}.npy").astype("float32")
    nt = a.shape[0] // 64 * 64
    a = a[:nt]
    f = Field(a, aux, nt)
    p = Planner(f"{HERE}/stores/{'t2m' if args.var == 't2m' else args.var}_120")
    lt = p.lt
    if len(lt.layers) != 1:
        raise ValueError("layered stores are not handled")
    coords = p.block_coords()
    chunk_bytes = len(coords) * p.block_size
    n_total = p.n_chunks * len(coords)
    # public grid range: last year's range, widened by 20% on each side
    span = float(aux.max() - aux.min())
    g0, g1 = float(F32(aux.min() - 0.2 * span)), float(F32(aux.max() + 0.2 * span))
    original = p.meta
    out = open(args.out, "a")
    for bk in args.buckets.split(","):
        B = None if bk == "none" else int(bk)
        p.meta = original if B is None else coarsen(original, lt.meta_size, lt.blocks_per_unit, g0, g1, B)
        base = dict(var=args.var, buckets=bk, g0=g0, g1=g1,
                    bucket_width=None if B is None else (g1 - g0) / B)
        if B is not None:
            grid = grid_points(g0, g1, B)
            # the claim: two thresholds in one bucket give the same reads
            rng = np.random.default_rng(0)
            same = 0
            for j in rng.integers(0, B, 20):
                t1, t2 = np.sort(rng.uniform(grid[j], grid[j + 1], 2))
                same += np.array_equal(p.reads(*p.gt(float(t1)), 0), p.reads(*p.gt(float(t2)), 0))
            # oracle: one query per bucket at gap 0 reveals each block's pair (a, b)
            t0 = time.time()
            first = np.full(f.truth.shape, B)
            last = np.full(f.truth.shape, -1)
            Rj = np.zeros((B, *f.truth.shape), bool)
            for j in range(B):
                Rj[j] = seen = observe(p.reads(*p.gt(float((grid[j] + grid[j + 1]) / 2)), 0), coords, 16,
                                       f.truth.shape)
                first[seen & (first == B)] = j
                last[seen] = j
            never = last < 0
            lo_b = np.where(never, 0, grid[np.minimum(first, B)])
            hi_b = np.where(never, grid[-1], grid[np.maximum(last, 0) + 1])
            est = np.clip(f.clim, lo_b, hi_b)
            _, cnt = np.unique(np.stack([first, last]).reshape(2, -1), axis=1, return_counts=True)
            pr = cnt / cnt.sum()
            bits = float(-(pr * np.log2(pr)).sum())
            info = dict(base, mode="oracle", queries=B, same_reads_in_bucket=f"{same}/20",
                        never_read_frac=float(never.mean()), pair_entropy_bits=bits)
            row = dict(info, attack="oracle_clip", **scores(est, f), **null_scores(est, f))
            out.write(json.dumps(row) + "\n")
            Rj = Rj[Rj.any((1, 2, 3))]  # buckets above or below all data read nothing
            if len(Rj) >= 3:
                est2 = attack(Rj, f)[0]
                out.write(json.dumps(dict(info, attack="oracle_cover", **scores(est2, f), **null_scores(est2, f))) + "\n")
            out.flush()
            print(f"B {B} (width {base['bucket_width']:.2f}): same reads within a bucket {same}/20; oracle "
                  f"{bits:.2f} bits/block, f1 {row['hot_f1']:.2f} (null {row['hot_f1_null']:.2f}) acc "
                  f"{row['acc']:.2f} (null {row['acc_null']:.2f}) rmse {row['rmse']:.2f} ({time.time() - t0:.0f}s)",
                  flush=True)
        for mode in [m for m in args.modes.split(",") if m not in ("", "none")]:
            for seed in range(args.seeds):
                t0 = time.time()
                T = np.quantile(a, np.random.default_rng(seed).uniform(0.02, 0.98, args.n))
                R = np.zeros((len(T), *f.truth.shape), bool)
                idx, nbytes, nreq, nmaybe = [], [], [], []
                for i, t in enumerate(T):
                    lo, hi = p.gt(float(t))
                    nmaybe.append(len(p.maybe(lo, hi)[0]))
                    rd = p.reads(lo, hi, 0 if mode in ("0", "object") else int(mode))
                    if mode == "object":
                        rd = object_reads(rd, chunk_bytes)
                    R[i] = observe(rd, coords, 16, f.truth.shape)
                    if mode != "0":
                        idx.append(anchors(rd, coords, 16))
                    nbytes.append(int((rd[:, 2] - rd[:, 1]).sum()))
                    nreq.append(len(rd))
                cost = dict(base, mode=mode, seed=seed, queries=len(T), mb_per_query=float(np.mean(nbytes)) / 1e6,
                            requests_per_query=float(np.mean(nreq)), decode_frac=float(np.mean(nmaybe)) / n_total)
                rows = []
                if R.reshape(len(R), -1).any(1).all() and not (R.all((1, 2, 3)).all()):
                    est = attack(R, f)[0]
                else:
                    est = f.clim
                rows.append(dict(cost, attack="cover", **scores(est, f), **null_scores(est, f)))
                if idx:
                    s = orient(seriate(R), R, f.clim)
                    rank = np.argsort(np.argsort(s))
                    T_hat = np.quantile(f.ref, (rank + 0.5) / len(rank))
                    for known, Tv in (("known", T), ("unknown", T_hat)):
                        est = spread(idx, [np.full(len(ix), v) for ix, v in zip(idx, Tv)], f, (2, 2, 2))
                        rows.append(dict(cost, attack=f"anchor_{known}_s2", **scores(est, f), **null_scores(est, f)))
                for r in rows:
                    out.write(json.dumps(r) + "\n")
                out.flush()
                msg = "; ".join(f"{r['attack']} f1 {r['hot_f1']:.2f} (null {r['hot_f1_null']:.2f})" for r in rows)
                print(f"B {bk} mode {mode} seed {seed}: {cost['mb_per_query']:.1f} MB, {cost['requests_per_query']:.0f} "
                      f"req, decode {cost['decode_frac']:.1%}; {msg} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
