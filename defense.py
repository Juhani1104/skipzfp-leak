"""Defenses against read-pattern leakage, each against its best attack, with its cost.

usage: python defense.py OUT.jsonl [--var t2m] [--order 120] [--queries 100,400]

Every defense rewrites the set of blocks a query reads (from SkipZFP's planner):
  merge g     SkipZFP's own merge_gap_blocks: fill holes of up to g blocks
  unit        read the whole 64x16x32 sub-chunk if any of its blocks is MAYBE
  chunk       read the whole object if any of its blocks is MAYBE
  dummy r     also read a fraction r of all blocks, chosen at random per query
  batch k     run k queries together, so the store sees only the union of their reads
  full        read every payload block in the model
Cost is payload MB and range requests per query. Batch costs are divided by the
number of queries in the complete batches used for scoring.

Attacks: "base" is leak.attack; "denoise" first drops read blocks with no read
neighbour (random dummy reads are isolated, real level sets are not); "ends" keeps
only the first and last block of each merged read, which are certainly MAYBE.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leak import Field, attack, scores  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TPC = 16  # blocks per chunk along time


def runs(chunk: np.ndarray, pos: np.ndarray, gap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge sorted (chunk, pos) blocks into reads: (chunk, first, last) per read."""
    if len(pos) == 0:
        return (np.empty(0, int),) * 3
    o = np.lexsort((pos, chunk))
    c, p = chunk[o], pos[o]
    brk = (np.diff(c) != 0) | (np.diff(p) > gap + 1)
    starts = np.r_[0, np.flatnonzero(brk) + 1]
    ends = np.r_[starts[1:] - 1, len(p) - 1]
    return c[starts], p[starts], p[ends]


def batch_reads(plans, size: int, blocks_per_chunk: int):
    """Return merged ranges for each complete batch's union of payload blocks."""
    batches = []
    for start in range(0, len(plans) - size + 1, size):
        # Number blocks across chunks so the union removes duplicates only within a chunk.
        ids = np.concatenate([
            np.asarray(chunk, dtype=np.int64) * blocks_per_chunk + pos
            for chunk, pos in plans[start:start + size]
        ])
        chunk, pos = np.divmod(np.unique(ids), blocks_per_chunk)
        batches.append(runs(chunk, pos, 0))
    return batches


def to_grid(chunk, first, last, coords, shape, ends_only=False):
    seen = np.zeros(shape, bool)
    if len(chunk) == 0:
        return seen
    if ends_only:
        c = np.r_[chunk, chunk]
        pos = np.r_[first, last]
    else:
        lens = last - first + 1
        pos = np.repeat(first - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(lens.sum())
        c = np.repeat(chunk, lens)
    xyz = coords[pos]
    seen[c * TPC + xyz[:, 0], xyz[:, 1], xyz[:, 2]] = True
    return seen


def defend(name, param, chunk, pos, p, rng, coords):
    """Return blocks read as (chunk, pos) after the defense."""
    bpc = p.lt.blocks_per_chunk
    bpu = p.lt.blocks_per_unit
    if name == "unit":
        u = np.unique(chunk.astype(np.int64) * (bpc // bpu) + pos // bpu)
        c = np.repeat(u // (bpc // bpu), bpu)
        q = (np.repeat(u % (bpc // bpu), bpu) * bpu + np.tile(np.arange(bpu), len(u)))
        return c, q
    if name == "chunk":
        u = np.unique(chunk)
        return np.repeat(u, bpc), np.tile(np.arange(bpc), len(u))
    if name == "full":
        return np.repeat(np.arange(p.n_chunks), bpc), np.tile(np.arange(bpc), p.n_chunks)
    if name == "dummy":
        k = int(param * p.n_chunks * bpc)
        flat = np.unique(np.r_[chunk.astype(np.int64) * bpc + pos, rng.integers(0, p.n_chunks * bpc, k)])
        return flat // bpc, flat % bpc
    return chunk, pos


def denoise(R: np.ndarray) -> np.ndarray:
    k = ndimage.generate_binary_structure(3, 1)
    k[1, 1, 1] = False
    out = R.copy()
    for i in range(len(R)):
        nb = ndimage.convolve(R[i].astype(np.uint8), k.astype(np.uint8), mode="constant")
        out[i] &= nb > 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--var", default="t2m")
    ap.add_argument("--target", default=f"{HERE}/data/target_2023_07.npy")
    ap.add_argument("--aux", default=f"{HERE}/data/aux_2022_07.npy")
    ap.add_argument("--order", default="120")
    ap.add_argument("--queries", default="100,400")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()

    a = np.load(args.target).astype("float32")
    nt = a.shape[0] // 64 * 64
    a = a[:nt]
    f = Field(a, np.load(args.aux).astype("float32"), nt)
    p = Planner(f"{HERE}/stores/{args.var}_{args.order}", "t2m")
    coords = p.block_coords()
    shape = f.truth.shape
    nqs = [int(x) for x in args.queries.split(",")]
    defenses = [("none", 0), ("merge", 16), ("merge", 250), ("merge", 4000), ("merge", 15625),
                ("unit", 0), ("chunk", 0), ("dummy", 0.01), ("dummy", 0.05), ("dummy", 0.2),
                ("batch", 4), ("batch", 16), ("full", 0)]
    out = open(args.out, "a")
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        T = np.quantile(a, rng.uniform(0.02, 0.98, max(nqs)))
        plans = [p.maybe(*p.gt(float(t))) for t in T]
        for name, param in defenses:
            gap = param if name == "merge" else 0
            queries_per_batch = int(param) if name == "batch" else 1
            if name == "batch":
                reads = batch_reads(plans, queries_per_batch, p.lt.blocks_per_chunk)
            else:
                drng = np.random.default_rng(1000 + seed)
                reads = (
                    runs(*defend(name, param, np.asarray(c, np.int64), np.asarray(b, np.int64), p, drng, coords), gap)
                    for c, b in plans
                )
            R = np.zeros((len(plans) // queries_per_batch, *shape), bool)
            E = np.zeros_like(R) if name == "merge" else None
            mb, req = [], []
            for i, (rc, rf, rl) in enumerate(reads):
                mb.append(float((rl - rf + 1).sum() * p.block_size / 1e6))
                req.append(len(rc))
                R[i] = to_grid(rc, rf, rl, coords, shape)
                if E is not None:
                    E[i] = to_grid(rc, rf, rl, coords, shape, ends_only=True)
            for n in nqs:
                # Keep the cost and read sets on the same set of complete batches.
                observations = n // queries_per_batch
                if observations < 2:
                    print(f"skip {name} {param} n={n}: fewer than two complete observations", flush=True)
                    continue
                logical_queries = observations * queries_per_batch
                Rn = R[:observations]
                mb_per_query = sum(mb[:observations]) / logical_queries
                requests_per_query = sum(req[:observations]) / logical_queries
                attacks = {"base": Rn}
                if name == "dummy":
                    attacks["denoise"] = denoise(Rn)
                if E is not None:
                    attacks["ends"] = E[:observations]
                for an, X in attacks.items():
                    if X.any(0).all() and X.all():
                        sc = scores(f.clim, f)  # nothing to rank: every query read everything
                    else:
                        est, _ = attack(X, f)
                        sc = scores(est, f)
                    row = dict(var=args.var, order=args.order, seed=seed, defense=name, param=param,
                               queries=n, logical_queries=logical_queries, observations=observations,
                               cost_model="batch_union" if name == "batch" else "per_query", attack=an,
                               mb_per_query=mb_per_query, requests_per_query=requests_per_query, **sc)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(f"seed {seed} {name} {param} n={n} {an}: rmse {sc['rmse']:.2f} acc {sc['acc']:.3f} "
                          f"hot_f1 {sc['hot_f1']:.3f} | {mb_per_query:.2f} MB {requests_per_query:.0f} req", flush=True)


if __name__ == "__main__":
    main()
