"""Leakage of real SkipZFP read patterns: merge gap x number of queries x layout.

usage: python merge_gaps.py OUT.jsonl [--var t2m] [--orders 012,120] [--seeds 3]

For each layout, merge gap and seed, draws 400 thresholds uniformly between the 2nd
and 98th percentile of the target field, plans every query with SkipZFP's own
planner (plan.py, checked byte for byte against real queries), turns the reads into
the blocks the store saw, and runs the attack on the first n queries. Each row also
records what the queries cost: payload bytes and range requests per query.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture import write  # noqa: E402
from leak import Field, attack, observe, scores  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GAPS = (0, 16, 64, 250, 1000, 4000, 15625)
NQ = (5, 10, 20, 50, 100, 200, 400)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--var", default="t2m")
    ap.add_argument("--target", default=f"{HERE}/data/target_2023_07.npy")
    ap.add_argument("--aux", default=f"{HERE}/data/aux_2022_07.npy")
    ap.add_argument("--orders", default="012,120")
    ap.add_argument("--gaps", default=",".join(map(str, GAPS)))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--qlo", type=float, default=0.02, help="thresholds are quantiles in [qlo, qhi]")
    ap.add_argument("--qhi", type=float, default=0.98)
    ap.add_argument("--nq", default=",".join(map(str, NQ)))
    args = ap.parse_args()
    nqs = [int(x) for x in args.nq.split(",")]

    a = np.load(args.target).astype("float32")
    nt = a.shape[0] // 64 * 64
    a = a[:nt]
    f = Field(a, np.load(args.aux).astype("float32"), nt)
    base = scores(f.clim, f)
    print("climatology", base, flush=True)
    out = open(args.out, "a")
    out.write(json.dumps(dict(var=args.var, attack="climatology", **base)) + "\n")

    for order in args.orders.split(","):
        sd = f"{HERE}/stores/{args.var}_{order}"
        if not os.path.exists(f"{sd}/zarr.json"):
            write(sd, a, tuple(int(c) for c in order))
        p = Planner(sd, "t2m")
        coords = p.block_coords()
        for gap in (int(g) for g in args.gaps.split(",")):
            for seed in range(args.seeds):
                t0 = time.time()
                rng = np.random.default_rng(seed)
                T = np.quantile(a, rng.uniform(args.qlo, args.qhi, max(nqs)))
                R = np.zeros((len(T), *f.truth.shape), bool)
                nbytes, nreq = [], []
                for i, t in enumerate(T):
                    rd = p.reads(*p.gt(float(t)), gap)
                    R[i] = observe(rd, coords, 16, f.truth.shape)
                    nbytes.append(int((rd[:, 2] - rd[:, 1]).sum()))
                    nreq.append(len(rd))
                for n in nqs:
                    est, _ = attack(R[:n], f)
                    known, _ = attack(R[:n], f, thresholds=T[:n])
                    row = dict(var=args.var, order=order, gap=gap, seed=seed, queries=n,
                               mb_per_query=float(np.mean(nbytes[:n]) / 1e6),
                               requests_per_query=float(np.mean(nreq[:n])),
                               read_frac=float(R[:n].mean()),
                               **scores(est, f),
                               **{f"known_{k}": v for k, v in scores(known, f).items()})
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                last = json.loads(open(args.out).readlines()[-1])
                print(f"{args.var} order {order} gap {gap} seed {seed}: {time.time() - t0:.0f}s, "
                      f"n={last['queries']} rmse {last['rmse']:.2f} hot_f1 {last['hot_f1']:.2f}", flush=True)


if __name__ == "__main__":
    main()
