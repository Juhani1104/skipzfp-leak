"""Threat-model variants: no auxiliary data, and two-sided range queries.

usage: python variants.py OUT.jsonl [--order 120] [--n 20,100] [--seeds 2]

no_aux   the attacker has no earlier field of the same kind, so it can only rank
         blocks. Scored with Spearman's rho between its ranking and the true block
         means, and with F1 of finding the hottest 5% of blocks by value (not anomaly).
range    queries lo < x <= hi with a random band 0.5-5% of the value range wide
         (query_range), which read blocks whose range meets the band.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from leak import Field, attack, estimate, observe, orient, scores, seriate  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def top_f1(est, truth, q=0.95):
    t = truth > np.quantile(truth, q)
    p = est > np.quantile(est, q)
    return float(2 * (t & p).sum() / (t.sum() + p.sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--order", default="120")
    ap.add_argument("--n", default="20,100")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    a = np.load(f"{HERE}/data/target_2023_07.npy").astype("float32")
    nt = a.shape[0] // 64 * 64
    a = a[:nt]
    f = Field(a, np.load(f"{HERE}/data/aux_2022_07.npy").astype("float32"), nt)
    p = Planner(f"{HERE}/stores/t2m_{args.order}")
    coords = p.block_coords()
    ns = [int(x) for x in args.n.split(",")]
    span = float(a.max() - a.min())
    out = open(args.out, "a")
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        T = np.quantile(a, rng.uniform(0.02, 0.98, max(ns)))
        W = rng.uniform(0.005, 0.05, max(ns)) * span
        for kind in ("gt", "range"):
            for gap in (0, 4000):
                R = np.zeros((len(T), *f.truth.shape), bool)
                for i, t in enumerate(T):
                    lo, hi = p.gt(float(t)) if kind == "gt" else (float(t), float(t + W[i]))
                    R[i] = observe(p.reads(lo, hi, gap), coords, 16, f.truth.shape)
                for n in ns:
                    X = R[:n]
                    # no auxiliary data: rank only; orientation is unknowable without it,
                    # so score the better of the two directions (an upper bound) and say so
                    s = seriate(X)
                    rank = np.empty(len(s))
                    rank[np.argsort(s)] = np.arange(len(s))
                    e = estimate(X, rank)
                    rho = float(stats.spearmanr(e.ravel(), f.truth.ravel())[0])
                    row = dict(seed=seed, kind=kind, gap=gap, queries=n,
                               no_aux_abs_rho=abs(rho),
                               no_aux_top_f1=max(top_f1(e, f.truth), top_f1(-e, f.truth)))
                    # with auxiliary data (orientation from climatology)
                    if kind == "range":
                        # midpoint of the band is the natural key once the order is known
                        so = orient(s, X, f.clim)
                        r2 = np.empty(len(so))
                        r2[np.argsort(so)] = np.arange(len(so))
                        from leak import quantile_map
                        est = quantile_map(estimate(X, r2), f.ref)
                    else:
                        est = attack(X, f)[0]
                    row.update(scores(est, f))
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(row, flush=True)


if __name__ == "__main__":
    main()
