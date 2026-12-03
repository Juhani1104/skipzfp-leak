"""Null baselines and attacks aimed at the defenses that looked strongest.

usage: python defense_attacks.py OUT.jsonl [--order 120] [--n 100,400] [--seeds 2]

1. Null: the same attack scored against a time-shifted truth (12 days later). A
   rebuilt field that only reflects geography and the seasonal cycle scores the
   same against both, so ACC above the null is information about this month.
2. Frequency attack on batched queries: a batch reads the union of several level
   sets, so seriation fails, but how often a block is read across batches still
   says how many thresholds fall inside its value range. Thresholds follow the
   field's own distribution, so rarely read blocks hold rare (extreme) values; the
   sign of the extreme comes from last year's climatology at that block.
3. Coarse defenses (merge 16 KB, unit) against the same frequency attack.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from defense import defend, runs, to_grid  # noqa: E402
from leak import Field, attack, hot_f1, scores  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SHIFT = 72  # 72 blocks of 4 h = 12 days


def null_scores(est, f):
    an = est - f.clim
    sh = np.roll(f.anom, SHIFT, axis=0)
    return dict(acc_null=float(np.corrcoef(an.ravel(), sh.ravel())[0, 1]), hot_f1_null=hot_f1(an, sh))


def freq_attack(R, f):
    """Rarely read blocks are extreme; which extreme comes from climatology's local anomaly sign."""
    freq = R.mean(0)
    rarity = 1 - freq / max(freq.max(), 1e-9)
    # warm-side or cold-side: compare the block's climatology with its time neighbours' mean
    sign = np.sign(f.clim - f.clim.mean(0, keepdims=True))
    sign[sign == 0] = 1
    est_anom = rarity * sign
    return f.clim + est_anom * f.anom.std() / max(est_anom.std(), 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--var", default="t2m")
    ap.add_argument("--target", default=f"{HERE}/data/target_2023_07.npy")
    ap.add_argument("--aux", default=f"{HERE}/data/aux_2022_07.npy")
    ap.add_argument("--order", default="120")
    ap.add_argument("--n", default="100,400")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()

    a = np.load(args.target).astype("float32")
    nt = a.shape[0] // 64 * 64
    a = a[:nt]
    f = Field(a, np.load(args.aux).astype("float32"), nt)
    p = Planner(f"{HERE}/stores/{args.var}_{args.order}", "t2m")
    coords = p.block_coords()
    shape = f.truth.shape
    ns = [int(x) for x in args.n.split(",")]
    out = open(args.out, "a")
    cfgs = [("none", 0), ("merge", 16), ("merge", 250), ("merge", 15625), ("unit", 0), ("batch", 4), ("batch", 16)]
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        T = np.quantile(a, rng.uniform(0.02, 0.98, max(ns)))
        plans = [p.maybe(*p.gt(float(t))) for t in T]
        for name, param in cfgs:
            gap = param if name == "merge" else 0
            R = np.zeros((len(T), *shape), bool)
            for i, (c, b) in enumerate(plans):
                c2, b2 = defend(name, param, np.asarray(c, np.int64), np.asarray(b, np.int64), p, None, coords)
                rc, rf, rl = runs(c2, b2, gap)
                R[i] = to_grid(rc, rf, rl, coords, shape)
            for n in ns:
                X = R[:n]
                if name == "batch":
                    k = int(param)
                    X = X[: n // k * k].reshape(n // k, k, *shape).any(1)
                for an in ("base", "freq"):
                    est = attack(X, f)[0] if an == "base" else freq_attack(X, f)
                    row = dict(var=args.var, seed=seed, defense=name, param=param, queries=n, attack=an,
                               **scores(est, f), **null_scores(est, f))
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(f"seed {seed} {name} {param} n={n} {an}: acc {row['acc']:.3f} (null {row['acc_null']:.3f}) "
                          f"hot_f1 {row['hot_f1']:.3f} (null {row['hot_f1_null']:.3f}) rmse {row['rmse']:.2f}", flush=True)


if __name__ == "__main__":
    main()
