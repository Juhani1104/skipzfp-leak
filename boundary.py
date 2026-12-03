"""Boundary attack on merged reads: use the first and last block of every read.

usage: python boundary.py OUT.jsonl [--seeds 3] [--var t2m]

Merging fills the space between nearby MAYBE blocks with blocks that may be OUT,
so the attack in leak.py, which treats every covered block as read, sees mostly
noise once reads are merged within 256 KB. But a merged read still starts at a
MAYBE block and ends at one, so its first and last blocks are known to hold the
threshold within their stored range: exact anchors, however large the merge gap.

This attack keeps only those anchors. An anchor of query i says the block's value
is near T_i. With the thresholds known (an upper bound) T_i is used as is;
without them, T_i comes from the query order that seriation recovers on the
covered blocks, mapped through last year's distribution like leak.attack. The
anchors' anomalies against last year's climatology are then spread to nearby
blocks by normalized Gaussian smoothing over (time, y, x), and blocks far from
every anchor fall back to the climatology.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from defense_attacks import null_scores  # noqa: E402
from leak import Field, attack, observe, orient, scores, seriate  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GAPS = "16,250,4000,15625,object"


def object_reads(reads: np.ndarray, chunk_bytes: int) -> np.ndarray:
    """The proposed fix: read every object that has a MAYBE block whole, in one request."""
    c = np.unique(reads[:, 0])
    return np.stack([c, np.zeros_like(c), np.full_like(c, chunk_bytes)], 1).reshape(-1, 3)
SIGMAS = ((1, 1, 1), (2, 2, 2), (4, 4, 4))


def anchors(reads: np.ndarray, coords: np.ndarray, t_per_chunk: int, bs: int = 64) -> np.ndarray:
    """(t, y, x) block indices of the first and last block of every read."""
    pos = np.concatenate([reads[:, 1] // bs, reads[:, 2] // bs - 1])
    chunk = np.concatenate([reads[:, 0], reads[:, 0]])
    c = coords[pos]
    return np.stack([chunk * t_per_chunk + c[:, 0], c[:, 1], c[:, 2]], 1)


def spread(idx: list, val: list, f: Field, sigma: tuple) -> np.ndarray:
    """Anchor values -> field: smooth the anchors' anomalies, climatology where none are near."""
    num = np.zeros(f.truth.shape)
    den = np.zeros(f.truth.shape)
    for (t, y, x), v in zip(np.concatenate(idx), np.concatenate(val)):
        num[t, y, x] += v - f.clim[t, y, x]
        den[t, y, x] += 1
    num = ndimage.gaussian_filter(num, sigma, mode="nearest")
    den = ndimage.gaussian_filter(den, sigma, mode="nearest")
    w = den / (den + 1e-3)  # near 1 close to an anchor, 0 far from all
    return f.clim + w * num / np.maximum(den, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--var", default="t2m")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--qlo", type=float, default=0.02, help="thresholds are quantiles in [qlo, qhi]")
    ap.add_argument("--qhi", type=float, default=0.98)
    ap.add_argument("--gaps", default=GAPS, help="merge gaps in blocks; 'object' reads whole objects")
    args = ap.parse_args()
    tag = "2023_07" if args.var == "t2m" else args.var
    a = np.load(f"{HERE}/data/target_{tag}.npy").astype("float32")
    aux = np.load(f"{HERE}/data/aux_{'2022_07' if args.var == 't2m' else args.var}.npy").astype("float32")
    nt = a.shape[0] // 64 * 64
    a = a[:nt]
    f = Field(a, aux, nt)
    store = f"{HERE}/stores/{'t2m' if args.var == 't2m' else args.var}_120"
    p = Planner(store)
    coords = p.block_coords()
    out = open(args.out, "a")
    chunk_bytes = len(coords) * p.block_size
    for gap in args.gaps.split(","):
        for seed in range(args.seeds):
            t0 = time.time()
            rng = np.random.default_rng(seed)
            T = np.quantile(a, rng.uniform(args.qlo, args.qhi, args.n))  # same thresholds as merge_gaps.py
            R = np.zeros((len(T), *f.truth.shape), bool)
            idx, nbytes, nreq = [], [], []
            for i, t in enumerate(T):
                rd = p.reads(*p.gt(float(t)), 0 if gap == "object" else int(gap))
                if gap == "object":
                    rd = object_reads(rd, chunk_bytes)
                R[i] = observe(rd, coords, 16, f.truth.shape)
                idx.append(anchors(rd, coords, 16))
                nbytes.append(int((rd[:, 2] - rd[:, 1]).sum()))
                nreq.append(len(rd))
            # thresholds from the recovered order (unknown-threshold model)
            s = orient(seriate(R), R, f.clim)
            rank = np.argsort(np.argsort(s))
            T_hat = np.quantile(f.ref, (rank + 0.5) / len(rank))
            n_anchor = len(np.unique(np.concatenate(idx), axis=0))
            base = dict(var=args.var, order="120", gap=gap if gap == "object" else int(gap),
                        mb_per_query=float(np.mean(nbytes) / 1e6), requests_per_query=float(np.mean(nreq)), seed=seed, queries=len(T),
                        anchor_blocks=int(n_anchor), anchor_frac=n_anchor / R[0].size)
            est = attack(R, f)[0]
            rows = [dict(base, attack="cover", **scores(est, f), **null_scores(est, f))]
            for sig in SIGMAS:
                for known, Tv in (("known", T), ("unknown", T_hat)):
                    val = [np.full(len(ix), v) for ix, v in zip(idx, Tv)]
                    est = spread(idx, val, f, sig)
                    rows.append(dict(base, attack=f"anchor_{known}_s{sig[0]}", **scores(est, f), **null_scores(est, f)))
            for r in rows:
                out.write(json.dumps(r) + "\n")
            out.flush()
            best = max(rows[1:], key=lambda r: r["hot_f1"])
            print(f"gap {gap} seed {seed}: anchors {n_anchor}; cover f1 {rows[0]['hot_f1']:.2f} acc "
                  f"{rows[0]['acc']:.2f}; best anchor {best['attack']} f1 {best['hot_f1']:.2f} (null {best['hot_f1_null']:.2f}) "
                  f"acc {best['acc']:.2f} (null {best['acc_null']:.2f}) "
                  f"rmse {best['rmse']:.2f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
