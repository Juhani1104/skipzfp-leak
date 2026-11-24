"""A weaker observer that sees only how much each query reads, not where.

usage: python volume.py OUT.jsonl [--var t2m] [--seeds 3]

A network eavesdropper on a TLS connection, or a store that only bills or logs
per query, sees per query the bytes served and the number of responses, but no
offsets. Two questions:

1. Query privacy: can it tell which threshold T the client asked for? It writes
   last year's field in the public SkipZFP format (the format and last year's data
   are public), runs SkipZFP's planner on it for 400 thresholds, and takes as T the
   one whose (bytes, requests) is nearest the observed pair (log scale, each
   feature divided by its spread). Scored by the median |T_hat - T| in kelvin and
   in quantile units, against a null that always guesses last year's median.
2. The month itself: with the thresholds known (public alert levels, say), the
   bytes read at high thresholds grow when the month is warmer. The attacker finds
   the shift d that best lines up the observed bytes(T) with last year's
   bytes(T - d); d estimates how much warmer the upper tail is than last year.
   Scored against the true shift of the 90th to 99th percentiles. One number per
   month, so this is an illustration, not a statistic.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boundary import object_reads  # noqa: E402
from capture import write  # noqa: E402
from plan import Planner  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = {"t2m": ("target_2023_07", "aux_2022_07", "t2m_120"),
          "t2m_01": ("target_t2m_01", "aux_t2m_01", "t2m_01_120")}
MODES = ("0", "4000", "object")


def volumes(p: Planner, T: np.ndarray, mode: str, chunk_bytes: int) -> np.ndarray:
    """(bytes, requests) per threshold, as the eavesdropper sees them."""
    out = []
    for t in T:
        rd = p.reads(*p.gt(float(t)), 0 if mode in ("0", "object") else int(mode))
        if mode == "object":
            rd = object_reads(rd, chunk_bytes)
        out.append(((rd[:, 2] - rd[:, 1]).sum(), len(rd)))
    return np.array(out, float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--var", default="t2m")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    tgt, aux_name, store = FIELDS[args.var]
    a = np.load(f"{HERE}/data/{tgt}.npy").astype("float32")
    aux = np.load(f"{HERE}/data/{aux_name}.npy").astype("float32")
    nt = a.shape[0] // 64 * 64
    a, aux = a[:nt], aux[:nt]
    aux_store = f"{HERE}/stores/aux_{store}"
    if not os.path.exists(f"{aux_store}/zarr.json"):
        write(aux_store, aux, (1, 2, 0))
    p = Planner(f"{HERE}/stores/{store}")
    q = Planner(aux_store)
    chunk_bytes = len(p.block_coords()) * p.block_size
    grid = np.quantile(aux, np.linspace(0.005, 0.995, 400))
    out = open(args.out, "a")
    for mode in MODES:
        cal = volumes(q, grid, mode, chunk_bytes)
        lc = np.log1p(cal)
        scale = np.maximum(lc.std(0), 1e-9)
        for seed in range(args.seeds):
            qs = np.random.default_rng(seed).uniform(0.02, 0.98, args.n)
            T = np.quantile(a, qs)
            obs = volumes(p, T, mode, chunk_bytes)
            res = {}
            for feat, cols in (("bytes", [0]), ("bytes_requests", [0, 1])):
                d = (((np.log1p(obs)[:, None, cols] - lc[None, :, cols]) / scale[cols]) ** 2).sum(-1)
                # ties (e.g. every query reads everything) are split evenly, not by grid order
                best = [np.flatnonzero(r == r.min()) for r in d]
                T_hat = np.array([grid[b].mean() for b in best])
                err = np.abs(T_hat - T)
                q_hat = np.searchsorted(np.sort(a.ravel()), T_hat) / a.size
                res[feat] = dict(median_err_k=float(np.median(err)), median_err_q=float(np.median(np.abs(q_hat - qs))),
                                 side_correct=float(np.mean((T_hat > np.median(aux)) == (T > np.median(aux)))))
            null = np.abs(np.median(aux) - T)
            row = dict(var=args.var, mode=mode, seed=seed, queries=args.n,
                       mb_per_query=float(obs[:, 0].mean() / 1e6), distinct_volumes=int(len(np.unique(obs[:, 0]))),
                       null_median_err_k=float(np.median(null)),
                       null_median_err_q=float(np.median(np.abs(0.5 - qs))), **{f"{k}_{m}": v for k, r in res.items()
                                                                                 for m, v in r.items()})
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{args.var} {mode} seed {seed}: T from bytes {res['bytes']['median_err_k']:.2f} K "
                  f"({res['bytes']['median_err_q']:.3f} q), bytes+requests {res['bytes_requests']['median_err_k']:.2f} K "
                  f"({res['bytes_requests']['median_err_q']:.3f} q), side {res['bytes_requests']['side_correct']:.2f}; "
                  f"null {row['null_median_err_k']:.2f} K ({row['null_median_err_q']:.3f} q); "
                  f"{row['distinct_volumes']} distinct volumes", flush=True)
        # 2. the month's upper tail, thresholds known: line up bytes(T) curves
        Tk = np.quantile(aux, np.linspace(0.90, 0.995, 40))
        ob = volumes(p, Tk, mode, chunk_bytes)[:, 0]
        shifts = np.linspace(-5, 5, 201)
        cost = [np.mean((np.log1p(ob) - np.log1p(np.interp(Tk - s, grid, cal[:, 0]))) ** 2) for s in shifts]
        d_hat = float(shifts[int(np.argmin(cost))])
        qq = np.linspace(0.90, 0.99, 10)
        d_true = float(np.mean(np.quantile(a, qq) - np.quantile(aux, qq)))
        row = dict(var=args.var, mode=mode, test="tail_shift", shift_hat_k=d_hat, shift_true_k=d_true,
                   flat=bool(np.ptp(cost) < 1e-12))
        out.write(json.dumps(row) + "\n")
        out.flush()
        print(f"{args.var} {mode}: upper-tail shift vs last year, estimated {d_hat:+.2f} K, true {d_true:+.2f} K"
              f"{' (no signal: cost flat)' if row['flat'] else ''}", flush=True)


if __name__ == "__main__":
    main()
