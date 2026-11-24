"""Hide the threshold from an observer who sees only response sizes: pad them to a public ladder.

usage: python pad.py OUT.jsonl [--fields t2m,t2m_01,jja_tiles] [--seeds 3] [--n 100]

volume.py showed that an observer who sees only the bytes and responses of each query,
such as a network eavesdropper on TLS, recovers the threshold to about 1 K even when
reads are merged within 256 KB. Here the client pads every query before sending it:

  ladder r   bytes up to the next rung r^k, by reading extra bytes it then discards (never
             past the whole array), and requests up to the next rung of the same ladder,
             by splitting reads, which adds no bytes
  constant   bytes to the whole array and requests to the most that any threshold needs
             on last year's field, so that every query looks the same

The ladder is public, so the attacker pads its calibration the same way (last year's
field in the public format, 400 thresholds, as in volume.py) and takes the threshold
whose padded volume is nearest. Ties, which padding creates on purpose, are split by
the median of the tied thresholds, which minimizes the expected absolute error when they
are equally likely. Each row also keeps the mean rule of volume.py, which with no
padding reproduces volume.py exactly.

A padded query lands on one of the rungs the calibration uses, so it reveals at most
log2(rungs) bits about its threshold; each row reports the number of rungs.

The padding is simulated on the reads SkipZFP's planner returns; SkipZFP is not changed.
Fields: July and January 2 m temperature (11 objects, as in volume.py), and June to
August as 544 tiles of 64x32x64 (summer.py), where a query can skip whole objects.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from capture import write as write_paper  # noqa: E402
from plan import Planner  # noqa: E402
from summer import write as write_chunks  # noqa: E402
from volume import MODES, volumes  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# name: (target data, auxiliary data, target store, auxiliary store, object shape)
FIELDS = {
    "t2m": ("target_2023_07", "aux_2022_07", "t2m_120", "aux_t2m_120", (64, 128, 256)),
    "t2m_01": ("target_t2m_01", "aux_t2m_01", "t2m_01_120", "aux_t2m_01_120", (64, 128, 256)),
    "jja_tiles": ("target_t2m_jja", "aux_t2m_jja", "t2m_jja_120_64x32x64", "aux_t2m_jja_120_64x32x64",
                  (64, 32, 64)),
}
SCHEMES = ("none", "1.1", "1.25", "1.5", "2", "constant")


def rung(x: np.ndarray, r: float) -> np.ndarray:
    """Smallest r^k >= x, for x >= 1 (0 stays 0: a query that reads nothing sends nothing)."""
    x = np.asarray(x, float)
    k = np.ceil(np.log(np.maximum(x, 1)) / np.log(r) - 1e-9)
    return np.where(x > 0, r**k, 0.0)


def pad(v: np.ndarray, scheme: str, array_bytes: float, max_requests: float) -> np.ndarray:
    """Padded (bytes, requests) per query."""
    b, q = v[:, 0], v[:, 1]
    if scheme == "none":
        return v.copy()
    if scheme == "constant":
        return np.stack([np.full_like(b, array_bytes), np.maximum(q, max_requests)], 1)
    r = float(scheme)
    return np.stack([np.minimum(rung(b, r), array_bytes), np.ceil(rung(q, r) - 1e-9)], 1)


def recover(obs: np.ndarray, cal: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Threshold estimates by nearest calibrated volume (log scale, as volume.py), ties by mean and by median."""
    lc = np.log1p(cal)
    scale = np.maximum(lc.std(0), 1e-9)
    d = (((np.log1p(obs)[:, None, :] - lc[None]) / scale) ** 2).sum(-1)
    best = [np.flatnonzero(r == r.min()) for r in d]
    return np.array([grid[b].mean() for b in best]), np.array([np.median(grid[b]) for b in best])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--fields", default=",".join(FIELDS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    out = open(args.out, "a")
    for name in args.fields.split(","):
        tgt, aux_name, store, aux_store, chunk = FIELDS[name]
        a = np.load(f"{HERE}/data/{tgt}.npy").astype("float32")
        aux = np.load(f"{HERE}/data/{aux_name}.npy").astype("float32")
        nt = a.shape[0] // 64 * 64
        a, aux = a[:nt], aux[:nt]
        if not os.path.exists(f"{HERE}/stores/{aux_store}/zarr.json"):
            if chunk == (64, 128, 256):
                write_paper(f"{HERE}/stores/{aux_store}", aux, (1, 2, 0))
            else:
                write_chunks(f"{HERE}/stores/{aux_store}", aux, chunk)
        p = Planner(f"{HERE}/stores/{store}")
        q = Planner(f"{HERE}/stores/{aux_store}")
        chunk_bytes = len(p.block_coords()) * p.block_size
        n_obj = int(np.prod([s // c for s, c in zip(a.shape, chunk)]))
        array_bytes = float(n_obj * chunk_bytes)
        grid = np.quantile(aux, np.linspace(0.005, 0.995, 400))
        for mode in MODES:
            t0 = time.time()
            cal_raw = volumes(q, grid, mode, chunk_bytes)
            obs_raw = {}
            for seed in range(args.seeds):
                qs = np.random.default_rng(seed).uniform(0.02, 0.98, args.n)
                obs_raw[seed] = (qs, np.quantile(a, qs), volumes(p, np.quantile(a, qs), mode, chunk_bytes))
            max_req = float(cal_raw[:, 1].max())
            rows = []
            for scheme in SCHEMES:
                cal = pad(cal_raw, scheme, array_bytes, max_req)
                rungs = len(np.unique(cal, axis=0))
                for seed, (qs, T, raw) in obs_raw.items():
                    obs = pad(raw, scheme, array_bytes, max_req)
                    est_mean, est_median = recover(obs, cal, grid)
                    err_mean, err_median = np.abs(est_mean - T), np.abs(est_median - T)
                    row = dict(field=name, mode=mode, scheme=scheme, seed=seed, queries=args.n,
                               objects=n_obj, array_mb=array_bytes / 1e6, rungs=rungs,
                               bits=float(np.log2(rungs)),
                               mb_raw=float(raw[:, 0].mean() / 1e6), mb_padded=float(obs[:, 0].mean() / 1e6),
                               requests_raw=float(raw[:, 1].mean()), requests_padded=float(obs[:, 1].mean()),
                               median_err_k=float(np.median(err_median)),
                               median_err_k_mean_rule=float(np.median(err_mean)),
                               null_median_err_k=float(np.median(np.abs(np.median(aux) - T))))
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    rows.append(row)
            print(f"{name} mode {mode}: {summary(rows)} ({time.time() - t0:.0f}s)", flush=True)


def summary(rs: list[dict]) -> str:
    parts = []
    for s in SCHEMES:
        g = [r for r in rs if r["scheme"] == s]
        if g:
            parts.append(f"{s}: {np.mean([r['median_err_k'] for r in g]):.2f} K, "
                         f"{np.mean([r['mb_padded'] for r in g]):.1f} MB, {np.mean([r['requests_padded'] for r in g]):.0f} req, "
                         f"{g[0]['rungs']} rungs")
    return "; ".join(parts) + f" | null {np.mean([r['null_median_err_k'] for r in rs]):.2f} K"


if __name__ == "__main__":
    main()
