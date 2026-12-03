"""Many objects: what whole-object reads still leak over a whole summer.

usage: python summer.py OUT.jsonl [--seeds 3] [--chunk 64,128,256]

One month is only 11 objects, and every query found a MAYBE block in all of them,
so whole-object reads were a full scan there. June to August 2023 is 34 objects
of 64 hours (2176 h), written with the same SkipZFP configuration. Now a query
for a high threshold can skip objects, which saves I/O and shows the store which
64-hour periods hold values above T: when the heat came.

Workloads: 100 random thresholds (2nd to 98th percentile, as before), 100 tail
thresholds (98th to 99.999th, "find the extreme heat"), and the public alert
levels 30, 35 and 38 C. Read modes: no merging, 256 KB, whole objects.

--chunk sets the object shape. The default keeps the paper's objects, which span
the whole region; 64,32,64 also cuts space into 16 tiles, as Zarr datasets often
do, so an object can be skipped for being in a cool place as well as a cool time.

Scores:
- blocks: hottest 5% F1 of leak.attack against a summer climatology (last
  year's same hour of day, smoothed over +-7 days), null 12 days later;
- objects: the number of queries that read each object ranks its maximum (as in
  parquet_leak.py), scored by Spearman rho and F1 of the hottest objects (5, or 5%
  when there are more than 100), null shifted by 4 objects in time (about 11
  days); for the alert levels,
  F1 of the objects read by x > T against the objects whose max exceeds T.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boundary import object_reads  # noqa: E402
from leak import BLOCK, DAY, Field, attack, hot_f1, scores  # noqa: E402
from plan import Planner  # noqa: E402
from variants import top_f1  # noqa: E402
from workload import f1  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
K = 273.15
OBJ_T = 64
SHIFT_OBJ = 4


def write(path: str, data: np.ndarray, chunks: tuple) -> None:
    """capture.write with another object shape."""
    import zarr
    from skipzfp import SkipZFPCodec, write_meta

    codec = SkipZFPCodec(rate=8, sub_chunk=(64, 16, 32), block_order=(1, 2, 0))
    g = zarr.open_group(zarr.storage.LocalStore(path), mode="w")
    z = g.create_array("t2m", shape=data.shape, chunks=chunks, dtype="float32", serializer=codec, compressors=None)
    z[:] = data
    write_meta(z, data)


def observe(reads, coords, grid, chunk_blocks, shape):
    """Blocks covered by reads (chunk, start, end); chunk ids are C order over the object grid."""
    seen = np.zeros(shape, bool)
    if len(reads) == 0:
        return seen
    starts, ends = reads[:, 1] // 64, reads[:, 2] // 64
    lens = ends - starts
    pos = np.repeat(starts - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(lens.sum())
    g = np.array(np.unravel_index(np.repeat(reads[:, 0], lens), grid)).T
    b = g * np.array(chunk_blocks) + coords[pos]
    seen[b[:, 0], b[:, 1], b[:, 2]] = True
    return seen


def per_object(x: np.ndarray, chunk: tuple) -> np.ndarray:
    """Max over each object, C order over the object grid."""
    n = [s // c for s, c in zip(x.shape, chunk)]
    return x.reshape(n[0], chunk[0], n[1], chunk[1], n[2], chunk[2]).max((1, 3, 5)).ravel()


class SummerField(Field):
    """Field with a climatology that follows the season: last year's same hour of day, +-7 days."""

    def __init__(self, target, aux, nt):
        super().__init__(target, aux, nt)
        clim = np.empty_like(self.ref)
        for k in range(DAY):
            clim[k::DAY] = ndimage.gaussian_filter1d(self.ref[k::DAY], 7, axis=0, mode="nearest")
        self.clim = clim
        self.anom = self.truth - self.clim


def null_scores(est, f):
    an = est - f.clim
    sh = np.roll(f.anom, 72, axis=0)
    return dict(acc_null=float(np.corrcoef(an.ravel(), sh.ravel())[0, 1]), hot_f1_null=hot_f1(an, sh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--chunk", default="64,128,256")
    args = ap.parse_args()
    chunk = tuple(int(c) for c in args.chunk.split(","))
    a = np.load(f"{HERE}/data/target_t2m_jja.npy").astype("float32")
    aux = np.load(f"{HERE}/data/aux_t2m_jja.npy").astype("float32")
    nt = a.shape[0] // OBJ_T * OBJ_T
    a, aux = a[:nt], aux[:nt]
    tag = "" if chunk == (64, 128, 256) else "_" + "x".join(map(str, chunk))
    store = f"{HERE}/stores/t2m_jja_120{tag}"
    if not os.path.exists(f"{store}/zarr.json"):
        write(store, a, chunk)
    f = SummerField(a, aux, nt)
    p = Planner(store)
    coords = p.block_coords()
    chunk_bytes = len(coords) * p.block_size
    grid = tuple(s // c for s, c in zip(a.shape, chunk))
    cblocks = tuple(c // BLOCK for c in chunk)
    n_obj = int(np.prod(grid))
    omax = per_object(a, chunk)
    # object anomaly: its hottest block's excess over the summer climatology
    oanom = per_object(f.anom, cblocks)
    topq = 1 - max(5, 0.05 * n_obj) / n_obj

    def roll(x):
        return np.roll(x.reshape(grid), SHIFT_OBJ, axis=0).ravel()
    file_mb = n_obj * chunk_bytes / 1e6
    out = open(args.out, "a")
    workloads = [("alert", None, np.array([K + 30, K + 35, K + 38]))]
    for seed in range(args.seeds):
        rng = np.random.default_rng(seed)
        workloads.append(("random", seed, np.quantile(a, rng.uniform(0.02, 0.98, args.n))))
        workloads.append(("tail", seed, np.quantile(a, rng.uniform(0.98, 0.99999, args.n))))
    for mode in ("0", "4000", "object"):
        for name, seed, T in workloads:
            t0 = time.time()
            R = np.zeros((len(T), *f.truth.shape), bool)
            objs = np.zeros((len(T), n_obj), bool)
            nbytes, nreq = [], []
            for i, t in enumerate(T):
                rd = p.reads(*p.gt(float(t)), 0 if mode in ("0", "object") else int(mode))
                if mode == "object":
                    rd = object_reads(rd, chunk_bytes)
                R[i] = observe(rd, coords, grid, cblocks, f.truth.shape)
                objs[i, np.unique(rd[:, 0])] = True
                nbytes.append(int((rd[:, 2] - rd[:, 1]).sum()))
                nreq.append(len(rd))
            row = dict(chunk=list(chunk), workload=name, seed=seed, mode=mode, queries=len(T), objects=n_obj,
                       file_mb=file_mb, read_equals_max_gt_T=float(np.mean([(o == (omax > t)).mean()
                                                                            for o, t in zip(objs, T)])),
                       mb_per_query=float(np.mean(nbytes) / 1e6), requests_per_query=float(np.mean(nreq)),
                       objects_read_frac=float(objs.mean()))
            if name == "alert":
                for t, o in zip(T, objs):
                    row[f"alert{t - K:.0f}_objects_true"] = int((omax > t).sum())
                    row[f"alert{t - K:.0f}_objects_read"] = int(o.sum())
                    row[f"alert{t - K:.0f}_object_f1"] = f1(o, omax > t)
            else:
                cnt = objs.sum(0) + 1e-6 * np.random.default_rng(1).random(n_obj)
                null_o = roll(omax)
                null_a = roll(oanom)
                row.update(obj_rho=float(stats.spearmanr(cnt, omax)[0]), obj_rho_null=float(stats.spearmanr(cnt, null_o)[0]),
                           obj_top_f1=top_f1(cnt, omax, topq), obj_top_f1_null=top_f1(cnt, null_o, topq),
                           obj_anom_rho=float(stats.spearmanr(cnt, oanom)[0]),
                           obj_anom_rho_null=float(stats.spearmanr(cnt, null_a)[0]))
                if R.reshape(len(R), -1).any(1).all() and not R.all():
                    est = attack(R, f)[0]
                    row.update(**scores(est, f), **null_scores(est, f))
            out.write(json.dumps(row) + "\n")
            out.flush()
            msg = (f"objects read {row['objects_read_frac']:.0%}")
            if name == "alert":
                msg += "; " + ", ".join(f"{t - K:.0f}C: read {row[f'alert{t - K:.0f}_objects_read']}/"
                                        f"{row[f'alert{t - K:.0f}_objects_true']} true, f1 "
                                        f"{row[f'alert{t - K:.0f}_object_f1']:.2f}" for t in T)
            else:
                msg += (f"; objects rho {row['obj_rho']:.2f} (null {row['obj_rho_null']:.2f}), top5 f1 "
                        f"{row['obj_top_f1']:.2f} (null {row['obj_top_f1_null']:.2f}), anomaly rho "
                        f"{row['obj_anom_rho']:.2f} (null {row['obj_anom_rho_null']:.2f})")
                if "hot_f1" in row:
                    msg += f"; blocks hot5% f1 {row['hot_f1']:.2f} (null {row['hot_f1_null']:.2f})"
            print(f"{mode} {name} {seed}: {row['mb_per_query']:.1f}/{file_mb:.1f} MB, {row['requests_per_query']:.0f} "
                  f"req; {msg} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
