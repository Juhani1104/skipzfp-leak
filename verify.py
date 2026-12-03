"""Independent checks of the experiments against the real SkipZFP reader.

usage: python verify.py [real|coords|bucket|control|ties|all]

real     SkipZFP's real query_gt, with every payload read logged, against the
         planner on the July store and both summer stores (34 time objects; 544
         tiles), gap 0 and 256 KB: same ranges byte for byte, and the store-side
         byte and request counts equal SkipZFP's own QueryResult counts.
coords   the map from storage position to (t, y, x) block that every attack
         uses: every block whose true values straddle T (min <= T < max) must
         be in the gap-0 read set. A wrong map fails this at once.
bucket   the bucketed zone map written into a copy of the July store, queried by
         the real, unchanged SkipZFP reader: counts equal the original store's,
         and reads equal the planner run on the in-memory coarsened map.
control  the summer attacks on read sets whose block positions are shuffled by
         one fixed permutation: the score must fall to the null, so the attack
         uses only what the reads say, never the truth.
ties     object and row-group "hottest 5%" F1 counts reads per object; many
         objects tie, so a single random tie-break would decide the F1.
         Here: the expected F1 over 500 random tie-breaks, and its range.
"""

import argparse
import asyncio
import os
import shutil
import sys
import tempfile

import numpy as np
import zarr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boundary import object_reads  # noqa: E402
from bucket import coarsen  # noqa: E402
from capture import LOG, LoggingStore  # noqa: E402
from leak import BLOCK, Field, attack, hot_f1, observe  # noqa: E402
from plan import Planner  # noqa: E402
from summer import OBJ_T, SummerField, per_object  # noqa: E402
from summer import observe as observe_grid  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.environ.get("VERIFY_SCRATCH", "/tmp/skipzfp-leak-verify")
STORES = {  # name: (store dir, data, object shape)
    "july": ("t2m_120", "target_2023_07", (64, 128, 256)),
    "summer_time": ("t2m_jja_120", "target_t2m_jja", (64, 128, 256)),
    "summer_tiles": ("t2m_jja_120_64x32x64", "target_t2m_jja", (64, 32, 64)),
}


def load(name):
    store, data, chunk = STORES[name]
    a = np.load(f"{HERE}/data/{data}.npy").astype("float32")
    a = a[: a.shape[0] // OBJ_T * OBJ_T]
    grid = tuple(s // c for s, c in zip(a.shape, chunk))
    return f"{HERE}/stores/{store}", a, chunk, grid


def real_reads(store_dir, t, gap, grid):
    from skipzfp import QueryOptions, query_gt

    g = zarr.open_group(LoggingStore(store_dir), mode="r")
    LOG.clear()
    r = query_gt(g["t2m"], float(t), options=QueryOptions(merge_gap_blocks=gap))
    rows = []
    for k, s, e in LOG:
        idx = tuple(int(i) for i in k.split("/c/")[1].split("/"))
        rows.append((int(np.ravel_multi_index(idx, grid)), s, e))
    return np.array(sorted(rows), np.int64).reshape(-1, 3), r


def check_real():
    print("== real SkipZFP query_gt vs planner")
    for name in STORES:
        store, a, chunk, grid = load(name)
        p = Planner(store)
        for q in (0.5, 0.99, 0.9999):
            t = float(np.quantile(a, q))
            for gap in (0, 4000):
                got, r = real_reads(store, t, gap, grid)
                want = p.reads(*p.gt(t), gap)
                want = want[np.lexsort((want[:, 1], want[:, 0]))]
                same = got.shape == want.shape and (got == want).all()
                nb = int((got[:, 2] - got[:, 1]).sum())
                ok_counts = nb == r.payload_bytes_read and len(got) == r.payload_requests
                print(f"{name} q{q} gap {gap}: {len(got)} reads, identical {same}, logger = QueryResult "
                      f"bytes/requests {ok_counts}, count {r.count} (exact {(a > t).sum()})", flush=True)
                assert same and ok_counts


def block_minmax(a):
    t, y, x = (s // BLOCK for s in a.shape)
    b = a.reshape(t, BLOCK, y, BLOCK, x, BLOCK)
    return b.min((1, 3, 5)), b.max((1, 3, 5))


def check_coords():
    print("== storage position -> block map")
    for name in STORES:
        store, a, chunk, grid = load(name)
        p = Planner(store)
        coords = p.block_coords()
        cb = tuple(c // BLOCK for c in chunk)
        bmin, bmax = block_minmax(a)
        for q in (0.1, 0.5, 0.9, 0.999):
            t = float(np.quantile(a, q))
            rd = p.reads(*p.gt(t), 0)
            if name == "july":
                R = observe(rd, coords, 16, bmin.shape)
            else:
                R = observe_grid(rd, coords, grid, cb, bmin.shape)
            straddle = (bmin <= t) & (bmax > t)
            missed = int((straddle & ~R).sum())
            extra = float((R & ~straddle).sum() / max(R.sum(), 1))
            print(f"{name} q{q}: straddling {straddle.sum()}, read {R.sum()}, straddling not read {missed}, "
                  f"read but not straddling {extra:.1%}", flush=True)
            assert missed == 0


def check_bucket():
    """Compare coarsened counts against the original store through the real reader."""
    print("== bucketed zone map in a real store, real reader")
    store, a, chunk, grid = load("july")
    aux = np.load(f"{HERE}/data/aux_2022_07.npy").astype("float32")
    span = float(aux.max() - aux.min())
    g0, g1 = float(np.float32(aux.min() - 0.2 * span)), float(np.float32(aux.max() + 0.2 * span))
    p = Planner(store)
    os.makedirs(SCRATCH, exist_ok=True)
    for B in (5, 51):
        # Rewrite only a private copy, even when checks share one scratch root.
        with tempfile.TemporaryDirectory(prefix=f"bucket_B{B}-", dir=SCRATCH) as scratch:
            dst = f"{scratch}/store"
            shutil.copytree(store, dst)
            coarse = coarsen(p.meta, p.lt.meta_size, p.lt.blocks_per_unit, g0, g1, B)
            meta_file = f"{dst}/t2m_meta/c/0/0/0/0"
            raw = np.fromfile(meta_file, np.uint8)
            assert raw.size == coarse.size, (raw.size, coarse.size)
            assert (raw == p.meta).all(), "plan_meta is not the stored map for a one-layer store"
            coarse.tofile(meta_file)
            q = Planner(dst)
            mem = Planner(store)
            mem.meta = coarse
            for qq in (0.05, 0.5, 0.95, 0.999):
                t = float(np.quantile(a, qq))
                got, r = real_reads(dst, t, 0, grid)
                _, r0 = real_reads(store, t, 0, grid)
                w = mem.reads(*mem.gt(t), 0)
                w = w[np.lexsort((w[:, 1], w[:, 0]))]
                same = got.shape == w.shape and (got == w).all()
                print(f"B {B} q{qq}: count coarse {r.count} = original {r0.count}: {r.count == r0.count}; reads = "
                      f"in-memory planner {same}; MB {r.payload_bytes_read / 1e6:.1f} vs {r0.payload_bytes_read / 1e6:.1f}",
                      flush=True)
                assert r.count == r0.count and same
                assert (q.reads(*q.gt(t), 0) == mem.reads(*mem.gt(t), 0)).all()


def check_control():
    print("== shuffled positions control (summer, gap 0, seed 0, 100 random thresholds)")
    aux = np.load(f"{HERE}/data/aux_t2m_jja.npy").astype("float32")
    for name in ("summer_time", "summer_tiles"):
        store, a, chunk, grid = load(name)
        f = SummerField(a, aux[: a.shape[0]], a.shape[0])
        p = Planner(store)
        coords = p.block_coords()
        cb = tuple(c // BLOCK for c in chunk)
        T = np.quantile(a, np.random.default_rng(0).uniform(0.02, 0.98, 100))
        R = np.stack([observe_grid(p.reads(*p.gt(float(t)), 0), coords, grid, cb, f.truth.shape) for t in T])
        perm = np.random.default_rng(7).permutation(R[0].size)
        Rp = R.reshape(len(R), -1)[:, perm].reshape(R.shape)
        sh = np.roll(f.anom, 72, axis=0)
        for label, X in (("real", R), ("shuffled", Rp)):
            est = attack(X, f)[0]
            an = est - f.clim
            print(f"{name} {label}: hot5% f1 {hot_f1(an, f.anom):.3f} (null {hot_f1(an, sh):.3f}), "
                  f"acc {np.corrcoef(an.ravel(), f.anom.ravel())[0, 1]:.3f}", flush=True)


def tie_f1(cnt, truth, topq, n=500, seed=0):
    """F1 of top (1 - topq) by cnt against truth's top, ties broken at random n times."""
    k = int(round((1 - topq) * len(cnt)))
    t = np.zeros(len(cnt), bool)
    t[np.argsort(-truth, kind="stable")[:k]] = True
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        o = np.lexsort((rng.random(len(cnt)), -cnt))[:k]
        p = np.zeros(len(cnt), bool)
        p[o] = True
        out.append(2 * (p & t).sum() / (2 * k))
    return np.mean(out), np.min(out), np.max(out)


def check_ties():
    print("== ties in per-object counts (expected F1 over 500 random tie-breaks)")
    for name in ("summer_time", "summer_tiles"):
        store, a, chunk, grid = load(name)
        p = Planner(store)
        n_obj = int(np.prod(grid))
        omax = per_object(a, chunk)
        topq = 1 - max(5, 0.05 * n_obj) / n_obj
        null = np.roll(omax.reshape(grid), 4, axis=0).ravel()
        for seed in range(3):
            rng = np.random.default_rng(seed)  # the draws of summer.py: random thresholds first, then tail
            rng.uniform(0.02, 0.98, 100)
            T = np.quantile(a, rng.uniform(0.98, 0.99999, 100))
            cnt = np.zeros(n_obj)
            for t in T:
                cnt[np.unique(object_reads(p.reads(*p.gt(float(t)), 0), 1)[:, 0])] += 1
            m, lo, hi = tie_f1(cnt, omax, topq)
            mn, lon, hin = tie_f1(cnt, null, topq)
            k = int(round((1 - topq) * n_obj))
            kth = np.sort(cnt)[::-1][k - 1]
            print(f"{name} tail seed {seed}: top-{k} objects F1 expected {m:.2f} ({lo:.2f}-{hi:.2f}), null {mn:.2f} "
                  f"({lon:.2f}-{hin:.2f}); objects tied at the cut (count {kth:.0f}): {(cnt == kth).sum()}", flush=True)
    # Parquet / DuckDB, time-sorted layout: 704 row groups (hours), max per row group
    from parquet_leak import rows_in_order

    a = np.load(f"{HERE}/data/target_2023_07.npy").astype("float32")[:704]
    for layout in ("time", "tiles"):
        _, rg_max = rows_in_order(a, layout)
        null = np.roll(rg_max, 288) if layout == "time" else np.roll(rg_max.reshape(-1, 11), 4, 1).ravel()
        for seed in range(3):
            T = np.quantile(a, np.random.default_rng(seed).uniform(0.98, 0.99999, 100))
            cnt = (rg_max[None, :] > T[:, None]).sum(0).astype(float)  # read set = max > T (verified 1.000)
            m, lo, hi = tie_f1(cnt, rg_max, 0.95)
            mn, lon, hin = tie_f1(cnt, null, 0.95)
            print(f"parquet {layout} seed {seed}: top 5% F1 expected {m:.2f} ({lo:.2f}-{hi:.2f}), "
                  f"null {mn:.2f} ({lon:.2f}-{hin:.2f})", flush=True)


if __name__ == "__main__":
    checks = dict(real=check_real, coords=check_coords, bucket=check_bucket, control=check_control, ties=check_ties)
    parser = argparse.ArgumentParser(description="Run independent SkipZFP experiment checks.")
    parser.add_argument("check", nargs="?", default="all", choices=(*checks, "all"))
    args = parser.parse_args()
    asyncio.set_event_loop(asyncio.new_event_loop())
    for name, fn in checks.items():
        if args.check in (name, "all"):
            fn()
