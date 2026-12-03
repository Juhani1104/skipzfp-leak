"""Leakage of encrypted Parquet under threshold filters, measured with pyarrow's real reader.

usage: python parquet_leak.py WORKDIR OUT.jsonl [--n 100] [--seeds 2]

The same month of temperature as the SkipZFP experiments is written as Parquet with
modular encryption (footer and data encrypted), in two common row orders, 704 row
groups of 32,768 rows each:

time   rows sorted by hour, then y, x: one row group per hour.
tiles  rows sorted by 16x32 spatial tile, then hour, then y, x: one row group per
       tile and 64 hours, like SkipZFP's objects.

A client with the keys runs count_rows(t2m > T) through pyarrow.dataset. pyarrow
skips row groups whose decrypted max is <= T, and a logging filesystem records the
byte ranges it reads, which is all the store sees (parquet_trace.py). A row group counts
as read when a range overlaps its t2m column chunk, so pyarrow's own coalescing of
nearby ranges is included.

Attack: a row group is read by x > T when its max is above T, so the number of
queries that read it ranks its max, warm end known. No auxiliary data, no
thresholds. Scored on the row groups' true max: Spearman rho, and F1 of finding the
hottest 5% of row groups. Row groups hold 32,768 values, so nearly every one has
a max above the 98th percentile; thresholds are drawn in the upper tail (98th to
99.999th percentile by default, "find the extreme heat"). The null scores the same ranking against the truth 12
days later (time) or about 11 days later (tiles: 4 windows of 64 h).
"""

import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pyarrow.parquet.encryption as pe
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parquet_trace  # noqa: E402
from variants import top_f1  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RG = 32 * 1024
TILE = (16, 32)


def rows_in_order(a: np.ndarray, layout: str) -> tuple[pa.Table, np.ndarray]:
    """The table in the layout's row order, and each row group's (index) key for scoring."""
    t, y, x = np.meshgrid(*(np.arange(s) for s in a.shape), indexing="ij")
    t, y, x, v = t.ravel(), y.ravel(), x.ravel(), a.ravel()
    if layout == "time":
        order = np.lexsort((x, y, t))
    else:
        tile = (y // TILE[0]) * (a.shape[2] // TILE[1]) + x // TILE[1]
        order = np.lexsort((x, y, t, tile))
    t, y, x, v = t[order], y[order], x[order], v[order]
    table = pa.table({"t": t.astype("int32"), "y": y.astype("int16"), "x": x.astype("int16"), "t2m": v})
    return table, v.reshape(-1, RG).max(1)


def write(table: pa.Table, path: str):
    kms = pe.KmsConnectionConfig()
    cf = pe.CryptoFactory(lambda c: parquet_trace.KMS(c))
    enc = pe.EncryptionConfiguration(footer_key="fk", column_keys={"ck": ["t2m"]},
                                     encryption_algorithm="AES_GCM_V1",
                                     cache_lifetime=datetime.timedelta(minutes=5),
                                     data_key_length_bits=128, plaintext_footer=False)
    pq.write_table(table, path, encryption_properties=cf.file_encryption_properties(kms, enc),
                   row_group_size=RG, write_statistics=True, compression="zstd")
    dec = pe.DecryptionConfiguration(cache_lifetime=datetime.timedelta(minutes=5))
    return cf, kms, dec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--qlo", type=float, default=0.98, help="thresholds are quantiles in [qlo, qhi]")
    ap.add_argument("--qhi", type=float, default=0.99999)
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    a = np.load(f"{HERE}/data/target_2023_07.npy").astype("float32")[:704]
    out = open(args.out, "a")
    for layout in ("time", "tiles"):
        table, rg_max = rows_in_order(a, layout)
        path = f"{args.work}/t2m_{layout}.parquet"
        cf, kms, dec = write(table, path)
        dprops = cf.file_decryption_properties(kms, dec)
        meta = pq.ParquetFile(path, decryption_properties=dprops).metadata
        ci = meta.schema.names.index("t2m")
        spans = np.array([(meta.row_group(i).column(ci).data_page_offset
                           if meta.row_group(i).column(ci).dictionary_page_offset is None
                           else min(meta.row_group(i).column(ci).dictionary_page_offset,
                                    meta.row_group(i).column(ci).data_page_offset),
                           meta.row_group(i).column(ci).total_compressed_size) for i in range(meta.num_row_groups)])
        stat_max = np.array([meta.row_group(i).column(ci).statistics.max for i in range(meta.num_row_groups)])
        assert np.allclose(stat_max, rg_max), "row group order differs from the scoring key"
        fso = ds.ParquetFragmentScanOptions(decryption_config=ds.ParquetDecryptionConfig(cf, kms, dec))
        dset = ds.dataset(path, format=ds.ParquetFileFormat(default_fragment_scan_options=fso),
                          filesystem=pafs.PyFileSystem(parquet_trace.Handler()))
        shift = 288 if layout == "time" else 4
        n_win = 11  # row groups per tile in the tiles layout
        for seed in range(args.seeds):
            t0 = time.time()
            T = np.quantile(a, np.random.default_rng(seed).uniform(args.qlo, args.qhi, args.n))
            R = np.zeros((args.n, len(spans)), bool)
            nbytes, nreq = [], []
            for i, thr in enumerate(T):
                parquet_trace.LOG.clear()
                dset.count_rows(filter=ds.field("t2m") > float(thr))
                for s, e in parquet_trace.LOG:
                    R[i] |= (s < spans[:, 0] + spans[:, 1]) & (e > spans[:, 0])
                nbytes.append(sum(e - s for s, e in parquet_trace.LOG))
                nreq.append(len(parquet_trace.LOG))
            exact = float(np.mean([(R[i] == (rg_max > T[i])).mean() for i in range(args.n)]))
            k = R.sum(0).astype(float)
            if layout == "time":
                null = np.roll(rg_max, shift)
            else:
                null = np.roll(rg_max.reshape(-1, n_win), shift, axis=1).ravel()
            row = dict(layout=layout, qlo=args.qlo, qhi=args.qhi, seed=seed, queries=args.n, row_groups=len(spans),
                       file_mb=os.path.getsize(path) / 1e6, mb_per_query=float(np.mean(nbytes)) / 1e6,
                       requests_per_query=float(np.mean(nreq)), read_frac=float(R.mean()),
                       read_equals_max_gt_T=exact,
                       rho=float(stats.spearmanr(k, rg_max)[0]), rho_null=float(stats.spearmanr(k, null)[0]),
                       top_f1=top_f1(k + 1e-6 * np.random.default_rng(1).random(len(k)), rg_max),
                       top_f1_null=top_f1(k + 1e-6 * np.random.default_rng(1).random(len(k)), null))
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{layout} seed {seed}: {row['file_mb']:.1f} MB file, {row['mb_per_query']:.1f} MB and "
                  f"{row['requests_per_query']:.0f} reads per query; read set = max>T for {exact:.3f} of row groups; "
                  f"rho {row['rho']:.3f} (null {row['rho_null']:.3f}), top5% f1 {row['top_f1']:.2f} "
                  f"(null {row['top_f1_null']:.2f}) ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
