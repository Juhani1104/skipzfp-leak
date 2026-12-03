"""The Parquet experiment again with DuckDB's own reader and its own Parquet encryption.

usage: python parquet_duckdb.py WORKDIR OUT.jsonl [--n 100] [--seeds 3]

parquet_leak.py used pyarrow. Here DuckDB writes the same table (same two row orders,
32,768 rows per row group) with its Parquet encryption (footer and columns
encrypted with one key, file magic PARE), and a client with the key runs
SELECT count(*) ... WHERE t2m > T over HTTP (httpfs), from a local server that
answers range requests like an object store and logs each one: exactly what the
store sees. DuckDB's HTTP metadata and file caches are turned off so that every
query reaches the server.

DuckDB cannot print the encrypted file's metadata, so each row group's byte span
is found by calibration: a query reading only row group i (WHERE rg = i, on an
extra row-group column) shows its ranges. The ranges every query reads (the
footer) are left out. Attack and scores are those of parquet_leak.py.
"""

import argparse
import json
import os
import sys
import time

import duckdb
import http.server
import threading
import numpy as np
import pyarrow as pa
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parquet_leak import RG, rows_in_order  # noqa: E402
from variants import top_f1  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LOG: list = []
KEY = "0123456789112345"  # test key, 128-bit


class RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves files from ROOT with HTTP range requests, like an object store, and logs each GET's range."""

    root = ""

    def _file(self):
        path = os.path.join(self.root, os.path.basename(self.path.split("?")[0]))
        return path if os.path.isfile(path) else None

    def do_HEAD(self):
        path = self._file()
        if path is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(os.path.getsize(path)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()

    def do_GET(self):
        path = self._file()
        if path is None:
            self.send_error(404)
            return
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        if rng:
            a, b = rng.split("=")[1].split("-")
            s, e = int(a), min(int(b) + 1 if b else size, size)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {s}-{e - 1}/{size}")
        else:
            s, e = 0, size
            self.send_response(200)
        LOG.append((s, e))
        self.send_header("Content-Length", str(e - s))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(s)
            self.wfile.write(f.read(e - s))

    def log_message(self, *a):
        pass


def serve(root: str) -> str:
    RangeHandler.root = root
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def ranges(con, sql: str) -> list:
    LOG.clear()
    con.sql(sql).fetchall()
    return list(LOG)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--qlo", type=float, default=0.98)
    ap.add_argument("--qhi", type=float, default=0.99999)
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    a = np.load(f"{HERE}/data/target_2023_07.npy").astype("float32")[:704]
    con = duckdb.connect()
    base = serve(os.path.abspath(args.work))
    con.sql("LOAD httpfs")
    # every query must reach the server, as it would with a fresh client
    for opt in ("enable_http_metadata_cache", "enable_external_file_cache"):
        try:
            con.sql(f"SET {opt} = false")
        except duckdb.Error:
            pass
    con.sql(f"PRAGMA add_parquet_key('k', '{KEY}')")
    out = open(args.out, "a")
    for layout in ("time", "tiles"):
        table, rg_max = rows_in_order(a, layout)
        n_rg = len(rg_max)
        table = table.append_column("rg", pa.array(np.repeat(np.arange(n_rg), RG).astype("int32")))
        path = os.path.abspath(f"{args.work}/t2m_{layout}_duck.parquet")
        con.register("tbl", table)
        con.sql(f"COPY (SELECT * FROM tbl) TO '{path}' (FORMAT parquet, ROW_GROUP_SIZE {RG}, "
                f"ENCRYPTION_CONFIG {{footer_key: 'k'}})")
        con.unregister("tbl")
        assert open(path, "rb").read(4) == b"PARE"
        src = f"read_parquet('{base}/{os.path.basename(path)}', encryption_config={{footer_key: 'k'}})"
        n_check = con.sql(f"SELECT count(*), count(DISTINCT rg) FROM {src}").fetchall()[0]
        assert n_check == (n_rg * RG, n_rg), n_check
        footer = set(ranges(con, f"SELECT count(*) FROM {src} WHERE t2m > 1e9"))
        spans = []
        for i in range(n_rg):
            rr = [r for r in ranges(con, f"SELECT sum(t2m) FROM {src} WHERE rg = {i}") if r not in footer]
            spans.append((min(s for s, _ in rr), max(e for _, e in rr)))
        spans = np.array(spans)
        assert (spans[1:, 0] >= spans[:-1, 1]).all(), "row group spans overlap or are out of order"
        shift = 288 if layout == "time" else 4
        for seed in range(args.seeds):
            t0 = time.time()
            T = np.quantile(a, np.random.default_rng(seed).uniform(args.qlo, args.qhi, args.n))
            R = np.zeros((args.n, n_rg), bool)
            nbytes, nreq = [], []
            for i, thr in enumerate(T):
                rr = [r for r in ranges(con, f"SELECT count(*) FROM {src} WHERE t2m > {float(thr)!r}") if r not in footer]
                for s, e in rr:
                    R[i] |= (s < spans[:, 1]) & (e > spans[:, 0])
                nbytes.append(sum(e - s for s, e in rr))
                nreq.append(len(rr))
            exact = float(np.mean([(R[i] == (rg_max > T[i])).mean() for i in range(args.n)]))
            k = R.sum(0).astype(float)
            null = np.roll(rg_max, shift) if layout == "time" else np.roll(rg_max.reshape(-1, 11), shift, 1).ravel()
            jit = 1e-6 * np.random.default_rng(1).random(len(k))
            row = dict(engine="duckdb", layout=layout, qlo=args.qlo, qhi=args.qhi, seed=seed, queries=args.n,
                       row_groups=n_rg, file_mb=os.path.getsize(path) / 1e6,
                       mb_per_query=float(np.mean(nbytes)) / 1e6, requests_per_query=float(np.mean(nreq)),
                       read_frac=float(R.mean()), read_equals_max_gt_T=exact,
                       rho=float(stats.spearmanr(k, rg_max)[0]), rho_null=float(stats.spearmanr(k, null)[0]),
                       top_f1=top_f1(k + jit, rg_max), top_f1_null=top_f1(k + jit, null))
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"duckdb {layout} seed {seed}: {row['file_mb']:.1f} MB file, {row['mb_per_query']:.1f} MB and "
                  f"{row['requests_per_query']:.0f} reads per query; read set = max>T for {exact:.3f}; rho "
                  f"{row['rho']:.3f} (null {row['rho_null']:.3f}), top5% f1 {row['top_f1']:.2f} "
                  f"(null {row['top_f1_null']:.2f}) ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
