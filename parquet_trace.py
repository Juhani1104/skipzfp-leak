"""Feasibility probe: does an encrypted Parquet file still show which row groups a query reads?

usage: python parquet_trace.py WORKDIR

Writes one month of temperature as Parquet with modular encryption (footer and
column encrypted, AES-GCM, an in-memory KMS for the test), then runs threshold
filters x > T through pyarrow.dataset with the decryption keys, as a client with
the keys would. A logging filesystem records every byte range the reader asks
for, which is what the object store sees. Prints, per threshold, the row groups
whose bytes were read against the row groups whose stored min/max contain T.
"""

import base64
import datetime
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import pyarrow.parquet as pq
import pyarrow.parquet.encryption as pe

HERE = os.path.dirname(os.path.abspath(__file__))
LOG: list = []


class KMS(pe.KmsClient):
    """Test KMS: wraps keys with a fixed master key by XOR. Not secure; only for the probe."""

    def __init__(self, config):
        super().__init__()

    def wrap_key(self, key_bytes, master_key_identifier):
        return base64.b64encode(bytes(b ^ 0x5A for b in key_bytes))

    def unwrap_key(self, wrapped_key, master_key_identifier):
        return bytes(b ^ 0x5A for b in base64.b64decode(wrapped_key))


class LoggingFile:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.path = path

    def read(self, n=-1):
        pos = self.f.tell()
        b = self.f.read(n)
        LOG.append((pos, pos + len(b)))
        return b

    def seek(self, pos, whence=0):
        return self.f.seek(pos, whence)

    def tell(self):
        return self.f.tell()

    def close(self):
        self.f.close()

    @property
    def closed(self):
        return self.f.closed

    def readable(self):
        return True

    def seekable(self):
        return True

    def size(self):
        return os.path.getsize(self.path)


class Handler(pafs.FileSystemHandler):
    def __init__(self):
        self.local = pafs.LocalFileSystem()

    def get_type_name(self):
        return "logging"

    def get_file_info(self, paths):
        return self.local.get_file_info(paths)

    def get_file_info_selector(self, selector):
        return self.local.get_file_info(selector)

    def open_input_file(self, path):
        return pa.PythonFile(LoggingFile(path), mode="r")

    def open_input_stream(self, path):
        return pa.PythonFile(LoggingFile(path), mode="r")

    def __eq__(self, other):
        return isinstance(other, Handler)

    def __ne__(self, other):
        return not self == other

    def normalize_path(self, path):
        return path

    # writes are not needed
    def create_dir(self, *a): raise NotImplementedError
    def delete_dir(self, *a): raise NotImplementedError
    def delete_dir_contents(self, *a): raise NotImplementedError
    def delete_root_dir_contents(self, *a): raise NotImplementedError
    def delete_file(self, *a): raise NotImplementedError
    def move(self, *a): raise NotImplementedError
    def copy_file(self, *a): raise NotImplementedError
    def open_output_stream(self, *a): raise NotImplementedError
    def open_append_stream(self, *a): raise NotImplementedError


def main() -> None:
    work = sys.argv[1]
    os.makedirs(work, exist_ok=True)
    a = np.load(f"{HERE}/data/target_2023_07.npy").astype("float32")[:704]
    # one row per (y, x) grid cell and hour, sorted by time then space: row groups are time slices
    t, y, x = np.meshgrid(np.arange(a.shape[0]), np.arange(a.shape[1]), np.arange(a.shape[2]), indexing="ij")
    table = pa.table({"t": t.ravel().astype("int32"), "y": y.ravel().astype("int16"),
                      "x": x.ravel().astype("int16"), "t2m": a.ravel()})
    kms_conf = pe.KmsConnectionConfig()
    cf = pe.CryptoFactory(lambda c: KMS(c))
    enc = pe.EncryptionConfiguration(footer_key="fk", column_keys={"ck": ["t2m"]}, encryption_algorithm="AES_GCM_V1",
                                     cache_lifetime=datetime.timedelta(minutes=5), data_key_length_bits=128,
                                     plaintext_footer=False)
    props = cf.file_encryption_properties(kms_conf, enc)
    path = f"{work}/t2m_enc.parquet"
    pq.write_table(table, path, encryption_properties=props, row_group_size=32 * 1024,
                   write_statistics=True, compression="zstd")
    dec = pe.DecryptionConfiguration(cache_lifetime=datetime.timedelta(minutes=5))
    dprops = cf.file_decryption_properties(kms_conf, dec)
    meta = pq.ParquetFile(path, decryption_properties=dprops).metadata
    ci = meta.schema.names.index("t2m")
    rgs = [(meta.row_group(i).column(ci).statistics.min, meta.row_group(i).column(ci).statistics.max,
            meta.row_group(i).column(ci).data_page_offset, meta.row_group(i).column(ci).total_compressed_size)
           for i in range(meta.num_row_groups)]
    print(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB, {meta.num_row_groups} row groups, "
          f"magic {open(path, 'rb').read()[:4]!r}")
    fs = pafs.PyFileSystem(Handler())
    pdc = ds.ParquetDecryptionConfig(cf, kms_conf, dec)
    fso = ds.ParquetFragmentScanOptions(decryption_config=pdc)
    dset = ds.dataset(path, format=ds.ParquetFileFormat(default_fragment_scan_options=fso), filesystem=fs)
    q = np.quantile(a, [0.5, 0.9, 0.99, 0.999])
    for T in q:
        LOG.clear()
        n = dset.count_rows(filter=ds.field("t2m") > float(T))
        read = set()
        for s, e in LOG:
            for i, (_, _, off, size) in enumerate(rgs):
                if s < off + size and e > off:
                    read.add(i)
        maybe = {i for i, (lo, hi, _, _) in enumerate(rgs) if hi > T}
        print(f"T {T:.2f}: {n} rows; {len(LOG)} reads; t2m chunks read {len(read)}, "
              f"row groups with max > T {len(maybe)}, same set: {read == maybe}")


if __name__ == "__main__":
    main()
