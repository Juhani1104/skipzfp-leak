"""Fetch a whole summer (June to August) of ERA5 2 m temperature, same region as fetch_july.py.

usage: python fetch_summer.py DATA_DIR

Writes target_t2m_jja.npy (2023) and aux_t2m_jja.npy (2022), 92 days of hourly
steps each (2208 x 128 x 256 float32), for the many-objects experiment (summer.py).
Months are fetched one at a time and cached, so a stalled run can be restarted.
"""

import os
import sys
from pathlib import Path

import dask
import numpy as np
import xarray as xr

SRC = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LAT = slice(73, 201)
LON = np.r_[1400:1440, 0:216]
DAYS = {6: 30, 7: 31, 8: 31}
dask.config.set(scheduler="threads", num_workers=16)

out = sys.argv[1]
Path(out).mkdir(parents=True, exist_ok=True)
ds = xr.open_zarr(SRC, storage_options={"token": "anon"}, chunks={"time": 24})

for year, role in ((2023, "target"), (2022, "aux")):
    parts = []
    for month, nd in DAYS.items():
        path = f"{out}/part_{role}_{year}_{month:02d}.npy"
        if not os.path.exists(path):
            days = []
            for d in range(1, nd + 1):
                x = ds["2m_temperature"].sel(time=slice(f"{year}-{month:02d}-{d:02d}T00",
                                                        f"{year}-{month:02d}-{d:02d}T23"))
                days.append(x.isel(latitude=LAT, longitude=LON).data.compute())
                if d % 10 == 0:
                    print(f"  {year}-{month:02d} day {d}", flush=True)
            np.save(path, np.concatenate(days).astype("float32"))
        parts.append(np.load(path))
    arr = np.concatenate(parts)
    np.save(f"{out}/{role}_t2m_jja.npy", arr)
    print(role, arr.shape, float(arr.min()), float(arr.max()), int(np.isnan(arr).sum()), flush=True)
