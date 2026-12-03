"""Fetch more ERA5 months over the same 128x256 European region as fetch_july.py.

usage: python fetch_months.py DATA_DIR

Writes, for the target year 2023 and the auxiliary year 2022:
  t2m_01   2 m temperature, January (winter)
  ws_07    10 m wind speed, July, from the u and v components in float64
  tp_07    total precipitation, July
Each file is 720 hourly steps (30 days) as float32.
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
dask.config.set(scheduler="threads", num_workers=16)

out = sys.argv[1]
Path(out).mkdir(parents=True, exist_ok=True)
ds = xr.open_zarr(SRC, storage_options={"token": "anon"}, chunks={"time": 24})


def cut(var: str, year: int, month: int) -> np.ndarray:
    """30 days, read one day at a time so progress shows and a stall is visible."""
    days = []
    for d in range(1, 31):
        a = f"{year}-{month:02d}-{d:02d}T00"
        b = f"{year}-{month:02d}-{d:02d}T23"
        x = ds[var].sel(time=slice(a, b)).isel(latitude=LAT, longitude=LON)
        days.append(x.data.compute())
        if d % 10 == 0:
            print(f"  {var} {year}-{month:02d} day {d}", flush=True)
    return np.concatenate(days)


for year, role in ((2023, "target"), (2022, "aux")):
    jobs = {
        "t2m_01": lambda: cut("2m_temperature", year, 1),
        "ws_07": lambda: np.hypot(
            cut("10m_u_component_of_wind", year, 7).astype("float64"),
            cut("10m_v_component_of_wind", year, 7).astype("float64"),
        ),
        "tp_07": lambda: cut("total_precipitation", year, 7),
    }
    for name, fn in jobs.items():
        path = f"{out}/{role}_{name}.npy"
        if os.path.exists(path):
            continue
        arr = fn().astype("float32")
        np.save(path, arr)
        print(name, role, arr.shape, float(np.nanmin(arr)), float(np.nanmax(arr)),
              int(np.isnan(arr).sum()), flush=True)
