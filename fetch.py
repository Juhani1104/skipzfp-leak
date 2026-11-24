"""Fetch ERA5 2 m temperature over Europe (same 128x256 region as SkipZFP's fetch_era5.py)."""
import sys, numpy as np, xarray as xr, dask
SRC = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LAT = slice(73, 201); LON = np.r_[1400:1440, 0:216]
dask.config.set(scheduler="threads", num_workers=16)
ds = xr.open_zarr(SRC, storage_options={"token": "anon"}, chunks={"time": 24})
for name, a, b in [("target_2023_07", "2023-07-01T00", "2023-07-30T23"), ("aux_2022_07", "2022-07-01T00", "2022-07-30T23")]:
    x = ds["2m_temperature"].sel(time=slice(a, b)).isel(latitude=LAT, longitude=LON)
    arr = x.data.compute().astype("float32")
    np.save(f"{sys.argv[1]}/{name}.npy", arr); print(name, arr.shape, float(np.nanmin(arr)), float(np.nanmax(arr)), flush=True)
