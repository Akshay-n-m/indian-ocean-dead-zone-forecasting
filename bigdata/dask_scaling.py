"""BIG DATA scaling benchmark: how does Dask throughput change with workers and chunk size?

Workload (the heaviest part of the big-data stage, on the full 4-D raw archive):
  bottom-oxygen extraction over all depth levels -> day-of-year climatology ->
  anomalies -> daily hypoxic-area time series.

Three configurations are compared:
  netcdf + threads    - shared memory, but NetCDF/HDF5 reads are serialised by a global lock
  netcdf + processes  - parallel reads, but every result is pickled between processes
  zarr + threads      - archive converted once to Zarr (chunked, lock-free reads):
                        the standard "analysis-ready" big-data layout

Writes results/dask_scaling.csv: scheduler, workers, chunk_days, seconds, GB_read, GB_per_s, speedup
"""
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dzp import config as C  # noqa: E402
from bigdata.build_features import open_raw, bottom_layer  # noqa: E402


ZARR = C.PROC_DIR / "bgc_o2.zarr"


def to_zarr():
    """Convert the 4-D oxygen archive to Zarr once (chunked by 128 days)."""
    import xarray as xr  # noqa: F401
    bgc, _ = open_raw(chunk_days=128)
    ds = bgc[["o2"]].chunk({"time": 128})          # Zarr needs uniform chunks
    for v in ds.variables:
        ds[v].encoding.clear()
    t0 = time.perf_counter()
    ds.to_zarr(ZARR, mode="w")
    dt = time.perf_counter() - t0
    print(f"converted to Zarr in {dt:.1f} s -> {ZARR}")
    return dt


def open_o2(fmt, chunk_days):
    import xarray as xr
    if fmt == "zarr":
        return xr.open_zarr(ZARR, chunks={"time": chunk_days})["o2"]
    bgc, _ = open_raw(chunk_days=chunk_days)
    return bgc["o2"]


def workload(chunk_days, fmt="netcdf"):
    o2 = open_o2(fmt, chunk_days)
    o2b, bottom_depth, ocean = bottom_layer(o2)
    clim = o2b.groupby("time.dayofyear").mean("time")
    anom = (o2b.groupby("time.dayofyear") - clim)
    hyp = (o2b < C.HYPOXIA_THRESHOLD).sum(("latitude", "longitude"))
    nbytes = o2.nbytes
    return [clim, anom.std("time"), hyp], nbytes


def main():
    import dask
    import pandas as pd
    C.ensure_dirs()
    ncpu = os.cpu_count() or 4
    workers = [w for w in (1, 2, 4, 8, 12, 16, 24, 32) if w <= ncpu]
    chunks = [32, 128, 365]
    if C.QUICK:
        workers = [w for w in workers if w in (1, 4, ncpu)] or [1]
        chunks = [128]
    rows = []
    try:
        import zarr  # noqa: F401
        conv = to_zarr()
        configs = [("netcdf", "threads"), ("netcdf", "processes"), ("zarr", "threads")]
    except ImportError:
        print("zarr not installed (pip install zarr) - skipping the Zarr comparison")
        conv, configs = None, [("netcdf", "threads"), ("netcdf", "processes")]
    for fmt, sched in configs:
        objs, _ = workload(128, fmt)           # warm-up: equal OS file-cache state
        with dask.config.set(scheduler="threads", num_workers=ncpu):
            dask.compute(*objs)
        for ch in chunks:
            for w in workers if ch == 128 else [max(workers)]:
                objs, nbytes = workload(ch, fmt)
                with dask.config.set(scheduler=sched, num_workers=w):
                    t0 = time.perf_counter()
                    dask.compute(*objs)
                    dt = time.perf_counter() - t0
                rows.append(dict(format=fmt, scheduler=sched, workers=w, chunk_days=ch, seconds=dt,
                                 GB_read=nbytes / 1e9, GB_per_s=nbytes / 1e9 / dt,
                                 zarr_conversion_s=conv))
                print(f"{fmt:>6} {sched:>9} workers={w:>2} chunk={ch:>3} days: {dt:6.2f} s  ({nbytes / 1e9 / dt:.2f} GB/s)")
    df = pd.DataFrame(rows)
    base = df[(df.format == "netcdf") & (df.scheduler == "threads") & (df.chunk_days == 128) & (df.workers == 1)].seconds
    df["speedup"] = base.iloc[0] / df.seconds if len(base) else float("nan")
    df.to_csv(C.RESULTS_DIR / "dask_scaling.csv", index=False)


if __name__ == "__main__":
    main()
