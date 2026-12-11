"""BIG DATA stage: out-of-core processing of the raw NetCDF archive with Dask.

What it does (all lazily, chunked over time, executed in parallel by Dask):
  1. Opens 10 years of 4-D oxygen/chlorophyll + surface physics as one dataset.
  2. Extracts BOTTOM oxygen (deepest valid level of every water column).
  3. Regrids 1/12-deg SST and currents onto the 0.25-deg biogeochemistry grid.
  4. Analytics: day-of-year climatology + anomalies, daily hypoxic area on the
     shelf, yearly hypoxia statistics, monthly shelf means, and lagged
     correlations showing which signals LEAD hypoxia (the basis for forecasting).
  5. Writes compact model-ready arrays for the ML stage and a raw binary grid
     for the C++/OpenMP and CUDA stages.

Outputs:
  $DZP_DATA/processed/grids.npz         gridded daily fields (T, H, W)
  $DZP_DATA/processed/dataset.npz       shelf-node features for the ST-GCN
  $DZP_DATA/processed/grid_raw.bin      binary input for cpp/preprocess_omp
  $DZP_DATA/processed/o2_bottom_climatology.nc
  results/hypoxic_area_daily.csv, hypoxia_yearly_stats.csv,
  results/shelf_monthly_means.csv, lag_correlation.csv, bigdata_timing.json
"""
import json
import sys
import time
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN land columns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dzp import config as C  # noqa: E402


def open_raw(chunk_days=64):
    import xarray as xr
    bgc_files = sorted(C.RAW_DIR.glob("bgc_*.nc"))
    phy_files = sorted(C.RAW_DIR.glob("phy_*.nc"))
    if not bgc_files or not phy_files:
        sys.exit(f"No raw files in {C.RAW_DIR}. Run data_pipeline/download.py "
                 f"(or make_synthetic.py) first.")
    kw = dict(combine="by_coords", chunks={"time": chunk_days}, parallel=True,
              data_vars="minimal", coords="minimal", compat="override")
    bgc = xr.open_mfdataset(bgc_files, **kw)
    phy = xr.open_mfdataset(phy_files, **kw)
    for name in ("bgc", "phy"):
        ds = bgc if name == "bgc" else phy
        ds = ds.assign_coords(time=ds["time"].dt.floor("D"))
        ds = ds.isel(time=np.nonzero(~ds.get_index("time").duplicated())[0]).sortby("time")
        if name == "bgc":
            bgc = ds
        else:
            phy = ds
    return bgc, phy


def bottom_layer(o2):
    """Lazy bottom-oxygen field + static bathymetry information."""
    import xarray as xr
    valid = o2.isel(time=0).notnull().compute()
    nlev = valid.sum("depth")                                  # levels in each column
    bottom_idx = nlev - 1
    level = xr.DataArray(np.arange(o2.sizes["depth"]), dims="depth")
    o2_bottom = o2.where(level == bottom_idx).max("depth")      # lazy, chunked
    depths = o2["depth"].values
    bd = np.where(nlev.values > 0, depths[np.clip(bottom_idx.values, 0, None)], np.nan)
    bottom_depth = xr.DataArray(bd.astype(np.float32), dims=("latitude", "longitude"),
                                coords={"latitude": o2.latitude, "longitude": o2.longitude})
    return o2_bottom, bottom_depth, nlev.values > 0


def regrid_physics(phy, bgc):
    phy = phy[C.PHY_VARS]
    if "depth" in phy.dims:
        phy = phy.isel(depth=0, drop=True)
    tgt = dict(latitude=bgc.latitude, longitude=bgc.longitude)
    lin = phy.interp(**tgt, method="linear")
    near = phy.interp(**tgt, method="nearest")
    return lin.fillna(near)


def cell_area_km2(lat, dlat=0.25, dlon=0.25):
    return (111.32 * dlat) * (111.32 * dlon * np.cos(np.deg2rad(lat)))


def main():
    import dask
    import pandas as pd
    import xarray as xr

    C.ensure_dirs()
    synthetic = (C.RAW_DIR / "SYNTHETIC_DATA_FLAG").exists()
    t_start = time.perf_counter()
    timings = {}

    bgc, phy = open_raw()
    print(f"BGC {dict(bgc.sizes)}  PHY {dict(phy.sizes)}  "
          f"raw on disk: {sum(f.stat().st_size for f in C.RAW_DIR.glob('*.nc')) / 1e9:.2f} GB")

    t0 = time.perf_counter()
    o2_bottom, bottom_depth, ocean = bottom_layer(bgc["o2"])
    chl = bgc["chl"].isel(depth=0, drop=True)
    phy_on = regrid_physics(phy, bgc)
    bgc_t, phy_t = xr.align(o2_bottom, phy_on, join="inner")
    o2_bottom, phy_on = bgc_t, phy_t
    chl = chl.sel(time=o2_bottom.time)

    ocean_da = xr.DataArray(ocean, dims=("latitude", "longitude"))
    shelf = ocean & (bottom_depth.values < C.SHELF_MAX_DEPTH)
    shelf_da = xr.DataArray(shelf, dims=("latitude", "longitude"))
    print(f"ocean cells: {ocean.sum()}, shelf cells (<{C.SHELF_MAX_DEPTH:.0f} m): {shelf.sum()}")

    # fill coastal gaps in regridded physics with the daily ocean mean
    phy_on = phy_on.where(ocean_da)
    phy_on = phy_on.fillna(phy_on.mean(("latitude", "longitude"))).where(ocean_da)

    # ---- analytics (lazy graph, computed together) --------------------------
    clim = o2_bottom.groupby("time.dayofyear").mean("time")
    anom = o2_bottom.groupby("time.dayofyear") - clim
    area = xr.DataArray(cell_area_km2(o2_bottom.latitude.values)[:, None]
                        * np.ones(o2_bottom.sizes["longitude"]),
                        dims=("latitude", "longitude"))
    hypoxic = (o2_bottom < C.HYPOXIA_THRESHOLD) & shelf_da
    hyp_area = (hypoxic * area).sum(("latitude", "longitude"))
    shelf_mean_o2 = o2_bottom.where(shelf_da).mean(("latitude", "longitude"))
    shelf_sst = phy_on["thetao"].where(shelf_da).mean(("latitude", "longitude"))
    shelf_chl = chl.where(shelf_da).mean(("latitude", "longitude"))
    shelf_v = phy_on["vo"].where(shelf_da).mean(("latitude", "longitude"))
    shelf_anom = anom.where(shelf_da).mean(("latitude", "longitude"))
    timings["graph_build_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    (clim_v, hyp_area_v, o2m, sstm, chlm, vm, anomm,
     o2b_np, chl_np, sst_np, u_np, v_np) = dask.compute(
        clim, hyp_area, shelf_mean_o2, shelf_sst, shelf_chl, shelf_v, shelf_anom,
        o2_bottom, chl, phy_on["thetao"], phy_on["uo"], phy_on["vo"])
    timings["dask_compute_s"] = time.perf_counter() - t0
    timings["dask_chunks"] = str(o2_bottom.chunks[0][:3]) + "..."
    print(f"dask compute: {timings['dask_compute_s']:.1f} s")

    times = pd.to_datetime(o2_bottom.time.values)
    clim_v.to_netcdf(C.PROC_DIR / "o2_bottom_climatology.nc")

    # ---- analytics outputs -----------------------------------------------------
    daily = pd.DataFrame({"date": times, "hypoxic_area_km2": hyp_area_v.values,
                          "shelf_mean_bottom_o2": o2m.values, "shelf_sst": sstm.values,
                          "shelf_chl": chlm.values, "shelf_v": vm.values,
                          "shelf_o2_anomaly": anomm.values})
    daily.to_csv(C.RESULTS_DIR / "hypoxic_area_daily.csv", index=False)

    rows = []
    for y, g in daily.groupby(daily.date.dt.year):
        a = g.hypoxic_area_km2.values
        onset = g.date[a > 0.1 * a.max()].min() if a.max() > 0 else pd.NaT
        rows.append(dict(year=y, max_area_km2=a.max(), mean_area_km2=a.mean(),
                         days_with_hypoxia=int((a > 0).sum()),
                         peak_date=g.date.iloc[int(a.argmax())].date(),
                         onset_date=onset.date() if pd.notna(onset) else None,
                         min_shelf_o2=g.shelf_mean_bottom_o2.min()))
    pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "hypoxia_yearly_stats.csv", index=False)

    monthly = daily.set_index("date")[["hypoxic_area_km2", "shelf_mean_bottom_o2",
                                       "shelf_sst", "shelf_chl"]].resample("MS").mean()
    monthly.to_csv(C.RESULTS_DIR / "shelf_monthly_means.csv")

    # which signals lead hypoxia? corr(driver(t), hypoxic_area(t + lag))
    lags = np.arange(0, 41)
    lc = {"lag_days": lags}
    for name in ("shelf_sst", "shelf_chl", "shelf_v", "shelf_mean_bottom_o2"):
        x = daily[name].values
        yv = daily.hypoxic_area_km2.values
        lc[name] = [np.corrcoef(x[:len(x) - L], yv[L:])[0, 1] if np.std(yv[L:]) > 0 else np.nan
                    for L in lags]
    pd.DataFrame(lc).to_csv(C.RESULTS_DIR / "lag_correlation.csv", index=False)

    # ---- model-ready arrays ------------------------------------------------------
    lat = o2_bottom.latitude.values.astype(np.float32)
    lon = o2_bottom.longitude.values.astype(np.float32)
    f32 = lambda a: np.asarray(a.values if hasattr(a, "values") else a, dtype=np.float32)
    o2b, chl_g, sst_g, u_g, v_g = map(f32, (o2b_np, chl_np, sst_np, u_np, v_np))
    day_index = times.values.astype("datetime64[D]").astype(np.int64)
    np.savez_compressed(C.PROC_DIR / "grids.npz", o2_bottom=o2b, chl=chl_g, sst=sst_g,
                        u=u_g, v=v_g, depth=bottom_depth.values.astype(np.float32),
                        ocean=ocean, shelf=shelf, lat=lat, lon=lon, days=day_index)

    rr, cc = np.nonzero(shelf)
    np.savez_compressed(
        C.PROC_DIR / "dataset.npz",
        o2=o2b[:, rr, cc], chl=chl_g[:, rr, cc], sst=sst_g[:, rr, cc],
        u=u_g[:, rr, cc], v=v_g[:, rr, cc], depth=bottom_depth.values[rr, cc].astype(np.float32),
        rows=rr, cols=cc, lat=lat[rr], lon=lon[cc], days=day_index,
        grid_shape=np.array([len(lat), len(lon)]), synthetic=synthetic)

    # binary for C++ / CUDA: int32 T,H,W ; float32 chl,sst,o2 (T,H,W) ; depth (H,W) ; u,v (T,H,W)
    T, H, W = o2b.shape
    depth_ocean = np.where(ocean, np.nan_to_num(bottom_depth.values, nan=0), np.nan).astype(np.float32)
    with open(C.PROC_DIR / "grid_raw.bin", "wb") as fh:
        np.array([T, H, W], dtype=np.int32).tofile(fh)
        for arr in (chl_g, sst_g, o2b):
            arr.astype(np.float32).tofile(fh)
        depth_ocean.tofile(fh)
        u_g.tofile(fh)
        v_g.tofile(fh)

    timings["total_s"] = time.perf_counter() - t_start
    timings.update(days=int(T), grid=[int(H), int(W)], shelf_nodes=int(shelf.sum()),
                   ocean_cells=int(ocean.sum()), synthetic=bool(synthetic))
    (C.RESULTS_DIR / "bigdata_timing.json").write_text(json.dumps(timings, indent=2))
    print(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
