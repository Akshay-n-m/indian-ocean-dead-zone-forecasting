"""Generate SYNTHETIC files with exactly the same structure as the Copernicus downloads.

Use this to test the whole pipeline in minutes before (or without) the real
download:   python data_pipeline/make_synthetic.py

The fields are physically *plausible* but invented: a west-coast-like shoreline,
a shelf, seasonal monsoon upwelling that lowers bottom oxygen from June to
October, a chlorophyll bloom before it, cooler upwelled SST, and a southward
coastal current. NEVER report results from synthetic data as real findings.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dzp import config as C  # noqa: E402

# Model depth levels (m) of the 0.25-deg global product down to ~222 m
LEVELS = np.array([0.51, 1.56, 2.67, 3.86, 5.14, 6.54, 8.09, 9.82, 11.77, 13.99,
                   16.53, 19.43, 22.76, 26.56, 30.87, 35.74, 41.18, 47.21, 53.85,
                   61.11, 69.02, 77.61, 86.93, 97.04, 108.03, 120.0, 133.08,
                   147.41, 163.16, 180.55, 199.79, 221.14], dtype=np.float32)


def coast_lon(lat):
    return 76.6 - (lat - 8.0) * 0.32          # ~76.6E at 8N -> ~72.8E at 20N


def bathymetry(lat2d, lon2d):
    """Depth (m) of the sea floor; NaN on land."""
    dist = coast_lon(lat2d) - lon2d          # degrees offshore (>0 = sea)
    shelf_w = 0.6 + (lat2d - 8.0) * 0.16     # shelf widens northwards
    depth = np.where(dist < shelf_w, 10 + 190 * dist / shelf_w,
                     200 + 2500 * (dist - shelf_w))
    return np.where(dist > 0.02, depth, np.nan).astype(np.float32)


def upwelling(doy, lat, year_amp):
    """0..1 seasonal upwelling/hypoxia index, earlier in the south."""
    peak = 235 + (lat - 8.0) * 2.0
    return year_amp * np.exp(-((doy - peak) / 38.0) ** 2)


def year_fields(year, lat, lon, rng, fine=False):
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    depth = bathymetry(lat2d, lon2d)
    ocean = ~np.isnan(depth)
    days = np.arange(np.datetime64(f"{year}-01-01"), np.datetime64(f"{year + 1}-01-01"))
    doy = (days - days.astype("datetime64[Y]")).astype(int) + 1
    amp = 0.7 + 0.5 * rng.random()                       # inter-annual (IOD-like) strength
    shelfness = np.clip(1 - np.nan_to_num(depth, nan=9999) / 250.0, 0, 1)
    D = doy[:, None, None].astype(np.float32)
    U = upwelling(D, lat2d[None], amp)                    # (T, H, W)
    noise = lambda s: rng.normal(0, s, U.shape).astype(np.float32)

    sst = 29.0 + 1.2 * np.sin(2 * np.pi * (D - 100) / 365) - 3.0 * upwelling(D + 8, lat2d[None], amp) * shelfness + noise(0.2)
    monsoon = np.exp(-((D - 200) / 50.0) ** 2)
    v = -0.35 * monsoon * (0.5 + shelfness) + noise(0.05)          # southward coastal current
    u = 0.05 * np.sin(2 * np.pi * D / 365) + noise(0.05)
    out = dict(depth=depth, ocean=ocean, days=days)
    if fine:
        out.update(thetao=np.where(ocean, sst, np.nan), uo=np.where(ocean, u, np.nan),
                   vo=np.where(ocean, v, np.nan))
        return out
    chl = 0.25 + 5.0 * upwelling(D + 20, lat2d[None], amp) * shelfness + np.abs(noise(0.1))
    o2_bottom = 190 - 175 * U * shelfness + noise(6.0)            # can go below 62.5
    # vertical profile: surface ~210, decaying towards the bottom value
    z = LEVELS[None, :, None, None]
    zfrac = np.clip(z / np.maximum(np.nan_to_num(depth, nan=1), 1)[None, None], 0, 1)
    o2 = 210 + (o2_bottom[:, None] - 210) * zfrac ** 1.5
    below = z > np.nan_to_num(depth, nan=-1)[None, None]
    o2 = np.where(below | ~ocean[None, None], np.nan, o2).astype(np.float32)
    chl3 = chl[:, None] * np.exp(-z / 40.0)
    chl3 = np.where(np.isnan(o2), np.nan, chl3).astype(np.float32)
    out.update(o2=o2, chl=chl3)
    return out


def main():
    import xarray as xr
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=C.YEARS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if C.REGION_KEY != "west":
        raise SystemExit("Synthetic test data only models the west coast; use REGION=west for the smoke test.")
    C.ensure_dirs()
    rng = np.random.default_rng(args.seed)
    R = C.REGION
    lat = np.arange(R["lat_min"], R["lat_max"] + 1e-6, 0.25, dtype=np.float32)
    lon = np.arange(R["lon_min"], R["lon_max"] + 1e-6, 0.25, dtype=np.float32)
    latf = np.arange(R["lat_min"], R["lat_max"] + 1e-6, 1 / 12, dtype=np.float32)
    lonf = np.arange(R["lon_min"], R["lon_max"] + 1e-6, 1 / 12, dtype=np.float32)
    for y in args.years:
        seed = int(rng.integers(1 << 31))
        f = year_fields(y, lat, lon, np.random.default_rng(seed))
        bgc = xr.Dataset(
            {"o2": (("time", "depth", "latitude", "longitude"), f["o2"], {"units": "mmol m-3"}),
             "chl": (("time", "depth", "latitude", "longitude"), f["chl"], {"units": "mg m-3"})},
            coords=dict(time=f["days"].astype("datetime64[ns]"), depth=LEVELS, latitude=lat, longitude=lon),
            attrs={"source": "SYNTHETIC test data - not real observations"})
        bgc.to_netcdf(C.RAW_DIR / f"bgc_{y}.nc")
        g = year_fields(y, latf, lonf, np.random.default_rng(seed), fine=True)
        phy = xr.Dataset(
            {k: (("time", "depth", "latitude", "longitude"), g[k][:, None]) for k in ("thetao", "uo", "vo")},
            coords=dict(time=g["days"].astype("datetime64[ns]"), depth=np.array([0.494], np.float32),
                        latitude=latf, longitude=lonf),
            attrs={"source": "SYNTHETIC test data - not real observations"})
        phy.to_netcdf(C.RAW_DIR / f"phy_{y}.nc")
        print(f"synthetic {y}: bgc {bgc['o2'].shape}, phy {phy['thetao'].shape}")
    (C.RAW_DIR / "SYNTHETIC_DATA_FLAG").write_text("Raw files in this folder are synthetic.\n")


if __name__ == "__main__":
    main()
