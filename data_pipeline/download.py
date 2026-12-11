"""Download Copernicus Marine data for the eastern Arabian Sea, one file per year.

Before running:   copernicusmarine login      (free account, one-time)

Files written to $DZP_DATA/raw/:
  bgc_<year>.nc   o2 + chl, 0-230 m, daily, 0.25 deg   (target + chlorophyll)
  phy_<year>.nc   thetao, uo, vo at the surface, daily, 1/12 deg  (SST + currents)

The multi-year ("my") reanalysis ends a few years before today; later years are
in the interim ("myint") product. For each year we try the datasets in order and
keep the first file that covers the whole year. Re-running skips finished years.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dzp import config as C  # noqa: E402


def covers_year(path, year):
    try:
        import xarray as xr
        with xr.open_dataset(path) as ds:
            t = ds["time"].values
            return len(t) >= 360 and str(t[0])[:4] == str(year) and str(t[-1])[:4] == str(year)
    except Exception:
        return False


def fetch(kind, year, datasets, variables, depth_range):
    import copernicusmarine as cm
    out = C.RAW_DIR / f"{kind}_{year}.nc"
    if out.exists() and covers_year(out, year):
        print(f"[skip] {out.name} already complete")
        return True
    for ds_id in datasets:
        if out.exists():
            out.unlink()
        print(f"[get ] {kind} {year} from {ds_id} ...", flush=True)
        t0 = time.perf_counter()
        try:
            cm.subset(
                dataset_id=ds_id,
                variables=variables,
                minimum_longitude=C.REGION["lon_min"],
                maximum_longitude=C.REGION["lon_max"],
                minimum_latitude=C.REGION["lat_min"],
                maximum_latitude=C.REGION["lat_max"],
                minimum_depth=depth_range[0],
                maximum_depth=depth_range[1],
                start_datetime=f"{year}-01-01T00:00:00",
                end_datetime=f"{year}-12-31T23:59:59",
                output_directory=str(C.RAW_DIR),
                output_filename=out.name,
            )
        except Exception as e:  # dataset may not cover this year
            print(f"       failed: {type(e).__name__}: {str(e)[:200]}")
            continue
        if out.exists() and covers_year(out, year):
            mb = out.stat().st_size / 1e6
            print(f"       ok: {mb:.0f} MB in {time.perf_counter() - t0:.0f} s")
            return True
        print("       file incomplete for this year, trying next dataset")
    print(f"[FAIL] could not download {kind} {year}. Check the dataset IDs in "
          f"dzp/config.py against https://data.marine.copernicus.eu")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*", default=C.YEARS)
    args = ap.parse_args()
    C.ensure_dirs()
    flag = C.RAW_DIR / "SYNTHETIC_DATA_FLAG"
    if flag.exists():
        print("Removing synthetic files before downloading real data.")
        for f in C.RAW_DIR.glob("*.nc"):
            f.unlink()
        flag.unlink()
    ok = True
    for y in args.years:
        ok &= fetch("bgc", y, C.BGC_DATASETS, C.BGC_VARS, (0.0, C.DOWNLOAD_MAX_DEPTH))
        ok &= fetch("phy", y, C.PHY_DATASETS, C.PHY_VARS, (0.0, 1.0))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
