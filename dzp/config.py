"""Central configuration for the Oceanic Dead Zone Predictor.

Every script imports its paths and settings from here, so changing the region,
years or thresholds in one place updates the whole pipeline.

Environment variables:
  DZP_DATA   where raw + processed data live (default: ~/dzp_data, as in run_all.sh).
             In WSL, putting data in the Linux filesystem (e.g. ~/dzp_data)
             is much faster than /mnt/r/...
  DZP_QUICK  set to 1 for a fast smoke-test run (fewer epochs, smaller benchmarks)
  DZP_REGION "west" (Arabian Sea, default) or "east" (Bay of Bengal). Each region
             keeps its own data folder and results folder, so they never overwrite
             each other:  west -> ~/dzp_data, results/ ;  east -> ~/dzp_data_east, results_east/
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---- Study regions: Indian continental shelf ------------------------------------
REGIONS = {
    # eastern Arabian Sea: Kanyakumari -> south Gujarat
    "west": dict(name="West coast of India (Arabian Sea)", short="west Indian shelf",
                 lon_min=68.0, lon_max=77.0, lat_min=8.0, lat_max=20.0),
    # western Bay of Bengal: Tamil Nadu -> West Bengal. Bounds keep Sri Lanka
    # (south of 10N) and Bangladesh (east of 88.5E) outside the box.
    "east": dict(name="East coast of India (Bay of Bengal)", short="east Indian shelf",
                 lon_min=79.0, lon_max=88.5, lat_min=10.0, lat_max=22.0),
}
REGION_KEY = os.environ.get("DZP_REGION", "west").lower()
if REGION_KEY not in REGIONS:
    raise SystemExit(f"DZP_REGION must be one of {list(REGIONS)}, got {REGION_KEY!r}")
REGION = REGIONS[REGION_KEY]
_suffix = "" if REGION_KEY == "west" else f"_{REGION_KEY}"

_DEFAULT_DATA = Path.home() / f"dzp_data{_suffix}"          # same default as run_all.sh
if REGION_KEY == "west" and not _DEFAULT_DATA.exists() and (ROOT / "data").exists():
    _DEFAULT_DATA = ROOT / "data"
DATA_DIR = Path(os.environ.get("DZP_DATA", _DEFAULT_DATA)).expanduser()
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / f"results{_suffix}"
FIG_DIR = RESULTS_DIR / "figures"
LOG_DIR = RESULTS_DIR / "logs"

QUICK = os.environ.get("DZP_QUICK", "0") == "1"

# ---- Time period and leakage-free split by year ------------------------------
YEARS = list(range(2013, 2023))          # 10 monsoon seasons
TRAIN_YEARS = list(range(2013, 2020))    # 2013-2019
VAL_YEARS = [2020]
TEST_YEARS = [2021, 2022]

# ---- Vertical selection --------------------------------------------------------
DOWNLOAD_MAX_DEPTH = 230.0   # metres; includes the 222 m model level
SHELF_MAX_DEPTH = 200.0      # graph nodes = continental-shelf cells shallower than this

# ---- Hypoxia definition ----------------------------------------------------------
# Copernicus o2 is in mmol m-3 (~ umol/L). 2 mg/L O2 = 62.5 mmol m-3.
HYPOXIA_THRESHOLD = 62.5

# ---- Forecasting setup ------------------------------------------------------------
INPUT_DAYS = 14          # history window fed to the model
HORIZONS = [7, 14]       # forecast lead times in days

# ---- Copernicus Marine datasets (multi-year, then interim continuation) ------------
BGC_DATASETS = [
    "cmems_mod_glo_bgc_my_0.25deg_P1D-m",
    "cmems_mod_glo_bgc_myint_0.25deg_P1D-m",
]
PHY_DATASETS = [
    "cmems_mod_glo_phy_my_0.083deg_P1D-m",
    "cmems_mod_glo_phy_myint_0.083deg_P1D-m",
]
BGC_VARS = ["o2", "chl"]
PHY_VARS = ["thetao", "uo", "vo"]


def ensure_dirs():
    for d in (RAW_DIR, PROC_DIR, RESULTS_DIR, FIG_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
