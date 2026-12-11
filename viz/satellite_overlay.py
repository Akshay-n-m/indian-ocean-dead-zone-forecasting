"""Put the forecast on REAL satellite imagery, for a non-specialist audience.

Downloads two images from NASA GIBS (Global Imagery Browse Services; public
domain, no login) for the study area:
  1. MODIS true-colour photo of the forecast's target date - what the satellite
     actually saw (the least cloudy Terra/Aqua image within +-5 days is chosen;
     monsoon clouds are common, which is itself why ocean models are needed)
  2. NASA Blue Marble cloud-free background
and overlays the ST-GCN hypoxia-risk forecast, the actual dead zone outline,
and city labels.

Output: results/figures/fig14_satellite_forecast.png
Imagery credit: NASA EOSDIS GIBS / Worldview (MODIS Terra & Aqua, Blue Marble).
"""
import io
import sys
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dzp import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GIBS = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
CITIES = {  # only those inside the map area are drawn
    "Mumbai": (19.08, 72.88), "Goa": (15.50, 73.83), "Mangaluru": (12.91, 74.86),
    "Kozhikode": (11.25, 75.78), "Kochi": (9.93, 76.27),
    "Chennai": (13.08, 80.27), "Puducherry": (11.93, 79.83), "Machilipatnam": (16.19, 81.14),
    "Visakhapatnam": (17.69, 83.22), "Puri": (19.81, 85.83), "Paradip": (20.32, 86.61),
    "Kolkata": (22.57, 88.36)}
# extra coastal towns, used only to name dead zones (too many to label on maps)
TOWNS = {"Dahanu": (19.97, 72.73), "Alibag": (18.64, 72.87), "Ratnagiri": (16.99, 73.31),
         "Malvan": (16.06, 73.47), "Karwar": (14.81, 74.13), "Bhatkal": (13.97, 74.56),
         "Udupi": (13.34, 74.75), "Kannur": (11.87, 75.37), "Ponnani": (10.77, 75.93),
         "Alappuzha": (9.49, 76.33), "Kollam": (8.89, 76.61), "Thiruvananthapuram": (8.52, 76.94),
         "Nagapattinam": (10.77, 79.84), "Cuddalore": (11.75, 79.77), "Nellore": (14.44, 79.99),
         "Ongole": (15.50, 80.05), "Kakinada": (16.99, 82.25), "Kalingapatnam": (18.33, 84.12),
         "Gopalpur": (19.26, 84.91), "Digha": (21.63, 87.51)}


def gibs_image(layer, bbox, time=None, width=900):
    """bbox = (lon_min, lat_min, lon_max, lat_max). Returns an RGB array or None."""
    lon0, lat0, lon1, lat1 = bbox
    height = int(width * (lat1 - lat0) / (lon1 - lon0))
    q = (f"SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS={layer}&STYLES=&CRS=EPSG:4326"
         f"&BBOX={lat0},{lon0},{lat1},{lon1}&WIDTH={width}&HEIGHT={height}&FORMAT=image/jpeg")
    if time:
        q += f"&TIME={time}"
    try:
        with urllib.request.urlopen(f"{GIBS}?{q}", timeout=60) as r:
            data = r.read()
        return plt.imread(io.BytesIO(data), format="jpeg")
    except Exception as e:
        print(f"  could not fetch {layer} {time or ''}: {type(e).__name__} {str(e)[:120]}")
        return None


def cloudiness(img, sea_mask):
    """Fraction of sea pixels that look like cloud (bright and grey)."""
    rgb = img[..., :3].astype(float)
    bright = rgb.min(-1) > 170
    grey = (rgb.max(-1) - rgb.min(-1)) < 40
    return float((bright & grey)[sea_mask].mean())


def main():
    C.ensure_dirs()
    p = C.RESULTS_DIR / "predictions.npz"
    g = C.PROC_DIR / "grids.npz"
    if not p.exists() or not g.exists():
        sys.exit("Run the model step first (needs results/predictions.npz and processed/grids.npz).")
    z, gr = np.load(p), np.load(g)
    lat, lon, ocean = gr["lat"], gr["lon"], gr["ocean"]
    gH, gW = z["grid_shape"]
    hi = len(z["horizons"]) - 1
    h = int(z["horizons"][hi])
    issue = date.fromisoformat(str(z["issue_day"])[:10])
    target = issue + timedelta(days=h)

    def grid(vals):
        a = np.full((gH, gW), np.nan)
        a[z["rows"], z["cols"]] = vals
        return a
    risk = grid(z[f"risk_{h}d"])
    actual = grid(z["actual"][hi])

    pad = 0.8
    bbox = (float(lon[z["cols"].min()]) - pad, float(lat[z["rows"].min()]) - pad,
            float(lon[z["cols"].max()]) + pad, float(lat[z["rows"].max()]) + pad)
    extent = [bbox[0], bbox[2], bbox[1], bbox[3]]

    print("Fetching NASA imagery ...")
    base = gibs_image("BlueMarble_NextGeneration", bbox)
    best, best_c, best_lbl = None, 2.0, ""
    for dd in [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5]:
        day = target + timedelta(days=dd)
        for sat in ("Terra", "Aqua"):
            img = gibs_image(f"MODIS_{sat}_CorrectedReflectance_TrueColor", bbox, day.isoformat())
            if img is None:
                continue
            H, W = img.shape[:2]
            yy = np.clip(((bbox[3] - (np.arange(H) + 0.5) * (bbox[3] - bbox[1]) / H - lat[0]) / 0.25).round().astype(int), 0, gH - 1)
            xx = np.clip(((bbox[0] + (np.arange(W) + 0.5) * (bbox[2] - bbox[0]) / W - lon[0]) / 0.25).round().astype(int), 0, gW - 1)
            sea = ocean[np.ix_(yy, xx)]
            c = cloudiness(img, sea)
            if c < best_c:
                best, best_c, best_lbl = img, c, f"{day:%d %b %Y}, MODIS {sat}"
            if best_c < 0.15:
                break
        if best_c < 0.15:
            break
    if best is None and base is None:
        sys.exit("No imagery could be downloaded (check the internet connection).")

    fig, axs = plt.subplots(1, 2, figsize=(11, 8.5))
    if best is not None:
        axs[0].imshow(best, extent=extent, origin="upper")
        axs[0].set_title(f"What the satellite saw: {best_lbl}\n(true colour; least cloudy image within ±5 days of the target date)", fontsize=10)
    else:
        axs[0].set_title("True-colour image unavailable", fontsize=10)
    ax = axs[1]
    if base is not None:
        ax.imshow(base, extent=extent, origin="upper")
    LON, LAT = np.meshgrid(lon, lat)
    shown = np.where(risk >= 0.2, risk, np.nan)
    m = ax.pcolormesh(LON, LAT, shown, cmap="Reds", vmin=0, vmax=1, alpha=0.75, shading="nearest")
    if np.nanmin(actual) < C.HYPOXIA_THRESHOLD:
        ax.contour(LON, LAT, np.nan_to_num(actual, nan=999), levels=[C.HYPOXIA_THRESHOLD],
                   colors="yellow", linewidths=1.6)
    ax.set_title(f"Our forecast, made {h} days earlier ({issue:%d %b %Y})\n"
                 f"red = chance of a dead zone on the sea floor on {target:%d %b %Y}\n"
                 "yellow line = where the dead zone actually was", fontsize=10)
    cb = fig.colorbar(m, ax=ax, shrink=0.45, pad=0.02)
    cb.set_label("Probability of hypoxia (O₂ < 2 mg/L)")
    for a in axs:
        for name, (la, lo) in CITIES.items():
            if bbox[1] < la < bbox[3] and bbox[0] < lo < bbox[2]:
                a.plot(lo, la, "o", ms=5, mfc="white", mec="black")
                a.text(lo + 0.12, la, name, fontsize=9, color="white", va="center",
                       bbox=dict(facecolor="black", alpha=0.45, lw=0, pad=1.5))
        a.set_xlim(extent[0], extent[1]); a.set_ylim(extent[2], extent[3])
        a.set_xlabel("Longitude (°E)"); a.set_ylabel("Latitude (°N)")
    fig.text(0.5, 0.01, "Imagery: NASA EOSDIS GIBS / Worldview (MODIS, Blue Marble). "
             "Forecast: ST-GCN on Copernicus Marine reanalysis. The dead zone is on the sea floor, "
             "so it cannot be seen directly in photos - that is why a model is needed.",
             ha="center", fontsize=7.5, color="#444", wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = C.FIG_DIR / "fig14_satellite_forecast.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(f"wrote {out.name}  (true-colour image: {best_lbl or 'none'})")


if __name__ == "__main__":
    main()
