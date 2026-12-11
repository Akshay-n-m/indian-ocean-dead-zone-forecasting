"""Count, name and track SEPARATE dead zones, and check whether the forecast gets them right.

A "dead zone" here is a connected patch of hypoxic shelf cells (bottom O2 < 62.5
mmol m-3), using 8-neighbour connectivity (cells touching at an edge or corner
belong to the same zone). Patches smaller than MIN_CELLS are ignored as noise.

For every test forecast (2021-2022) and lead time, predicted zones are compared
with the zones that actually occurred:
  - count accuracy       did the forecast predict the right NUMBER of zones?
  - zone detection rate  share of real zones overlapped by a predicted zone
  - false zone rate      share of predicted zones with no real hypoxia under them
Also counts zones on every day of 2013-2022 (history).

Shelf-EDGE cells that are hypoxic for most of January-April in the training years
are excluded from zone counting: their low oxygen comes from the deep oxygen-minimum
zone touching the outer shelf all year, not from the seasonal coastal dead zone,
and before the monsoon they appear as a broken chain of tiny "zones". They are
still shown in the monthly seasonality panel (fig16) for comparison.

Outputs (results folder of the current region):
  dead_zones_test.csv, dead_zone_skill.csv, dead_zones_history.csv,
  figures/fig15_dead_zone_forecasts.png, figures/fig16_dead_zone_history.png,
  and extra lines appended to SUMMARY.md
"""
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dzp import config as C  # noqa: E402
from viz.satellite_overlay import CITIES, TOWNS  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
MIN_CELLS = 2                         # ~1,400 km2 at 0.25 deg
EIGHT = np.ones((3, 3), dtype=int)    # 8-neighbour connectivity
MODELS = {"stgcn": "ST-GCN", "anomaly_persistence": "anomaly persistence", "persistence": "persistence"}
ZONE_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#f2a600", "#008a17"]  # no red: red = forecast


def label_zones(mask):
    """Connected hypoxic patches >= MIN_CELLS. Returns (label grid, number of zones)."""
    lab, n = ndimage.label(mask, structure=EIGHT)
    if n == 0:
        return lab, 0
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.nonzero(sizes >= MIN_CELLS)[0] + 1
    out = np.zeros_like(lab)
    for new, old in enumerate(keep, start=1):
        out[lab == old] = new
    return out, len(keep)


def nearest_city(la, lo):
    best = min({**CITIES, **TOWNS}.items(), key=lambda kv: (kv[1][0] - la) ** 2 + (kv[1][1] - lo) ** 2)
    return best[0]


def describe(lab, n, lat, lon, area):
    zones = []
    for z in range(1, n + 1):
        r, c = np.nonzero(lab == z)
        la, lo = lat[r].mean(), lon[c].mean()
        zones.append(dict(zone=z, cells=len(r), area_km2=float(area[r, c].sum()),
                          lat=float(la), lon=float(lo), near=nearest_city(la, lo),
                          lat_span=f"{lat[r].min():.1f}-{lat[r].max():.1f}N"))
    return zones


def compare(actual_lab, n_act, pred_mask, pred_lab, n_pred, actual_mask):
    detected = sum(1 for z in range(1, n_act + 1) if pred_mask[actual_lab == z].any())
    false = sum(1 for z in range(1, n_pred + 1) if not actual_mask[pred_lab == z].any())
    return detected, false


def main():
    C.ensure_dirs()
    tf, gp = C.RESULTS_DIR / "test_forecasts.npz", C.PROC_DIR / "grids.npz"
    if not tf.exists() or not gp.exists():
        sys.exit("Needs results/test_forecasts.npz (re-run the model step) and processed/grids.npz.")
    z, g = np.load(tf), np.load(gp)
    lat, lon, shelf = g["lat"], g["lon"], g["shelf"]
    gH, gW = z["grid_shape"]
    area = (111.32 * 0.25) * (111.32 * 0.25 * np.cos(np.deg2rad(lat)))[:, None] * np.ones((1, gW))
    thr = C.HYPOXIA_THRESHOLD
    rows, cols = z["rows"], z["cols"]
    H = [int(h) for h in z["horizons"]]
    issue = pd.to_datetime(z["issue_days"])

    # cells hypoxic on >50 % of Jan-Apr days in TRAINING years = shelf-edge OMZ cells
    o2 = g["o2_bottom"]
    days = pd.to_datetime(g["days"].astype("datetime64[D]"))
    pre = (days.month <= 4) & days.year.isin(C.TRAIN_YEARS)
    edge = shelf & ((o2[pre] < thr).mean(0) > 0.5)
    allowed = shelf & ~edge
    print(f"{int(edge.sum())} shelf-edge cells hypoxic before the monsoon (oxygen-minimum zone) are "
          f"excluded from zone counting; {int(allowed.sum())} shelf cells remain")

    def grid_mask(vals):
        m = np.zeros((gH, gW), bool)
        m[rows, cols] = vals < thr
        return m & allowed

    # ---------------------------------------------------- test forecasts ---
    recs = []
    for s in range(len(issue)):
        for i, h in enumerate(H):
            act = grid_mask(z["actual"][s, i])
            alab, na = label_zones(act)
            for key in MODELS:
                pm = grid_mask(z[key][s, i])
                plab, npred = label_zones(pm)
                det, false = compare(alab, na, pm, plab, npred, act)
                recs.append(dict(issue_day=issue[s].date(), target_day=(issue[s] + pd.Timedelta(days=h)).date(),
                                 horizon_days=h, model=key, actual_zones=na, predicted_zones=npred,
                                 detected=det, false_zones=false))
    t = pd.DataFrame(recs)
    t["target_month"] = pd.to_datetime(t.target_day).dt.month
    t.to_csv(C.RESULTS_DIR / "dead_zones_test.csv", index=False)

    skill = []
    for (key, h), d in t.groupby(["model", "horizon_days"]):
        for subset, m in (("all_days", np.ones(len(d), bool)),
                          ("monsoon_jun_nov", d.target_month.between(6, 11).values)):
            q = d[m]
            skill.append(dict(model=key, horizon_days=h, subset=subset,
                              mean_actual_zones=q.actual_zones.mean(), mean_predicted_zones=q.predicted_zones.mean(),
                              count_exact_rate=(q.actual_zones == q.predicted_zones).mean(),
                              count_within_1_rate=((q.actual_zones - q.predicted_zones).abs() <= 1).mean(),
                              count_MAE=(q.actual_zones - q.predicted_zones).abs().mean(),
                              zone_detection_rate=q.detected.sum() / max(1, q.actual_zones.sum()),
                              false_zone_rate=q.false_zones.sum() / max(1, q.predicted_zones.sum())))
    sk = pd.DataFrame(skill)
    sk.to_csv(C.RESULTS_DIR / "dead_zone_skill.csv", index=False)
    show = sk[sk.subset == "monsoon_jun_nov"].round(3)
    print("DEAD-ZONE SKILL (test years, June-November):\n" + show.drop(columns="subset").to_string(index=False))

    # --------------------------------------------------------- history ---
    hist = []
    for k in range(len(days)):
        lab, n = label_zones((o2[k] < thr) & allowed)
        sizes = [area[lab == j].sum() for j in range(1, n + 1)]
        hist.append(dict(date=days[k].date(), zones=n, total_area_km2=float(sum(sizes)),
                         largest_zone_km2=float(max(sizes)) if sizes else 0.0,
                         hypoxic_cells_seasonal=int(((o2[k] < thr) & allowed).sum()),
                         hypoxic_cells_edge=int(((o2[k] < thr) & edge).sum())))
    hd = pd.DataFrame(hist)
    hd.to_csv(C.RESULTS_DIR / "dead_zones_history.csv", index=False)

    # --------------------------------------------------------- figures ---
    hmax = max(H)
    st = t[(t.horizon_days == hmax)]
    act_series = st[st.model == "stgcn"][["target_day", "actual_zones"]].set_index("target_day")
    fig = plt.figure(figsize=(14, 9.5))
    years = sorted(pd.to_datetime(st.target_day).dt.year.unique())
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.6])
    width = 6 // max(1, len(years))
    for yi, yr in enumerate(years):
        ax = fig.add_subplot(gs[0, yi * width:(yi + 1) * width])
        q0 = st[(pd.to_datetime(st.target_day).dt.year == yr) & st.target_month.between(6, 11)]
        a = q0[q0.model == "stgcn"]
        ax.step(pd.to_datetime(a.target_day), a.actual_zones, where="mid", color="#1a1a1a", lw=1.6, label="actual")
        for key, c, ls in (("stgcn", "#257de0", "-"), ("persistence", "#888780", ":")):
            q = q0[q0.model == key]
            ax.step(pd.to_datetime(q.target_day), q.predicted_zones, where="mid", color=c, lw=1.2, ls=ls,
                    label=f"{MODELS[key]} ({hmax}-day forecast)")
        ax.set_title(f"{yr}, June–November", fontsize=10)
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
        if yi == 0:
            ax.set_ylabel("Number of separate\ndead zones")
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"How many separate dead zones? Test years, {C.REGION['short']}", y=0.995)
    gs_maps = [gs[1, 0:2], gs[1, 2:4], gs[1, 4:6]]

    # three dates with the most real zones, at least 20 days apart
    cand = st[(st.model == "stgcn") & st.target_month.between(6, 11)].sort_values("actual_zones", ascending=False)
    picks = []
    for _, r in cand.iterrows():
        if r.actual_zones == 0:
            break
        if all(abs((pd.Timestamp(r.target_day) - pd.Timestamp(p.target_day)).days) >= 20 for p in picks):
            picks.append(r)
        if len(picks) == 3:
            break
    issue_str = z["issue_days"]
    LON, LAT = np.meshgrid(lon, lat)
    summary_rows = []
    for j in range(3):
        ax = fig.add_subplot(gs_maps[j])
        ax.set_facecolor("#d3d1c7")
        if j >= len(picks):
            ax.set_title("no further dates with dead zones"); ax.set_xticks([]); ax.set_yticks([])
            continue
        r = picks[j]
        s = int(np.nonzero(issue_str == str(r.issue_day))[0][0])
        hi = H.index(hmax)
        act = grid_mask(z["actual"][s, hi])
        alab, na = label_zones(act)
        pm = grid_mask(z["stgcn"][s, hi])
        plab, npred = label_zones(pm)
        base = np.where(shelf, 0.0, np.nan)
        ax.pcolormesh(LON, LAT, np.where(g["ocean"], base, np.nan), cmap="Greys", vmin=-1, vmax=3, shading="nearest")
        colors = np.full((gH, gW), np.nan)
        colors[alab > 0] = (alab[alab > 0] - 1) % len(ZONE_COLORS)
        from matplotlib.colors import ListedColormap
        ax.pcolormesh(LON, LAT, colors, cmap=ListedColormap(ZONE_COLORS), vmin=-0.5,
                      vmax=len(ZONE_COLORS) - 0.5, shading="nearest")
        for pr, pc in zip(*np.nonzero(pm)):
            ax.add_patch(Rectangle((lon[pc] - 0.125, lat[pr] - 0.125), 0.25, 0.25, fill=False,
                                   ec="#ec4647", lw=1.1))
        zones = describe(alab, na, lat, lon, area)
        sea_side = -1 if C.REGION_KEY == "west" else 1        # labels go out to sea, away from land
        for zz in zones:
            r_, c_ = np.nonzero(alab == zz["zone"])
            x_edge = lon[c_].min() if sea_side < 0 else lon[c_].max()
            tx = x_edge + sea_side * 0.7
            ax.plot([x_edge + sea_side * 0.12, tx - sea_side * 0.12], [zz["lat"], zz["lat"]], color="#1a1a1a", lw=0.6)
            ax.text(tx, zz["lat"], str(zz["zone"]), fontsize=8, weight="bold", ha="center", va="center",
                    color="white", bbox=dict(boxstyle="circle,pad=0.15", fc="#1a1a1a", lw=0))
        rr, cc = np.nonzero(shelf)
        ax.set_xlim(lon[cc.min()] - 1.2, lon[cc.max()] + 1.2)
        ax.set_ylim(lat[rr.min()] - 0.6, lat[rr.max()] + 0.6)
        ax.set_aspect("equal")
        ax.set_title(f"{pd.Timestamp(r.target_day):%d %b %Y}: {na} real zone{'s' * (na != 1)}\n"
                     f"ST-GCN predicted {npred} ({hmax} days ahead)", fontsize=10)
        ax.set_xlabel("Longitude (°E)")
        if j == 0:
            ax.set_ylabel("Latitude (°N)")
        for zz in zones:
            summary_rows.append(f"  - {pd.Timestamp(r.target_day):%d %b %Y}, zone {zz['zone']}: "
                                f"{zz['area_km2']:,.0f} km², {zz['lat_span']}, off {zz['near']}")
    fig.text(0.5, 0.005, "Coloured cells = real dead zones (numbered); red squares = cells where ST-GCN forecast "
             f"hypoxia {hmax} days earlier; light grey = continental shelf.", ha="center", fontsize=8, color="#444")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(C.FIG_DIR / "fig15_dead_zone_forecasts.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  wrote fig15_dead_zone_forecasts.png")

    fig = plt.figure(figsize=(12, 7.5))
    gs2 = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.1])
    a0 = fig.add_subplot(gs2[0]); a1 = fig.add_subplot(gs2[1], sharex=a0); a2 = fig.add_subplot(gs2[2])
    hdt = pd.to_datetime(hd.date)
    a0.plot(hdt, hd.zones, color="#257de0", lw=0.9)
    a0.set_ylabel("Separate zones")
    a0.yaxis.get_major_locator().set_params(integer=True)
    a0.set_title(f"Seasonal dead zones on the {C.REGION['short']}, 2013–2022 (shelf-edge OMZ cells excluded)")
    a1.fill_between(hdt, hd.total_area_km2 / 1000, color="#b4b2a9", lw=0, label="all zones")
    a1.plot(hdt, hd.largest_zone_km2 / 1000, color="#257de0", lw=0.9, label="largest single zone")
    a1.set_ylabel("Area (thousand km²)")
    a1.legend(frameon=False, fontsize=8)
    mon_tab = hd.assign(month=hdt.dt.month).groupby("month")[["hypoxic_cells_seasonal", "hypoxic_cells_edge"]].mean()
    mon_tab.to_csv(C.RESULTS_DIR / "hypoxia_by_month.csv")
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    a2.bar(names, mon_tab.hypoxic_cells_edge, color="#888780", width=0.7, label="shelf-edge cells (oxygen-minimum zone)")
    a2.bar(names, mon_tab.hypoxic_cells_seasonal, bottom=mon_tab.hypoxic_cells_edge, color="#257de0", width=0.7,
           label="other shelf cells (seasonal dead zone)")
    a2.set_ylabel("Hypoxic cells\n(daily mean)")
    a2.set_title("When does hypoxia happen? Mean number of hypoxic shelf cells by month", fontsize=10)
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig16_dead_zone_history.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  wrote fig16_dead_zone_history.png")

    # --------------------------------------------------------- summary ---
    mon = hd[pd.to_datetime(hd.date).dt.month.between(6, 11)]
    peak_m = names[int(mon_tab.sum(1).values.argmax())]
    lines = ["", "## Separate dead zones",
             f"- {int(edge.sum())} shelf-edge cells are hypoxic even before the monsoon (oxygen-minimum zone); "
             f"they are excluded from zone counting. {int(allowed.sum())} shelf cells remain.",
             f"- Hypoxic cells by month (other shelf cells): {mon_tab.hypoxic_cells_seasonal.min():.0f} at the lowest "
             f"to {mon_tab.hypoxic_cells_seasonal.max():.0f} at the peak; overall peak month {peak_m} "
             f"(fig16, hypoxia_by_month.csv)",
             f"- 2013–2022, June–November: on average {mon.zones.mean():.1f} separate seasonal zones per day "
             f"(max {hd.zones.max()} on {hd.loc[hd.zones.idxmax(), 'date']})"]
    no_season = mon.zones.mean() < 0.3 and mon_tab.hypoxic_cells_seasonal.max() <= 5
    if no_season:
        lines.append("- Almost no hypoxia outside the shelf-edge cells: this coast has NO seasonal coastal dead "
                     "zone at this 0.25° resolution, so there are no zones to forecast and zone scores are not reported.")
    for h in H:
        for key in ("stgcn", "persistence"):
            q = sk[(sk.model == key) & (sk.horizon_days == h) & (sk.subset == "monsoon_jun_nov")].iloc[0]
            real = t[(t.model == key) & (t.horizon_days == h) & t.target_month.between(6, 11)].actual_zones.sum()
            if no_season or real == 0:
                continue
            lines.append(f"- {h}-day {MODELS[key]}: zone count exactly right {q.count_exact_rate:.0%} of days "
                         f"(within ±1: {q.count_within_1_rate:.0%}), detected {q.zone_detection_rate:.0%} of real zones, "
                         f"{q.false_zone_rate:.0%} false zones")
    if summary_rows:
        lines += ["- Example dates (fig15):"] + summary_rows
    summ = C.RESULTS_DIR / "SUMMARY.md"
    text = summ.read_text() if summ.exists() else "# Results summary\n"
    if "## Separate dead zones" in text:
        text = text[:text.index("\n## Separate dead zones")] + "\n"
    summ.write_text(text.rstrip("\n") + "\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
