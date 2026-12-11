"""Turn every CSV/NPZ in results/ into report-ready figures + a summary.

Each figure is skipped (with a message) if its input is missing, so this can be
run after any subset of the pipeline. Land appears in grey because it is NaN in
the data itself - no external coastline files are needed.

Outputs: results/figures/*.png (300 DPI) and results/SUMMARY.md
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dzp import config as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # land cells are all-NaN
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
COL = {"persistence": "#888780", "climatology": "#b4b2a9", "anomaly_persistence": "#f2a600",
       "temporal_only": "#f47230", "stgcn": "#257de0", "cpu_sequential": "#888780",
       "cpu_openmp": "#f47230", "cuda_naive": "#ee7fac", "cuda_warp_row": "#00b894",
       "cuda_crc": "#257de0", "cuda_vec4": "#6a4ce2", "cuda_global": "#00b894",
       "cuda_texture": "#257de0"}
R = C.RESULTS_DIR
SYNTH = False
summary = []


def save(fig, name):
    if SYNTH:
        fig.text(0.99, 0.01, "SYNTHETIC TEST DATA", ha="right", va="bottom", color="#ec4647", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def ocean_map(ax, lon, lat, field, ocean, title, cmap="viridis", vmin=None, vmax=None, contour=None):
    ax.set_facecolor("#d3d1c7")                       # land
    f = np.where(ocean, field, np.nan)
    m = ax.pcolormesh(lon, lat, f, cmap=cmap, vmin=vmin, vmax=vmax, shading="nearest")
    if contour is not None and np.nanmin(f) < contour < np.nanmax(f):
        ax.contour(lon, lat, np.nan_to_num(f, nan=999), levels=[contour], colors="#ec4647", linewidths=1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.set_aspect("equal")
    return m


def fig_oxygen_map():
    p = C.PROC_DIR / "grids.npz"
    if not p.exists():
        return print("  skip oxygen map (no grids.npz)")
    g = np.load(p)
    days = g["days"].astype("datetime64[D]")
    month = days.astype("datetime64[M]").astype(int) % 12 + 1
    yrs = days.astype("datetime64[Y]").astype(int) + 1970
    shelf_min = [np.nanmean(g["o2_bottom"][(yrs == y) & (month == 9)][:, g["shelf"]]) for y in np.unique(yrs)]
    y = np.unique(yrs)[int(np.nanargmin(shelf_min))]
    sel = (yrs == y) & (month == 9)
    fig, axs = plt.subplots(1, 3, figsize=(12, 5))
    m = ocean_map(axs[0], g["lon"], g["lat"], np.nanmean(g["o2_bottom"][sel], 0), g["ocean"],
                  f"Bottom O₂, September {y}\n(red line = hypoxia, 62.5 mmol m⁻³)", "RdYlBu", 0, 220, C.HYPOXIA_THRESHOLD)
    fig.colorbar(m, ax=axs[0], shrink=0.7, label="mmol m⁻³")
    m = ocean_map(axs[1], g["lon"], g["lat"], np.log10(np.nanmean(g["chl"][sel], 0) + 1e-3), g["ocean"],
                  f"Surface chlorophyll-a (log₁₀), Sep {y}", "YlGn")
    fig.colorbar(m, ax=axs[1], shrink=0.7, label="log₁₀ mg m⁻³")
    m = ocean_map(axs[2], g["lon"], g["lat"], np.nanmean(g["sst"][sel], 0), g["ocean"],
                  f"Sea surface temperature, Sep {y}", "inferno")
    fig.colorbar(m, ax=axs[2], shrink=0.7, label="°C")
    q = 3
    uu, vv = np.nanmean(g["u"][sel], 0), np.nanmean(g["v"][sel], 0)
    LON, LAT = np.meshgrid(g["lon"], g["lat"])
    axs[2].quiver(LON[::q, ::q], LAT[::q, ::q], uu[::q, ::q], vv[::q, ::q], color="white", scale=4, width=0.004)
    save(fig, "fig1_ocean_state_september.png")
    summary.append(f"- Worst September for shelf bottom oxygen: **{y}** (mean {np.nanmin(shelf_min):.1f} mmol m⁻³)")


def fig_hypoxic_area():
    p = R / "hypoxic_area_daily.csv"
    if not p.exists():
        return print("  skip hypoxic area (no csv)")
    d = pd.read_csv(p, parse_dates=["date"])
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.fill_between(d.date, d.hypoxic_area_km2 / 1000, color="#257de0", alpha=0.25, lw=0)
    ax.plot(d.date, d.hypoxic_area_km2 / 1000, color="#257de0", lw=1)
    ax.set_ylabel("Hypoxic shelf area\n(thousand km²)")
    ax.set_title(f"Daily extent of hypoxia (dead zones) on the {C.REGION['short']}")
    save(fig, "fig2_hypoxic_area_timeseries.png")
    ys = pd.read_csv(R / "hypoxia_yearly_stats.csv") if (R / "hypoxia_yearly_stats.csv").exists() else None
    if ys is not None:
        summary.append(f"- Peak hypoxic area across years: {ys.max_area_km2.min():,.0f} to {ys.max_area_km2.max():,.0f} km²; "
                       f"typical peak date {pd.to_datetime(ys.peak_date).dt.strftime('%b').mode().iat[0]}")
    lc = R / "lag_correlation.csv"
    if lc.exists():
        l = pd.read_csv(lc)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for c, lab in (("shelf_sst", "SST"), ("shelf_chl", "Chlorophyll-a"), ("shelf_v", "Northward current"),
                       ("shelf_mean_bottom_o2", "Bottom O₂")):
            ax.plot(l.lag_days, l[c], label=lab, lw=2)
        ax.axhline(0, color="#c2c2c2", lw=1)
        ax.set_xlabel("Lead time (days)"); ax.set_ylabel("Correlation with hypoxic area")
        ax.set_title("Which signals lead the dead zone?"); ax.legend(frameon=False, fontsize=8)
        save(fig, "fig3_lagged_correlation.png")


def fig_forecasts():
    p = R / "forecast_metrics.csv"
    if not p.exists():
        return print("  skip forecasts (no metrics)")
    allm = pd.read_csv(p)
    if "nodes" not in allm:
        allm["nodes"] = "all_nodes"
    order = ["persistence", "climatology", "anomaly_persistence", "temporal_only", "stgcn"]
    H = sorted(allm.horizon_days.unique())
    sets = [n for n in ("all_nodes", "seasonal_nodes") if n in allm.nodes.unique()]
    fig, axs = plt.subplots(len(sets), 2, figsize=(11, 3.8 * len(sets)), squeeze=False)
    w = 0.16
    for r, nodes in enumerate(sets):
        m = allm[(allm.subset == "monsoon_jun_nov") & (allm.nodes == nodes)]
        nn = int(m.n_nodes.iat[0]) if "n_nodes" in m else None
        for k, metric in enumerate(("RMSE", "F1")):
            ax = axs[r, k]
            for i, name in enumerate(order):
                vals = [m[(m.model == name) & (m.horizon_days == h)][metric].iat[0] for h in H]
                ax.bar(np.arange(len(H)) + (i - 2) * w, vals, w, label=name.replace("_", " "), color=COL[name])
            ax.set_xticks(range(len(H))); ax.set_xticklabels([f"{h}-day forecast" for h in H])
            label = "all shelf cells" if nodes == "all_nodes" else "seasonal cells only"
            ax.set_title(f"{metric} — {label}" + (f" ({nn})" if nn else ""), fontsize=10)
        axs[r, 0].set_ylabel("RMSE (mmol m⁻³), lower = better")
        axs[r, 1].set_ylabel("Hypoxia F1, higher = better")
        for h in H:
            s = m[(m.model == "stgcn") & (m.horizon_days == h)].iloc[0]
            b = m[(m.horizon_days == h) & (m.model != "stgcn")].sort_values("RMSE").iloc[0]
            summary.append(f"- {h}-day ST-GCN, {label}: RMSE {s.RMSE:.1f}, F1 {s.F1:.2f} "
                           f"(best other: {b.model}, RMSE {b.RMSE:.1f}, F1 {b.F1:.2f})")
    axs[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Forecast skill on unseen years 2021–2022 (June–November)")
    save(fig, "fig4_forecast_skill.png")
    mi = R / "model_info.json"
    if mi.exists():
        info = json.loads(mi.read_text())
        if "seasonal_nodes" in info:
            summary.append(f"- Shelf cells: {info['seasonal_nodes']} seasonal, {info['permanent_hypoxic_nodes']} permanently "
                           f"hypoxic (oxygen-minimum zone), {info['never_hypoxic_nodes']} never hypoxic")

    pp = R / "predictions.npz"
    if pp.exists():
        z = np.load(pp)
        gH, gW = z["grid_shape"]
        g = np.load(C.PROC_DIR / "grids.npz") if (C.PROC_DIR / "grids.npz").exists() else None
        lon = g["lon"] if g is not None else np.arange(gW)
        lat = g["lat"] if g is not None else np.arange(gH)
        hi = len(z["horizons"]) - 1
        h = int(z["horizons"][hi])
        def grid(vals):
            a = np.full((gH, gW), np.nan); a[z["rows"], z["cols"]] = vals; return a
        fig, axs = plt.subplots(1, 4, figsize=(15, 4.6))
        ocean = np.ones((gH, gW), bool)
        panels = [(z["actual"][hi], "Actual bottom O₂", "RdYlBu", 0, 220),
                  (z["stgcn"][hi], f"ST-GCN forecast ({h} days ahead)", "RdYlBu", 0, 220),
                  (z["persistence"][hi], "Persistence baseline", "RdYlBu", 0, 220),
                  (z[f"risk_{h}d"], "Hypoxia risk probability", "Reds", 0, 1)]
        for ax, (vals, title, cm, lo, hi_) in zip(axs, panels):
            mm = ocean_map(ax, lon, lat, grid(vals), ocean, title, cm, lo, hi_,
                           C.HYPOXIA_THRESHOLD if cm == "RdYlBu" else None)
            fig.colorbar(mm, ax=ax, shrink=0.6)
            ax.set_ylim(lat[z["rows"].min()] - 0.5, lat[z["rows"].max()] + 0.5)
            ax.set_xlim(lon[z["cols"].min()] - 0.5, lon[z["cols"].max()] + 0.5)
        fig.suptitle(f"Forecast issued {z['issue_day']} for {h} days later (test year)")
        save(fig, "fig5_forecast_maps.png")
        fig, ax = plt.subplots(figsize=(11, 3.4))
        t = pd.to_datetime(z["ts_days"])
        ax.plot(t, z["ts_actual"], color="#1a1a1a", lw=1.5, label="actual")
        ax.plot(t, z["ts_stgcn"], color=COL["stgcn"], lw=1.5, label=f"ST-GCN ({h}-day ahead)")
        ax.plot(t, z["ts_persistence"], color=COL["persistence"], lw=1, ls=":", label="persistence")
        ax.axhline(C.HYPOXIA_THRESHOLD, color="#c2c2c2", ls="--", lw=1.5)
        ax.text(t[0], C.HYPOXIA_THRESHOLD + 3, "hypoxia threshold", fontsize=8, color="#666")
        ax.set_ylabel("Bottom O₂ (mmol m⁻³)")
        ax.set_title(f"Most hypoxia-prone shelf cell ({float(z['ts_node_lat']):.2f}°N, {float(z['ts_node_lon']):.2f}°E), test years")
        ax.legend(frameon=False, fontsize=8)
        save(fig, "fig6_forecast_timeseries.png")


def fig_omp():
    p = R / "omp_scaling.csv"
    if not p.exists():
        return print("  skip OpenMP (no csv)")
    d = pd.read_csv(p)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for ds, ls in zip(d.dataset.unique(), ["-", "--", ":"]):
        t = d[(d.dataset == ds) & (d.stage == "total")]
        for sch, c in (("static", "#888780"), ("dynamic", "#257de0"), ("guided", "#00b894")):
            s = t[t.schedule == sch].sort_values("threads")
            axs[0].plot(s.threads, s.speedup, ls, color=c, marker="o", ms=4, label=f"{sch} ({ds})")
            axs[1].plot(s.threads, s.efficiency, ls, color=c, marker="o", ms=4)
        th = np.sort(t.threads.unique())
        axs[0].plot(th, th, color="#c2c2c2", lw=1, ls=(0, (6, 4)), label="ideal")
    axs[0].set_xlabel("Threads"); axs[0].set_ylabel("Speedup vs sequential"); axs[0].legend(frameon=False, fontsize=7)
    axs[1].set_xlabel("Threads"); axs[1].set_ylabel("Parallel efficiency"); axs[1].set_ylim(0, 1.2)
    fig.suptitle("OpenMP preprocessing: mask + regrid + float4 pack + CSR build")
    save(fig, "fig7_openmp_scaling.png")
    best = d[d.stage == "total"].sort_values("speedup").iloc[-1]
    summary.append(f"- OpenMP best: {best.speedup:.1f}x on {best.threads} threads ({best.schedule} schedule, {best.dataset} data)")
    st = d[(d.schedule != "sequential") & (d.stage != "total")]
    if len(st):
        mx = st.threads.max()
        bars = st[st.threads == mx].pivot_table(index="stage", columns="schedule", values="speedup")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars.reindex(["mask", "regrid", "pack", "csr"]).plot.bar(ax=ax, color=["#257de0", "#00b894", "#888780"], width=0.7)
        ax.set_ylabel(f"Speedup at {mx} threads"); ax.set_xlabel(""); ax.legend(frameon=False, fontsize=8)
        ax.set_title("Per-stage speedup by scheduling policy")
        save(fig, "fig8_openmp_stages.png")


def fig_cuda():
    p = R / "cuda_spmm.csv"
    if p.exists():
        d = pd.read_csv(p)
        Fs = sorted(d.features.unique())
        fig, axs = plt.subplots(1, len(Fs), figsize=(4 * len(Fs), 3.8), sharey=True)
        axs = np.atleast_1d(axs)
        syn = d[d.graph == "synthetic_grid"]
        for ax, F in zip(axs, Fs):
            s = syn[syn.features == F]
            for impl in [i for i in COL if i in s.impl.unique()]:
                q = s[s.impl == impl].sort_values("nodes")
                ax.plot(q.nodes, q.time_ms, marker="o", ms=4, color=COL[impl], label=impl.replace("_", " "))
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Graph nodes"); ax.set_title(f"{F} features per node")
        axs[0].set_ylabel("SpMM time (ms, log)"); axs[0].legend(frameon=False, fontsize=7)
        fig.suptitle("Graph aggregation Z = A·X: CPU vs CUDA kernels")
        save(fig, "fig9_cuda_spmm.png")
        big = syn[syn.nodes == syn.nodes.max()]
        for F in Fs:
            b = big[(big.features == F) & big.impl.str.startswith("cuda")].sort_values("time_ms").iloc[0]
            summary.append(f"- SpMM, {int(b.nodes):,} nodes, F={F}: best GPU kernel {b.impl} = {b.speedup_vs_seq:.0f}x vs sequential CPU")
        real = d[d.graph == "ocean_real"]
        if len(real):
            b = real[real.impl.str.startswith("cuda")].sort_values("speedup_vs_seq").iloc[-1]
            summary.append(f"- Real upsampled ocean graph ({int(b.nodes):,} nodes): {b.impl} {b.speedup_vs_seq:.0f}x vs sequential")
    p = R / "cuda_streams.csv"
    if p.exists():
        d = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(8, 3.6))
        sync = d[d.method == "sync_pageable"].total_ms.iat[0]
        ax.axhline(sync, color="#888780", ls=(0, (6, 4)), lw=1.5)
        ax.text(1, sync, " synchronous, pageable", va="bottom", fontsize=8, color="#666")
        for meth, c in (("depth_first", "#f47230"), ("breadth_first", "#257de0"),
                        ("async_pinned", "#257de0")):
            s = d[d.method == meth].sort_values("streams")
            if len(s):
                ax.plot(s.streams, s.total_ms, marker="o", color=c, label=meth.replace("_", "-") + " issue order")
        ax.set_xlabel("CUDA streams"); ax.set_ylabel("Total time, all daily batches (ms)")
        ax.set_xscale("log", base=2); ax.legend(frameon=False, fontsize=8); ax.set_ylim(bottom=0)
        ax.set_title("Overlapping PCIe transfers with compute (1 copy engine)")
        save(fig, "fig10_cuda_streams.png")
        summary.append(f"- CUDA streams: {d.speedup_vs_sync.max():.2f}x faster than synchronous transfers")
    p = R / "cuda_regrid.csv"
    if p.exists():
        d = pd.read_csv(p)
        big = d[d.src_h == d.src_h.max()]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(big.impl.str.replace("_", "\n"), big.time_ms, color=[COL.get(i, "#888") for i in big.impl], width=0.6)
        ax.set_yscale("log"); ax.set_ylabel("Time (ms, log)")
        ax.set_title(f"Bilinear regrid {big.src_h.iat[0]}² → x{big.upsample.iat[0]} (float4)")
        save(fig, "fig11_regrid_texture.png")
        t = big.set_index("impl").time_ms
        summary.append(f"- Regrid: texture {t['cpu_sequential'] / t['cuda_texture']:.0f}x vs sequential, "
                       f"global-memory kernel {t['cpu_sequential'] / t['cuda_global']:.0f}x")


def fig_bigdata_and_training():
    p = R / "dask_scaling.csv"
    if p.exists():
        d = pd.read_csv(p)
        if "scheduler" not in d:
            d["scheduler"] = "threads"
        if "format" not in d:
            d["format"] = "netcdf"
        d["config"] = d.format + " + " + d.scheduler
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
        for cfg, c in (("netcdf + threads", "#888780"), ("netcdf + processes", "#f47230"), ("zarr + threads", "#257de0")):
            s = d[(d.config == cfg) & (d.chunk_days == 128)].sort_values("workers")
            if len(s):
                axs[0].plot(s.workers, s.seconds, marker="o", color=c, label=cfg)
        axs[0].set_xlabel("Dask workers"); axs[0].set_ylabel("Seconds"); axs[0].legend(frameon=False, fontsize=8)
        axs[0].set_title("Big-data stage: storage format x scheduler"); axs[0].set_ylim(bottom=0)
        best = d.sort_values("seconds").iloc[0]
        c = d[(d.config == best.config) & (d.workers == d.workers.max())].sort_values("chunk_days")
        axs[1].bar(c.chunk_days.astype(str) + " days", c.seconds, color="#00b894", width=0.5)
        axs[1].set_xlabel("Chunk size"); axs[1].set_ylabel("Seconds"); axs[1].set_title(f"Effect of chunk size ({best.config})")
        save(fig, "fig12_dask_scaling.png")
        base = d[(d.config == "netcdf + threads") & (d.workers == 1) & (d.chunk_days == 128)]
        if len(base):
            summary.append(f"- Dask: {base.GB_read.iat[0]:.2f} GB 4-D oxygen archive, {base.seconds.iat[0]:.1f} s (NetCDF, 1 worker) -> "
                           f"{best.seconds:.1f} s ({best.config}, {int(best.workers)} workers, {base.seconds.iat[0] / best.seconds:.1f}x)")
    p = R / "train_device_timing.csv"
    if p.exists():
        d = pd.read_csv(p)
        if len(d) == 2:
            r = d.set_index("device").ms_per_batch
            summary.append(f"- ST-GCN training step: CPU {r['cpu']:.0f} ms vs GPU {r['cuda']:.0f} ms per batch ({r['cpu'] / r['cuda']:.1f}x)")
    p = R / "training_history.csv"
    if p.exists():
        d = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for name, c in (("temporal_only", COL["temporal_only"]), ("stgcn", COL["stgcn"])):
            s = d[d.model == name]
            ax.plot(s.epoch, s.val_rmse, color=c, marker="o", ms=3, label=name.replace("_", " "))
        ax.set_xlabel("Epoch"); ax.set_ylabel("Validation RMSE (mmol m⁻³)"); ax.legend(frameon=False)
        ax.set_title("Training curves (validation year 2020)")
        save(fig, "fig13_training_curves.png")


def main():
    global SYNTH
    C.ensure_dirs()
    info = R / "bigdata_timing.json"
    if info.exists():
        SYNTH = json.loads(info.read_text()).get("synthetic", False)
    for f in (fig_oxygen_map, fig_hypoxic_area, fig_forecasts, fig_omp, fig_cuda, fig_bigdata_and_training):
        try:
            f()
        except Exception as e:  # keep going so one broken input doesn't block the rest
            print(f"  !! {f.__name__} failed: {type(e).__name__}: {e}")
    gi = R / "gpu_info.txt"
    head = ["# Results summary", "", f"Region: **{C.REGION['name']}** ({C.REGION['lat_min']}–{C.REGION['lat_max']}°N, "
            f"{C.REGION['lon_min']}–{C.REGION['lon_max']}°E)", ""]
    if SYNTH:
        head += ["> **WARNING: produced from SYNTHETIC test data. Do not report these numbers.**", ""]
    if gi.exists():
        head += [f"Hardware: GPU {gi.read_text().splitlines()[0]}", ""]
    (R / "SUMMARY.md").write_text("\n".join(head + summary) + "\n")
    print("\n".join(head + summary))


if __name__ == "__main__":
    main()
