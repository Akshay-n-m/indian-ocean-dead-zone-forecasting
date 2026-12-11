"""MACHINE LEARNING stage: train and evaluate the ST-GCN hypoxia forecaster.

Task: from the last 14 days of [chlorophyll, SST, bottom O2, currents u/v, depth,
season] at every shelf node, predict bottom O2 at every node 7 and 14 days ahead,
then classify hypoxia (O2 < 62.5 mmol m-3 ~ 2 mg/L).

Models compared on held-out years (2021-2022, never seen in training):
  persistence            O2(t + h) = O2(t)
  climatology            O2(t + h) = mean O2 for that day of year (train years)
  anomaly_persistence    climatology(t + h) + today's anomaly
  temporal_only          same network with the graph convolution switched off
  stgcn                  full directed, current-weighted ST-GCN

Outputs: results/forecast_metrics.csv, training_history.csv, train_device_timing.csv,
         predictions.npz, stgcn.pt
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dzp import config as C  # noqa: E402
from dzp.graph import edge_structure, SELF_WEIGHT  # noqa: E402
from dzp.metrics import all_metrics  # noqa: E402


# ------------------------------------------------------------------- data ----
def load_data():
    d = np.load(C.PROC_DIR / "dataset.npz")
    days = d["days"].astype("datetime64[D]")
    years = days.astype("datetime64[Y]").astype(int) + 1970
    months = days.astype("datetime64[M]").astype(int) % 12 + 1
    doy = (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) + 1
    T, N = d["o2"].shape
    season = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1)
    feats = np.stack([
        np.log10(np.maximum(d["chl"], 1e-3)), d["sst"], d["o2"], d["u"], d["v"],
        np.broadcast_to(d["depth"][None, :], (T, N)),
        np.broadcast_to(season[:, None, 0], (T, N)),
        np.broadcast_to(season[:, None, 1], (T, N)),
    ], axis=-1).astype(np.float32)                       # [T, N, 8]
    feats = np.nan_to_num(feats, nan=0.0)
    return dict(feats=feats, o2=np.nan_to_num(d["o2"]).astype(np.float32),
                u=np.nan_to_num(d["u"]).astype(np.float32), v=np.nan_to_num(d["v"]).astype(np.float32),
                rows=d["rows"], cols=d["cols"], lat=d["lat"], lon=d["lon"],
                grid_shape=tuple(int(x) for x in d["grid_shape"]), days=days, years=years,
                months=months, doy=doy, synthetic=bool(d["synthetic"]))


def climatology(o2, doy, train_mask, half_window=7):
    """Smoothed day-of-year mean per node from training days only."""
    N = o2.shape[1]
    s = np.zeros((367, N)); c = np.zeros((367, 1))
    np.add.at(s, doy[train_mask], o2[train_mask])
    np.add.at(c, doy[train_mask], 1)
    out = np.zeros_like(s)
    for k in range(1, 367):
        idx = [((k - 1 + o) % 366) + 1 for o in range(-half_window, half_window + 1)]
        out[k] = s[idx].sum(0) / np.maximum(c[idx].sum(0), 1)
    return out.astype(np.float32)


def sample_indices(D, split_years, horizons):
    T = len(D["years"])
    hmax = max(horizons)
    t = np.arange(C.INPUT_DAYS - 1, T - hmax)
    ok = np.isin(D["years"][t], split_years) & np.isin(D["years"][t + hmax], split_years)
    return t[ok]


# ------------------------------------------------------------------ model ----
def run(args):
    import torch
    from model.stgcn import STGCN, batch_adjacency

    torch.manual_seed(0)
    np.random.seed(0)
    C.ensure_dirs()
    D = load_data()
    H = args.horizons
    T, N, Cin = D["feats"].shape
    print(f"{T} days x {N} shelf nodes x {Cin} features | synthetic={D['synthetic']}")
    if N > 3000:
        print("WARNING: dense per-sample adjacency is memory-heavy for N > 3000; lower --batch")

    tr, va, te = (sample_indices(D, y, H) for y in (C.TRAIN_YEARS, C.VAL_YEARS, C.TEST_YEARS))
    print(f"samples  train {len(tr)}  val {len(va)}  test {len(te)}")
    train_day_mask = np.isin(D["years"], C.TRAIN_YEARS)

    # normalisation from training years only (no leakage)
    mu = D["feats"][train_day_mask].reshape(-1, Cin).mean(0)
    sd = D["feats"][train_day_mask].reshape(-1, Cin).std(0) + 1e-6
    mu[6:], sd[6:] = 0.0, 1.0                                  # season sin/cos stay as-is
    o2_mu, o2_sd = float(mu[2]), float(sd[2])

    gH, gW = D["grid_shape"]
    src, dst, ex, ey = edge_structure(D["rows"], D["cols"], gH, gW)
    print(f"graph: {N} nodes, {len(src)} candidate directed edges")

    dev = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("device:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU")
    to = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
    Fe = to((D["feats"] - mu) / sd)
    O2n = to((D["o2"] - o2_mu) / o2_sd)
    U, V = to(D["u"]), to(D["v"])
    g = dict(src=to(src, torch.long), dst=to(dst, torch.long), ex=to(ex), ey=to(ey))
    Ht = to(np.array(H), torch.long)
    lags = to(np.arange(C.INPUT_DAYS - 1, -1, -1), torch.long)

    def batch(ts, Fe=Fe, O2n=O2n, U=U, V=V, g=g, Ht=Ht, lags=lags):
        idx = ts[:, None] - lags[None, :]                      # [B, T_in]
        x = Fe[idx].permute(0, 3, 1, 2)                        # [B, C, T_in, N]
        Af, Ab = batch_adjacency(U[idx].mean(1), V[idx].mean(1), g["src"], g["dst"],
                                 g["ex"], g["ey"], N, SELF_WEIGHT)
        y = O2n[ts[:, None] + Ht[None, :]]                     # [B, nh, N]
        last = O2n[ts]                                         # [B, N]
        return x, Af, Ab, y, last

    def predict(model, ts_np, bs=64):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(ts_np), bs):
                ts = to(ts_np[i:i + bs], torch.long)
                x, Af, Ab, _, last = batch(ts)
                out.append((last[:, None, :] + model(x, Af, Ab)).cpu().numpy())
        return np.concatenate(out) * o2_sd + o2_mu             # [S, nh, N] in mmol m-3

    def train(use_graph, name):
        model = STGCN(Cin, C.INPUT_DAYS, len(H), use_graph=use_graph).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
        best, best_state, bad, hist = math.inf, None, 0, []
        y_val = D["o2"][va[:, None] + np.array(H)[None, :]]
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = np.random.permutation(tr)
            t0 = time.perf_counter()
            tot = 0.0
            for i in range(0, len(perm), args.batch):
                ts = to(perm[i:i + args.batch], torch.long)
                x, Af, Ab, y, last = batch(ts)
                loss = torch.mean((last[:, None, :] + model(x, Af, Ab) - y) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(ts)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ep_time = time.perf_counter() - t0
            val_rmse = float(np.sqrt(np.mean((predict(model, va) - y_val) ** 2)))
            sched.step(val_rmse)
            hist.append(dict(model=name, epoch=ep, train_mse_norm=tot / len(perm),
                             val_rmse=val_rmse, epoch_seconds=ep_time))
            print(f"  [{name}] epoch {ep:>3}  train {tot / len(perm):.4f}  val RMSE {val_rmse:6.2f}  ({ep_time:.1f}s)")
            if val_rmse < best - 1e-3:
                best, bad = val_rmse, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= args.patience:
                    print(f"  [{name}] early stop")
                    break
        model.load_state_dict(best_state)
        return model, hist

    histories = []
    models = {}
    for name, use_graph in (("temporal_only", False), ("stgcn", True)):
        print(f"training {name} ...")
        models[name], h = train(use_graph, name)
        histories += h
    torch.save({"state_dict": models["stgcn"].state_dict(), "mu": mu, "sd": sd,
                "horizons": H, "input_days": C.INPUT_DAYS}, C.RESULTS_DIR / "stgcn.pt")

    # ------------------------------------------------------------ evaluate ---
    clim = climatology(D["o2"], D["doy"], train_day_mask)
    Harr = np.array(H)
    def baselines(ts):
        tgt = ts[:, None] + Harr[None, :]
        last = D["o2"][ts]
        cl_t = clim[D["doy"][tgt]]                             # [S, nh, N]
        return {"persistence": np.repeat(last[:, None, :], len(H), 1),
                "climatology": cl_t,
                "anomaly_persistence": cl_t + (last - clim[D["doy"][ts]])[:, None, :]}

    def evaluate(ts):
        preds = baselines(ts)
        for name, m in models.items():
            preds[name] = predict(m, ts)
        return preds, D["o2"][ts[:, None] + Harr[None, :]]

    val_preds, val_true = evaluate(va)
    sigma = {h: float(np.sqrt(np.mean((val_preds["stgcn"][:, i] - val_true[:, i]) ** 2))) for i, h in enumerate(H)}
    test_preds, test_true = evaluate(te)

    # Cells hypoxic on 1-95 % of TRAINING days are "seasonal". Cells hypoxic almost always
    # (outer shelf inside the permanent Arabian Sea oxygen-minimum zone) or never are trivial
    # to predict and inflate scores, so they are reported separately.
    hyp_freq = (D["o2"][train_day_mask] < C.HYPOXIA_THRESHOLD).mean(0)
    seasonal = (hyp_freq >= 0.01) & (hyp_freq <= 0.95)
    permanent = hyp_freq > 0.95
    print(f"nodes: {seasonal.sum()} seasonal, {permanent.sum()} permanently hypoxic, "
          f"{(~seasonal & ~permanent).sum()} never hypoxic (training years)")
    node_sets = {"all_nodes": np.ones(N, bool), "seasonal_nodes": seasonal}

    rows = []
    tgt_month = D["months"][te[:, None] + Harr[None, :]]
    for name, P in test_preds.items():
        for i, h in enumerate(H):
            for subset, m in (("all_days", np.ones(len(te), bool)),
                              ("monsoon_jun_nov", (tgt_month[:, i] >= 6) & (tgt_month[:, i] <= 11))):
                for nodes_name, nm in node_sets.items():
                    met = all_metrics(test_true[m, i][:, nm], P[m, i][:, nm], C.HYPOXIA_THRESHOLD)
                    rows.append(dict(model=name, horizon_days=h, subset=subset, nodes=nodes_name,
                                     n_samples=int(m.sum()), n_nodes=int(nm.sum()), **met))
    import pandas as pd
    met_df = pd.DataFrame(rows)
    met_df.to_csv(C.RESULTS_DIR / "forecast_metrics.csv", index=False)
    pd.DataFrame(histories).to_csv(C.RESULTS_DIR / "training_history.csv", index=False)
    for nodes_name in node_sets:
        show = met_df[(met_df.subset == "monsoon_jun_nov") & (met_df.nodes == nodes_name)][
            ["model", "horizon_days", "MAE", "RMSE", "precision", "recall", "F1"]]
        print(f"\nTEST (2021-2022, monsoon season, {nodes_name}):\n" + show.to_string(index=False, float_format="%.3f"))

    # --------------------------------------------- maps + time series -------
    hi = len(H) - 1
    hyp_counts = (test_true[:, hi] < C.HYPOXIA_THRESHOLD).sum(1)
    k = int(np.argmax(hyp_counts))
    from scipy.special import ndtr
    risk = {f"risk_{h}d": ndtr((C.HYPOXIA_THRESHOLD - test_preds["stgcn"][k, i]) / max(sigma[h], 1e-3))
            for i, h in enumerate(H)}
    node = int(np.argmin(D["o2"][np.isin(D["years"], C.TEST_YEARS)].mean(0)))
    np.savez_compressed(
        C.RESULTS_DIR / "predictions.npz",
        issue_day=D["days"][te[k]].astype(str), horizons=Harr,
        actual=test_true[k], stgcn=test_preds["stgcn"][k], persistence=test_preds["persistence"][k],
        anomaly_persistence=test_preds["anomaly_persistence"][k],
        rows=D["rows"], cols=D["cols"], grid_shape=np.array(D["grid_shape"]),
        ts_days=D["days"][te + H[hi]].astype(str), ts_actual=test_true[:, hi, node],
        ts_stgcn=test_preds["stgcn"][:, hi, node], ts_persistence=test_preds["persistence"][:, hi, node],
        ts_node_lat=D["lat"][node], ts_node_lon=D["lon"][node], sigma=np.array([sigma[h] for h in H]),
        seasonal=seasonal, permanent=permanent, synthetic=D["synthetic"], **risk)
    # every test forecast, for the dead-zone counting/tracking analysis (viz/dead_zones.py)
    np.savez_compressed(
        C.RESULTS_DIR / "test_forecasts.npz",
        issue_days=D["days"][te].astype(str), horizons=Harr, actual=test_true.astype(np.float32),
        stgcn=test_preds["stgcn"].astype(np.float32),
        persistence=test_preds["persistence"].astype(np.float32),
        anomaly_persistence=test_preds["anomaly_persistence"].astype(np.float32),
        rows=D["rows"], cols=D["cols"], grid_shape=np.array(D["grid_shape"]))

    # ------------------------------------------------ GPU vs CPU training ---
    timing = []
    if not args.skip_device_timing:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dname in devices:
            dv = torch.device(dname)
            m = STGCN(Cin, C.INPUT_DAYS, len(H)).to(dv)
            opt = torch.optim.Adam(m.parameters(), 1e-3)
            mv = lambda a: a.to(dv)
            gg = {k2: mv(v2) for k2, v2 in g.items()}
            FeD, O2D, UD, VD, HtD, lagD = map(mv, (Fe, O2n, U, V, Ht, lags))
            nb = 5 if C.QUICK else 20
            for it in range(nb + 2):
                if it == 2:
                    if dname == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                ts = torch.as_tensor(np.random.choice(tr, args.batch), device=dv)
                x, Af, Ab, y, last = batch(ts, FeD, O2D, UD, VD, gg, HtD, lagD)
                loss = torch.mean((last[:, None, :] + m(x, Af, Ab) - y) ** 2)
                opt.zero_grad(); loss.backward(); opt.step()
            if dname == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / nb * 1000
            timing.append(dict(device=dname, ms_per_batch=ms, batch_size=args.batch, nodes=N,
                               cpu_threads=torch.get_num_threads()))
            print(f"training step on {dname}: {ms:.1f} ms/batch")
        pd.DataFrame(timing).to_csv(C.RESULTS_DIR / "train_device_timing.csv", index=False)

    (C.RESULTS_DIR / "model_info.json").write_text(json.dumps(dict(
        nodes=N, features=Cin, input_days=C.INPUT_DAYS, horizons=H, train_samples=len(tr),
        val_samples=len(va), test_samples=len(te), val_sigma=sigma, device=str(dev),
        parameters=sum(p.numel() for p in models["stgcn"].parameters()),
        seasonal_nodes=int(seasonal.sum()), permanent_hypoxic_nodes=int(permanent.sum()),
        never_hypoxic_nodes=int((~seasonal & ~permanent).sum()),
        synthetic=D["synthetic"]), indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="*", default=C.HORIZONS)
    ap.add_argument("--epochs", type=int, default=5 if C.QUICK else 40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--cpu", action="store_true", help="force CPU training")
    ap.add_argument("--skip-device-timing", action="store_true")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
