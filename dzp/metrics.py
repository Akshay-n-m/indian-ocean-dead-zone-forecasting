"""Forecast evaluation metrics (regression + hypoxia detection)."""
import numpy as np


def regression_metrics(y_true, y_pred, mape_floor=5.0):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    err = y_pred - y_true
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    # MAPE masked on near-zero values to avoid division blow-ups
    m = np.abs(y_true) > mape_floor
    mape = 100.0 * np.mean(np.abs(err[m]) / np.abs(y_true[m])) if m.any() else np.nan
    return dict(MAE=mae, RMSE=rmse, MAPE=mape)


def hypoxia_metrics(y_true, y_pred, threshold):
    t = np.asarray(y_true).ravel() < threshold
    p = np.asarray(y_pred).ravel() < threshold
    tp = np.sum(t & p)
    fp = np.sum(~t & p)
    fn = np.sum(t & ~p)
    tn = np.sum(~t & ~p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    return dict(precision=precision, recall=recall, F1=f1, accuracy=acc,
                hypoxic_fraction=t.mean())


def all_metrics(y_true, y_pred, threshold):
    out = regression_metrics(y_true, y_pred)
    out.update(hypoxia_metrics(y_true, y_pred, threshold))
    return out
