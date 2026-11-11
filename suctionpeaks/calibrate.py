from __future__ import annotations

import numpy as np

CONCENTRATION = {"high": 4.86, "middle": 1.02}

# (concentration class, true volume ml, area with plateaus corrected) from last year's results table
LAST_YEAR = [
    ("high", 4, 275238134.0),
    ("high", 4, 394857294.0),
    ("high", 2, 194686107.0),
    ("high", 1, 91777984.0),
    ("high", 1, 83971951.0),
    ("middle", 3, 60069782.0),
    ("middle", 2, 34137923.0),
    ("middle", 1, 17035709.0),
    ("middle", 1, 17624664.0),
]


def normalise(area: np.ndarray, klass: list[str]) -> np.ndarray:
    return np.asarray(area, float) / np.array([CONCENTRATION[k] for k in klass])


def fit_through_origin(x: np.ndarray, y: np.ndarray) -> float:
    """Slope k of y = k * x (least squares, no intercept)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float((x * y).sum() / (x * x).sum())


def leave_one_out(area: np.ndarray, volume: np.ndarray, klass: list[str]) -> np.ndarray:
    """Predict each recording's volume from a fit that never saw it."""
    x = normalise(area, klass)
    y = np.asarray(volume, float)
    pred = np.empty_like(y)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        k = fit_through_origin(x[m], y[m])
        pred[i] = k * x[i]
    return pred


def estimate_volume(area: float, klass: str, k: float) -> float:
    return k * area / CONCENTRATION[klass]


def report(rows=LAST_YEAR) -> dict:
    klass = [r[0] for r in rows]
    vol = np.array([r[1] for r in rows], float)
    area = np.array([r[2] for r in rows], float)
    k = fit_through_origin(normalise(area, klass), vol)
    fit_pred = k * normalise(area, klass)
    loo = leave_one_out(area, vol, klass)
    return {
        "k_ml_per_normalised_area": k,
        "fit_error_ml": (fit_pred - vol).round(2).tolist(),
        "leave_one_out_pred_ml": loo.round(2).tolist(),
        "leave_one_out_error_ml": (loo - vol).round(2).tolist(),
        "leave_one_out_rmse_ml": float(np.sqrt(np.mean((loo - vol) ** 2))),
        "leave_one_out_mean_abs_error_ml": float(np.mean(np.abs(loo - vol))),
    }
