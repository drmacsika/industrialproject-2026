"""Evaluation functions for Task R (pre-registered in results_r/preregistration.md).

Primary estimator (chosen by the user): one value per sample = the mean of the sample's passes or recordings; the
slope of a group is the geometric mean of value / amount over its samples; errors are log ratios. The program's pass
fit (straight line through zero on passes, suctionpeaks.volume.fit_slope, with leave-one-sample-out as in
suctionpeaks.samples) is computed next to it.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402,F401
from suctionpeaks.volume import fit_slope, loo_estimates  # noqa: E402

LEVEL = 0.90
MARGIN = (0.85, 1.15)


# ------------------------------------------------------------------ per sample
def per_sample(df: pd.DataFrame, col: str = "value") -> pd.DataFrame:
    """df: one row per pass with columns sample, group, amount, <col>. Returns one row per sample."""
    g = df.groupby("sample", sort=False).agg(group=("group", "first"), amount=("amount", "first"),
                                             value=(col, "mean"), passes=(col, "size"))
    g["y"] = g["value"] / g["amount"]
    return g.reset_index()


def _logy(ps):
    y = ps["y"].to_numpy(float)
    if len(y) == 0 or np.any(~np.isfinite(y)) or np.any(y <= 0):
        return None
    return np.log(y)


def gm_slope(ps: pd.DataFrame) -> float:
    ly = _logy(ps)
    return float(np.exp(ly.mean())) if ly is not None else float("nan")


def ls_slope(df: pd.DataFrame, col: str = "value") -> float:
    x, v = df[col].to_numpy(float), df["amount"].to_numpy(float)
    if len(x) == 0 or np.any(~np.isfinite(x)):
        return float("nan")
    return fit_slope(x, v)


# ------------------------------------------------------------------ intervals
def welch_ratio(ps_a: pd.DataFrame, ps_b: pd.DataFrame, level: float = LEVEL):
    """Ratio of the geometric-mean slopes a / b with a Welch-type t-interval on the per-sample log ratios."""
    la, lb = _logy(ps_a), _logy(ps_b)
    if la is None or lb is None or len(la) < 2 or len(lb) < 2:
        return dict(ratio=float("nan"), lo=float("nan"), hi=float("nan"), df=float("nan"))
    d = la.mean() - lb.mean()
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1)) if se > 0 else len(la) + len(lb) - 2
    t = stats.t.ppf(0.5 + level / 2, dof)
    return dict(ratio=float(np.exp(d)), lo=float(np.exp(d - t * se)), hi=float(np.exp(d + t * se)), df=float(dof))


def jackknife_ls_ratio(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str = "value", level: float = LEVEL):
    """Ratio of the program's pass-fit slopes a / b, with an approximate interval: delete-one-sample jackknife of the
    log ratio within each group, t with min(n_a, n_b) - 1 degrees of freedom."""
    ka, kb = ls_slope(df_a, col), ls_slope(df_b, col)
    if not (ka > 0 and kb > 0):
        return dict(ratio=float("nan"), lo=float("nan"), hi=float("nan"))
    var = 0.0
    ns = []
    for df, other, is_a in ((df_a, kb, True), (df_b, ka, False)):
        samples = df["sample"].unique()
        ns.append(len(samples))
        th = []
        for s in samples:
            k = ls_slope(df[df["sample"] != s], col)
            th.append(np.log(k / other) if is_a else np.log(other / k))
        th = np.array(th)
        var += (len(th) - 1) / len(th) * ((th - th.mean()) ** 2).sum()
    se = np.sqrt(var)
    t = stats.t.ppf(0.5 + level / 2, max(1, min(ns) - 1))
    lr = np.log(ka / kb)
    return dict(ratio=float(ka / kb), lo=float(np.exp(lr - t * se)), hi=float(np.exp(lr + t * se)))


def verdict(lo: float, hi: float, margin=MARGIN) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "no value"
    if margin[0] <= lo and hi <= margin[1]:
        return "fits"
    if hi < margin[0] or lo > margin[1]:
        return "fails"
    return "inconclusive"


# ------------------------------------------------------------------ errors
def err_stats(est, true) -> dict:
    est, true = np.asarray(est, float), np.asarray(true, float)
    ok = np.isfinite(est) & (est > 0)
    if not ok.all():
        return dict(rms_log=float("nan"), rmse=float("nan"), worst=float("nan"), bias_pct=float("nan"), n=int(len(est)))
    le = np.log(est / true)
    e = est - true
    return dict(rms_log=float(np.sqrt((le ** 2).mean())), rmse=float(np.sqrt((e ** 2).mean())),
                worst=float(np.abs(e).max()), bias_pct=float((np.exp(le.mean()) - 1) * 100), n=int(len(est)))


def loo_gm(ps: pd.DataFrame) -> np.ndarray:
    """Leave-one-sample-out estimates (geometric-mean slope of the other samples of the same table)."""
    est = np.full(len(ps), np.nan)
    for i in range(len(ps)):
        k = gm_slope(ps.drop(index=ps.index[i]))
        if k > 0:
            est[i] = ps["value"].iloc[i] / k
    return est


def loo_ls_per_sample(df: pd.DataFrame, col: str = "value") -> pd.DataFrame:
    """The program's leave-one-sample-out (pass fit, samples.evaluate_material): per-sample mean of pass estimates."""
    d = df.rename(columns={"amount": "volume"}).reset_index(drop=True)
    if d[col].isna().any():
        return pd.DataFrame(columns=["sample", "true", "est"])
    est = loo_estimates(d, col, "sample")
    d = d.assign(_est=est)
    return d.groupby("sample", sort=False).agg(true=("volume", "first"), est=("_est", "mean")).reset_index()


def holdout_gm(ps_train: pd.DataFrame, ps_test: pd.DataFrame) -> np.ndarray:
    k = gm_slope(ps_train)
    return ps_test["value"].to_numpy(float) / k if k > 0 else np.full(len(ps_test), np.nan)


def holdout_ls(df_train: pd.DataFrame, df_test: pd.DataFrame, col: str = "value") -> pd.DataFrame:
    k = ls_slope(df_train, col)
    d = df_test.assign(_est=df_test[col].to_numpy(float) / k)
    return d.groupby("sample", sort=False).agg(true=("amount", "first"), est=("_est", "mean")).reset_index()


# ------------------------------------------------------------------ separation (user note 5)
def separation(a, b) -> dict:
    """How well a quantity separates two sets of samples: |difference of means| / pooled within-group spread, and the
    rank separation (AUC, reported as max(AUC, 1 - AUC)). a and b are per-sample values on a log scale."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return dict(d=float("nan"), auc=float("nan"))
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    gt = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
    return dict(d=float(abs(a.mean() - b.mean()) / sp) if sp > 0 else float("inf"), auc=float(max(gt, 1 - gt)))
