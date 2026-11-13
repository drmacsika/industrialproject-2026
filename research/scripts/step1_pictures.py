"""Step 1 of Task R: what are the wide peaks of the weak groups (phantom middle and tumour)?

Research only. It changes nothing in the program and writes only under results_r/.

How to run (from the project folder):

    PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=<a scratch folder> .venv/bin/python results_r/scripts/step1_pictures.py

What it does, in this order:
  1. Phantom passes (high and middle). For every threshold-85 cluster head (valid detections only) it finds the
     "event": the run around the head where the 2 ms smoothed adc2 stays at or above 0.5 x the head height, searched
     up to 2 s on each side (no cap). It measures the event (see describe()). It does the same for threshold-20 cluster
     heads that lie more than 50 ms from every valid threshold-85 detection ("extra20": what the low threshold adds).
  2. Single-piece template: the median of the height-normalised isolated pulses of phantom high
     (common.isolated_pulses). Every event is then fitted with one template and with sums of 2 to 5 shifted
     templates (greedy choice of the shifts, amplitudes by non-negative least squares).
  3. Reference cases, all without tumour data:
       single piece   isolated phantom-high pulses;
       merged pieces  synthetic sums of 2 to 5 templates (random spacings and heights) plus real flow noise;
       flow artefact  threshold-20 cluster heads in the Big pieces water and zero windows;
       (check only)   threshold-85 cluster heads in the Big pieces middle, high and low windows (15 pieces each).
  4. The numeric rules of the classes are fixed from these references and saved to results_r/tables/step1_rules.json.
  5. Only then the tumour recordings are opened, measured and classified with the rules read back from that file.
  6. Pictures (results_r/pictures/step1_*.png) and tables (results_r/tables/wide_events.csv,
     step1_fractions.csv, step1_reference_events.csv, step1_picture_windows.csv).

The random choices use a fixed seed (SEED). Tumour amounts are never used (the tumour rows have none).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.signal import fftconvolve, find_peaks

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 20261112
FS = C.FS
DPI = 110

HALF = 0.5                # event = run where s2 >= HALF x head height
SEARCH_S = 2.0            # ... searched up to this far on each side (uncapped)
SUBPROM = 0.2             # sub-maxima: prominence >= SUBPROM x head height
SUBDIST_MS = 5.0          # ... at least this far apart (the program's minimum distance)
CORR_PAD_MS = 50.0        # adc2 / lagged adc1 correlation over the event +- this
FIT_PAD_MS = 20.0         # template fit over the event +- this
DEC = 25                  # template fit at 50 kHz / 25 = 2 kHz
KMAX = 5                  # up to 5 templates
TPL_HALF_MS = 150.0       # template support before trimming
TPL_TRIM = 0.02           # template set to 0 beyond its first drop below this on each side
EXTRA_GAP_S = 0.05        # extra20: more than 50 ms from every valid threshold-85 detection
WIDE_FACTOR = 3.0         # wide = duration > 3 x |lag| of the pass
COPY_MIN = 0.5            # adc1 copy searched from 0.5 x |pass lag| (same sign as the pass lag) ...
COPY_MAXF = 2.0           # ... up to max(COPY_MAXF x |pass lag|, COPY_MAXF x event duration) ...
OWN_LAG_MAX_MS = 250.0    # ... and never beyond this delay
COPY_DEC = 10             # ... at 50 kHz / 10 = 5 kHz
K_MAX = 30.0              # largest template stretch
NULL_OFFSET_S = (1.0, 3.0)  # null copy score: adc1 taken this far away
N_TRAIN = 3               # dense train: at least 3 sub-maxima ("no or few" = at most 2 for a slow bump)
REF_Q = 97.5              # single-piece and merged limits: this percentile of the reference set
N_SYNTH_PER_K = 300       # synthetic merges per number of pieces (2 to 5)
N_RANDOM = 12
N_WIDE = 6
N_OVERLAY = 50
WIDE_ROLL = 15
WIDE_SEP_S = 6.0          # wide windows of one recording at least this far apart (strips do not overlap)

CLASSES = ["single", "merged", "dense_train", "slow_bump", "stuck", "artefact", "unclear"]
CLASS_COLOR = {"single": "#2a78d6", "merged": "#1baf7a", "dense_train": "#eb6834", "slow_bump": "#eda100",
               "stuck": "#e87ba4", "artefact": "#52514e", "unclear": "#b9b8b2"}
GROUP_LABEL = {"phantom_high": "phantom high", "phantom_middle": "phantom middle", "tumour_high": "tumour"}
COL2, COL1, COLSH, COLPL, COLRISE = "#2a78d6", "#eb6834", "#6250d6", "#eda100", "#52514e"
RULES_PATH = os.path.join(C.TABLES, "step1_rules.json")


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ template fit
class Template:
    """Single-piece template (height 1 at the centre), cut to where it is not zero. dec_at(k) gives it at 2 kHz,
    stretched in time by k (a piece moving k times slower is k times longer)."""

    def __init__(self, full: np.ndarray, centre: int):
        nz = np.flatnonzero(full)
        a, b = int(nz[0]), int(nz[-1]) + 1
        self.full, self.centre = full[a:b].astype(np.float64), centre - a
        above = np.where(self.full >= 0.5)[0]
        self.fwhm_ms = (above[-1] - above[0] + 1) / FS * 1000.0
        self._cache = {}

    def dec_at(self, k: float = 1.0):
        k = round(float(k), 1)
        if k not in self._cache:
            half = max(self.centre, len(self.full) - 1 - self.centre)
            m = int(np.ceil(half * k / DEC))
            u = self.centre + np.arange(-m, m + 1) * DEC / k
            T = np.interp(u, np.arange(len(self.full)), self.full, left=0.0, right=0.0)
            self._cache[k] = (T, m)
        return self._cache[k]


def fit_templates(y: np.ndarray, T: np.ndarray, c: int, kmax: int = KMAX) -> list:
    """Relative residual ||y - fit||^2 / ||y||^2 for 1..kmax shifted copies of T (centre index c): greedy shifts,
    non-negative least-squares amplitudes."""
    y = np.asarray(y, np.float64)
    n, M = len(y), len(T)
    ny = float((y * y).sum())
    if n < 3 or ny <= 0:
        return [np.nan] * kmax
    pl, pr = np.zeros(c), np.zeros(M - 1 - c)
    normsq = np.correlate(np.concatenate([pl, np.ones(n), pr]), T * T, "valid")
    cols, taus, out = [], [], []
    r = y.copy()
    for _ in range(kmax):
        cr = np.correlate(np.concatenate([pl, r, pr]), T, "valid")
        gain = np.where(cr > 0, cr * cr / np.maximum(normsq, 1e-12), 0.0)
        if taus:
            gain[taus] = 0.0
        tau = int(np.argmax(gain))
        if gain[tau] <= 0:
            out.append(out[-1] if out else 1.0)
            continue
        z = np.zeros(n)
        lo = tau - c
        a, b = max(0, lo), min(n, lo + M)
        z[a:b] = T[a - lo:b - lo]
        taus.append(tau)
        cols.append(z)
        A = np.stack(cols, 1)
        amp, _ = nnls(A, y)
        r = y - A @ amp
        out.append(float((r * r).sum() / ny))
    return out


# ------------------------------------------------------------------ event descriptors
def event_bounds(s, i, level, W):
    n = len(s)
    lo, hi = max(0, i - W), min(n, i + W + 1)
    left = s[lo:i + 1][::-1] < level
    right = s[i:hi] < level
    trunc = False
    if left.any():
        L = i - int(np.argmax(left)) + 1
    else:
        L, trunc = lo, True
    if right.any():
        R = i + int(np.argmax(right)) - 1
    else:
        R, trunc = hi - 1, True
    return L, R, trunc


def _dec(x: np.ndarray, q: int) -> np.ndarray:
    m = len(x) // q
    return x[:m * q].astype(np.float64).reshape(m, q).mean(1)


def lagged_corr(x: np.ndarray, yext: np.ndarray) -> np.ndarray:
    """Pearson correlation of x with every window of yext of the same length (k = 0 .. len(yext) - len(x))."""
    m = len(x)
    xc = x - x.mean()
    sx = np.sqrt((xc * xc).sum())
    if sx <= 0 or len(yext) < m:
        return np.full(max(0, len(yext) - m + 1), np.nan)
    num = fftconvolve(yext, xc[::-1], mode="valid")
    cs = np.concatenate([[0.0], np.cumsum(yext)])
    cs2 = np.concatenate([[0.0], np.cumsum(yext * yext)])
    s1, s2 = cs[m:] - cs[:-m], cs2[m:] - cs2[:-m]
    sy = np.sqrt(np.maximum(s2 - s1 * s1 / m, 1e-12))
    return num / (sx * sy)


def copy_scores(s2, s1, a, b, lag_n, i, dur_n):
    """Lagged copy of the event on adc1. adc1 is shifted by every delay with the sign of the pass lag, from
    COPY_MIN x |pass lag| up to max(COPY_MAXF x |pass lag|, COPY_MAXF x event duration), at most OWN_LAG_MAX_MS
    (each piece has its own delay; a slow piece is long and has a long delay), at 5 kHz.
    corr_best: the largest correlation of adc2 over [a, b) with the shifted adc1; own_lag_ms: that delay (signed).
    corr_null: the same search with adc1 taken 1 to 3 s away (random, seeded by the event index): what an unrelated
    stretch of adc1 gives."""
    n = len(s2)
    q = COPY_DEC
    m = abs(lag_n)
    lo = max(q, int(np.floor(COPY_MIN * m / q)) * q)
    hi = min(OWN_LAG_MAX_MS * FS / 1000, COPY_MAXF * max(m, dur_n))
    hi = max(lo + q, int(np.ceil(hi / q)) * q)
    lo_sh, hi_sh = (lo, hi) if lag_n >= 0 else (-hi, -lo)
    a, b = max(a, -lo_sh), min(b, n - hi_sh)
    b = a + ((b - a) // q) * q
    if b - a < 3 * q:
        return np.nan, np.nan, np.nan
    x = _dec(s2[a:b], q)
    cc = lagged_corr(x, _dec(s1[a + lo_sh:b + hi_sh], q))
    if not np.isfinite(cc).any():
        return np.nan, np.nan, np.nan
    k = int(np.nanargmax(cc))
    best, own = float(cc[k]), (lo_sh + k * q) / FS * 1000.0
    rng = np.random.default_rng([SEED, int(i)])
    null = np.nan
    off = int(rng.uniform(NULL_OFFSET_S[0], NULL_OFFSET_S[1]) * FS)
    for sgn in ((1, -1) if rng.random() < 0.5 else (-1, 1)):
        o = sgn * off
        if a + o + lo_sh >= 0 and b + o + hi_sh <= n:
            cn = lagged_corr(x, _dec(s1[a + o + lo_sh:b + o + hi_sh], q))
            null = float(np.nanmax(cn)) if np.isfinite(cn).any() else np.nan
            break
    return best, own, null


def describe(s2, s1, keep, i, lag_n, tpl: Template | None = None) -> dict:
    """Descriptors of the event around index i (a cluster head). s2, s1: 2 ms smoothed adc2, adc1 minus baseline.
    lag_n: pass lag in samples (adc1 later when positive)."""
    n = len(s2)
    j0, j1 = max(0, i - 5), min(n, i + 6)
    i = j0 + int(np.argmax(s2[j0:j1]))
    h = float(s2[i])
    L, R, trunc = event_bounds(s2, i, HALF * h, int(SEARCH_S * FS))
    seg = s2[L:R + 1]
    pk, _ = find_peaks(seg, prominence=SUBPROM * h, distance=max(1, int(SUBDIST_MS * FS / 1000)))
    n_sub = max(1, len(pk))
    valley = np.nan
    if len(pk) >= 2:
        valley = min(float(seg[pk[k]:pk[k + 1] + 1].min()) for k in range(len(pk) - 1)) / h
    pad = int(CORR_PAD_MS * FS / 1000)
    a, b = max(0, L - pad, -lag_n), min(n, R + 1 + pad, n - lag_n)
    corr, cgain = np.nan, np.nan
    if b - a > 10:
        x = s2[a:b].astype(np.float64)
        y = s1[a + lag_n:b + lag_n].astype(np.float64)
        sx, sy = x.std(), y.std()
        if sx > 0 and sy > 0:
            corr = float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))
        cgain = float((x * y).sum() / max(1e-9, (x * x).sum()))
    corr_best, own_lag, corr_null = copy_scores(s2, s1, max(0, L - pad), min(n, R + 1 + pad), lag_n, i, R - L + 1)
    k_speed = 1.0
    if np.isfinite(own_lag) and lag_n:
        k_speed = float(np.clip(abs(own_lag) / (abs(lag_n) / FS * 1000.0), 1.0, K_MAX))
    fp = int(FIT_PAD_MS * FS / 1000)
    fa, fb = max(0, L - fp), min(n, R + 1 + fp)
    yy = s2[fa:fb]
    m = len(yy) // DEC
    yd = yy[:m * DEC].reshape(m, DEC).mean(1).astype(np.float32)
    d = dict(i=i, L=L, R=R, height=h, dur_ms=(R - L + 1) / FS * 1000.0, truncated=bool(trunc), n_sub=int(n_sub),
             valley_rel=valley, corr_lag=corr, corr_best=corr_best, own_lag_ms=own_lag, corr_null=corr_null,
             k_speed=k_speed, copy_gain=cgain,
             plateau_frac=float(1.0 - keep[L:R + 1].mean()), _yd=yd)
    if tpl is not None:
        add_fit(d, tpl)
    return d


def add_fit(d: dict, tpl: Template):
    """Template fits with the template at the normal speed and stretched by k_speed (|own lag| / |pass lag|); the
    better of the two is kept for each number of templates."""
    y = d.pop("_yd")
    res = np.array(fit_templates(y, *tpl.dec_at(1.0)))
    d["res1_k1"] = float(res[0])
    if d.get("k_speed", 1.0) > 1.05:
        res = np.fmin(res, np.array(fit_templates(y, *tpl.dec_at(d["k_speed"]))))
    for k, v in enumerate(res, 1):
        d[f"res{k}"] = float(v)


def finish(d: dict, lag_ms: float):
    d["lag_ms"] = lag_ms
    d["lag_abs_ms"] = abs(lag_ms)
    d["dur_over_lag"] = d["dur_ms"] / abs(lag_ms) if lag_ms else np.nan
    ol = d.get("own_lag_ms", np.nan)
    d["dur_over_own_lag"] = d["dur_ms"] / abs(ol) if np.isfinite(ol) and ol else np.nan
    d["wide"] = bool(d["dur_ms"] > WIDE_FACTOR * abs(lag_ms))
    return d


def run_copy(s2, s1, keep, L, R, lag_n, g) -> tuple:
    """For a run where adc2 stays at or above 85 counts (samples L..R): its length (ms), and the adc1 level over the
    same run shifted by the pass lag, relative to gain x the adc2 level (medians): about 1 = adc1 shows the same level
    (material passing both spots), about 0 = nothing on adc1. run_copy_best: the largest such value over delays of the
    pass-lag sign from 0.5 x |pass lag| to min(1 s, 2 x run length) (slow material has long delays)."""
    n = len(s2)
    m2 = float(np.median(s2[L:R + 1]))
    run_ms = (R - L + 1) / FS * 1000.0

    def lev(sh):
        a, b = L + sh, R + 1 + sh
        if a < 0 or b > n or not np.isfinite(g) or g <= 0 or m2 <= 0:
            return np.nan
        return float(np.median(s1[a:b])) / (g * m2)

    c_lag = lev(lag_n)
    sgn = 1 if lag_n >= 0 else -1
    hi = int(min(FS, 2 * (R - L + 1)))
    lo = max(1, abs(lag_n) // 2)
    vals = [lev(sgn * int(x)) for x in np.linspace(lo, max(lo, hi), 24)]
    vals = [x for x in vals if np.isfinite(x)]
    best = max(vals) if vals else np.nan
    return float(L), float(R), run_ms, c_lag, best, float(1.0 - keep[L:R + 1].mean())


def detection_runs_table(dets: pd.DataFrame) -> pd.DataFrame:
    """Per unit and group: what the wide threshold-85 detections (program width_ms >= 150) sit on."""
    out = []
    groups = [((g, u), d) for (g, u), d in dets.groupby(["group", "unit"], sort=False)]
    groups += [((g, "ALL"), dets[dets["group"] == g]) for g in C.GROUPS]
    for (g, u), d in groups:
        w = d[d["width_ms"] >= 150]
        r = dict(group=g, unit=u, n_valid_det=len(d), n_wide_det=len(w), share_wide_det=len(w) / max(1, len(d)))
        if len(w):
            r.update(med_run85_ms=float(w["run85_ms"].median()), share_run_ge_300ms=float((w["run85_ms"] >= 300).mean()),
                     share_run_truncated_2s=float(w["run_truncated"].mean()),
                     med_dets_in_run=float(w["dets_in_run"].median()),
                     med_run_copy_lag=float(w["run_copy_lag"].median()),
                     med_run_copy_best=float(w["run_copy_best"].median()),
                     share_copy_best_lt_0_25=float((w["run_copy_best"] < 0.25).mean()),
                     share_copy_best_ge_0_5=float((w["run_copy_best"] >= 0.5).mean()),
                     share_run_touches_plateau=float((w["run_plateau_frac"] > 0).mean()),
                     med_base_rise=float(w["base_rise"].median()))
            ru = w.drop_duplicates(["id", "pass_no", "run_t0"])
            rk = d.assign(is_head=np.isclose(d["time_s"], d["head_t"])).groupby(["id", "pass_no", "run_t0"])["is_head"].sum()
            cl = rk.reindex(pd.MultiIndex.from_frame(ru[["id", "pass_no", "run_t0"]])).to_numpy()
            r.update(n_runs_with_wide_det=len(ru), med_run85_ms_per_run=float(ru["run85_ms"].median()),
                     med_clusters_per_run=float(np.median(cl)), share_runs_one_cluster=float(np.mean(cl <= 1)),
                     share_all_heads_on_these_runs=float(cl.sum() / max(1, np.isclose(d["time_s"], d["head_t"]).sum())),
                     share_runs_copy_best_lt_0_25=float((ru["run_copy_best"] < 0.25).mean()))
        nw = d[d["width_ms"] < 150]
        if len(nw):
            r.update(narrow_med_run85_ms=float(nw["run85_ms"].median()),
                     narrow_med_run_copy_best=float(nw["run_copy_best"].median()))
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ rules
def classify(e: dict, R: dict) -> str:
    c = e["corr_best"]
    if not np.isfinite(e.get("res5", np.nan)):
        return "unclear"
    if e["height"] <= R["h_art"] and e["dur_ms"] <= R["d_art"]:
        return "artefact"
    if not np.isfinite(c) or not np.isfinite(e["dur_over_own_lag"]):
        return "unclear"
    wide = e["dur_ms"] > R["wide_factor"] * e["lag_abs_ms"]
    if wide and c < R["c_copy_wide"]:
        return "stuck"
    if e["n_sub"] == 1 and e["res1"] <= R["r1_single"] and e["dur_over_own_lag"] <= R["d_single"]:
        return "single"
    if e["res5"] <= R["r5_merge"]:
        return "merged"
    if not wide:
        return "unclear"
    return "dense_train" if e["n_sub"] >= R["n_train"] else "slow_bump"


def youden(pos: np.ndarray, neg: np.ndarray) -> tuple:
    """Threshold c maximising P(pos >= c) - P(neg >= c); the midpoint between the two neighbouring values."""
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    v = np.unique(np.concatenate([pos, neg]))
    best, cbest = -2.0, np.nan
    for k, c in enumerate(v):
        j = np.mean(pos >= c) - np.mean(neg >= c)
        if j > best:
            best = j
            cbest = 0.5 * (c + v[k - 1]) if k > 0 else c
    return float(cbest), float(best)


# ------------------------------------------------------------------ passes
def head_pool(rows: pd.DataFrame, is_tumour: bool) -> pd.DataFrame:
    """All valid threshold-85 cluster heads of a set, with their pass and unit (sample or recording)."""
    out = []
    for row in rows.to_dict("records"):
        p = C.peaks_table(row["id"], 85)
        p = p[p["cluster_head"]]
        for w in C.pass_windows(row):
            q = p[(p["time_s"] >= w["b0"]) & (p["time_s"] < w["b1"])]
            out.append(pd.DataFrame(dict(id=row["id"], group=row["group"], pass_no=w["pass_no"],
                                         unit=row["id"] if is_tumour else row["sample"], time_s=q["time_s"].values)))
    return pd.concat(out, ignore_index=True)


def spread_pick(pool: pd.DataFrame, n: int, rng, min_sep_s: float = 1.0) -> pd.DataFrame:
    """n random heads, taking the units (samples or recordings) in turn, at least min_sep_s apart."""
    chosen = []
    units = list(pool["unit"].unique())
    rng.shuffle(units)
    k = 0
    while len(chosen) < n and k < 50 * n:
        u = units[k % len(units)]
        k += 1
        cand = pool[pool["unit"] == u]
        if chosen:
            bad = np.zeros(len(cand), bool)
            for c in chosen:
                bad |= (cand["id"].values == c["id"]) & (np.abs(cand["time_s"].values - c["time_s"]) < min_sep_s)
            cand = cand[~bad]
        if len(cand) == 0:
            continue
        chosen.append(cand.iloc[int(rng.integers(len(cand)))].to_dict())
    return pd.DataFrame(chosen)


def grab(sig, row, win, ctx, t_c: float, half_s: float, p85all: pd.DataFrame, extra20_t: np.ndarray) -> dict:
    """Signal pieces around t_c for the pictures."""
    n = len(sig.x2)
    ic = int(round(t_c * FS)) - sig.i0
    a, b = max(0, ic - int(half_s * FS)), min(n, ic + int(half_s * FS))
    lag_n = int(round(ctx["lag_ms"] / 1000 * FS))
    g = ctx.get("gain_xc", np.nan)
    if not (np.isfinite(g) and g > 0.03):
        g = ctx.get("h1h2_med85", np.nan)
    s1 = sig.s1(2.0)
    idx = np.clip(np.arange(a, b) + lag_n, 0, n - 1)
    t0, t1 = (sig.i0 + a) / FS, (sig.i0 + b) / FS
    q = p85all[(p85all["time_s"] >= t0) & (p85all["time_s"] < t1)]
    return dict(id=row["id"], group=row["group"], pass_no=win["pass_no"], t_c=t_c, t=(sig.i0 + np.arange(a, b)) / FS,
                x2=sig.x2[a:b].copy(), x1=sig.x1[a:b].copy(), s2=sig.s2(2.0)[a:b].copy(), s1=s1[a:b].copy(),
                s1sh=(s1[idx] / g).astype(np.float32), gain=float(g), lag_ms=ctx["lag_ms"],
                keep=sig.keep[a:b].copy(), rise=(sig.base_prog2[a:b] - sig.quiet2[a:b]).astype(np.float32),
                det=q[q["valid"]][["time_s", "height2"]].to_numpy(),
                plat=q[q["in_plateau"]][["time_s", "height2"]].to_numpy(),
                heads=q[q["valid"] & q["cluster_head"]][["time_s", "height2"]].to_numpy(),
                ex20=np.asarray([t for t in extra20_t if t0 <= t < t1]))


def sweep(rows: pd.DataFrame, tpl: Template | None, picks: pd.DataFrame | None, want_iso: bool, want_det: bool,
          half_s_for_picks: dict | None = None, measure: bool = True):
    """Measure every pass of a set. Returns events (list of dict), iso (list of (snippet, ref dict)), per-pass
    detection tables (for the wide-window choice), pass info, and picture pieces for the picks."""
    events, iso_snips, iso_refs, dets, passes, pieces = [], [], [], [], [], {}
    for row in rows.to_dict("records"):
        rec = C.safe_open(row)
        p85all = C.peaks_table(row["id"], 85, valid_only=False)
        p20 = C.peaks_table(row["id"], 20)
        for win in C.pass_windows(row, C.PAD_S, rec.n / FS):
            t_start = time.time()
            sig = C.load_signal(rec, win, "default")
            ctx = C.context(sig, row)
            lag_ms = float(ctx["lag_ms"])
            lag_n = int(round(lag_ms / 1000 * FS))
            s2, s1, keep = sig.s2(2.0), sig.s1(2.0), sig.keep
            n = len(s2)
            inb = (p85all["time_s"] >= win["b0"]) & (p85all["time_s"] < win["b1"])
            pp = p85all[inb]
            v = pp[pp["valid"]].sort_values("time_s")
            heads = v[v["cluster_head"]]
            vt = v["time_s"].to_numpy()
            ht = heads["time_s"].to_numpy()
            csize = v.groupby("cluster").size()
            q20 = p20[(p20["time_s"] >= win["b0"]) & (p20["time_s"] < win["b1"]) & p20["cluster_head"]]
            t20 = q20["time_s"].to_numpy()
            if len(vt):
                pos = np.searchsorted(vt, t20)
                dist = np.full(len(t20), np.inf)
                for o in (pos - 1, pos):
                    ok = (o >= 0) & (o < len(vt))
                    dist[ok] = np.minimum(dist[ok], np.abs(vt[o[ok]] - t20[ok]))
            else:
                dist = np.full(len(t20), np.inf)
            ex20 = q20[dist > EXTRA_GAP_S]
            base = dict(id=row["id"], group=row["group"], sample=row.get("sample", ""), pass_no=win["pass_no"])
            for kind, tab in ((("head85", heads), ("extra20", ex20)) if measure else ()):
                for r in tab.itertuples():
                    i = int(round(r.time_s * FS)) - sig.i0
                    if i < 0 or i >= n:
                        continue
                    d = describe(s2, s1, keep, i, lag_n, tpl)
                    tl, tr = (sig.i0 + d["L"]) / FS, (sig.i0 + d["R"]) / FS
                    d.update(base, kind=kind, time_s=float(r.time_s), height2_prog=float(r.height2),
                             width_ms_prog=float(r.width_ms), delay_ms_prog=float(r.delay_ms),
                             cluster_size=int(csize.get(r.cluster, 1)) if kind == "head85" else np.nan,
                             heads85_in_event=int(((ht >= tl) & (ht <= tr)).sum()),
                             base_rise=float(sig.base_prog2[i] - sig.quiet2[i]))
                    events.append(finish(d, lag_ms))
            if want_det:
                g = ctx.get("gain_xc", np.nan)
                if not (np.isfinite(g) and g > 0.03):
                    g = ctx.get("h1h2_med85", np.nan)
                udur = np.empty(len(v))
                runs = np.empty((len(v), 7))
                cache = {}
                for k, t in enumerate(vt):
                    i = int(round(t * FS)) - sig.i0
                    i = min(max(i, 0), n - 1)
                    L, R, _ = event_bounds(s2, i, HALF * float(s2[i]), int(SEARCH_S * FS))
                    udur[k] = (R - L + 1) / FS * 1000.0
                    L, R, tr = event_bounds(s2, i, 85.0, int(SEARCH_S * FS))
                    if (L, R) not in cache:
                        cache[(L, R)] = run_copy(s2, s1, keep, L, R, lag_n, g) + (float(tr),)
                    runs[k] = cache[(L, R)]
                ndet = pd.Series(list(zip(runs[:, 0], runs[:, 1]))).map(
                    pd.Series(list(zip(runs[:, 0], runs[:, 1]))).value_counts()).to_numpy()
                head_of = heads.set_index("cluster")["time_s"]
                dets.append(pd.DataFrame(dict(id=row["id"], group=row["group"], unit=row.get("sample", row["id"]),
                                              pass_no=win["pass_no"], time_s=vt, width_ms=v["width_ms"].to_numpy(),
                                              udur_ms=udur, head_t=v["cluster"].map(head_of).to_numpy(),
                                              run_t0=(sig.i0 + runs[:, 0]) / FS,
                                              run85_ms=runs[:, 2], run_copy_lag=runs[:, 3], run_copy_best=runs[:, 4],
                                              run_plateau_frac=runs[:, 5], run_truncated=runs[:, 6].astype(bool),
                                              dets_in_run=ndet,
                                              base_rise=sig.base_prog2[np.clip(np.round(vt * FS).astype(int) - sig.i0,
                                                                               0, n - 1)]
                                              - sig.quiet2[np.clip(np.round(vt * FS).astype(int) - sig.i0, 0, n - 1)])))
            if want_iso and row["group"] == "phantom_high":
                idx, hts, _ = C.local_maxima(s2, keep, C.FLOOR, C.MIN_DIST_MS)
                iso = C.isolated_pulses(sig, ctx["H"])
                vals, cnt = np.unique(hts, return_counts=True)
                uniq = set(vals[cnt == 1].tolist())
                pos_of = {float(hh): int(ii) for ii, hh in zip(idx, hts) if float(hh) in uniq}
                hw = int(TPL_HALF_MS / 1000 * FS)
                for hh in iso["height"].to_numpy():
                    i = pos_of.get(float(hh))
                    if i is None or i - hw < 0 or i + hw + 1 > n:
                        continue
                    iso_snips.append((s2[i - hw:i + hw + 1] / hh).astype(np.float32))
                    d = describe(s2, s1, keep, i, lag_n, None)
                    d.update(base, kind="ref_single", time_s=(sig.i0 + i) / FS)
                    iso_refs.append(finish(d, lag_ms))
            if picks is not None and len(picks):
                mine = picks[(picks["id"] == row["id"]) & (picks["pass_no"] == win["pass_no"])]
                ex_t = ex20["time_s"].to_numpy()
                for r in mine.itertuples():
                    pieces[(r.id, r.pass_no, round(r.time_s, 5), r.what)] = grab(
                        sig, row, win, ctx, r.time_s, half_s_for_picks[r.what], p85all, ex_t)
            passes.append(dict(base, lag_ms=lag_ms, gain_xc=ctx.get("gain_xc"), H=ctx["H"], n_iso=ctx["n_iso"],
                               base_rise_med=ctx["base_rise_med"], base_rise_p90=ctx["base_rise_p90"],
                               noise_quiet=ctx["noise_quiet"], plateau_frac=ctx["plateau_frac"],
                               n_heads85=len(heads), n_extra20=len(ex20)))
            log(f'  "{row["id"]}" pass {win["pass_no"]}: {len(heads)} heads, {len(ex20)} extra20, lag {lag_ms:.1f} ms '
                f'({time.time() - t_start:.1f} s)')
            del sig
    return events, iso_snips, iso_refs, dets, passes, pieces


# ------------------------------------------------------------------ references
def build_template(snips: list) -> Template:
    med = np.median(np.stack(snips), axis=0)
    c = len(med) // 2
    return Template(_trim(med, c), c)


def _trim(x: np.ndarray, c: int) -> np.ndarray:
    """Set a height-normalised pulse to 0 beyond its first drop below TPL_TRIM on each side of the centre c."""
    t = x.astype(np.float64).copy()
    bl = np.where(t[:c][::-1] < TPL_TRIM)[0]
    br = np.where(t[c:] < TPL_TRIM)[0]
    a = c - int(bl[0]) if len(bl) else 0
    b = c + int(br[0]) if len(br) else len(t) - 1
    t[:a] = 0.0
    t[b + 1:] = 0.0
    return t


def synthetic_merges(tpl: Template, snips: list, heights: np.ndarray, passes: pd.DataFrame, rng) -> list:
    """Sums of 2 to 5 single pieces with random spacings (0.5 x template FWHM to 50 ms, so the program would merge
    them) and random relative heights (0.3 to 1), scaled so the tallest point matches a random phantom-high head
    height, plus flow noise from the Big pieces water group. The pieces are real isolated phantom-high pulses drawn at
    random (height-normalised and trimmed like the template): the median template alone is too regular, real single
    pieces vary in width. adc1 = gain x the same sum delayed by a phantom-high pass lag, plus the adc1 flow noise."""
    noise = C.water_noise()
    n1, n2 = C.smooth(noise[:, 0], 2.0), C.smooth(noise[:, 1], 2.0)
    N = int(1.2 * FS)
    c0 = len(snips[0]) // 2
    lagg = passes[["lag_ms", "gain_xc"]].dropna().to_numpy()
    out = []
    for k in range(2, 6):
        for _ in range(N_SYNTH_PER_K):
            gaps = rng.uniform(0.5 * tpl.fwhm_ms, 50.0, k - 1) / 1000.0
            centres = np.concatenate([[0.0], np.cumsum(gaps)])
            centres = centres - centres.mean() + 0.6
            amps = rng.uniform(0.3, 1.0, k)
            clean = np.zeros(N)
            for c, aamp in zip(centres, amps):
                T = _trim(snips[int(rng.integers(len(snips)))], c0)
                ci = int(round(c * FS))
                lo = ci - c0
                a, b = max(0, lo), min(N, lo + len(T))
                clean[a:b] += aamp * T[a - lo:b - lo]
            clean *= rng.choice(heights) / clean.max()
            lag_ms, g = lagg[int(rng.integers(len(lagg)))]
            lag_n = int(round(lag_ms / 1000 * FS))
            o = int(rng.integers(len(n2) - N))
            s2 = (clean + n2[o:o + N]).astype(np.float32)
            sh = np.roll(clean, lag_n)
            s1 = (g * sh + n1[o:o + N]).astype(np.float32)
            i = int(np.argmax(clean))
            d = describe(s2, s1, np.ones(N, bool), i, lag_n, tpl)
            d.update(id="synthetic", group="synthetic", kind="ref_merged", n_pieces=k, pass_no=0, time_s=np.nan)
            out.append(finish(d, float(lag_ms)))
    return out


def bigpieces_events(tpl: Template):
    """Threshold-20 heads in the water and zero windows (flow artefacts) and threshold-85 heads in the piece windows
    (check). The lag is the median signed lag of the three piece windows."""
    row = C.load_rows("bigpieces").iloc[0].to_dict()
    rec = C.safe_open(row)
    wins = C.pass_windows(row)
    sigs, lags = {}, {}
    for w in wins:
        sigs[w["pass_no"]] = C.load_signal(rec, w, "default")
        lags[w["pass_no"]] = C.transit_lag(sigs[w["pass_no"]])[0]
    lag_pieces = float(np.median([lags[g] for g in ("middle", "high", "low")]))
    out = []
    for w in wins:
        g = w["pass_no"]
        sig = sigs[g]
        thr, kind = (20, "ref_artefact") if g in ("water", "zero") else (85, "bigpieces_check")
        lag_ms = lags[g] if kind == "bigpieces_check" else lag_pieces
        det = C.program_detections(rec, w, thr)
        heads = det[det["valid"] & det["cluster_head"]].sort_values("time_s")
        for r in heads.itertuples():
            i = int(round(r.time_s * FS)) - sig.i0
            if i < 0 or i >= len(sig.x2):
                continue
            d = describe(sig.s2(2.0), sig.s1(2.0), sig.keep, i, int(round(lag_ms / 1000 * FS)), tpl)
            d.update(id=row["id"], group="bigpieces", sample="", pass_no=g, kind=kind, time_s=float(r.time_s),
                     height2_prog=float(r.height2))
            out.append(finish(d, lag_ms))
        log(f"  Big pieces {g}: {len(heads)} heads at threshold {thr}, lag {lag_ms:.1f} ms")
    return out, lags


def fix_rules(single: pd.DataFrame, merged: pd.DataFrame, artefact: pd.DataFrame, ph_ev: pd.DataFrame) -> dict:
    h_art = float(np.percentile(artefact["height"], REF_Q))
    c_dur, j_dur = youden(-artefact["dur_ms"].to_numpy(float), -single["dur_ms"].to_numpy(float))
    pw = ph_ev[ph_ev["wide"]]
    c_wide, j_wide = youden(pw["corr_best"].to_numpy(float), pw["corr_null"].to_numpy(float))
    r1, j_r1 = youden(-single["res1"].to_numpy(float), -merged["res1"].to_numpy(float))
    R = dict(
        h_art=h_art,
        d_art=-c_dur,
        c_copy_wide=c_wide,
        d_single=float(np.nanpercentile(single["dur_over_own_lag"], REF_Q)),
        r1_single=-r1,
        r5_merge=float(np.percentile(merged["res5"], REF_Q)),
        n_train=N_TRAIN,
        wide_factor=WIDE_FACTOR,
    )
    R["how"] = {
        "h_art": f"{REF_Q} percentile of the heights of the flow artefacts (threshold-20 cluster heads in the Big "
                 f"pieces water and zero windows, n={len(artefact)})",
        "d_art": f"Youden threshold on the event duration (ms): flow artefacts (shorter) against isolated "
                 f"phantom-high pulses (n={len(single)}); J = {j_dur:.3f}",
        "c_copy_wide": f"Youden threshold between corr_best (adc1 at the event) and corr_null (adc1 taken 1 to 3 s "
                       f"away, same delays searched) of the wide phantom events (n={len(pw)}); J = {j_wide:.3f}. "
                       "Used only for wide events (stuck or not): in dense phantom flow a random adc1 stretch often "
                       "correlates with a narrow pulse, so the copy test has little power for narrow events",
        "d_single": f"{REF_Q} percentile of duration / |own lag| of the isolated phantom-high pulses",
        "own lag": "each event's own adc1 delay: the shift (same sign as the pass lag, from 0.5 x |pass lag| to "
                   f"max(2 x |pass lag|, 2 x duration), at most {OWN_LAG_MAX_MS:g} ms) with the largest adc2/adc1 "
                   "correlation (corr_best)",
        "fits": "residuals res1..res5 use the template at normal speed or stretched by |own lag| / |pass lag| "
                "(the better of the two)",
        "r1_single": f"Youden threshold on the one-template residual: isolated phantom-high pulses (lower) against "
                     f"the synthetic merges; J = {j_r1:.3f}",
        "r5_merge": f"{REF_Q} percentile of the five-template residual of the synthetic merges "
                    f"(n={len(merged)}, 2 to 5 real isolated pulses)",
        "n_train": "fixed by definition: a slow bump has no or few (at most 2) sub-maxima",
        "wide_factor": "fixed by the task: wide = duration > 3 x |lag| of the pass; also the 'long' of stuck pieces",
    }
    R["order"] = ["no template fit -> unclear",
                  "height <= h_art and duration <= d_art -> artefact",
                  "no finite corr_best or own lag -> unclear",
                  "wide and corr_best < c_copy_wide (no lagged adc1 copy) -> stuck",
                  "n_sub == 1 and res1 <= r1_single and duration/|own lag| <= d_single -> single "
                  "(single and wide = a slow single piece)",
                  "res5 <= r5_merge -> merged",
                  "not wide -> unclear",
                  "n_sub >= n_train -> dense_train, else -> slow_bump"]
    return R


# ------------------------------------------------------------------ wide windows
def choose_wide(dets: pd.DataFrame, n: int) -> pd.DataFrame:
    cands = []
    for (rid, pno), d in dets.groupby(["id", "pass_no"], sort=False):
        d = d.sort_values("time_s").reset_index(drop=True)
        if len(d) < WIDE_ROLL:
            continue
        rw = d["width_ms"].rolling(WIDE_ROLL, center=True).median()
        ru = d["udur_ms"].rolling(WIDE_ROLL, center=True).median()
        ok = rw.notna()
        cands.append(pd.DataFrame(dict(id=rid, group=d["group"], unit=d["unit"], pass_no=pno, time_s=d["head_t"],
                                       roll_width_ms=rw, roll_udur_ms=ru))[ok])
    c = pd.concat(cands, ignore_index=True)
    c["key1"] = c["roll_width_ms"].round(0)
    c = c.sort_values(["key1", "roll_udur_ms"], ascending=False).reset_index(drop=True)
    chosen = []
    nrec = c["id"].nunique()
    cap = 0
    while len(chosen) < n and cap < n:
        cap += 1
        for r in c.itertuples():
            if len(chosen) >= n:
                break
            if sum(1 for x in chosen if x["id"] == r.id) >= cap:
                continue
            if any(x["id"] == r.id and abs(x["time_s"] - r.time_s) < WIDE_SEP_S for x in chosen):
                continue
            if cap == 1 and nrec >= n and any(x["id"] == r.id for x in chosen):
                continue
            chosen.append(r._asdict())
    return pd.DataFrame(chosen).drop(columns=["Index"])


# ------------------------------------------------------------------ pictures
def _shade(ax, t, keep, **kw):
    if keep.all():
        return
    m = (~keep).astype(int)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], m, [0]])))
    for a, b in zip(edges[::2], edges[1::2]):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=COLPL, alpha=0.18, lw=0, **kw)


def _title(pc, ev):
    s = f'"{pc["id"]}"\npass {pc["pass_no"]}, head at {pc["t_c"]:.3f} s'
    if ev is not None:
        s += (f' | {ev["class"]}, {ev["dur_ms"]:.0f} ms = {ev["dur_over_lag"]:.1f} x |lag| {ev["lag_abs_ms"]:.0f} ms, '
              f'{ev["n_sub"]} max, r={ev["corr_lag"]:.2f}, base rise {ev["base_rise"]:+.0f}')
    return s


def draw_window(fig, spec, pc, ev, zoom_ms=500.0):
    sub = spec.subgridspec(2, 1, height_ratios=[3, 1.3], hspace=0.05)
    a2, a1 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    tr = (pc["t"] - pc["t_c"]) * 1000.0
    sel = np.abs(tr) <= zoom_ms
    t = tr[sel]
    a2.plot(t[::2], pc["x2"][sel][::2], color=COL2, alpha=0.22, lw=0.4)
    a2.plot(t, pc["s2"][sel], color=COL2, lw=1.0, label="adc2, 2 ms smoothed (raw faint)")
    a2.plot(t, pc["s1sh"][sel], color=COLSH, lw=0.9, ls="--",
            label="adc1 shifted by the pass lag, divided by the gain")
    a2.plot(t, pc["rise"][sel], color=COLRISE, lw=0.8, label="program baseline minus quiet line")
    a2.axhline(85, color="#0b0b0b", lw=0.7, ls="--")
    a2.axhline(20, color="#0b0b0b", lw=0.7, ls=":")
    for arr, mk, col, lab, sz in ((pc["det"], "o", "#0b0b0b", "valid detection (85)", 9),
                                  (pc["plat"], "x", "#d55181", "in-plateau detection (85)", 22),
                                  (pc["heads"], "v", "#008300", "cluster head (85)", 30)):
        if len(arr):
            tt = (arr[:, 0] - pc["t_c"]) * 1000.0
            ok = np.abs(tt) <= zoom_ms
            yy = arr[ok, 1] + (0.06 * max(100.0, float(pc["s2"][sel].max())) if mk == "v" else 0)
            a2.scatter(tt[ok], yy, marker=mk, s=sz, color=col, lw=0.8, zorder=5, label=lab)
    if len(pc["ex20"]):
        tt = (pc["ex20"] - pc["t_c"]) * 1000.0
        ok = np.abs(tt) <= zoom_ms
        ii = np.searchsorted(pc["t"], pc["ex20"][ok])
        ii = np.clip(ii, 0, len(pc["t"]) - 1)
        a2.scatter(tt[ok], pc["s2"][ii], marker="o", s=18, facecolor="none", edgecolor="#52514e", lw=0.8, zorder=5,
                   label="extra head at threshold 20")
    _shade(a2, t, pc["keep"][sel])
    a2.set_xlim(-zoom_ms, zoom_ms)
    a2.set_xticklabels([])
    a2.set_ylabel("adc2 (counts)", fontsize=7)
    a2.set_title(_title(pc, ev), fontsize=6.5, loc="left")
    a1.plot(t[::2], pc["x1"][sel][::2], color=COL1, alpha=0.22, lw=0.4)
    a1.plot(t, pc["s1"][sel], color=COL1, lw=0.9, label="adc1, 2 ms smoothed (raw faint)")
    _shade(a1, t, pc["keep"][sel])
    a1.set_xlim(-zoom_ms, zoom_ms)
    a1.set_ylabel("adc1", fontsize=7)
    a1.set_xlabel("ms from the head", fontsize=7)
    for a in (a2, a1):
        a.tick_params(labelsize=6)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    return a2, a1


def window_figure(pcs, evmap, title, path):
    n = len(pcs)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(18, 4.3 * nrow + 0.8))
    gs = fig.add_gridspec(nrow, ncol, hspace=0.45, wspace=0.18, top=1 - 0.9 / (4.3 * nrow + 0.8), bottom=0.04,
                          left=0.04, right=0.99)
    handles = None
    for k, pc in enumerate(pcs):
        a2, a1 = draw_window(fig, gs[k // ncol, k % ncol], pc, evmap.get((pc["id"], round(pc["t_c"], 5))))
        h2, l2 = a2.get_legend_handles_labels()
        h1, l1 = a1.get_legend_handles_labels()
        if handles is None or len(h2) + len(h1) > len(handles[0]):
            handles = (h2 + h1, l2 + l1)
    from matplotlib.patches import Patch
    hh, ll = handles
    hh = hh + [Patch(color=COLPL, alpha=0.3), plt.Line2D([], [], color="k", ls="--", lw=0.7),
               plt.Line2D([], [], color="k", ls=":", lw=0.7)]
    ll = ll + ["plateau mask", "threshold 85", "threshold 20"]
    fig.legend(hh, ll, loc="upper center", ncol=6, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 1 - 0.25 / (4.3 * nrow + 0.8)))
    fig.suptitle(title, fontsize=11, y=1 - 0.02 / (4.3 * nrow + 0.8), va="top")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def strip_figure(pcs, evmap, title, path):
    fig, axs = plt.subplots(len(pcs), 1, figsize=(16, 2.5 * len(pcs) + 0.8), squeeze=False)
    for ax, pc in zip(axs[:, 0], pcs):
        t = pc["t"]
        st = slice(None, None, 10)
        ax.plot(t[st], pc["s2"][st], color=COL2, lw=0.7, label="adc2, 2 ms smoothed")
        ax.plot(t[st], pc["s1sh"][st], color=COLSH, lw=0.6, ls="--", label="adc1 shifted by lag / gain")
        ax.plot(t[st], pc["rise"][st], color=COLRISE, lw=0.8, label="program baseline minus quiet line")
        ax.axhline(85, color="k", lw=0.6, ls="--")
        ax.axhline(20, color="k", lw=0.6, ls=":")
        ax.axvspan(pc["t_c"] - 0.5, pc["t_c"] + 0.5, color="#2a78d6", alpha=0.07, lw=0)
        _shade(ax, t, pc["keep"])
        if len(pc["heads"]):
            ax.scatter(pc["heads"][:, 0], pc["heads"][:, 1], marker="v", s=14, color="#008300", zorder=5,
                       label="cluster head (85)")
        if len(pc["plat"]):
            ax.scatter(pc["plat"][:, 0], pc["plat"][:, 1], marker="x", s=14, color="#d55181", zorder=5,
                       label="in-plateau detection (85)")
        if len(pc["ex20"]):
            ii = np.clip(np.searchsorted(t, pc["ex20"]), 0, len(t) - 1)
            ax.scatter(pc["ex20"], pc["s2"][ii], marker="o", s=12, facecolor="none", edgecolor="#52514e", zorder=5,
                       label="extra head at threshold 20")
        ev = evmap.get((pc["id"], round(pc["t_c"], 5)))
        ax.set_title(_title(pc, ev).replace("\n", " | "), fontsize=7, loc="left")
        ax.set_xlim(t[0], t[-1])
        ax.tick_params(labelsize=6)
        ax.set_ylabel("counts", fontsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[-1, 0].set_xlabel("time in the recording (s)", fontsize=7)
    axs[0, 0].legend(fontsize=6.5, ncol=6, loc="upper right", frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def overlay_figure(snips: dict, tpl: Template, path):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    tt = (np.arange(-int(0.4 * FS), int(0.4 * FS) + 1)[::10]) / FS * 1000.0
    tf = (np.arange(len(tpl.full)) - tpl.centre) / FS * 1000.0
    for ax, g in zip(axs, C.GROUPS):
        S = np.stack(snips[g]) if snips[g] else np.zeros((0, len(tt)))
        for y in S:
            ax.plot(tt, y, color="#898781", lw=0.4, alpha=0.35)
        if len(S):
            ax.plot(tt, np.median(S, axis=0), color="#0b0b0b", lw=2.0, label="median of the heads")
        ax.plot(tf, tpl.full, color=COL2, lw=1.3, ls="--", label="single-piece template (phantom high)")
        ax.axhline(0.5, color="k", lw=0.5, ls=":")
        ax.set_title(f"{GROUP_LABEL[g]}: {len(S)} random cluster heads", fontsize=9)
        ax.set_xlabel("ms from the head", fontsize=8)
        ax.set_xlim(-400, 400)
        ax.set_ylim(-0.4, 1.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("adc2 / head height (2 ms smoothed)", fontsize=8)
    axs[0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Height-normalised, peak-aligned threshold-85 cluster heads (dotted line: half height)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def descriptor_figure(refs: pd.DataFrame, ev: pd.DataFrame, R: dict, path):
    """Four panels: the copy rule, the reference cases, and the threshold-85 heads of the three groups."""
    fig, axs = plt.subplots(2, 2, figsize=(16, 11))
    GS = [("phantom_high", "phantom high", COL2), ("phantom_middle", "phantom middle", "#eda100"),
          ("tumour_high", "tumour", "#eb6834")]
    a = axs[0, 0]
    bins = np.linspace(-1, 1, 41)
    pw = ev[ev["group"].str.startswith("phantom") & ev["wide"]]
    a.hist(pw["corr_best"].dropna(), bins=bins, density=True, histtype="step", lw=1.6, color=COL2,
           label=f"phantom wide events, adc1 at the event (n={pw['corr_best'].notna().sum()})")
    a.hist(pw["corr_null"].dropna(), bins=bins, density=True, histtype="step", lw=1.4, color="#52514e", ls="--",
           label=f"same events, adc1 taken 1 to 3 s away (n={pw['corr_null'].notna().sum()})")
    tw = ev[(ev["group"] == "tumour_high") & ev["wide"]]
    if len(tw):
        a.hist(tw["corr_best"].dropna(), bins=bins, density=True, histtype="step", lw=1.2, color="#eb6834",
               label=f"tumour wide events (rules not fitted on these, n={tw['corr_best'].notna().sum()})")
    a.axvline(R["c_copy_wide"], color="k", lw=0.8)
    a.set_xlabel("best correlation of adc2 with adc1 shifted by the event's own delay", fontsize=8)
    a.set_title(f"Copy rule for wide events: copy when r >= {R['c_copy_wide']:.2f}, else 'stuck'", fontsize=9)
    a.legend(fontsize=7, frameon=False, loc="upper left")
    a = axs[0, 1]
    for kind, lab, col in (("ref_single", "isolated phantom-high pulses", COL2),
                           ("ref_merged", "synthetic merges (2 to 5 real pulses)", "#1baf7a"),
                           ("ref_artefact", "flow artefacts (Big pieces water, zero)", "#52514e"),
                           ("bigpieces_check", "Big pieces pieces (check only)", "#e87ba4")):
        d = refs[refs["kind"] == kind]
        a.scatter(d["dur_over_own_lag"], d["res1"], s=5, alpha=0.4, color=col, lw=0, label=f"{lab} (n={len(d)})")
    a.axvline(R["d_single"], color="k", lw=0.8, ls=":")
    a.axhline(R["r1_single"], color="k", lw=0.8, ls="--")
    a.set_xscale("log")
    a.set_xlabel("duration / |own delay| (log)", fontsize=8)
    a.set_ylabel("residual with one template", fontsize=8)
    a.set_title("Reference cases: single piece = below the dashed line and left of the dotted line", fontsize=9)
    a.legend(fontsize=7, frameon=False, markerscale=3)
    a = axs[1, 0]
    for g, lab, col in GS:
        d = ev[(ev["group"] == g) & (ev["kind"] == "head85")]
        a.scatter(d["dur_over_lag"], d["dur_over_own_lag"], s=5, alpha=0.4, color=col, lw=0, label=f"{lab} (n={len(d)})")
    a.axvline(R["wide_factor"], color="k", lw=0.8, ls="--")
    a.axhline(R["d_single"], color="k", lw=0.8, ls=":")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlabel("duration / |pass lag| (log); right of dashed = wide", fontsize=8)
    a.set_ylabel("duration / |own delay| (log); below dotted = as short as a single piece", fontsize=8)
    a.set_title("Threshold-85 heads: wide by the pass lag, but how long in their own transit time?", fontsize=9)
    a.legend(fontsize=7, frameon=False, markerscale=3)
    a = axs[1, 1]
    for g, lab, col in GS:
        d = ev[(ev["group"] == g) & (ev["kind"] == "head85")]
        a.scatter(d["dur_over_lag"], d["res5"], s=5, alpha=0.4, color=col, lw=0, label=f"{lab} (n={len(d)})")
    a.axvline(R["wide_factor"], color="k", lw=0.8, ls="--")
    a.axhline(R["r5_merge"], color="k", lw=0.8, ls=":")
    a.set_xscale("log")
    a.set_ylim(-0.02, 1.02)
    a.set_xlabel("duration / |pass lag| (log)", fontsize=8)
    a.set_ylabel("residual with up to 5 templates; below dotted = merged-like", fontsize=8)
    a.set_title("Threshold-85 heads: can 5 single-piece shapes explain the event?", fontsize=9)
    a.legend(fontsize=7, frameon=False, markerscale=3)
    for ax in axs.flat:
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def class_bar_figure(fr: pd.DataFrame, path):
    d = fr[(fr["kind"] == "head85") & fr["level"].isin(["sample", "recording", "group"])].copy()
    d["label"] = np.where(d["level"] == "group", "ALL " + d["group"].map(GROUP_LABEL), d["unit"].str.slice(0, 28))
    fig, axs = plt.subplots(1, 2, figsize=(17, 0.32 * len(d) + 1.6), sharey=True)
    y = np.arange(len(d))
    for ax, pre, ttl in ((axs[0], "frac_", "all threshold-85 cluster heads"),
                         (axs[1], "wide_frac_", "wide heads only (duration > 3 x |lag|)")):
        left = np.zeros(len(d))
        for c in CLASSES:
            v = d[pre + c].fillna(0).to_numpy()
            ax.barh(y, v, left=left, color=CLASS_COLOR[c], edgecolor="white", lw=1, label=c)
            left += v
        ax.set_title(ttl, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of heads", fontsize=8)
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    labels = [f"{lab} (n={n}, wide {w:.0%})" for lab, n, w in zip(d["label"], d["n"], d["share_wide"])]
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(labels)
    axs[0].invert_yaxis()
    axs[1].legend(fontsize=7, frameon=False, ncol=4, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


# ------------------------------------------------------------------ fractions
def x20_classes(ev: pd.DataFrame, rid: str, t: float, half_s: float = 0.5) -> str:
    """Classes of the threshold-20 extra heads within +-half_s of t, as 'class:count' pairs."""
    d = ev[(ev["kind"] == "extra20") & (ev["id"] == rid) & ((ev["time_s"] - t).abs() <= half_s)]
    return " ".join(f"{k}:{v}" for k, v in d["class"].value_counts().items())


def fraction_rows(ev: pd.DataFrame) -> pd.DataFrame:
    out = []

    def one(d, level, group, unit, kind):
        r = dict(level=level, group=group, unit=unit, kind=kind, n=len(d), n_wide=int(d["wide"].sum()),
                 share_wide=float(d["wide"].mean()) if len(d) else np.nan,
                 median_dur_ms=float(d["dur_ms"].median()) if len(d) else np.nan,
                 share_heads_sharing_event=float((d["heads85_in_event"] > 1).mean()) if len(d) else np.nan)
        w = d[d["wide"]]
        for c in CLASSES:
            r["frac_" + c] = float((d["class"] == c).mean()) if len(d) else np.nan
            r["wide_frac_" + c] = float((w["class"] == c).mean()) if len(w) else np.nan
        out.append(r)

    for kind in ("head85", "extra20"):
        e = ev[ev["kind"] == kind]
        for g in C.GROUPS:
            eg = e[e["group"] == g]
            if g.startswith("phantom"):
                units = [("sample", u, eg[eg["sample"] == u]) for u in eg["sample"].unique()]
            else:
                units = [("recording", u, eg[eg["id"] == u]) for u in eg["id"].unique()]
            for (rid, p), d in eg.groupby(["id", "pass_no"], sort=False):
                one(d, "pass", g, f"{rid} | pass {p}", kind)
            for level, u, d in units:
                one(d, level, g, u, kind)
            one(eg, "group", g, "pooled", kind)
            # equal weight per unit
            sub = pd.DataFrame([r for r in out if r["group"] == g and r["kind"] == kind
                                and r["level"] in ("sample", "recording")])
            if len(sub):
                m = {k: float(sub[k].mean()) for k in sub.columns if k.startswith(("frac_", "wide_frac_", "share"))}
                out.append(dict(level="group_unit_mean", group=g, unit=f"mean of {len(sub)} units", kind=kind,
                                n=int(sub["n"].sum()), n_wide=int(sub["n_wide"].sum()), **m))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ main
COLS = ["id", "group", "sample", "pass_no", "kind", "time_s", "height", "height2_prog", "width_ms_prog",
        "delay_ms_prog", "dur_ms", "truncated", "lag_ms", "lag_abs_ms", "dur_over_lag", "own_lag_ms",
        "dur_over_own_lag", "k_speed", "n_sub", "valley_rel", "res1_k1", "res1", "res2", "res3", "res4", "res5",
        "corr_lag", "corr_best", "corr_null", "copy_gain", "plateau_frac", "base_rise", "cluster_size",
        "heads85_in_event", "class", "wide"]


def main():
    t_all = time.time()
    rng = np.random.default_rng(SEED)
    for d in (C.PICTURES, C.TABLES, C.NOTES):
        os.makedirs(d, exist_ok=True)
    half = {"random": 0.5, "wide": 3.0, "overlay": 0.45}

    # ---- 1. phantoms (no template yet; the fits come after the template is made)
    ph_rows = C.load_rows("phantom")
    ph_pool = head_pool(ph_rows, False)
    picks = []
    for g in ("phantom_high", "phantom_middle"):
        pg = ph_pool[ph_pool["group"] == g]
        picks.append(spread_pick(pg, N_RANDOM, rng).assign(what="random"))
        picks.append(spread_pick(pg, N_OVERLAY, rng, 0.5).assign(what="overlay"))
    ph_picks = pd.concat(picks, ignore_index=True)
    log("Phantom passes")
    ph_ev, iso_snips, iso_refs, ph_dets, ph_passes, ph_pieces = sweep(ph_rows, None, ph_picks, True, True, half)

    # ---- 2. template and fits
    tpl = build_template(iso_snips)
    log(f"Template from {len(iso_snips)} isolated phantom-high pulses, full width at half height {tpl.fwhm_ms:.1f} ms")
    for d in ph_ev + iso_refs:
        add_fit(d, tpl)

    # ---- 3. reference cases
    ph_passes = pd.DataFrame(ph_passes)
    ph_ev = pd.DataFrame(ph_ev)
    hi_heights = ph_ev.loc[(ph_ev["group"] == "phantom_high") & (ph_ev["kind"] == "head85"), "height"].to_numpy()
    log("Synthetic merges")
    syn = synthetic_merges(tpl, iso_snips, hi_heights, ph_passes[ph_passes["group"] == "phantom_high"], rng)
    log("Big pieces")
    bp, bp_lags = bigpieces_events(tpl)
    refs = pd.DataFrame(iso_refs + syn + bp)
    single, merged = refs[refs["kind"] == "ref_single"], refs[refs["kind"] == "ref_merged"]
    artefact = refs[refs["kind"] == "ref_artefact"]

    # ---- 4. rules: fixed on phantom, synthetic and Big pieces data only, saved before any tumour data is opened
    R = fix_rules(single, merged, artefact, ph_ev)
    refs["class"] = [classify(r, R) for r in refs.to_dict("records")]
    conf = refs.groupby("kind")["class"].value_counts(normalize=True).unstack(fill_value=0).round(4)
    R["reference_check"] = {k: {c: float(v) for c, v in row.items() if v > 0} for k, row in conf.iterrows()}
    R["reference_counts"] = refs["kind"].value_counts().to_dict()
    R["template"] = dict(n_pulses=len(iso_snips), fwhm_ms=tpl.fwhm_ms, half_ms=TPL_HALF_MS, trim=TPL_TRIM)
    R["bigpieces_lag_ms"] = {k: float(v) for k, v in bp_lags.items()}
    R["seed"] = SEED
    R["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(RULES_PATH, "w") as f:
        json.dump(R, f, indent=2)
    log(f"Rules saved to {os.path.relpath(RULES_PATH, C.ROOT)}: " + json.dumps({k: R[k] for k in (
        "h_art", "d_art", "c_copy_wide", "d_single", "r1_single", "r5_merge", "n_train", "wide_factor")}))
    log("Reference check:\n" + conf.to_string())

    # ---- 5. tumours: opened only now, classified with the rules read back from the file
    with open(RULES_PATH) as f:
        RR = json.load(f)
    ph_ev["class"] = [classify(r, RR) for r in ph_ev.to_dict("records")]
    tu_rows = C.load_rows("tumour")
    tu_pool = head_pool(tu_rows, True)
    tu_picks = pd.concat([spread_pick(tu_pool, N_RANDOM, rng).assign(what="random"),
                          spread_pick(tu_pool, N_OVERLAY, rng, 0.5).assign(what="overlay")], ignore_index=True)
    log("Tumour recordings")
    tu_ev, _, _, tu_dets, tu_passes, tu_pieces = sweep(tu_rows, tpl, tu_picks, False, True, half)
    tu_ev = pd.DataFrame(tu_ev)
    tu_ev["class"] = [classify(r, RR) for r in tu_ev.to_dict("records")]
    tu_ev["sample"] = ""
    ev = pd.concat([ph_ev, tu_ev], ignore_index=True)
    ev = ev[COLS].sort_values(["group", "id", "pass_no", "kind", "time_s"]).reset_index(drop=True)
    ev.to_csv(os.path.join(C.TABLES, "wide_events.csv"), index=False)
    refs.reindex(columns=COLS + ["n_pieces"]).to_csv(os.path.join(C.TABLES, "step1_reference_events.csv"), index=False)
    pd.concat([ph_passes, pd.DataFrame(tu_passes)], ignore_index=True).to_csv(
        os.path.join(C.TABLES, "step1_passes.csv"), index=False)
    fr = fraction_rows(ev)
    fr.to_csv(os.path.join(C.TABLES, "step1_fractions.csv"), index=False)

    # ---- 6. wide windows (needs the uncapped durations), then a second read of those passes
    dets = pd.concat(ph_dets + tu_dets, ignore_index=True)
    wc = []
    for (g, u), d in list(dets.groupby(["group", "unit"], sort=False)) + [((g, "ALL"), dets[dets["group"] == g])
                                                                          for g in C.GROUPS]:
        hd = d[np.isclose(d["time_s"], d["head_t"])]
        wc.append(dict(group=g, unit=u, n_valid_det=len(d), n_heads=len(hd),
                       det_per_cluster=len(d) / max(1, len(hd)),
                       med_width_prog_all_det=float(d["width_ms"].median()),
                       med_width_prog_heads=float(hd["width_ms"].median()),
                       med_udur_all_det=float(d["udur_ms"].median()), med_udur_heads=float(hd["udur_ms"].median()),
                       share_det_width_ge_150=float((d["width_ms"] >= 150).mean()),
                       share_heads_width_ge_150=float((hd["width_ms"] >= 150).mean())))
    pd.DataFrame(wc).to_csv(os.path.join(C.TABLES, "step1_width_check.csv"), index=False)
    detection_runs_table(dets).to_csv(os.path.join(C.TABLES, "step1_wide_detections.csv"), index=False)
    wide = pd.concat([choose_wide(dets[dets["group"] == g], N_WIDE) for g in C.GROUPS], ignore_index=True)
    wide["what"] = "wide"
    log("Second read for the wide windows")
    pieces = dict(ph_pieces)
    pieces.update(tu_pieces)
    for rows, pool in ((ph_rows, wide[wide["group"].str.startswith("phantom")]),
                       (tu_rows, wide[wide["group"] == "tumour_high"])):
        rr = rows[rows["id"].isin(pool["id"])]
        _, _, _, _, _, pcs = sweep(rr, tpl, pool, False, False, half, measure=False)
        pieces.update(pcs)
    evh = ev[ev["kind"] == "head85"]
    evmap = {(r["id"], round(r["time_s"], 5)): r for r in evh.to_dict("records")}
    allpicks = pd.concat([ph_picks, tu_picks, wide], ignore_index=True)
    rows_out = []
    for r in allpicks.itertuples():
        e = evmap.get((r.id, round(r.time_s, 5)))
        pc = pieces.get((r.id, r.pass_no, round(r.time_s, 5), r.what))
        rows_out.append(dict(group=r.group, what=r.what, id=r.id, pass_no=r.pass_no, time_s=r.time_s,
                             roll_width_ms=getattr(r, "roll_width_ms", np.nan),
                             roll_udur_ms=getattr(r, "roll_udur_ms", np.nan),
                             **({k: e[k] for k in ("class", "dur_ms", "dur_over_lag", "n_sub", "corr_lag", "res1",
                                                   "res5", "base_rise", "heads85_in_event")} if e else {}),
                             n_extra20_in_window=(int(np.sum(np.abs(pc["ex20"] - r.time_s) <= 0.5))
                                                  if pc is not None else np.nan),
                             extra20_classes=x20_classes(ev, r.id, r.time_s)))
    pw = pd.DataFrame(rows_out)
    pw.to_csv(os.path.join(C.TABLES, "step1_picture_windows.csv"), index=False)

    # ---- 7. pictures
    log("Pictures")
    for g in C.GROUPS:
        tag = g if g != "tumour_high" else "tumour_high"
        for what, ttl in (("random", f"{GROUP_LABEL[g]}: {N_RANDOM} random threshold-85 cluster heads (1 s windows)"),
                          ("wide", f"{GROUP_LABEL[g]}: the {N_WIDE} widest stretches (rolling median width of "
                                   f"{WIDE_ROLL} detections; 1 s windows)")):
            sel = allpicks[(allpicks["group"] == g) & (allpicks["what"] == what)]
            pcs = [pieces[(r.id, r.pass_no, round(r.time_s, 5), what)] for r in sel.itertuples()
                   if (r.id, r.pass_no, round(r.time_s, 5), what) in pieces]
            window_figure(pcs, evmap, ttl, os.path.join(C.PICTURES, f"step1_{tag}_{what}.png"))
            if what == "wide":
                strip_figure(pcs, evmap, f"{GROUP_LABEL[g]}: 6 s context around the {N_WIDE} wide windows "
                             "(blue band: the 1 s window)", os.path.join(C.PICTURES, f"step1_{tag}_wide_context.png"))
    ov = {g: [] for g in C.GROUPS}
    for (rid, pno, tc, what), pc in pieces.items():
        if what != "overlay":
            continue
        m = len(pc["s2"]) // 2
        hw = int(0.4 * FS)
        ic = int(np.argmin(np.abs(pc["t"] - tc)))
        if ic - hw < 0 or ic + hw + 1 > len(pc["s2"]):
            continue
        h = float(pc["s2"][ic])
        ov[pc["group"]].append((pc["s2"][ic - hw:ic + hw + 1] / h)[::10])
        del m
    overlay_figure(ov, tpl, os.path.join(C.PICTURES, "step1_overlay.png"))
    descriptor_figure(refs, ev, RR, os.path.join(C.PICTURES, "step1_descriptors.png"))
    class_bar_figure(fr, os.path.join(C.PICTURES, "step1_classes.png"))

    # ---- 8. summary on screen
    pd.set_option("display.width", 220)
    cols = ["level", "group", "unit", "kind", "n", "share_wide"] + ["frac_" + c for c in CLASSES]
    show = fr[fr["level"].isin(["group", "group_unit_mean", "sample", "recording"])][cols].copy()
    show["unit"] = show["unit"].str.slice(0, 34)
    log(show.round(3).to_string(index=False))
    log(f"Done in {time.time() - t_all:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
