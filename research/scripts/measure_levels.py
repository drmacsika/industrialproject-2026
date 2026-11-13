"""Level family: time above a relative level, the integral over H, Poisson occupancy and burst length.

Pre-registration section 3, families (c), (f1), (f3) and (d). Let s = the 2 ms moving average of adc2 minus baseline
(sig.s2(2)). Only kept samples (outside the plateau mask) are used.

tabove (c)      seconds with s > f x H, divided by: none; lag = |transit lag| in s; delay = the program's median
                |delay_ms| of the threshold-85 cluster heads in s.
                Why it could be independent of brightness: the level f x H scales with the window's own typical
                piece height H, so a dimmer signal gives the same time above it. Dividing by the transit time removes
                the flow speed.
intH (f1)       (sum of adc2 minus baseline over kept samples) / fs / H: signed, unsmoothed. Divided as in (c).
                Why: the integral scales with brightness and so does H; the ratio cancels it (a volume-type measure).
occup (f3)      Poisson occupancy count: in consecutive 1 s blocks from the window start (blocks with less than 0.1 s
                kept are skipped), p = share of kept samples with s > f x H, capped at 0.99; the count is the sum of
                -(kept seconds / tau_f) x ln(1 - p), tau_f = median time above f x H of the isolated pulses.
                Why: the level is relative to H, and tau_f is measured at the same relative level, so both scale
                away; the logarithm corrects for overlapping pulses.
burst_cum (d)   seconds between 5% and 95% of the cumulative sum of s x [s > floor] (kept samples only).
                Why: where the signal mass lies in time does not change when the signal is scaled (the floor scales
                with it in the contract test). Not eligible as primary: it depends on how long the operator sucked.
burst_det       diagnostic: core1 - core0 of the window (first to last valid threshold-85 detection).
spacing_med     diagnostic: median interval (s) between consecutive threshold-85 cluster heads in [b0, b1).
burst_over_spacing  diagnostic: burst_det / spacing_med.
The three diagnostics come from times only, so they do not depend on brightness; spacing is not an amount.

Any missing context item (NaN or absent, as for Big pieces) gives NaN for the values that need it.
"""
import numpy as np

import common as C

FS_LEVELS = (0.1, 0.25, 0.5)
DIVS = ("none", "lag", "delay")
MEASURES = {
    "tabove": [{"f": f, "div": d} for f in FS_LEVELS for d in DIVS],
    "intH": [{"div": d} for d in DIVS],
    "occup": [{"f": f} for f in FS_LEVELS],
    "burst_cum": [{}],
    "burst_det": [{}],
    "spacing_med": [{}],
    "burst_over_spacing": [{}],
}

NAN = float("nan")


def _num(ctx, key):
    try:
        v = float(ctx.get(key, NAN))
    except (TypeError, ValueError):
        return NAN
    return v if np.isfinite(v) else NAN


def _divisor(ctx, div):
    """The divisor in seconds (1 for none); NaN when it is missing or not positive."""
    if div == "none":
        return 1.0
    v = _num(ctx, "lag_abs_ms" if div == "lag" else "delay_abs_med85")
    return v / 1000.0 if np.isfinite(v) and v > 0 else NAN


def _occup(s, keep, thr, tau, fs):
    if not (np.isfinite(thr) and np.isfinite(tau) and tau > 0):
        return NAN
    n, blk, total = len(s), int(fs), 0.0
    for a in range(0, n, blk):
        k = keep[a:a + blk]
        nk = int(k.sum())
        if nk < 0.1 * fs:
            continue
        p = min(float(np.mean(s[a:a + blk][k] > thr)), 0.99)
        total += -(nk / fs / tau) * np.log1p(-p)
    return float(total)


def _burst_cum(s, keep, fs):
    floor = C.lvl(C.FLOOR)
    u = np.where(keep & (s > floor), s, 0.0).astype(np.float64)
    cs = np.cumsum(u)
    tot = cs[-1] if len(cs) else 0.0
    if not tot > 0:
        return NAN
    i5 = int(np.searchsorted(cs, 0.05 * tot, side="left"))
    i95 = int(np.searchsorted(cs, 0.95 * tot, side="left"))
    return (i95 - i5) / fs


def _spacing_med(row, win):
    if row.get("group") == "bigpieces":
        return NAN
    try:
        p = C.peaks_table(row["id"], 85)
    except (FileNotFoundError, OSError, KeyError):
        return NAN
    if "cluster_head" not in p.columns:
        return NAN
    t = p.loc[p["cluster_head"] & (p["time_s"] >= win["b0"]) & (p["time_s"] < win["b1"]), "time_s"].to_numpy()
    t = np.sort(t)
    return float(np.median(np.diff(t))) if len(t) >= 2 else NAN


def compute(sig, ctx, row):
    fs = float(sig.fs)
    s = sig.s2(2.0)
    keep = np.asarray(sig.keep, bool)
    sk = s[keep]
    H = _num(ctx, "H")
    h_ok = np.isfinite(H) and H > 0
    out = []

    for f in FS_LEVELS:
        secs = float((sk > f * H).sum()) / fs if h_ok else NAN
        for d in DIVS:
            out.append(dict(measure="tabove", param=f"f={f:g};div={d}", value=secs / _divisor(ctx, d)))

    integ = float(np.asarray(sig.x2, np.float64)[keep].sum()) / fs / H if h_ok else NAN
    for d in DIVS:
        out.append(dict(measure="intH", param=f"div={d}", value=integ / _divisor(ctx, d)))

    for f in FS_LEVELS:
        val = _occup(s, keep, f * H, _num(ctx, f"tau_{f:g}"), fs) if h_ok else NAN
        out.append(dict(measure="occup", param=f"f={f:g}", value=val))

    out.append(dict(measure="burst_cum", param="", value=_burst_cum(s, keep, fs)))

    w = sig.win
    try:
        bdet = float(w["core1"]) - float(w["core0"])
    except (KeyError, TypeError, ValueError):
        bdet = NAN
    sp = _spacing_med(row, w)
    out.append(dict(measure="burst_det", param="", value=bdet))
    out.append(dict(measure="spacing_med", param="", value=sp))
    out.append(dict(measure="burst_over_spacing", param="", value=bdet / sp if np.isfinite(sp) and sp > 0 else NAN))
    return out
