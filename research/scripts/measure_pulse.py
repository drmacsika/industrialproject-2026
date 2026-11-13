"""Pulse family: amounts in units of the window's own standard pulse (pre-registration section 3, f2, f4 and e).

unitarea (f2)   sum of adc2 minus baseline over the kept samples, divided by fs (a signed, unsmoothed integral in
                count*s), divided by the median (stat=median) or mean (stat=mean) area of the isolated pulses of the
                same pass (ctx iso_area_med / iso_area_mean, pooled over the recording when the pass has too few).
                Why it could be independent of brightness: the integral and the pulse area scale by the same factor
                when the signal is brighter, so the ratio is a count of standard pulses; overlap does not matter.
campbell (f4)   shot-noise (Campbell) rate. s = 2 ms moving average of adc2 minus baseline, in consecutive 1 s blocks
                from the window start, on the kept samples of each block (the last block may be shorter):
                    mu = mean(s), v = var(s) - noise^2 (population variance; noise = ctx noise_quiet, 0 if NaN),
                    nu = mu^2 / v * mean(A2) / mean(A)^2   (A, A2 = area and squared area of the isolated pulses).
                nu = 0 when fewer than 0.1 s are kept, max(s) < floor (C.lvl(C.FLOOR)), mu <= 0 or v <= 0.
                Value = sum of nu x kept seconds of the block. NaN when the pulse statistics are not available.
                Why: mu^2 / v and mean(A2) / mean(A)^2 are both unchanged when the signal is scaled; the rate also
                tolerates overlapping pulses.
chanratio (e)   diagnostic only, not an amount: median over the relprom-type maxima of s2 (height >= C.lvl(40),
                distance 5 ms, prominence wlen 0.4 s, prominence / height >= 0.5, kept only) of s1[t + L] / s2[t],
                with L = the signed transit lag (ctx lag_ms) in samples. NaN when the lag is NaN or no maximum.
gain_xc (e)     diagnostic only: ctx gain_xc (least-squares slope of adc1(t + lag) on adc2(t)).
                Why both are unchanged by scaling: they are ratios of the two channels; they describe the setup
                (the channel balance), not the amount.

All parameters with one setting use param "".
"""
import numpy as np

import common as C

MEASURES = {"unitarea": [{"stat": "median"}, {"stat": "mean"}], "campbell": [{}], "chanratio": [{}],
            "gain_xc": [{}]}

BLOCK_S = 1.0
MIN_KEPT_S = 0.1
CHAN_FLOOR = 40.0
CHAN_RELPROM = 0.5


def _num(ctx, key):
    v = ctx.get(key, np.nan)
    try:
        v = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return v


def unitarea(sig, ctx):
    integral = float(sig.x2[sig.keep].astype(np.float64).sum()) / sig.fs
    out = []
    for stat, key in (("median", "iso_area_med"), ("mean", "iso_area_mean")):
        a = _num(ctx, key)
        val = integral / a if np.isfinite(a) and a != 0 else float("nan")
        out.append(dict(measure="unitarea", param=f"stat={stat}", value=val))
    return out


def campbell(sig, ctx):
    am, a2m = _num(ctx, "iso_area_mean"), _num(ctx, "iso_area2_mean")
    if not (np.isfinite(am) and np.isfinite(a2m)) or am == 0:
        return float("nan")
    shape = a2m / am ** 2
    noise = _num(ctx, "noise_quiet")
    noise = 0.0 if not np.isfinite(noise) else noise
    s = sig.s2(2.0)
    keep = sig.keep
    n = int(round(BLOCK_S * sig.fs))
    floor = C.lvl(C.FLOOR)
    total = 0.0
    for a in range(0, len(s), n):
        x = s[a:a + n][keep[a:a + n]].astype(np.float64)
        kept_s = len(x) / sig.fs
        if kept_s < MIN_KEPT_S or x.max() < floor:
            continue
        mu = x.mean()
        v = x.var() - noise ** 2
        if mu <= 0 or v <= 0:
            continue
        total += mu ** 2 / v * shape * kept_s
    return float(total)


def chanratio(sig, ctx):
    lag = _num(ctx, "lag_ms")
    if not np.isfinite(lag):
        return float("nan")
    L = int(round(lag / 1000.0 * sig.fs))
    s2, s1 = sig.s2(2.0), sig.s1(2.0)
    idx, hts, prom = C.local_maxima(s2, sig.keep, C.lvl(CHAN_FLOOR), C.MIN_DIST_MS, 0.4)
    sel = prom / hts >= CHAN_RELPROM
    idx, hts = idx[sel], hts[sel]
    j = idx + L
    ok = (j >= 0) & (j < len(s1))
    if not ok.any():
        return float("nan")
    return float(np.median(s1[j[ok]] / s2[idx[ok]]))


def compute(sig, ctx, row):
    out = unitarea(sig, ctx)
    out.append(dict(measure="campbell", param="", value=campbell(sig, ctx)))
    out.append(dict(measure="chanratio", param="", value=chanratio(sig, ctx)))
    out.append(dict(measure="gain_xc", param="", value=_num(ctx, "gain_xc")))
    return out
