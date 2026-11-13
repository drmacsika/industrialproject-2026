"""Candidate families (a) relprom, (b) maxima and (f5) coinc: counts of local maxima per pass window.

All counts use only the kept samples (maxima inside the plateau mask are dropped). Absolute levels go through
common.lvl(); every other rule is relative.

relprom  (a)  Local maxima of s = sig.s2(2) (2 ms moving average of adc2 minus baseline) with height >= floor,
              distance 5 ms, prominence computed with wlen 0.4 s, outside the mask; counted when
              prominence / height >= r.  Grid: r in {0.2, 0.5, 0.8} x floor in {40, 85}.  Param "r=..;floor=..".
              Why it could be independent of brightness: prominence / height is a ratio, so it does not change when
              the signal is scaled; only the floor is absolute, and pieces well above it are counted the same.
maxima   (b)  Local maxima of the k ms moving average of adc2 minus baseline with height >= floor, prominence >=
              0.25 x floor, distance k ms and prominence wlen max(0.4 s, 10 k), outside the mask.
              Grid: k in {2, 5, 10, 20, 50} ms x floor in {40, 85}.  Param "k=..;floor=..".
              Why: the number of maxima of a smoothed signal does not depend on its scale above the floor.
coinc    (f5) The relprom maxima at floor 40 with prominence / height >= r that have an adc1 copy: with L the signed
              transit lag (ctx["lag_ms"], positive = adc1 later) and t the sample of the maximum,
              max(s1 over [t+L-5 ms, t+L+5 ms]) - median(s1 over [t+L-100 ms, t+L-50 ms]) >= 0.12 x height,
              with s1 = sig.s1(2). Both index ranges are clipped to the window; a maximum whose clipped copy range or
              clipped reference range is empty has no copy. NaN when the lag is NaN or missing.
              Grid: r in {0.2, 0.5, 0.8}.  Param "r=..".
              Why: relative criteria only (the copy level is a fraction of the adc2 height), and pulses seen in one
              channel only (artefacts) are rejected.
"""
import numpy as np
from scipy.signal import find_peaks

import common as C

R_GRID = (0.2, 0.5, 0.8)
FLOORS = (40, 85)
K_GRID = (2, 5, 10, 20, 50)
COPY_HALF_MS = 5.0
REF_MS = (100.0, 50.0)       # reference stretch: from t+L-100 ms to t+L-50 ms
COPY_FRAC = 0.12

MEASURES = {
    "relprom": [{"r": r, "floor": f} for r in R_GRID for f in FLOORS],
    "maxima": [{"k": k, "floor": f} for k in K_GRID for f in FLOORS],
    "coinc": [{"r": r} for r in R_GRID],
}


def _ptext(p: dict) -> str:
    return ";".join(f"{k}={v:g}" for k, v in p.items())


def _samples(ms: float) -> int:
    return int(ms * C.FS / 1000)


def _relprom_maxima(s, keep, floor):
    """Indices, heights and prominences of the 2 ms maxima at or above floor, outside the mask."""
    if len(s) < 3:
        e = np.zeros(0)
        return e.astype(int), e, e
    idx, props = find_peaks(s, height=C.lvl(floor), distance=max(1, _samples(C.MIN_DIST_MS)), prominence=0,
                            wlen=int(0.4 * C.FS) | 1)
    ok = keep[idx]
    return idx[ok], props["peak_heights"][ok], props["prominences"][ok]


def _has_copy(s1, idx, hts, lag_ms):
    """True for each maximum that has an adc1 copy at t + lag."""
    n = len(s1)
    ls = int(round(lag_ms * C.FS / 1000))
    h = _samples(COPY_HALF_MS)
    r0, r1 = _samples(REF_MS[0]), _samples(REF_MS[1])
    out = np.zeros(len(idx), bool)
    for j, (t, ht) in enumerate(zip(idx, hts)):
        c = int(t) + ls
        a, b = max(0, c - h), min(n, c + h + 1)
        ra, rb = max(0, c - r0), min(n, c - r1 + 1)
        if b <= a or rb <= ra:
            continue
        out[j] = float(np.max(s1[a:b])) - float(np.median(s1[ra:rb])) >= COPY_FRAC * ht
    return out


def compute(sig, ctx, row):
    out = []
    keep = sig.keep
    s = sig.s2(2.0)
    rel = {}
    for f in FLOORS:
        idx, hts, prom = _relprom_maxima(s, keep, f)
        rel[f] = (idx, hts, prom)
        ratio = prom / hts if len(hts) else np.zeros(0)
        for r in R_GRID:
            out.append(dict(measure="relprom", param=_ptext({"r": r, "floor": f}),
                            value=float(np.sum(ratio >= r))))
    for k in K_GRID:
        sk = sig.s2(float(k))
        for f in FLOORS:
            if len(sk) < 3:
                v = 0.0
            else:
                idx, _ = find_peaks(sk, height=C.lvl(f), prominence=0.25 * C.lvl(f), distance=max(1, _samples(k)),
                                    wlen=int(max(0.4, 10 * k / 1000) * C.FS) | 1)
                v = float(np.sum(keep[idx]))
            out.append(dict(measure="maxima", param=_ptext({"k": k, "floor": f}), value=v))
    lag = ctx.get("lag_ms", np.nan) if ctx is not None else np.nan
    try:
        lag = float(lag)
    except (TypeError, ValueError):
        lag = np.nan
    idx, hts, prom = rel[40]
    if np.isfinite(lag):
        copy = _has_copy(sig.s1(2.0), idx, hts, lag) if len(idx) else np.zeros(0, bool)
        ratio = prom / hts if len(hts) else np.zeros(0)
    for r in R_GRID:
        v = float(np.sum(copy & (ratio >= r))) if np.isfinite(lag) else np.nan
        out.append(dict(measure="coinc", param=_ptext({"r": r}), value=v))
    return out
