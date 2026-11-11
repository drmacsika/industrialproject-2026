from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .io import FS, Recording
from .signal import (
    Plateau,
    baseline_samples,
    block_baseline,
    find_plateaus,
    smooth,
)

CHUNK = 30 * FS  # samples processed at a time (30 s)
MARGIN = FS  # extra context read on each side of a chunk (1 s)

PEAK_COLUMNS = [
    "time_s",
    "height2",
    "height1",
    "width_ms",
    "area",
    "delay_ms",
    "confirmed",
    "in_plateau",
    "valid",
    "klass",
]


@dataclass
class Params:
    """Detection settings. Heights are ADC counts above the local baseline."""

    threshold: float = 85.0  # minimum height on the detection channel (adc2); 70-100 is the safe range on the reference file
    smooth_ms: float = 2.0  # moving average length
    min_distance_ms: float = 5.0  # minimum time between two peaks
    detect_channel: int = 2  # 1 or 2; the other channel is used for the cross-check
    confirm_min: float = 15.0  # a real peak must rise at least this much on the other channel...
    confirm_frac: float = 0.12  # ...or at least this fraction of its detection-channel height
    max_delay_ms: float = 25.0  # ...within this time of the detection-channel peak
    plateau_margin_s: float = 0.5  # wide detections this close to a plateau on the detection channel are dropped
    plateau_narrow_ms: float = 15.0
    plateau_min_level: tuple = (50.0, 60.0)  # minimum plateau height for (adc1, adc2)
    class_bounds: tuple | None = None
    segment_gap_s: float | None = None  # quiet gap that separates groups of peaks; None = chosen automatically


def classify_height(h: np.ndarray, bounds: tuple | None, threshold: float) -> np.ndarray:
    if bounds is None:
        return np.where(h >= threshold, "peak", "below threshold")
    lo, hi = bounds
    out = np.where(h >= hi, "high", np.where(h >= lo, "middle", "low"))
    return np.where(h >= threshold, out, "below threshold")


def _features(s_det: np.ndarray, s_oth: np.ndarray, idx: np.ndarray, p: Params) -> dict:
    """Per-peak features from baseline-subtracted, smoothed signals (detection channel, other channel)."""
    W = int(0.1 * FS)  # look 100 ms to each side for width and area
    D = int(p.max_delay_ms / 1000 * FS)
    PRE_A, PRE_B = int(0.2 * FS), int(0.1 * FS)
    n = len(s_det)
    width = np.empty(len(idx), np.float32)
    area = np.empty(len(idx), np.float32)
    h_oth = np.empty(len(idx), np.float32)
    delay = np.empty(len(idx), np.float32)
    for k, i in enumerate(idx):
        lo, hi = max(0, i - W), min(n, i + W + 1)
        seg = s_det[lo:hi]
        c = i - lo
        h = seg[c]
        half = 0.5 * h
        left = seg[: c + 1][::-1] < half
        right = seg[c:] < half
        li = int(np.argmax(left)) if left.any() else len(left)
        ri = int(np.argmax(right)) if right.any() else len(right)
        width[k] = (li + ri) / FS * 1000.0
        tiny = 0.05 * h
        left5 = seg[: c + 1][::-1] < tiny
        right5 = seg[c:] < tiny
        l5 = int(np.argmax(left5)) if left5.any() else len(left5)
        r5 = int(np.argmax(right5)) if right5.any() else len(right5)
        area[k] = np.clip(seg[c - l5 : c + r5 + 1], 0, None).sum() / FS * 1000.0
        a, b = max(0, i - D), min(n, i + D + 1)
        j = a + int(np.argmax(s_oth[a:b]))
        delay[k] = (j - i) / FS * 1000.0
        pre = s_oth[max(0, i - PRE_A) : max(1, i - PRE_B)]
        h_oth[k] = s_oth[j] - (np.median(pre) if len(pre) else 0.0)
    return {"width_ms": width, "area": area, "h_oth": h_oth, "delay_ms": delay}


def detect_range(
    rec: Recording,
    start: int,
    stop: int,
    p: Params,
    base_blocks: np.ndarray,
) -> pd.DataFrame:
    """Detect peaks whose index lies in [start, stop). Reads `MARGIN` extra samples on each side."""
    s0, s1 = max(0, start - MARGIN), min(rec.n, stop + MARGIN)
    seg = np.asarray(rec.data[s0:s1]).astype(np.float32)
    det, oth = (1, 0) if p.detect_channel == 2 else (0, 1)
    r_det = seg[:, det] - baseline_samples(base_blocks, s0, s1, det)
    r_oth = seg[:, oth] - baseline_samples(base_blocks, s0, s1, oth)
    s_det, s_oth = smooth(r_det, p.smooth_ms), smooth(r_oth, p.smooth_ms)
    dist = max(1, int(p.min_distance_ms / 1000 * FS))
    idx, _ = find_peaks(s_det, height=p.threshold, distance=dist)
    idx = idx[(idx + s0 >= start) & (idx + s0 < stop)]
    if len(idx) == 0:
        return pd.DataFrame({c: [] for c in PEAK_COLUMNS})
    f = _features(s_det, s_oth, idx, p)
    h_det = s_det[idx]
    h1, h2 = (f["h_oth"], h_det) if p.detect_channel == 2 else (h_det, f["h_oth"])
    ref = h_det  # the cross-check scales with the detection-channel height
    confirmed = (f["h_oth"] >= np.maximum(p.confirm_min, p.confirm_frac * ref)) & (
        np.abs(f["delay_ms"]) <= p.max_delay_ms
    )
    return pd.DataFrame(
        {
            "time_s": (idx + s0) / FS,
            "height2": h2,
            "height1": h1,
            "width_ms": f["width_ms"],
            "area": f["area"],
            "delay_ms": f["delay_ms"] if p.detect_channel == 2 else -f["delay_ms"],
            "confirmed": confirmed,
        }
    )


def apply_plateaus(peaks: pd.DataFrame, plateaus: list[Plateau], p: Params) -> pd.DataFrame:
    """Flag peaks that sit inside a plateau of the detection channel, then add class and validity."""
    out = peaks.copy()
    flag = np.zeros(len(out), bool)
    t = out["time_s"].to_numpy()
    wide = out["width_ms"].to_numpy() > p.plateau_narrow_ms
    for pl in plateaus:
        if pl.channel != p.detect_channel:
            continue
        inside = (t >= pl.start_s) & (t <= pl.end_s)  # everything inside the plateau is dropped
        near = (t >= pl.start_s - p.plateau_margin_s) & (t <= pl.end_s + p.plateau_margin_s)
        flag |= inside | (near & wide)
    out["in_plateau"] = flag
    out["valid"] = ~flag
    det_height = out["height2"] if p.detect_channel == 2 else out["height1"]
    out["klass"] = classify_height(det_height.to_numpy(), p.class_bounds, p.threshold)
    return out[PEAK_COLUMNS]


def _class_name(median: float, bounds: tuple | None) -> str:
    """high / middle / low from a median height, or "" when the class limits are not calibrated."""
    if bounds is None:
        return ""
    lo, hi = bounds
    return "high" if median >= hi else ("middle" if median >= lo else "low")


def auto_gap(times, min_gap_s: float = 3.0, min_ratio: float = 3.0) -> float | None:
    """Pick the quiet gap that separates groups: the biggest jump in the sorted gaps between peaks.

    Short gaps (inside a group) and long gaps (between groups) form two clusters; the cut is placed
    halfway (geometrically) across the biggest jump. Returns None when there is no clear jump."""
    t = np.sort(np.asarray(times, float))
    if len(t) < 3:
        return None
    g = np.sort(np.diff(t))[::-1]  # largest gap first
    best, best_ratio = None, 0.0
    for k in range(len(g) - 1):
        if g[k] < min_gap_s or g[k + 1] <= 0:
            break
        ratio = g[k] / g[k + 1]
        if ratio >= min_ratio and ratio > best_ratio:
            best, best_ratio = float(np.sqrt(g[k] * g[k + 1])), ratio
    return best


def auto_class_bounds(segments: pd.DataFrame, min_peaks: int = 5, min_ratio: float = 1.4):
    """Class limits (low|middle, middle|high) from the file's own groups, or None.

    Strict: needs at least three groups of at least `min_peaks` peaks whose median heights form three
    distinct levels. The two biggest jumps between neighbouring medians (each at least `min_ratio` times)
    separate low | middle | high, and each limit sits halfway between the two medians on a ratio scale
    (the geometric mean). Tiny groups are ignored when finding the levels."""
    g = segments[segments["n_peaks"] >= min_peaks]
    meds = np.sort(g["median_height"].to_numpy(float))
    if len(meds) < 3 or meds[0] <= 0:
        return None
    ratios = meds[1:] / meds[:-1]
    top2 = np.argsort(ratios)[::-1][:2]
    if ratios[top2].min() < min_ratio:
        return None
    c1, c2 = np.sort(top2)  # a cut after meds[c1] (low | middle) and after meds[c2] (middle | high)
    return (float(np.sqrt(meds[c1] * meds[c1 + 1])), float(np.sqrt(meds[c2] * meds[c2 + 1])))


def segment_table(peaks: pd.DataFrame, gap_s: float | None = None, bounds: tuple | None = None, use_confirmed: bool = False) -> pd.DataFrame:
    """Split the valid peaks into groups ("segments") at quiet gaps.

    `gap_s=None` chooses the gap automatically (see auto_gap). The gap used is stored in `result.attrs["gap_s"]`."""
    v = peaks[peaks["valid"]]
    if use_confirmed:
        v = v[v["confirmed"]]
    v = v.sort_values("time_s")
    cols = ["segment", "t_start", "t_end", "n_peaks", "median_height", "max_height", "class"]
    if len(v) == 0:
        return pd.DataFrame(columns=cols)
    t = v["time_s"].to_numpy()
    gap = auto_gap(t) if gap_s is None else gap_s
    cut_at = [i for i in range(1, len(t)) if t[i] - t[i - 1] > gap] if gap is not None else []
    cuts = [0] + cut_at + [len(t)]
    rows = []
    for k in range(len(cuts) - 1):
        g = v.iloc[cuts[k] : cuts[k + 1]]
        med = float(g["height2"].median())
        rows.append(
            {
                "segment": k + 1,
                "t_start": float(g["time_s"].iloc[0]),
                "t_end": float(g["time_s"].iloc[-1]),
                "n_peaks": int(len(g)),
                "median_height": med,
                "max_height": float(g["height2"].max()),
                "class": _class_name(med, bounds),
            }
        )
    out = pd.DataFrame(rows, columns=cols)
    out.attrs["gap_s"] = gap
    return out


def window_table(peaks: pd.DataFrame, size: int = 15, step: int = 5, use_confirmed: bool = False, bounds: tuple | None = None) -> pd.DataFrame:
    """Sliding windows of `size` consecutive valid peaks, moving forward `step` peaks at a time.

    Use step=size for non-overlapping windows. The median height of each window shows how the typical
    peak changes through the recording; the class name appears only when `bounds` are calibrated."""
    v = peaks[peaks["valid"]]
    if use_confirmed:
        v = v[v["confirmed"]]
    v = v.sort_values("time_s")
    cols = ["window", "t_start", "t_end", "n_peaks", "median_height", "max_height", "class", "complete"]
    n = len(v)
    if n == 0:
        return pd.DataFrame(columns=cols)
    step = max(1, int(step))
    starts = list(range(0, max(1, n - size + 1), step))
    if starts[-1] + size < n:
        starts.append(n - size)  # make sure the last peaks are covered
    rows = []
    for w, a in enumerate(starts):
        g = v.iloc[a : a + size]
        med = float(g["height2"].median())
        rows.append(
            {
                "window": w + 1,
                "t_start": float(g["time_s"].iloc[0]),
                "t_end": float(g["time_s"].iloc[-1]),
                "n_peaks": int(len(g)),
                "median_height": med,
                "max_height": float(g["height2"].max()),
                "class": _class_name(med, bounds),
                "complete": bool(len(g) == size),
            }
        )
    return pd.DataFrame(rows, columns=cols)


def fit_class_bounds(group_peaks: dict[str, np.ndarray]) -> tuple[float, float]:
    """Class boundaries from a reference recording: geometric means between group medians."""
    lo_med = float(np.median(group_peaks["low"]))
    mid_med = float(np.median(group_peaks["middle"]))
    hi_med = float(np.median(group_peaks["high"]))
    return (float(np.sqrt(lo_med * mid_med)), float(np.sqrt(mid_med * hi_med)))
