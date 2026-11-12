"""Setup guard: do a recording's two sensor channels look like those of its calibration recordings?

Why: the tumour recordings differ from the phantom recordings in the adc1/adc2 height ratio (tumour sample means 0.31
to 0.40, phantom recordings 0.17 to 0.21, no overlap), while the transit time is about the same (see the Task R
report). A recording whose ratio lies outside its calibration recordings may have been recorded with a different
setup, so the calibration may not apply to it, in the same way as a different peak level (the level guard in
estimate.py). The setup itself is not confirmed.

  recording_setup(valid_peaks)   (ratio, signed_delay) of one recording, from its valid peaks:
                                 ratio = median of height1 / height2 over the cluster heads (detections closer than
                                 50 ms are one cluster, clusters.add_clusters; the head is the tallest on adc2),
                                 signed_delay = median delay_ms of the same heads. Heads with height2 not above 0
                                 are ignored. (nan, nan) when there is no usable head.
  reference_range(ratios)        (min x (1 - SETUP_MARGIN), max x (1 + SETUP_MARGIN)) of the calibration recordings
  sample_ratio(ratios)           the mean of the ratios of a sample's recordings
  outside(ratio, rng)            True when the ratio lies outside the range

Nothing here detects peaks or changes a number of any calibration or estimate.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .clusters import DEFAULT_GAP_MS, add_clusters

SETUP_MARGIN = 0.25             # the reference range is widened by this fraction on each side


def recording_setup(valid_peaks: pd.DataFrame, gap_ms: float = DEFAULT_GAP_MS) -> tuple[float, float]:
    """(ratio, signed_delay) of one recording from its valid peaks (as volume.read_valid returns them)."""
    v = valid_peaks
    if v is None or len(v) == 0 or not {"time_s", "height1", "height2", "delay_ms"} <= set(v.columns):
        return float("nan"), float("nan")
    v = v.assign(valid=True) if "valid" not in v.columns else v
    heads = add_clusters(v, gap_ms)
    heads = heads[heads["cluster_head"] & (heads["height2"] > 0)]
    if len(heads) == 0:
        return float("nan"), float("nan")
    ratio = float(np.median(heads["height1"].to_numpy(float) / heads["height2"].to_numpy(float)))
    delay = float(np.median(heads["delay_ms"].to_numpy(float)))
    return ratio, delay


def reference_range(ratios) -> tuple[float, float]:
    """(low, high) of the calibration recordings' ratios, widened by SETUP_MARGIN; (nan, nan) when there are none."""
    r = [float(x) for x in ratios if x is not None and math.isfinite(float(x))]
    if not r:
        return float("nan"), float("nan")
    return min(r) * (1 - SETUP_MARGIN), max(r) * (1 + SETUP_MARGIN)


def sample_ratio(ratios) -> float:
    """The ratio of a sample: the mean of the ratios of its recordings (nan when none is usable)."""
    r = [float(x) for x in ratios if x is not None and math.isfinite(float(x))]
    return float(np.mean(r)) if r else float("nan")


def outside(ratio: float, rng: tuple[float, float]) -> bool:
    """True when the ratio is a number and lies outside the range (a range of nan never flags)."""
    lo, hi = rng
    if not (math.isfinite(ratio) and math.isfinite(lo) and math.isfinite(hi)):
        return False
    return ratio < lo or ratio > hi


def direction(delay: float) -> int:
    """+1, -1, or 0 (no direction: zero or not a number)."""
    if not math.isfinite(delay) or delay == 0:
        return 0
    return 1 if delay > 0 else -1


def opposite_to_all(delay: float, others) -> bool:
    """True when the delay has a direction and it is opposite to the direction of every one of the others (and there
    is at least one other with a direction)."""
    d = direction(delay)
    ds = [direction(x) for x in others]
    return d != 0 and bool(ds) and all(x == -d for x in ds)
