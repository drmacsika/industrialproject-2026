"""Peak clusters: detections closer than a few milliseconds are one blob of overlapping pieces.

The detector reports every local maximum, so a dense blob of overlapping pieces (or a wide bump with a noisy top)
is reported several times. ``add_clusters`` marks which detections belong together and which one is the tallest
(the head of the cluster). Counting heads gives the number of blobs; summing the area of the heads does not count
the same area twice.

It does not change which peaks are detected or which are valid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_GAP_MS = 50.0


def add_clusters(peaks: pd.DataFrame, gap_ms: float = DEFAULT_GAP_MS) -> pd.DataFrame:
    """Return a copy of the peaks table with two new columns.

    cluster       0, 1, 2, ... among the valid peaks in time order; -1 for peaks inside plateaus (not valid)
    cluster_head  True for the tallest detection (on adc2) of each cluster
    """
    out = peaks.reset_index(drop=True).copy()
    out["cluster"] = -1
    out["cluster_head"] = False
    if len(out) == 0 or "valid" not in out.columns:
        return out
    v = out[out["valid"]].sort_values("time_s")
    if v.empty:
        return out
    label = np.concatenate([[0], np.cumsum(np.diff(v["time_s"].to_numpy()) > gap_ms / 1000.0)])
    out.loc[v.index, "cluster"] = label
    heads = v.assign(_c=label).groupby("_c")["height2"].idxmax()
    out.loc[heads.to_numpy(), "cluster_head"] = True
    return out
