"""A one-picture overview of an analysed recording."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io import BLOCK, FS
from .signal import block_baseline

CLASS_COLORS = {"high": "#c0392b", "middle": "#d98324", "low": "#2c6fbb"}
SEG_COLORS = ["#2f6f5e", "#c97c3d", "#2c6fbb", "#8a63b5", "#b04a4a", "#3d8f9f"]


def _envelope(blocks: np.ndarray, ch: int, buckets: int = 3000):
    nb = blocks.shape[0]
    per = max(1, nb // buckets)
    m = nb // per
    mn = blocks[: m * per, ch, 0].reshape(m, per).min(axis=1)
    mx = blocks[: m * per, ch, 2].reshape(m, per).max(axis=1)
    return np.arange(m) * per * BLOCK / FS, mn, mx


def plot_overview(res, path: str) -> None:
    rec, peaks, pl, seg = res.recording, res.peaks, res.plateaus, res.segments
    named = res.bounds is not None  # names appear when class limits exist (automatic or set by you)
    base = block_baseline(rec.blocks)
    centres = (np.arange(base.shape[0]) + 0.5) * BLOCK / FS
    y_of = lambda d: np.interp(d["time_s"], centres, base[:, 1]) + d["height2"]
    fig, ax = plt.subplots(2, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1.4]})
    t, mn, mx = _envelope(rec.blocks, 1)
    ax[0].fill_between(t, mn, mx, color="#e07b00", alpha=0.35, linewidth=0)
    v = peaks[peaks["valid"]]
    bad = peaks[~peaks["valid"]]
    if len(bad):
        b = bad.iloc[:: max(1, len(bad) // 600)]
        ax[0].scatter(b["time_s"], y_of(b), s=5, color="#8a8f98", alpha=0.6, label=f"inside plateau, dropped ({len(bad)})")
    records = seg.to_dict("records") if seg is not None else []
    # shaded groups, labelled with the numbers (and the name only when the class limits are calibrated)
    for i, r in enumerate(records):
        c = SEG_COLORS[i % len(SEG_COLORS)]
        for a in ax:
            a.axvspan(r["t_start"] - 1.5, r["t_end"] + 1.5, color=c, alpha=0.10, linewidth=0)
        n = r["n_peaks"]
        text = f"{n} peak{'s' if n != 1 else ''}\nmedian {r['median_height']:.0f}" + (f"\n{r['class']}" if named else "")
        ax[0].text((r["t_start"] + r["t_end"]) / 2, 0.98, text, transform=ax[0].get_xaxis_transform(), ha="center", va="top", fontsize=8, color="#1b2a4a")
    # dots: one neutral colour, or the group's class colour when the limits are calibrated
    if named and records:
        for name, col in CLASS_COLORS.items():
            sel = np.zeros(len(v), bool)
            for r in records:
                if r["class"] == name:
                    sel |= ((v["time_s"] >= r["t_start"]) & (v["time_s"] <= r["t_end"])).to_numpy()
            g = v[sel]
            if len(g):
                ax[0].scatter(g["time_s"], y_of(g), s=22, color=col, zorder=3, label=f"{name} group ({len(g)} peaks)")
    else:
        ax[0].scatter(v["time_s"], y_of(v), s=22, color="#1b2a4a", zorder=3, label=f"peaks ({len(v)})")
    ax[0].axhline(float(np.median(base[:, 1])) + res.params.threshold, color="k", ls="--", lw=0.8, label=f"threshold {res.params.threshold:.0f}")
    for q in pl.itertuples():
        for a in ax:
            if (a is ax[0] and q.channel == 2) or (a is ax[1] and q.channel == 1):
                a.axvspan(q.start_s, q.end_s, color="red", alpha=0.25, linewidth=0)
    ax[0].set_ylabel("adc2 (ADC counts)")
    limits = f"class limits {res.bounds[0]:.0f} / {res.bounds[1]:.0f} ({res.bounds_source})" if res.bounds else f"class limits: {res.bounds_source}"
    ax[0].set_title(f"{rec.name}: {rec.duration:.0f} s, {len(v)} real peaks in {len(records)} groups (coloured bands), {len(pl)} plateaus (red)\n{limits}", fontsize=10)
    ax[0].legend(loc="upper right", fontsize=8, bbox_to_anchor=(1.0, 0.72))
    t, mn, mx = _envelope(rec.blocks, 0)
    ax[1].fill_between(t, mn, mx, color="#2c6fbb", alpha=0.4, linewidth=0)
    ax[1].set_ylabel("adc1")
    ax[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)
