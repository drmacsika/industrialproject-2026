"""Step 4 of Task R: what do low thresholds do to the known empty groups of the Big pieces reference recording?

Research only. It changes nothing in the program and writes only under results_r/ (tables/, pictures/).

How to run (from the project folder):

    PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=<a scratch folder> .venv/bin/python results_r/scripts/step4_bigpieces.py

The recording "Big pieces [15-high] [15-middle] [15-low] [15-zero] [water]" has known group windows
(suctionpeaks.demo.BIG_PIECES_GROUPS): 15 pieces each in high, middle and low; no dyed piece in zero (pieces with no
dye) and water (water only). Every valid detection in zero or water is false. The recording ends at about 336.5 s,
before the 341 s end of the water window, so the water window is used up to the end of the recording.

What it does, in this order:
  1. Opens the recording with common.safe_open (refuses unless the cache is reused as it is, so nothing is written to
     cache/), checks by content that it is the Big pieces recording, and notes the size and time stamp of its cache
     files, to check at the end that they did not change.
  2. Runs the program's own analysis, suctionpeaks.pipeline.analyze, once for each threshold in THRESHOLDS. Each one
     is a full run of its own (not a filter on the threshold-20 result).
  3. For each threshold and group, from res.peaks (a detection is in a group when its time lies in [start, end], both
     ends included, as in the program's demo): valid detections, clusters (rows with cluster_head True), median height
     (adc2) of the valid detections and of the cluster heads, detections and clusters per minute (per minute of the
     window that the recording covers), and how many are confirmed on adc1 (the program's "confirmed" column).
     It adds the older demo sweep (archive/demo_results/threshold_sweep.csv, read only), which filtered the
     threshold-20 detections by height, and the difference. Table: results_r/tables/bigpieces_thresholds.csv.
  4. Describes every threshold-20 cluster head in zero and water (the false ones) with the program's own numbers
     (height2, height1, width_ms, delay_ms, confirmed) and two simple shape numbers from the 2 ms smoothed adc2 minus
     the program baseline:
        slow_frac   the 100 ms moving average at the head divided by the head height (near 1: a slow wobble;
                    near 0: a short bump);
        raw_jump    the largest jump between two raw adc2 samples within 1 ms of the head, divided by the head height
                    (large: a one-sample spike that the 2 ms smoothing has spread out);
     and, for comparison, the same numbers for the threshold-85 cluster heads of the high, middle and low groups (real
     pieces). Table: results_r/tables/bigpieces_false_t20.csv (column "set": false_zero, false_water, real_high, ...).
  5. Pictures (about 110 dpi):
        step4_empty_windows.png   the whole zero and water windows: 2 ms smoothed adc2 and adc1 minus the program
                                  baseline (min and max per 10 ms), the valid detections at T = 20, 30, 40 and lines at
                                  those levels;
        step4_false_t20.png       8 one-second windows around false threshold-20 cluster heads (the 2 tallest and 2
                                  chosen at random, seed SEED, in each of zero and water), both channels;
        step4_real_low.png        4 one-second windows around threshold-20 cluster heads in the low group (real, small
                                  pieces), drawn the same way, to compare.
     The picture windows are listed in results_r/tables/step4_picture_windows.csv.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.ndimage import uniform_filter1d  # noqa: E402

from suctionpeaks import io as spio  # noqa: E402
from suctionpeaks.demo import BIG_PIECES_GROUPS, is_big_pieces  # noqa: E402
from suctionpeaks.detect import Params  # noqa: E402
from suctionpeaks.pipeline import analyze  # noqa: E402
from suctionpeaks.sniff import strip_ending  # noqa: E402

THRESHOLDS = (20, 30, 40, 50, 85)
PICTURE_T = (20, 30, 40)
EMPTY = ("zero", "water")
FULL = ("high", "middle", "low")
SEED = 20261112
DPI = 110
OLD_SWEEP = os.path.join(C.ROOT, "archive", "demo_results", "threshold_sweep.csv")
SLOW_MS = 100.0
JUMP_MS = 1.0
T_COLORS = {20: "0.45", 30: "C1", 40: "C3"}
T_SIZES = {20: 10, 30: 22, 40: 40}


def cache_state(path):
    """Size and time stamp of the cache files of a recording (to check that nothing was rewritten)."""
    real = os.path.realpath(path)
    out = {}
    for p in spio._paths(strip_ending(real), C.CACHE):
        st = os.stat(p)
        out[os.path.basename(p)] = (st.st_size, st.st_mtime_ns)
    return out


def in_group(t, a, b):
    return (t >= a) & (t <= b)


def window(rid, g, a, b):
    return C.Window(id=rid, group="bigpieces", pass_no=g, t0=a, t1=b, b0=a, b1=b, core0=a, core1=b)


def shape_numbers(rec, heads: pd.DataFrame) -> pd.DataFrame:
    """slow_frac and raw_jump of each head (see the docstring), from a 1 s piece of signal around it."""
    bb = C.base_blocks(rec)
    w_slow = int(SLOW_MS * C.FS / 1000)
    w_jump = int(JUMP_MS * C.FS / 1000)
    slow, jump = [], []
    for t, h in zip(heads["time_s"], heads["height2"]):
        i = int(round(t * C.FS))
        a, b = max(0, i - C.FS // 2), min(rec.n, i + C.FS // 2)
        raw = np.asarray(rec.data[a:b, 1]).astype(np.float32)
        x = raw - C.baseline_samples(bb, a, b, 1)
        s = C.smooth(x, 2.0)
        k = i - a
        slow.append(float(uniform_filter1d(s, w_slow, mode="nearest")[k] / h))
        seg = raw[max(0, k - w_jump):k + w_jump + 1]
        jump.append(float(np.max(np.abs(np.diff(seg))) / h) if len(seg) > 1 else float("nan"))
    return heads.assign(slow_frac=slow, raw_jump=jump)


def envelope(t, y, n):
    m = len(y) // n
    yy = y[: m * n].reshape(m, n)
    return t[: m * n: n] + 0.5 * n / C.FS, yy.min(1), yy.max(1)


def main():
    t_start = time.time()
    row = C.load_rows("bigpieces").iloc[0]
    rec = C.safe_open(row)                       # first: refuses if opening would write to cache/
    assert is_big_pieces(rec), "the Big pieces recording was not recognised by its content"
    path = os.path.join(C.ROOT, row["full_path"])
    before = cache_state(path)
    dur = rec.duration
    rid = row["id"]
    print(f"recording {rec.n:,} rows, {dur:.2f} s")

    # ---- 2. the program's own analysis, once per threshold
    peaks = {}
    for T in THRESHOLDS:
        t0 = time.time()
        res = analyze(path, Params(threshold=float(T)), C.CACHE, log=lambda *a: None)
        p = res.peaks.copy()
        for c in ("confirmed", "valid", "cluster_head", "in_plateau"):
            p[c] = p[c].astype(bool)
        peaks[T] = p
        print(f"T={T}: {len(p)} detections, {int(p['valid'].sum())} valid ({time.time() - t0:.1f} s)")

    # ---- 3. table per threshold and group
    old = pd.read_csv(OLD_SWEEP).set_index("threshold")
    rows = []
    for T in THRESHOLDS:
        p = peaks[T]
        for g, (a, b, exp) in BIG_PIECES_GROUPS.items():
            b_eff = min(float(b), dur)
            m = in_group(p["time_s"], a, b)
            v = p[m & p["valid"]]
            hd = p[m & p["cluster_head"]]
            minutes = (b_eff - a) / 60.0
            o = int(old.loc[T, g]) if T in old.index else np.nan
            rows.append(dict(
                threshold=T, group=g, expected=exp, t0_s=a, t1_s=b, t1_used_s=round(b_eff, 3),
                minutes=round(minutes, 4),
                n_all=int(m.sum()), n_in_plateau=int((m & ~p["valid"]).sum()),
                n_valid=len(v), n_clusters=len(hd),
                median_height2_valid=float(v["height2"].median()) if len(v) else np.nan,
                median_height2_heads=float(hd["height2"].median()) if len(hd) else np.nan,
                max_height2_valid=float(v["height2"].max()) if len(v) else np.nan,
                valid_per_min=len(v) / minutes, clusters_per_min=len(hd) / minutes,
                n_valid_confirmed=int(v["confirmed"].sum()), n_heads_confirmed=int(hd["confirmed"].sum()),
                frac_valid_confirmed=float(v["confirmed"].mean()) if len(v) else np.nan,
                old_sweep_valid=o, valid_minus_old=len(v) - o if np.isfinite(o) else np.nan,
            ))
    tab = pd.DataFrame(rows)
    os.makedirs(C.TABLES, exist_ok=True)
    tab.to_csv(os.path.join(C.TABLES, "bigpieces_thresholds.csv"), index=False, float_format="%.6g")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(tab[["threshold", "group", "expected", "n_valid", "n_clusters", "median_height2_heads",
                   "valid_per_min", "n_valid_confirmed", "old_sweep_valid", "valid_minus_old"]].to_string(index=False))

    # ---- 4. false heads at T = 20 and real heads at T = 85
    parts = []
    for g in EMPTY:
        a, b, _ = BIG_PIECES_GROUPS[g]
        p = peaks[20]
        parts.append(p[in_group(p["time_s"], a, b) & p["cluster_head"]].assign(set=f"false_{g}", threshold=20))
    for g in FULL:
        a, b, _ = BIG_PIECES_GROUPS[g]
        p = peaks[85]
        parts.append(p[in_group(p["time_s"], a, b) & p["cluster_head"]].assign(set=f"real_{g}", threshold=85))
    p20 = peaks[20]
    v20 = p20[p20["valid"]].sort_values("time_s").reset_index(drop=True)
    heads = pd.concat(parts, ignore_index=True)
    # detections per cluster (threshold of the head)
    n_in = []
    for _, h in heads.iterrows():
        p = peaks[int(h["threshold"])]
        n_in.append(int(((p["cluster"] == h["cluster"]) & p["valid"]).sum()))
    heads["n_det_in_cluster"] = n_in
    heads = shape_numbers(rec, heads)
    heads["h1_over_h2"] = heads["height1"] / heads["height2"]
    cols = ["set", "threshold", "time_s", "height2", "height1", "h1_over_h2", "width_ms", "area", "delay_ms",
            "confirmed", "n_det_in_cluster", "slow_frac", "raw_jump"]
    heads[cols].to_csv(os.path.join(C.TABLES, "bigpieces_false_t20.csv"), index=False, float_format="%.6g")
    summ = heads.groupby("set").agg(
        n=("time_s", "size"), h2_med=("height2", "median"), h2_max=("height2", "max"),
        h1h2_med=("h1_over_h2", "median"), width_med=("width_ms", "median"),
        delay_med=("delay_ms", "median"), absdelay_med=("delay_ms", lambda x: x.abs().median()),
        conf=("confirmed", "mean"), slow_med=("slow_frac", "median"), jump_med=("raw_jump", "median"),
        ndet_med=("n_det_in_cluster", "median"))
    print(summ.to_string(float_format=lambda x: f"{x:.3g}"))

    # ---- 5. pictures
    os.makedirs(C.PICTURES, exist_ok=True)
    pic_rows = []

    # (a) whole zero and water windows
    fig, ax = plt.subplots(2, 2, figsize=(15, 7.5), sharex="col",
                           gridspec_kw=dict(width_ratios=[BIG_PIECES_GROUPS["zero"][1] - BIG_PIECES_GROUPS["zero"][0],
                                                          dur - BIG_PIECES_GROUPS["water"][0]]))
    for j, g in enumerate(EMPTY):
        a, b, _ = BIG_PIECES_GROUPS[g]
        b_eff = min(float(b), dur)
        sig = C.load_signal(rec, window(rid, g, a, b_eff), "default")
        t = sig.time(np.arange(len(sig.x2)))
        for r, (s, name, col) in enumerate(((sig.s2(2.0), "adc2", "C0"), (sig.s1(2.0), "adc1", "C2"))):
            tt, lo, hi = envelope(t, s, int(0.01 * C.FS))
            ax[r, j].fill_between(tt, lo, hi, color=col, alpha=0.55, lw=0)
            ax[r, j].axhline(0, color="k", lw=0.5)
            for T in PICTURE_T:
                p = peaks[T]
                v = p[in_group(p["time_s"], a, b) & p["valid"]]
                if r == 0:
                    ax[r, j].scatter(v["time_s"], v["height2"], s=T_SIZES[T], facecolor="none",
                                     edgecolor=T_COLORS[T], lw=1.0, zorder=3, label=f"valid detections, T = {T} ({len(v)})")
                    ax[r, j].axhline(T, color=T_COLORS[T], ls="--", lw=0.9)
                else:
                    ax[r, j].scatter(v["time_s"] + v["delay_ms"] / 1000, v["height1"], s=T_SIZES[T], facecolor="none",
                                     edgecolor=T_COLORS[T], lw=1.0, zorder=3)
            ax[r, j].set_ylabel(f"{name}, counts above baseline")
            ax[r, j].set_ylim(-30, 75)
        ax[0, j].set_title(f'"{g}" window ({a} to {b_eff:.1f} s): no dyed piece, every detection is false', fontsize=10)
        ax[0, j].legend(loc="upper right", fontsize=8)
        ax[1, j].set_xlabel("time (s)")
        if g == "water":
            ax[1, j].text(0.99, 0.02, f"the recording ends at {dur:.1f} s (window end {b} s)", ha="right",
                          va="bottom", fontsize=8, transform=ax[1, j].transAxes)
    ax[1, 0].text(0.01, 0.02, "adc1: each detection drawn at its adc1 match (time + delay_ms, height1)", fontsize=8,
                  transform=ax[1, 0].transAxes)
    fig.suptitle("Big pieces, empty windows: 2 ms smoothed signal minus the program baseline (min and max per 10 ms)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(C.PICTURES, "step4_empty_windows.png"), dpi=DPI)
    plt.close(fig)

    # (b) 8 one-second windows around false T = 20 heads; (c) 4 around real low-group heads
    rng = np.random.default_rng(SEED)

    def pick(df, n_top, n_rand):
        df = df.sort_values("height2", ascending=False)
        chosen = []
        def ok(t):
            return all(abs(t - c) > 1.0 for c in chosen)
        for _, h in df.iterrows():
            if len([1 for _ in chosen]) >= n_top:
                break
            if ok(h["time_s"]):
                chosen.append(h["time_s"])
        rest = df[[ok(t) for t in df["time_s"]]]
        order = rng.permutation(len(rest))
        for k in order:
            if len(chosen) >= n_top + n_rand:
                break
            t = rest["time_s"].iloc[k]
            if ok(t):
                chosen.append(t)
        return chosen

    fh = heads[heads["set"].str.startswith("false")]
    sel = []
    for g in EMPTY:
        d = fh[fh["set"] == f"false_{g}"]
        tt = pick(d, 2, 2)
        sel += [(g, t, "tallest" if k < 2 else "random") for k, t in enumerate(tt)]
    low_a, low_b, _ = BIG_PIECES_GROUPS["low"]
    low20 = p20[in_group(p20["time_s"], low_a, low_b) & p20["cluster_head"]]
    sel_low = [("low", t, "random") for t in sorted(rng.choice(low20["time_s"].to_numpy(), 4, replace=False))]

    def one_second(axx, g, tc, why, T_show=20):
        a, b = tc - 0.5, tc + 0.5
        sig = C.load_signal(rec, window(rid, g, a, b), "default")
        t = sig.time(np.arange(len(sig.x2)))
        axx.plot(t, sig.x2, color="C0", lw=0.3, alpha=0.25, label="adc2 raw")
        axx.plot(t, sig.s2(2.0), color="C0", lw=0.9, label="adc2, 2 ms")
        axx.plot(t, sig.s1(2.0), color="C2", lw=0.9, label="adc1, 2 ms")
        axx.axhline(T_show, color="0.45", ls="--", lw=0.8)
        axx.axhline(0, color="k", lw=0.4)
        p = peaks[T_show]
        v = p[(p["time_s"] >= a) & (p["time_s"] < b) & p["valid"]]
        axx.scatter(v["time_s"], v["height2"], s=16, facecolor="none", edgecolor="k", zorder=4, label=f"valid, T = {T_show}")
        axx.scatter(v["time_s"] + v["delay_ms"] / 1000, v["height1"], s=16, marker="x", color="C2", zorder=4,
                    label="its adc1 match")
        h = p[np.isclose(p["time_s"], tc) & p["cluster_head"]].iloc[0]
        hh = heads[np.isclose(heads["time_s"], tc)]
        extra = ""
        if len(hh):
            hh = hh.iloc[0]
            extra = f", slow {hh['slow_frac']:.2f}, jump {hh['raw_jump']:.2f}"
        axx.set_title(f"{g} {why}: {tc:.3f} s, h2 {h['height2']:.0f}, h1 {h['height1']:.0f}, width "
                      f"{h['width_ms']:.1f} ms, delay {h['delay_ms']:.1f} ms, "
                      f"{'confirmed' if h['confirmed'] else 'not confirmed'}{extra}", fontsize=8)
        lo = min(-30.0, float(np.percentile(sig.x2, 0.1)))
        hi = max(60.0, 1.15 * float(max(sig.s2(2.0).max(), sig.s1(2.0).max())))
        axx.set_ylim(lo, hi)
        axx.set_xlim(a, b)
        pic_rows.append(dict(picture=None, group=g, why=why, time_s=tc, t0_s=a, t1_s=b, height2=h["height2"],
                             height1=h["height1"], width_ms=h["width_ms"], delay_ms=h["delay_ms"],
                             confirmed=bool(h["confirmed"]), n_valid_t20_in_window=len(v)))

    fig, ax = plt.subplots(4, 2, figsize=(15, 12))
    for k, (g, tc, why) in enumerate(sel):
        one_second(ax[k % 4, k // 4], g, tc, why)
        pic_rows[-1]["picture"] = "step4_false_t20.png"
    for axx in ax[-1]:
        axx.set_xlabel("time (s)")
    for axx in ax[:, 0]:
        axx.set_ylabel("counts above baseline")
    ax[0, 0].legend(loc="upper left", fontsize=7, ncol=3)
    fig.suptitle("False detections at threshold 20 (Big pieces zero and water windows): 1 s around a cluster head",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(C.PICTURES, "step4_false_t20.png"), dpi=DPI)
    plt.close(fig)

    fig, ax = plt.subplots(2, 2, figsize=(15, 6.5))
    for k, (g, tc, why) in enumerate(sel_low):
        one_second(ax.flat[k], g, tc, why)
        pic_rows[-1]["picture"] = "step4_real_low.png"
    ax[0, 0].legend(loc="upper left", fontsize=7, ncol=3)
    for axx in ax[-1]:
        axx.set_xlabel("time (s)")
    fig.suptitle("For comparison: real pieces of the low group (threshold-20 cluster heads), drawn the same way",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(C.PICTURES, "step4_real_low.png"), dpi=DPI)
    plt.close(fig)
    pd.DataFrame(pic_rows).to_csv(os.path.join(C.TABLES, "step4_picture_windows.csv"), index=False,
                                  float_format="%.6g")

    after = cache_state(path)
    assert after == before, f"the cache files changed: {before} -> {after}"
    print(f"cache files unchanged; done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
