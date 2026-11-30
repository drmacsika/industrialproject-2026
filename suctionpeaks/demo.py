from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .detect import Params, apply_plateaus, detect_range, window_table, CHUNK
from .io import BLOCK, FS
from .pipeline import analyze, format_timings
from .signal import baseline_samples, block_baseline, find_plateaus, smooth

# Reference recording "Big pieces [15-high][15-middle][15-low][15-zero][water]" (time windows in seconds, expected peaks)
BIG_PIECES_GROUPS = {
    "middle": (11, 76, 15),
    "high": (91, 151, 15),
    "low": (158, 212, 15),
    "zero": (221, 268, 0),
    "water": (281, 341, 0),
}
# How the Big pieces recording is recognised: by its content, never by its name. It has 16,823,552 rows (336.5 s at
# 50,000 rows per second) and a typical adc2 level (the median of the block medians) of 666 counts. The row count is
# exact and must match within one block (0.1 s), which allows a re-export that cuts or adds a partial block; the
# nearest other recording is 12 percent shorter. The level is a second check against an unrelated recording that
# happens to be as long.
BIG_PIECES_ROWS = 16_823_552
BIG_PIECES_ROWS_TOLERANCE = BLOCK
BIG_PIECES_ADC2_LEVEL = 666.0
BIG_PIECES_LEVEL_TOLERANCE = 10.0
COLORS = {"middle": "C2", "high": "C3", "low": "C0", "zero": "C7", "water": "C9"}


def parse_groups(text: str) -> dict:
    """'middle:11-76:15,high:91-151:15' -> dict"""
    out = {}
    for item in text.split(","):
        name, span, exp = item.split(":")
        a, b = span.split("-")
        out[name.strip()] = (float(a), float(b), int(exp))
    return out


def is_big_pieces(rec) -> bool:
    """True when the recording is the Big pieces reference recording, judged by its content (length and level)."""
    if abs(rec.n - BIG_PIECES_ROWS) > BIG_PIECES_ROWS_TOLERANCE:
        return False
    level = float(np.median(rec.blocks[:, 1, 1]))
    return abs(level - BIG_PIECES_ADC2_LEVEL) <= BIG_PIECES_LEVEL_TOLERANCE


def group_counts(peaks: pd.DataFrame, groups: dict) -> pd.DataFrame:
    v = peaks[peaks["valid"]]
    rows = []
    for g, (a, b, exp) in groups.items():
        m = (v["time_s"] >= a) & (v["time_s"] <= b)
        h = v.loc[m, "height2"]
        rows.append(
            {
                "group": g,
                "expected": exp,
                "found": int(m.sum()),
                "difference": int(m.sum()) - exp,
                "median_height": float(h.median()) if m.sum() else float("nan"),
                "min_height": float(h.min()) if m.sum() else float("nan"),
                "max_height": float(h.max()) if m.sum() else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _envelope(x: np.ndarray, buckets: int = 3000):
    m = len(x) // buckets
    r = x[: m * buckets].reshape(buckets, m)
    return r.min(1), r.max(1), np.arange(buckets) * m / FS


def run_demo(reference: str, out_dir: str, params: Params | None = None, plateau_file: str | None = None, cache_dir: str = "cache", groups: dict | None = None, log=print) -> str:
    os.makedirs(out_dir, exist_ok=True)
    p = params or Params()
    lines = []
    res = analyze(reference, p, cache_dir, log)
    lines.append("1. LOADING AND TIMING")
    lines.append(format_timings(res))
    rec = res.recording
    base = block_baseline(rec.blocks)
    if not groups:  # the built-in groups are the Big pieces ones: use them only for that recording
        groups = BIG_PIECES_GROUPS if is_big_pieces(rec) else None

    # Figure 1: raw, both channels
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    for c, col in enumerate(("C0", "C1")):
        mn, mx, t = _envelope(np.asarray(rec.data[:, c]), 3000)
        ax[c].fill_between(t, mn, mx, color=col, alpha=0.6)
        ax[c].set_ylabel(f"adc{c + 1} (ADC counts)")
    ax[0].set_title(f"1. Raw recording, both channels: {rec.name} ({rec.duration:.0f} s, {rec.n:,} rows)")
    ax[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_raw_both_channels.png"), dpi=90)
    plt.close(fig)

    # Figure 2: baseline removal, before and after on one section
    a0, a1 = int(10 * FS), min(rec.n, int(80 * FS))
    seg = np.asarray(rec.data[a0:a1, 1]).astype(np.float32)
    b = baseline_samples(base, a0, a1, 1)
    t = np.arange(a0, a1) / FS
    step = 25
    fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
    ax[0].plot(t[::step], seg[::step], lw=0.6, color="C1", label="raw adc2")
    ax[0].plot(t[::step], b[::step], lw=1.6, color="k", label="estimated baseline")
    ax[0].set_ylim(np.percentile(seg, 0.5) - 20, np.percentile(seg, 99.9) * 1.02)
    ax[0].legend(loc="upper left")
    ax[0].set_title("2. Baseline removal (adc2, 10 to 80 s): before (top) and after (bottom)")
    ax[1].plot(t[::step], (seg - b)[::step], lw=0.6, color="C1")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_ylabel("counts above baseline")
    ax[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_baseline_removal.png"), dpi=90)
    plt.close(fig)

    if groups:
        # Figure 3: detected peaks and counts per group
        lines.append("")
        lines.append(f"3. DETECTED PEAKS PER GROUP (threshold {p.threshold:.0f} counts above baseline)")
        gc = group_counts(res.peaks, groups)
        lines.append(gc.to_string(index=False, float_format=lambda x: f"{x:.0f}"))
        tot_exp, tot_found = int(gc["expected"].sum()), int(gc["found"].sum())
        lines.append(f"  total expected {tot_exp}, found {tot_found}; false detections in the empty groups: {int(gc[gc['expected'] == 0]['found'].sum())}")
        gc.to_csv(os.path.join(out_dir, "group_counts.csv"), index=False)
        v = res.peaks[res.peaks["valid"]]
        mn, mx, t = _envelope(np.asarray(rec.data[:, 1]).astype(np.float32) - np.median(rec.data[:, 1]), 3000)
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.fill_between(t, mn, mx, color="C1", alpha=0.35)
        for g, (a, b_, exp) in groups.items():
            ax.axvspan(a, b_, color=COLORS.get(g, "C5"), alpha=0.08)
            n = int(((v["time_s"] >= a) & (v["time_s"] <= b_)).sum())
            ax.text((a + b_) / 2, 0.97, f"{g}: {n} of {exp}", ha="center", va="top", fontsize=10, transform=ax.get_xaxis_transform())
        ax.scatter(v["time_s"], v["height2"], s=14, color="k", zorder=3, label="detected peaks")
        ax.axhline(p.threshold, color="r", ls="--", lw=1, label=f"threshold {p.threshold:.0f}")
        ax.set_title("3. Detected peaks (adc2) versus the known group structure")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("counts above baseline")
        ax.legend(loc="center right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig3_detected_peaks.png"), dpi=90)
        plt.close(fig)

        # Figure 4: threshold sweep
        lines.append("")
        lines.append("4. THRESHOLD SWEEP (what happens if the threshold is too low or too high)")
        low = Params(**{**p.__dict__, "threshold": 20.0})
        parts = [detect_range(rec, a, min(a + CHUNK, rec.n), low, base) for a in range(0, rec.n, CHUNK)]
        allp = apply_plateaus(pd.concat(parts, ignore_index=True), find_plateaus(rec.blocks, min_level=p.plateau_min_level), low)
        allp = allp[allp["valid"]]
        Ts = [20, 30, 40, 50, 60, 70, 85, 100, 125, 150, 200, 300]
        table = {g: [] for g in groups}
        for T in Ts:
            h = allp[allp["height2"] >= T]
            for g, (a, b_, exp) in groups.items():
                table[g].append(int(((h["time_s"] >= a) & (h["time_s"] <= b_)).sum()))
        sweep = pd.DataFrame(table, index=Ts)
        sweep.index.name = "threshold"
        lines.append(sweep.to_string())
        lines.append("  expected: " + ", ".join(f"{g}={e}" for g, (_, _, e) in groups.items()))
        sweep.to_csv(os.path.join(out_dir, "threshold_sweep.csv"))
        fig, ax = plt.subplots(figsize=(9, 5))
        for g, (_, _, e) in groups.items():
            ax.plot(Ts, [min(x, 60) for x in table[g]], "-o", color=COLORS.get(g, "C5"), label=f"{g} (expected {e})")
        ax.set_xscale("log")
        ax.set_xlabel("threshold (counts above baseline)")
        ax.set_ylabel("peaks detected (capped at 60)")
        ax.set_title("4. Too low: false peaks flood in. Too high: real peaks are lost.")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "fig4_threshold_sweep.png"), dpi=90)
        plt.close(fig)
    else:
        lines.append("")
        lines.append("3. DETECTED PEAKS PER GROUP")
        lines.append("  Skipped: this recording is not the Big pieces reference and no --groups were given, so there are "
                     "no known groups to compare with.")
        lines.append("")
        lines.append("4. THRESHOLD SWEEP")
        lines.append("  Skipped: the sweep is counted per known group (see section 3).")

    # Figure 5: plateau
    lines.append("")
    lines.append("5. PLATEAU HANDLING")
    if plateau_file:
        pres = analyze(plateau_file, p, cache_dir, lambda *a: None)
        pr = pres.recording
        naive_params = Params(**{**p.__dict__})
        pb = block_baseline(pr.blocks)
        naive = pd.concat([detect_range(pr, a, min(a + CHUNK, pr.n), naive_params, pb) for a in range(0, pr.n, CHUNK)], ignore_index=True)
        pl = pres.plateaus
        lines.append(f"  file: {pr.name}")
        lines.append("  plateaus found: " + "; ".join(f"adc{int(r.channel)} {r.start_s:.1f}-{r.end_s:.1f} s level {r.level:.0f}" for r in pl.itertuples()))
        lines.append(f"  peaks reported by a plain detector (no plateau handling): {len(naive)}")
        lines.append(f"  peaks kept after plateau handling: {int(pres.peaks['valid'].sum())}  (dropped inside plateaus: {int((~pres.peaks['valid']).sum())})")
        if len(pl):
            first = pl[pl.channel == 2].iloc[0] if (pl.channel == 2).any() else pl.iloc[0]
            w0, w1 = max(0.0, first.start_s - 4), first.end_s + 6
            i0, i1 = int(w0 * FS), int(min(pr.duration, w1) * FS)
            tt = np.arange(i0, i1) / FS
            fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
            for c, col in enumerate(("C0", "C1")):
                x = np.asarray(pr.data[i0:i1, c])
                m = len(x) // 3000
                r = x[: m * 3000].reshape(m, 3000)
                tx = tt[: m * 3000 : 3000]
                ax[c].fill_between(tx, r.min(1), r.max(1), color=col, alpha=0.7)
                ax[c].set_ylabel(f"adc{c + 1}")
                for q in pl.itertuples():
                    if q.channel == c + 1:
                        ax[c].axvspan(q.start_s, q.end_s, color="red", alpha=0.18)
            n_in = int(((naive["time_s"] >= w0) & (naive["time_s"] <= w1)).sum())
            ax[0].set_xlim(w0, min(pr.duration, w1))
            ax[0].set_title(f"5. Plateau (red): a plain detector reports {n_in} 'peaks' in this stretch, plateau handling keeps none of them")
            ax[1].set_xlabel("time (s)")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "fig5_plateau.png"), dpi=90)
            plt.close(fig)
    else:
        lines.append("  (no plateau file given; pass --plateau-file to include this step)")
        pl = res.plateaus
        lines.append(f"  plateaus found in the reference recording: {len(pl)}")

    # Figure 6: channel delay
    lines.append("")
    lines.append("6. TWO CHANNELS: DELAY AND WIDTH")
    v = res.peaks[res.peaks["valid"]]
    lines.append(f"  peaks confirmed on the other channel: {int(v['confirmed'].sum())} of {len(v)}")
    lines.append(f"  median |delay| between channels: {v['delay_ms'].abs().median():.1f} ms; median peak width: {v['width_ms'].median():.1f} ms")
    if len(v) > 2:
        lines.append(f"  correlation between peak width and |delay|: {np.corrcoef(v['width_ms'], v['delay_ms'].abs())[0, 1]:.2f}")
    top = v.sort_values("height2", ascending=False).iloc[len(v) // 2 if len(v) > 4 else 0]
    c0 = int(top["time_s"] * FS)
    seg = np.asarray(rec.data[c0 - 1500 : c0 + 1500]).astype(np.float32)
    tt = (np.arange(-1500, 1500)) / FS * 1000
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for c, col in enumerate(("C0", "C1")):
        s = smooth(seg[:, c] - np.median(seg[:300, c]), 1.0)
        ax[0].plot(tt, s / s.max(), color=col, label=f"adc{c + 1} (peak {s.max():.0f} counts)")
    ax[0].set_xlabel("time around the peak (ms)")
    ax[0].set_ylabel("height, scaled to 1")
    ax[0].set_title("6. The same piece seen by both channels")
    ax[0].legend()
    ax[1].scatter(v["delay_ms"].abs(), v["width_ms"], s=18, c="k")
    ax[1].plot([0, v["width_ms"].max()], [0, v["width_ms"].max()], "r--", lw=1, label="width = delay")
    ax[1].set_xlabel("delay between channels (ms)")
    ax[1].set_ylabel("peak width at half height (ms)")
    ax[1].set_title("Every peak: width follows the delay")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_channel_delay.png"), dpi=90)
    plt.close(fig)

    res.peaks.to_csv(os.path.join(out_dir, "peaks.csv"), index=False)
    res.plateaus.to_csv(os.path.join(out_dir, "plateaus.csv"), index=False)
    wins = window_table(res.peaks, 15, 15, bounds=res.bounds)
    wins.to_csv(os.path.join(out_dir, "windows_of_15.csv"), index=False)
    lines.append("")
    lines.append("7. WINDOWS OF 15 PEAKS (median height decides the class)")
    lines.append(wins.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "demo_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return text
