"""Equal-scale strips: fixed-length windows of a recording, every panel with the same time span and the same y range.

A whole recording squeezed into one picture cannot be read, and two pictures with different scales cannot be compared.
Here every panel shows exactly ``--window-s`` seconds (default 60) of adc2 above the baseline, with the same y range
(``--ymax``, default 2500 counts) in every panel and every picture, so peak heights and spacing look the same
size everywhere. The file name is in every title. Only the busiest windows are drawn, so a 4.7 hour recording does not
make hundreds of pictures.

Run:  python -m suctionpeaks strips ID [ID ...]
      (ID = the first column of manifest.csv; the file and its number of passes come from the manifest; pictures go
      to results/<id>/strips/ and the id is in every title)
The older form  python -m suctionpeaks.strips "data/FILE.csv" --passes 3  still works (pictures go to
results/<recording name>/strips/); it prints a note that points to the form above.
It uses the same cache as the other commands (the CSV is converted once). Needs the recording, not only the tables.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from .detect import Params
from .io import FS
from .pipeline import analyze
from .signal import baseline_samples, block_baseline
from .volume import split_passes

BUCKETS = 2000        # min/max pairs per panel (each one keeps the highest and lowest sample of its slice)
OLD_COMMAND_NOTE = ("Note: this command takes the number of passes from --passes. Prefer: python -m suctionpeaks "
                    "strips ID (file and passes from manifest.csv)")


def pick_windows(times, t_lo: float, t_hi: float, window_s: float, count: int):
    """Start times of the `count` busiest non-overlapping windows between t_lo and t_hi, in time order.

    Windows sit on a grid of window_s starting at t_lo; busiest = most peaks (ties: earlier first).
    """
    times = np.asarray(times, float)
    n_win = max(1, int(np.ceil((t_hi - t_lo) / window_s)))
    idx = np.clip(((times - t_lo) // window_s).astype(int), 0, n_win - 1)
    counts = np.bincount(idx, minlength=n_win)
    order = sorted(range(n_win), key=lambda i: (-counts[i], i))[:count]
    return [t_lo + i * window_s for i in sorted(order)]


def draw_page(res, base, windows, window_s: float, ymax: float, title: str):
    """One figure, one panel per window start. Returns the matplotlib figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec = res.recording
    peaks = res.peaks
    heads = peaks[peaks["cluster_head"]] if "cluster_head" in peaks.columns else peaks[peaks["valid"]]
    fig, axs = plt.subplots(len(windows), 1, figsize=(14, 2.3 * len(windows) + 0.9), squeeze=False)
    clipped = 0
    for ax, w0 in zip(axs[:, 0], windows):
        i0 = int(max(0.0, w0) * FS)
        i1 = int(min(rec.duration, w0 + window_s) * FS)
        y = rec.data[i0:i1, 1].astype(np.float32) - baseline_samples(base, i0, i1, 1)
        nb = min(BUCKETS, max(1, len(y) // 10))
        per = len(y) // nb
        yy = y[: nb * per].reshape(nb, per)
        t = w0 + (np.arange(nb) + 0.5) * per / FS
        ax.fill_between(t, yy.min(axis=1), yy.max(axis=1), color="#2C6FBB", lw=0.6)
        for p in res.plateaus.itertuples() if len(res.plateaus) else []:
            if p.channel == 2 and p.end_s >= w0 and p.start_s <= w0 + window_s:
                ax.axvspan(p.start_s, p.end_s, color="#C0392B", alpha=0.25, lw=0)
        h = heads[(heads["time_s"] >= w0) & (heads["time_s"] < w0 + window_s)]
        ax.scatter(h["time_s"], np.minimum(h["height2"], ymax), s=14, color="#C97C3D", zorder=3, edgecolor="white", linewidth=0.3)
        clipped += int((h["height2"] > ymax).sum())
        ax.set_xlim(w0, w0 + window_s)
        ax.set_ylim(-100, ymax)
        ax.grid(alpha=0.3)
        ax.set_ylabel("adc2 above baseline")
        ax.text(0.005, 0.93, f"{w0:.0f} to {w0 + window_s:.0f} s   {len(h)} clusters", transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(facecolor="white", alpha=0.8, lw=0))
    axs[-1, 0].set_xlabel("time (s)")
    note = f"   ({clipped} peaks above {ymax:g} not fully shown)" if clipped else ""
    fig.suptitle(f"{title}   every panel {window_s:g} s wide, y from -100 to {ymax:g}{note}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def make_strips(path: str, out_dir: str, window_s: float = 60.0, count: int = 4, passes: int = 1,
                ymax: float = 2500.0, threshold: float = 85.0, cache_dir: str = "cache", log=print, name=None):
    """Pictures of the busiest windows, one per pass. name (for example the manifest id) is used in the picture names
    and titles instead of the file name."""
    res = analyze(path, Params(threshold=threshold), cache_dir, log=lambda *a: None)
    base = block_baseline(res.recording.blocks)
    v = res.peaks[res.peaks["valid"]].sort_values("time_s")
    if v.empty:
        log("No valid peaks, nothing to draw.")
        return []
    parts, note = split_passes(v["time_s"].to_numpy(), passes)
    if note:
        log("Note: " + note)
    os.makedirs(out_dir, exist_ok=True)
    stem = name or os.path.splitext(os.path.basename(path))[0]
    title = name or os.path.basename(path)
    written = []
    for k, ix in enumerate(parts, 1):
        t = v["time_s"].to_numpy()[ix]
        t_lo = float(np.floor(t[0]))
        windows = pick_windows(v["time_s"].to_numpy()[ix], t_lo, float(t[-1]), window_s, count)
        label = f"{title}, pass {k} of {len(parts)}" if len(parts) > 1 else title
        fig = draw_page(res, base, windows, window_s, ymax, label)
        name = f"{stem}_pass{k}_strips.png" if len(parts) > 1 else f"{stem}_strips.png"
        fig.savefig(os.path.join(out_dir, name), dpi=90)
        import matplotlib.pyplot as plt
        plt.close(fig)
        written.append(os.path.join(out_dir, name))
        log(f"wrote {os.path.join(out_dir, name)}  (windows starting at {', '.join(f'{w:.0f}' for w in windows)} s)")
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m suctionpeaks.strips", description="Equal-scale strips of the busiest windows of a recording.")
    ap.add_argument("file", help="the recording (CSV or its binary cache)")
    ap.add_argument("--window-s", type=float, default=60.0, help="seconds shown in every panel (default 60)")
    ap.add_argument("--count", type=int, default=4, help="busiest windows per picture (default 4)")
    ap.add_argument("--passes", type=int, default=1, help="number of suction passes; one picture per pass (default 1)")
    ap.add_argument("--ymax", type=float, default=2500.0, help="top of the y axis in every panel (default 2500)")
    ap.add_argument("--threshold", type=float, default=85.0)
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--out", default="results", help="root results folder; pictures go to <out>/<recording>/strips/ (default results)")
    a = ap.parse_args(argv)
    print(OLD_COMMAND_NOTE)
    stem = os.path.splitext(os.path.basename(a.file))[0]
    paths = make_strips(a.file, os.path.join(a.out, stem, "strips"), a.window_s, a.count, a.passes, a.ymax, a.threshold, a.cache_dir)
    return 0 if paths else 2


def main_by_id(argv=None) -> int:
    """python -m suctionpeaks strips ID [ID ...]: the file and its passes come from the manifest."""
    from .io import RecordingError
    from .manifest import ManifestError, read_manifest

    ap = argparse.ArgumentParser(prog="python -m suctionpeaks strips",
                                 description="Equal-scale strips of the busiest windows of recordings named by their "
                                             "manifest id. The file and its number of passes come from the manifest.")
    ap.add_argument("ids", nargs="+", metavar="ID", help="ids from the first column of the manifest")
    ap.add_argument("--manifest", default="manifest.csv", help="the table of facts (default manifest.csv)")
    ap.add_argument("--out", default="results", help="root results folder; pictures go to <out>/<id>/strips/ "
                                                     "(default results)")
    ap.add_argument("--window-s", type=float, default=60.0, help="seconds shown in every panel (default 60)")
    ap.add_argument("--count", type=int, default=4, help="busiest windows per picture (default 4)")
    ap.add_argument("--ymax", type=float, default=2500.0, help="top of the y axis in every panel (default 2500)")
    ap.add_argument("--threshold", type=float, default=85.0)
    ap.add_argument("--cache-dir", default="cache")
    a = ap.parse_args(argv)
    try:
        m = read_manifest(a.manifest, a.cache_dir)
    except FileNotFoundError:
        print(f"No manifest at \"{a.manifest}\".", file=sys.stderr)
        return 2
    except ManifestError as e:
        print(e, file=sys.stderr)
        return 2
    rows = {x.lower(): r for x, r in zip(m["id"], m.itertuples())}
    unknown = [x for x in a.ids if x.lower() not in rows]
    if unknown:
        print("Unknown id(s): " + ", ".join(f"\"{x}\"" for x in unknown) + f". The ids are in the first column of "
              f"\"{a.manifest}\".", file=sys.stderr)
        return 2
    failed = 0
    for x in a.ids:
        r = rows[x.lower()]
        out_dir = os.path.join(a.out, r.id, "strips")
        print(f"\"{r.id}\": \"{r.path}\", {r.passes} pass(es) from the manifest")
        try:
            paths = make_strips(r.full_path, out_dir, a.window_s, a.count, int(r.passes), a.ymax, a.threshold,
                                a.cache_dir, name=r.id)
        except RecordingError as e:
            print(f"  stopped: {e}")
            paths = []
        if not paths:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
