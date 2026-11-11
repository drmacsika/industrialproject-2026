#!/usr/bin/env python3
"""Peak label viewer for two-sensor CSV files (adc1, adc2 at 50,000 samples/s).

Examples
  python label_viewer.py data.csv --start 90 --window 10                 interactive
  python label_viewer.py data.csv --start 90 --window 10 --png out.png   save a picture only
  python label_viewer.py data.csv --start 90 --candidates 150            also show find_peaks suggestions

Interactive controls
  left click   mark a peak            right click  remove the nearest mark
  x            switch between "peak" and "not a peak" marks
  right/left   next / previous window s            save now
Labels are saved to <csv name>_labels.csv with columns: file, time_s, label.
By default no suggestions are shown, so your labels stay independent of any detector.
"""
import argparse
import os
import sys

import matplotlib

if "--png" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

FS = 50_000  # samples per second

# keep matplotlib's default shortcuts from clashing with ours
for _k in ("keymap.save", "keymap.back", "keymap.forward"):
    plt.rcParams[_k] = []


def load(csv_path, cache_dir="."):
    """Return an (n, 2) int16 memory map. The CSV is converted once, in chunks."""
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, os.path.splitext(os.path.basename(csv_path))[0] + ".int16")
    if not os.path.exists(cache):
        print("First run: converting the CSV to a binary file (one time only)...")
        with open(cache, "wb") as f:
            for chunk in pd.read_csv(csv_path, dtype=np.int16, chunksize=5_000_000):
                chunk.values.tofile(f)
    return np.memmap(cache, dtype=np.int16, mode="r").reshape(-1, 2)


class Viewer:
    def __init__(self, data, name, start, window, prominence, label_path):
        self.data, self.name = data, name
        self.t0, self.win, self.prom = start, window, prominence
        self.label_path = label_path
        self.mode = "peak"
        self.labels = []  # list of (time_s, "peak" | "not_peak")
        if os.path.exists(label_path):
            df = pd.read_csv(label_path)
            self.labels = list(zip(df.time_s, df.label))
        self.fig, self.axs = plt.subplots(2, 1, sharex=True, figsize=(14, 7))

    def draw(self):
        i0 = int(self.t0 * FS)
        i1 = min(len(self.data), int((self.t0 + self.win) * FS))
        seg = np.asarray(self.data[i0:i1]).astype(np.float32)
        t = np.arange(i0, i1) / FS
        step = max(1, len(t) // 150_000)  # thin the plot only for very long windows
        names = ("Sensor 1 (adc1)", "Sensor 2 (adc2)")
        for ax, col, colour, nm in zip(self.axs, (0, 1), ("C0", "C1"), names):
            ax.clear()
            ax.plot(t[::step], seg[::step, col], lw=0.7, color=colour)
            ax.set_ylabel(nm)
        if self.prom:
            smooth = np.convolve(seg[:, 1], np.ones(101) / 101, "same")
            peaks, _ = find_peaks(smooth, prominence=self.prom, distance=500)
            for n, j in enumerate(peaks, 1):
                self.axs[1].plot(t[j], seg[j, 1], "v", color="red", ms=9)
                self.axs[1].annotate(str(n), (t[j], seg[j, 1]), textcoords="offset points",
                                     xytext=(0, 8), ha="center", color="red")
        for lt, lab in self.labels:
            if self.t0 <= lt <= self.t0 + self.win:
                colour = "green" if lab == "peak" else "purple"
                for ax in self.axs:
                    ax.axvline(lt, color=colour, lw=1.2, ls="--")
        self.axs[0].set_title(f"{self.name}   {self.t0:.1f} to {self.t0 + self.win:.1f} s   "
                              f"mode: {self.mode}   (green = peak, purple = not a peak)")
        self.axs[1].set_xlabel("time (s)")
        self.fig.tight_layout()
        self.fig.canvas.draw_idle()

    def on_click(self, e):
        tb = getattr(self.fig.canvas, "toolbar", None)
        if e.inaxes not in self.axs or (tb is not None and tb.mode != ""):
            return  # ignore clicks while the zoom or pan tool is active
        if e.button == 1:
            self.labels.append((round(float(e.xdata), 4), self.mode))
        elif e.button == 3 and self.labels:
            j = int(np.argmin([abs(lt - e.xdata) for lt, _ in self.labels]))
            if abs(self.labels[j][0] - e.xdata) < 0.05:
                self.labels.pop(j)
        self.draw()

    def on_key(self, e):
        if e.key == "right":
            self.t0 += self.win
        elif e.key == "left":
            self.t0 = max(0.0, self.t0 - self.win)
        elif e.key == "x":
            self.mode = "not_peak" if self.mode == "peak" else "peak"
        elif e.key == "s":
            self.save()
            return
        self.draw()

    def save(self):
        df = pd.DataFrame({"file": self.name,
                           "time_s": [lt for lt, _ in self.labels],
                           "label": [lab for _, lab in self.labels]}).sort_values("time_s")
        df.to_csv(self.label_path, index=False)
        print("saved", self.label_path, f"({len(df)} marks)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--start", type=float, default=0.0, help="window start in seconds")
    ap.add_argument("--window", type=float, default=10.0, help="window length in seconds")
    ap.add_argument("--candidates", type=float, default=0.0,
                    help="show find_peaks suggestions with this minimum prominence (0 = off)")
    ap.add_argument("--png", help="save the window to this PNG file instead of opening a viewer")
    ap.add_argument("--cache-dir", default=".", help="where to keep the converted binary file")
    a = ap.parse_args()

    name = os.path.basename(a.csv)
    data = load(a.csv, a.cache_dir)
    v = Viewer(data, name, a.start, a.window, a.candidates, os.path.splitext(name)[0] + "_labels.csv")
    v.draw()
    if a.png:
        v.fig.savefig(a.png, dpi=80)
        print("wrote", a.png)
        return
    v.fig.canvas.mpl_connect("button_press_event", v.on_click)
    v.fig.canvas.mpl_connect("key_press_event", v.on_key)
    v.fig.canvas.mpl_connect("close_event", lambda e: v.save())
    plt.show()


if __name__ == "__main__":
    main()
