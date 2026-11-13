#!/usr/bin/env python3
"""Make the example recordings: a few seconds of made-up signal per file, so anyone can try the program.

Run from the project folder, with the virtual environment on:

    python tools/make_example.py                 writes example/data/
    python tools/make_example.py --folder DIR    writes DIR/data/ (for checks in a temporary folder)

The recordings are made up. Each one has quiet noise on both channels and a clean, narrow peak for each piece, with
a smaller copy on adc1 a few milliseconds later. About 10 pieces per ml in each suction pass. The facts about the
recordings (amounts, passes) are in "example/manifest.csv"; this script only writes the signals.

The output is the same on every run (fixed random seeds), takes a few seconds, and is about 13 MB in all.
Uses numpy and the standard library only.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

FS = 50_000                 # samples per second, the same as the real recordings
BASELINE = (505, 675)       # adc1, adc2
NOISE = 3.0                 # standard deviation of the quiet signal
HEIGHT = (350.0, 450.0)     # peak height on adc2 (uniform)
COPY = 0.35                 # the adc1 copy is this much of the adc2 peak ...
COPY_DELAY_S = 0.004        # ... and comes this much later
WIDTH_S = 0.0025            # standard deviation of one peak
SPACING_S = (0.08, 0.14)    # time from one peak to the next inside a pass (well above the 50 ms cluster gap)
PAUSE_S = 3.5               # quiet time between two suction passes (a break needs at least 3 s, see detect.auto_gap)
EDGE_S = 0.5                # quiet time at the start and at the end

# file name, peaks in each suction pass, random seed. The amounts are in example/manifest.csv.
RECORDINGS = [
    ("phantom_1ml.csv", [10], 1),
    ("phantom_2ml_3passes.csv", [19, 21, 20], 2),
    ("phantom_3ml", [31], 3),                       # no ending on purpose: the program reads it by its content
    ("phantom_4ml.csv", [39], 4),
    ("sample_to_predict.csv", [25], 5),
]
TRUTH = {"sample_to_predict": 2.5}                  # the made-up amount (ml) of the recording to predict


def peak_times(counts, rng) -> tuple[list, float]:
    """Peak times for passes with the given numbers of peaks, and the length of the recording in seconds."""
    times, t = [], EDGE_S
    for k, c in enumerate(counts):
        if k:
            t += PAUSE_S
        for _ in range(c):
            times.append(t)
            t += rng.uniform(*SPACING_S)
    return times, t + EDGE_S


def make_signal(counts, seed: int) -> np.ndarray:
    """The two channels as an (n, 2) array of whole numbers."""
    rng = np.random.default_rng(seed)
    times, seconds = peak_times(counts, rng)
    n = int(round(seconds * FS))
    t = np.arange(n) / FS
    a1 = BASELINE[0] + rng.normal(0.0, NOISE, n)
    a2 = BASELINE[1] + rng.normal(0.0, NOISE, n)
    for tp in times:
        h = rng.uniform(*HEIGHT)
        lo, hi = max(0, int((tp - 0.02) * FS)), min(n, int((tp + 0.03) * FS))
        a2[lo:hi] += h * np.exp(-0.5 * ((t[lo:hi] - tp) / WIDTH_S) ** 2)
        a1[lo:hi] += COPY * h * np.exp(-0.5 * ((t[lo:hi] - tp - COPY_DELAY_S) / WIDTH_S) ** 2)
    return np.stack([a1, a2], axis=1).round().astype(np.int64)


def write_csv(path: str, data: np.ndarray, chunk: int = 100_000) -> None:
    """A recording CSV: the header adc1,adc2 and one line per sample, always with \\n line endings."""
    with open(path, "w", newline="\n", encoding="ascii") as f:
        f.write("adc1,adc2\n")
        for i in range(0, len(data), chunk):
            part = data[i:i + chunk]
            f.write(("%d,%d\n" * len(part)) % tuple(part.ravel().tolist()))


def make_example(folder: str = "example") -> list:
    """Write every example recording to <folder>/data/. Returns [(path, size in bytes)]."""
    data_dir = os.path.join(folder, "data")
    os.makedirs(data_dir, exist_ok=True)
    written = []
    for name, counts, seed in RECORDINGS:
        path = os.path.join(data_dir, name)
        write_csv(path, make_signal(counts, seed))
        written.append((path, os.path.getsize(path)))
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python tools/make_example.py",
                                 description="Write the made-up example recordings to FOLDER/data/.")
    ap.add_argument("--folder", default="example", help="the example folder (default example)")
    a = ap.parse_args(argv)
    written = make_example(a.folder)
    for path, size in written:
        print(f"  \"{path}\"  {size / 1e6:.1f} MB")
    total = sum(s for _, s in written)
    print(f"Wrote {len(written)} made-up recordings ({total / 1e6:.1f} MB) to \"{os.path.join(a.folder, 'data')}\".")
    manifest = os.path.join(a.folder, "manifest.csv")
    if os.path.exists(manifest):
        print(f"Next: python -m suctionpeaks run --manifest \"{manifest}\" --out \"{os.path.join(a.folder, 'results')}\" "
              f"--cache-dir \"{os.path.join(a.folder, 'cache')}\"")
    else:
        print(f"Note: there is no \"{manifest}\"; the facts about these recordings are in \"example/manifest.csv\".")
    return 0


if __name__ == "__main__":
    sys.exit(main())
