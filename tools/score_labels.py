#!/usr/bin/env python3
"""Compare peaks marked by hand with the peaks the program found, in short windows of a recording.

Run from the project folder, with the virtual environment on:

    python tools/score_labels.py LABELS PEAKS --start 60 [--length 10]
    python tools/score_labels.py --window LABELS PEAKS 60 --window LABELS2 PEAKS2 45 --markdown "research/hand_check.md"

LABELS is a file written by tools/label_viewer.py (columns file, time_s, label); only the marks with label "peak"
count. PEAKS is a peaks table written by analyze or run (results/<id>/t85/<id>_peaks.csv). The window is
[start, start + length) seconds; the label viewer shows 10 seconds, so that is the default length.

For each window and each tolerance (default 50 and 100 ms) it prints:
  marks             the hand marks in the window
  detections        the valid detections of the program in the window
  groups            the peak groups (clusters) those detections belong to
  groups with mark  peak groups that hold at least one mark: a mark lies between the group's first detection minus
                    the tolerance and its last detection plus the tolerance
  marks in a group  marks that lie inside a peak group in the same sense
With --markdown it also writes a page with the tables, a short reading and the caveats. Nothing else is written.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LENGTH = 10.0
DEFAULT_TOLERANCES = (50.0, 100.0)
COLUMNS = ("marks", "detections", "groups", "groups with mark", "marks in a group")


def read_marks(path: str):
    """Times (s) of the hand marks with label "peak" (every row when there is no label column)."""
    df = pd.read_csv(path)
    if "label" in df.columns:
        df = df[df["label"].astype(str).str.strip().str.lower() == "peak"]
    return df["time_s"].to_numpy(float)


def recording_name(labels_path: str) -> str:
    """The recording a labels file belongs to: its "file" column without the ending, or the file name."""
    try:
        files = pd.read_csv(labels_path, usecols=["file"])["file"].dropna().astype(str).unique()
    except (ValueError, KeyError):
        files = []
    if len(files) == 1:
        name = files[0]
        return name[:-4] if name.lower().endswith(".csv") else name
    base = os.path.basename(labels_path)
    return base[: -len("_labels.csv")] if base.endswith("_labels.csv") else os.path.splitext(base)[0]


def read_detections(path: str) -> pd.DataFrame:
    """Valid detections with their cluster number (worked out with suctionpeaks.clusters when the column is missing)."""
    p = pd.read_csv(path)
    if "cluster" not in p.columns:
        sys.path.insert(0, ROOT)
        from suctionpeaks.clusters import add_clusters

        if "valid" not in p.columns:
            p["valid"] = True
        p = add_clusters(p)
    if "valid" in p.columns:
        p = p[p["valid"].astype(bool)]
    return p[p["cluster"] >= 0][["time_s", "cluster"]]


def score(marks, detections: pd.DataFrame, start: float, length: float = DEFAULT_LENGTH,
          tolerances=DEFAULT_TOLERANCES) -> dict:
    """Counts for one window. Returns {"marks", "detections", "groups", "by_tolerance": {tol_ms: (groups with mark,
    marks in a group)}}."""
    end = start + length
    m = [float(x) for x in marks if start <= x < end]
    if "valid" in detections.columns:
        detections = detections[detections["valid"].astype(bool)]
    detections = detections[detections["cluster"] >= 0]
    d = detections[(detections["time_s"] >= start) & (detections["time_s"] < end)]
    spans = [(float(g["time_s"].min()), float(g["time_s"].max())) for _, g in d.groupby("cluster")]
    out = {"marks": len(m), "detections": len(d), "groups": len(spans), "by_tolerance": {}}
    for tol_ms in tolerances:
        tol = tol_ms / 1000.0
        held = sum(any(lo - tol <= x <= hi + tol for x in m) for lo, hi in spans)
        inside = sum(any(lo - tol <= x <= hi + tol for lo, hi in spans) for x in m)
        out["by_tolerance"][tol_ms] = (held, inside)
    return out


def rows_for(windows, tol_ms: float) -> list:
    """[(name, start, marks, detections, groups, groups with mark, marks in a group)] at one tolerance."""
    return [(w["name"], w["start"], w["marks"], w["detections"], w["groups"], *w["by_tolerance"][tol_ms])
            for w in windows]


def text_table(windows, tol_ms: float) -> str:
    rows = rows_for(windows, tol_ms)
    width = max([len("recording")] + [len(r[0]) for r in rows])
    lines = [f"Tolerance {tol_ms:g} ms",
             f"  {'recording':<{width}}  {'start':>7}  " + "  ".join(f"{c:>{len(c)}}" for c in COLUMNS)]
    for r in rows:
        lines.append(f"  {r[0]:<{width}}  {r[1]:>6g}s  " + "  ".join(f"{v:>{len(c)}}" for v, c in zip(r[2:], COLUMNS)))
    return "\n".join(lines)


def markdown_table(windows, tol_ms: float) -> str:
    head = "| recording | window | " + " | ".join(COLUMNS) + " |"
    lines = [head, "|" + "---|" * (2 + len(COLUMNS))]
    for w, r in zip(windows, rows_for(windows, tol_ms)):
        lines.append(f"| {r[0]} | {r[1]:g} to {r[1] + w['length']:g} s | " + " | ".join(str(v) for v in r[2:]) + " |")
    return "\n".join(lines)


def reading(windows, tol_ms: float) -> str:
    """One plain paragraph about what the counts show, built from the numbers."""
    marks = sum(w["marks"] for w in windows)
    dets = sum(w["detections"] for w in windows)
    groups = sum(w["groups"] for w in windows)
    held, inside = (sum(w["by_tolerance"][tol_ms][k] for w in windows) for k in (0, 1))
    more = [w for w in windows if w["marks"] > w["groups"]]
    text = (f"In the {len(windows)} window{'s' if len(windows) != 1 else ''} a person marked {marks} peaks. The program "
            f"found {dets} detections there, which it counts as {groups} peak groups (detections closer than 50 ms are "
            f"one group). With a tolerance of {tol_ms:g} ms, {inside} of the {marks} marks lie inside a peak group and "
            f"{held} of the {groups} peak groups hold at least one mark. ")
    if more:
        text += (f"In {len(more)} of the windows the person counted more peaks than the program has peak groups: where "
                 "pieces overlap, a person marks each peak, but the program counts the overlapping peaks together as "
                 "one peak group. One peak group can also hold many detections, so the number of detections says "
                 "little about the number of pieces.")
    else:
        text += "In every window the program has at least as many peak groups as the person marked peaks."
    return text


def markdown_page(windows, tolerances, notes=(), command: str = "") -> str:
    lengths = " or ".join(sorted({f"{w['length']:g}" for w in windows}))
    parts = ["# Hand check of the peak groups", "",
             "Peaks marked by hand in short windows of real recordings, compared with the peak groups the program "
             "finds there (threshold 85). The program counts peak groups: peaks that overlap are counted together as "
             "one group, so a person may count more peaks by eye.", ""]
    for tol in tolerances:
        parts += [f"## Tolerance {tol:g} ms", "", markdown_table(windows, tol), ""]
    parts += ["Columns: marks = hand marks in the window; detections = the program's valid detections; groups = the "
              "peak groups they form; groups with mark = peak groups that hold at least one mark; marks in a group = "
              "marks that lie inside a peak group. \"Inside\" means between the group's first detection minus the "
              "tolerance and its last detection plus the tolerance.", "",
              "## What it shows", "", reading(windows, tolerances[0]), "",
              "## Caveats", "",
              f"- Only {len(windows)} window{'s' if len(windows) != 1 else ''} of {lengths} seconds "
              f"{'were' if len(windows) != 1 else 'was'} checked, so this is a small sample.",
              f"- The tolerances are stated above ({' and '.join(f'{t:g} ms' for t in tolerances)}); other tolerances "
              "give other numbers.",
              *[f"- {n}" for n in notes],
              "- This is not a measure of how accurate the program is in general. It only shows how hand marks and "
              "peak groups relate in these windows.", ""]
    if command:
        parts += ["## How this page was made", "", "    " + command, ""]
    return "\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python tools/score_labels.py",
                                 description="Compare hand-marked peaks with the program's peak groups in windows.")
    ap.add_argument("labels", nargs="?", help="labels file from tools/label_viewer.py")
    ap.add_argument("peaks", nargs="?", help="peaks table from analyze or run (<id>_peaks.csv)")
    ap.add_argument("--start", type=float, help="window start in seconds (with LABELS and PEAKS)")
    ap.add_argument("--window", nargs=3, action="append", default=[], metavar=("LABELS", "PEAKS", "START"),
                    help="one window; repeat for several")
    ap.add_argument("--length", type=float, default=DEFAULT_LENGTH, help="window length in seconds (default 10)")
    ap.add_argument("--tolerance", type=float, nargs="+", default=list(DEFAULT_TOLERANCES),
                    help="tolerances in ms (default 50 100)")
    ap.add_argument("--markdown", help="also write a page with the tables to this file")
    ap.add_argument("--note", action="append", default=[], help="an extra caveat line for the page; repeat for several")
    a = ap.parse_args(argv)

    specs = [tuple(w) for w in a.window]
    if a.labels or a.peaks or a.start is not None:
        if not (a.labels and a.peaks and a.start is not None):
            ap.error("give LABELS, PEAKS and --start together (or use --window)")
        specs.insert(0, (a.labels, a.peaks, a.start))
    if not specs:
        ap.error("no window: give LABELS PEAKS --start S, or --window LABELS PEAKS START")
    windows = []
    for labels, peaks, start in specs:
        for path in (labels, peaks):
            if not os.path.isfile(path):
                print(f"There is no file \"{path}\".", file=sys.stderr)
                return 2
        try:
            start = float(start)
        except ValueError:
            print(f"The window start \"{start}\" is not a number of seconds.", file=sys.stderr)
            return 2
        s = score(read_marks(labels), read_detections(peaks), start, a.length, a.tolerance)
        windows.append(dict(s, name=recording_name(labels), start=start, length=a.length))
    for tol in a.tolerance:
        print(text_table(windows, tol))
        print()
    print(reading(windows, a.tolerance[0]))
    if a.markdown:
        quoted = " ".join(f'"{x}"' if any(c in x for c in " ()[]") else x for x in (argv if argv is not None
                                                                                  else sys.argv[1:]))
        with open(a.markdown, "w", encoding="utf-8") as f:
            f.write(markdown_page(windows, a.tolerance, a.note, "python tools/score_labels.py " + quoted))
        print(f"\nWrote \"{a.markdown}\".")
    return 0


if __name__ == "__main__":
    sys.exit(main())
