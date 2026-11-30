"""Data for the web viewer: plain functions with no web code, so that they are easy to test.

  cache_status(path, cache_dir)   "not converted", "ready" or "out of date", decided as io.convert_csv decides it
  overview(...)                   the whole recording, at most 4000 points per channel, with passes and plateaus
  window(...)                     a short window: signal (at most 6000 points), detections and peak clusters
  find_unlisted(m, cache_dir)     recordings in the manifest's folders that are not in the manifest
  open_sentence(result)           the plain line shown after a recording was opened (open_short: its short form)
  recording_tag(...)              the grey tag of a recording in the picker: material and amount
  check_lines(path, rid)          the lines of check_report.txt that name one recording
  update_sentence(...)            what "Update all results" does, with the time it took on this computer

Nothing here detects peaks in a new way or changes a number: the window uses detect.detect_range,
detect.apply_plateaus and clusters.add_clusters exactly as the pipeline does, and the passes come from
volume.split_passes with the number of passes from the manifest.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np
import pandas as pd

from . import io as sio
from .clusters import DEFAULT_GAP_MS, add_clusters
from .detect import Params, apply_plateaus, detect_range
from .io import BLOCK, FS
from .manifest import RECORDING_KINDS
from .sniff import HEAD_BYTES, sniff_recording, strip_ending
from .volume import split_passes

OVERVIEW_POINTS = 4000          # points per channel in the overview (min and max of 2000 slices)
WINDOW_POINTS = 6000            # points of signal in the detail view (min and max of 3000 slices)
MARKER_LIMIT = 3000             # marker points per trace
MIN_WINDOW_S, MAX_WINDOW_S = 0.05, 120.0

READY, NOT_CONVERTED, OUT_OF_DATE = "ready", "not converted", "out of date"
_FINGERPRINTS: dict = {}        # (real path, size, mtime_ns) -> fingerprint, so a listing does not read 2 MB per file


# ------------------------------------------------------------------ cache status
def _signature(real: str) -> dict:
    """io._signature, with the fingerprint kept between calls while the file does not change."""
    st = os.stat(real)
    key = (real, st.st_size, st.st_mtime_ns)
    if key not in _FINGERPRINTS:
        _FINGERPRINTS[key] = sio._fingerprint(real, st.st_size)
    return {"real_path": real, "size": st.st_size, "mtime": int(st.st_mtime), "mtime_ns": st.st_mtime_ns,
            "fingerprint": _FINGERPRINTS[key]}


def cache_status(path: str, cache_dir: str) -> dict:
    """{status, detail, bin_path, kind}: the same choice of cache file and the same verdict (io._judge) as
    io.convert_csv, without converting anything.

    ready          the cache can be used as it is (reuse), or after a small update of its meta file (upgrade, moved)
    out of date    the cache belongs to this file but the file changed, or the cache is incomplete (rebuild)
    not converted  there is no cache for this file yet
    A converted binary file is ready. A file that is not a recording gets status "not a recording"."""
    kind, detail = sniff_recording(path, cache_dir)
    if kind == "cache":
        return dict(status=READY, detail="a converted binary file", bin_path=path, kind=kind)
    if kind not in ("csv", "csv-no-header"):
        return dict(status="not a recording", detail=detail, bin_path="", kind=kind)
    real = os.path.realpath(path)
    sig = _signature(real)
    stem = strip_ending(real)
    other = f"{stem}_{hashlib.sha256(real.encode('utf-8')).hexdigest()[:8]}"
    verdict, why, bin_path = "new", "", ""
    for cand in (stem, other):
        bin_path, blk_path, meta_path = sio._paths(cand, cache_dir)
        meta = sio._read_meta(meta_path)
        if meta is None or not (os.path.exists(bin_path) and os.path.exists(blk_path)):
            verdict, why = "new", ""
        else:
            verdict, why = sio._judge(meta, sig, bin_path)
        if verdict != "other":
            break
    else:
        verdict, why, bin_path = "new", "both cache names belong to other recordings", ""
    if verdict in ("reuse", "upgrade", "moved"):
        return dict(status=READY, detail="", bin_path=bin_path, kind=kind)
    if verdict == "rebuild":
        return dict(status=OUT_OF_DATE, detail=why, bin_path=bin_path, kind=kind)
    return dict(status=NOT_CONVERTED, detail=why, bin_path=bin_path, kind=kind)


def bytes_per_row(path: str) -> float:
    """Average length of a line in the first 4 KB of a CSV recording (to guess its number of rows)."""
    try:
        with open(path, "rb") as f:
            head = f.read(HEAD_BYTES)
    except OSError:
        return 10.0
    lines = head.count(b"\n")
    return len(head) / lines if lines else 10.0


def conversion_speed(cache_dir: str):
    """MB of CSV per second, measured on this computer: the median over the meta files of earlier conversions that
    took more than 1 s. None when there is no such conversion yet (then the time is not known)."""
    speeds = []
    try:
        names = os.listdir(cache_dir)
    except OSError:
        names = []
    for n in names:
        if not n.endswith(".meta.json"):
            continue
        try:
            with open(os.path.join(cache_dir, n), encoding="utf-8") as f:
                meta = json.load(f)
            secs, size = float(meta.get("convert_seconds") or 0), float((meta.get("source") or {}).get("size") or 0)
            if secs > 1 and size > 0:
                speeds.append(size / 1e6 / secs)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
    return float(np.median(speeds)) if speeds else None


def conversion_seconds(size_bytes: float, cache_dir: str):
    """Seconds that converting size_bytes of CSV takes on this computer, or None when no speed was measured yet."""
    speed = conversion_speed(cache_dir)
    return None if speed is None else size_bytes / 1e6 / speed


# ------------------------------------------------------------------ plain numbers
def size_text(n_bytes: float) -> str:
    if n_bytes >= 1e9:
        return f"{n_bytes / 1e9:.1f} GB"
    if n_bytes >= 1e6:
        return f"{n_bytes / 1e6:.0f} MB"
    return f"{max(n_bytes, 0) / 1e3:.0f} KB"


def time_text(seconds: float) -> str:
    if seconds < 1:
        return "less than 1 s"
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60} s" if s % 60 else f"{s // 60} min"
    return f"{s // 3600} h {(s % 3600) // 60} min"


def conversion_note(size_bytes: int, cache_dir: str) -> str:
    """How long the first Open of a file of this size takes, from the speed measured on this computer."""
    seconds = conversion_seconds(size_bytes, cache_dir)
    if seconds is None:
        return ("First time only: this computer has not converted a recording yet, so the time is not known; large "
                "files take minutes.")
    minutes = seconds / 60
    about = "less than a minute" if minutes < 1 else f"about {math.ceil(minutes)} minute{'s' if minutes > 1 else ''}"
    return f"First time only: {about} for {size_text(size_bytes)} (measured on this computer)."


def open_sentence(r: dict) -> str:
    """The plain line after an Open job, from its result fields."""
    size, took = size_text(r["file_size_bytes"]), time_text(r["seconds"])
    length = f"{r['rows']:,} rows, {time_text(r['duration_s'])} of recording"
    facts = f"{size}, {length}"
    if r.get("converted"):
        return f"Opened {size} in {took} (first time only). {length}."
    if r.get("up_to_date"):
        return f"Opened in {took} (results already up to date). {facts}."
    if r.get("saved"):
        return f"Opened in {took}; the peaks were found and saved to the results folder. {facts}."
    return f"Opened in {took}. {facts}."


def open_short(r: dict) -> str:
    """The short line under the picker: "Opened 198 MB in 2 s", with "(first time only)" after a conversion."""
    line = f"Opened {size_text(r['file_size_bytes'])} in {time_text(r['seconds'])}"
    return line + " (first time only)" if r.get("converted") else line


def peaks_headline(n) -> str:
    """The main sentence of "See the peaks": the peak clusters of the whole recording, called peak groups."""
    if n is None:
        return "The number of peak groups is not known yet."
    n = int(n)
    if n == 0:
        return "No peak groups in this recording"
    return f"{n:,} peak group{'' if n == 1 else 's'} in this recording"


def recording_tag(material: str, amount: float, unit: str, role: str) -> str:
    """The grey tag of a recording in the picker: its material and amount, in plain words."""
    if not material:
        return "not described"
    if role == "reference":
        return "reference"
    if amount is None or (isinstance(amount, float) and math.isnan(amount)):
        return f"{material}, amount unknown"
    return f"{material}, {amount:g} {unit}".strip()


# ------------------------------------------------------------------ overview
def envelope(blocks: np.ndarray, max_points: int = OVERVIEW_POINTS) -> dict:
    """Min and max per slice of the 0.1 s blocks: at most max_points points per channel (max_points / 2 slices)."""
    nb = blocks.shape[0]
    slices = max(1, min(nb, max_points // 2))
    per = int(math.ceil(nb / slices))
    slices = int(math.ceil(nb / per))
    pad = slices * per - nb
    mn = np.pad(blocks[:, :, 0], ((0, pad), (0, 0)), mode="edge").reshape(slices, per, 2).min(axis=1)
    mx = np.pad(blocks[:, :, 2], ((0, pad), (0, 0)), mode="edge").reshape(slices, per, 2).max(axis=1)
    t = (np.arange(slices) * per + per / 2.0) * BLOCK / FS
    t = np.minimum(t, nb * BLOCK / FS)
    return {"t": t.round(2).tolist(), "min1": mn[:, 0].tolist(), "max1": mx[:, 0].tolist(),
            "min2": mn[:, 1].tolist(), "max2": mx[:, 1].tolist()}


def valid_sorted(peaks: pd.DataFrame) -> pd.DataFrame:
    if peaks is None or len(peaks) == 0 or "valid" not in peaks.columns:
        return pd.DataFrame(columns=list(peaks.columns) if peaks is not None else [])
    return peaks[peaks["valid"].astype(bool)].sort_values("time_s").reset_index(drop=True)


def passes_of(valid: pd.DataFrame, n_pass: int) -> tuple[list, str]:
    """[{number, start_s, end_s}] of the suction passes (volume.split_passes at the longest pauses), and its note."""
    if len(valid) == 0:
        return [], ""
    t = valid["time_s"].to_numpy(float)
    parts, note = split_passes(t, int(n_pass))
    return [{"number": k, "start_s": float(t[ix[0]]), "end_s": float(t[ix[-1]])}
            for k, ix in enumerate(parts, 1) if len(ix)], note


def first_peak(valid: pd.DataFrame):
    """Time of the head of the first peak cluster (the first pass starts there), or None without valid peaks."""
    if len(valid) == 0:
        return None
    if "cluster_head" in valid.columns:
        heads = valid[valid["cluster_head"].astype(bool)]
        if len(heads):
            return float(heads["time_s"].min())
    return float(valid["time_s"].min())


def plateau_list(plateaus, lo: float | None = None, hi: float | None = None) -> list:
    return [{"channel": int(p.channel), "start_s": float(p.start_s), "end_s": float(p.end_s), "level": float(p.level)}
            for p in plateaus if lo is None or (p.end_s >= lo and p.start_s <= hi)]


def overview(rec, peaks: pd.DataFrame, n_pass: int, plateaus) -> dict:
    valid = valid_sorted(peaks)
    passes, note = passes_of(valid, n_pass)
    return {"duration_s": rec.duration, "rows": rec.n, "envelope": envelope(rec.blocks), "passes": passes,
            "pass_note": note, "plateaus": plateau_list(plateaus), "first_peak_s": first_peak(valid)}


# ------------------------------------------------------------------ window
def clamp_window(start: float, length: float, duration: float) -> tuple[float, float]:
    length = float(min(max(float(length), MIN_WINDOW_S), MAX_WINDOW_S))
    length = min(length, duration)
    start = float(min(max(0.0, float(start)), max(0.0, duration - length)))
    return start, length


def signal_points(rec, a: int, b: int, channel: int, max_points: int = WINDOW_POINTS) -> dict:
    """The signal of one channel in [a, b): every sample when there are at most max_points of them, otherwise the
    min and the max of max_points / 2 slices, in time order (so the line keeps every spike)."""
    seg = np.asarray(rec.data[a:b, channel - 1])
    n = seg.shape[0]
    if n <= max_points:
        return {"t": ((a + np.arange(n)) / FS).round(5).tolist(), "y": seg.astype(int).tolist(), "every_sample": True}
    slices = max_points // 2
    per = int(math.ceil(n / slices))
    m = n // per
    r = seg[: m * per].reshape(m, per)
    imin, imax = r.argmin(axis=1), r.argmax(axis=1)
    first = np.minimum(imin, imax)
    second = np.maximum(imin, imax)
    base = np.arange(m) * per
    idx = np.empty(2 * m, dtype=np.int64)
    idx[0::2], idx[1::2] = base + first, base + second
    if m * per < n:                                         # the short last slice
        tail = seg[m * per:]
        extra = np.array(sorted({m * per + int(tail.argmin()), m * per + int(tail.argmax())}))
        idx = np.concatenate([idx, extra])[:max_points]
    return {"t": ((a + idx) / FS).round(5).tolist(), "y": seg[idx].astype(int).tolist(), "every_sample": False}


def detect_window(rec, base, plateaus, a: int, b: int, threshold: float) -> pd.DataFrame:
    """Detections in [a, b) at another threshold: detect_range on the window and 1 s on each side (for the plateau
    margin and the clusters at the edges), then apply_plateaus and add_clusters, then cut to the window."""
    p = Params(threshold=float(threshold))
    lo, hi = max(0, a - FS), min(rec.n, b + FS)
    det = apply_plateaus(detect_range(rec, lo, hi, p, base), plateaus, p)
    det = add_clusters(det, DEFAULT_GAP_MS)
    return det


def _baseline_at(base: np.ndarray, t: np.ndarray, channel: int) -> np.ndarray:
    centres = (np.arange(base.shape[0]) + 0.5) * BLOCK / FS
    return np.interp(t, centres, base[:, channel - 1])


def _capped(df: pd.DataFrame, limit: int = MARKER_LIMIT) -> tuple[pd.DataFrame, int]:
    return df.iloc[:limit], int(len(df))


def window(rec, base, plateaus, peaks: pd.DataFrame, start: float, length: float, threshold: float, channel: int,
           analysis_threshold: float) -> dict:
    """Everything the detail view needs for one window."""
    channel = 1 if int(channel) == 1 else 2
    start, length = clamp_window(start, length, rec.duration)
    a, b = int(round(start * FS)), int(round((start + length) * FS))
    b = min(max(b, a + 1), rec.n)
    t0, t1 = a / FS, b / FS
    same = peaks is not None and float(threshold) == float(analysis_threshold)
    det = peaks if same else detect_window(rec, base, plateaus, a, b, threshold)
    if det is None or len(det) == 0:
        det = pd.DataFrame(columns=["time_s", "height2", "height1", "width_ms", "delay_ms", "valid", "cluster",
                                    "cluster_head"])
    det = det[(det["time_s"] >= t0) & (det["time_s"] < t1)].sort_values("time_s")
    if not same and det["valid"].astype(bool).any():     # number the clusters of this window from 0
        first = int(det.loc[det["valid"].astype(bool), "cluster"].min())
        det = det.assign(cluster=np.where(det["valid"].astype(bool), det["cluster"] - first, -1))
    valid = det[det["valid"].astype(bool)]
    heads = valid[valid["cluster_head"].astype(bool)]
    inside = det[~det["valid"].astype(bool)]
    others = valid[~valid["cluster_head"].astype(bool)]
    hcol = "height2" if channel == 2 else "height1"

    def markers(df):
        df, total = _capped(df)
        t = df["time_s"].to_numpy(float)
        y = _baseline_at(base, t, channel) + df[hcol].to_numpy(float)
        return {"t": t.round(5).tolist(), "y": y.round(1).tolist(),
                "cluster": df["cluster"].astype(int).tolist(), "total": total, "shown": int(len(df))}

    table, total_heads = _capped(heads)
    rows = [{"time_s": round(float(r.time_s), 4), "height": round(float(getattr(r, hcol)), 1),
             "height2": round(float(r.height2), 1), "width_ms": round(float(r.width_ms), 2),
             "delay_ms": round(float(r.delay_ms), 2), "cluster": int(r.cluster)} for r in table.itertuples()]
    n_clusters, n_valid = int(len(heads)), int(len(valid))
    sentence = (f"{n_clusters} peak cluster{'' if n_clusters == 1 else 's'} in this window; {n_valid} "
                f"detection{'' if n_valid == 1 else 's'} merged into them.")
    if len(inside):
        sentence += f" {len(inside)} detection{'' if len(inside) == 1 else 's'} inside a plateau (grey) are not counted."
    traces = {"detections": markers(others), "heads": markers(heads), "in_plateau": markers(inside)}
    caps = [f"Showing {traces[k]['shown']} of {traces[k]['total']} {what}; make the window shorter to see all."
            for k, what in (("detections", "detections"), ("heads", "cluster heads"),
                            ("in_plateau", "detections inside plateaus")) if traces[k]["total"] > traces[k]["shown"]]
    if total_heads > len(table):
        caps.append(f"The table shows the first {len(table)} of {total_heads} clusters.")
    note = "" if same else (f"Peaks found again in this window only, at threshold {float(threshold):g}. The cluster "
                            f"numbers count from the start of the window; the saved results use threshold "
                            f"{float(analysis_threshold):g}.")
    return {"start_s": t0, "end_s": t1, "length_s": t1 - t0, "channel": channel, "threshold": float(threshold),
            "signal": signal_points(rec, a, b, channel), **traces, "clusters": rows, "sentence": sentence,
            "caps": caps, "note": note,
            "plateaus": plateau_list(plateaus, t0, t1), "n_clusters": n_clusters, "n_valid": n_valid,
            "n_in_plateau": int(len(inside)), "ids_local": not same}


# ------------------------------------------------------------------ files not in the manifest
def token_of(real: str) -> str:
    return hashlib.sha256(real.encode("utf-8")).hexdigest()[:20]


def find_unlisted(m: pd.DataFrame, cache_dir: str, folders=None) -> list:
    """Recordings (recognised by content, not by ending) in the folders of the manifest's recordings (or in
    `folders`), not in their sub-folders, that are not in the manifest. A link is listed only when the file it points
    at is not in the manifest and not listed already. Returns [{token, name, folder, real, size_bytes, kind}]."""
    listed = {os.path.realpath(p) for p in m["full_path"]} if m is not None and len(m) else set()
    if folders is None:
        folders = sorted({os.path.dirname(p) for p in m["full_path"]}) if m is not None and len(m) else []
    out, seen = [], set()
    for folder in folders:
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            continue
        for name in names:
            p = os.path.join(folder, name)
            if name.startswith(".") or not os.path.isfile(p):
                continue
            real = os.path.realpath(p)
            if real in listed or real in seen:
                continue
            kind, _ = sniff_recording(p, cache_dir)
            if kind not in RECORDING_KINDS:
                continue
            seen.add(real)
            out.append(dict(token=token_of(real), name=name, folder=folder, path=p, real=real,
                            size_bytes=os.path.getsize(real), kind=kind))
    return out


# ------------------------------------------------------------------ saved counts
def summary_counts(out: str, rid: str, threshold: float) -> dict | None:
    """Valid peaks and peak clusters of the whole recording, from <out>/<id>/t<threshold>/<id>_summary.json."""
    p = os.path.join(out, rid, f"t{threshold:g}", f"{rid}_summary.json")
    try:
        with open(p, encoding="utf-8") as f:
            s = json.load(f)
    except (OSError, ValueError):
        return None
    return {"peaks_valid": s.get("peaks_valid"), "clusters_valid": s.get("clusters_valid"),
            "duration_s": s.get("duration_s")}


# ------------------------------------------------------------------ checks and the update button
def check_lines(path: str, rid: str) -> list:
    """The lines of a check report (check_report.txt) that name the recording rid as a whole word, each with its
    indented continuation lines. [] when the report does not exist."""
    import re

    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return []
    body = text.split("\n\n", 1)[1] if "\n\n" in text else text
    blocks = []
    for line in body.splitlines():
        if not line.strip():
            continue
        if line[:1].isspace() and blocks:
            blocks[-1].append(line)
        else:
            blocks.append([line])
    word = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(rid) + r"(?![A-Za-z0-9_])")
    return ["\n".join(b) for b in blocks if any(word.search(x) for x in b)]


def _saved_seconds(out: str, rid: str, threshold: float):
    """Seconds the last analysis of rid took on this computer (timings.total_s of its summary), or None."""
    p = os.path.join(out, rid, f"t{threshold:g}", f"{rid}_summary.json")
    try:
        with open(p, encoding="utf-8") as f:
            return float(json.load(f)["timings"]["total_s"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def update_sentence(rows: list, out: str, threshold: float, cache_dir: str) -> str:
    """What "Update all results" does and how long it usually takes on this computer. rows: [(id, path, up to date)]
    of the recordings it would analyse (not the reference recordings)."""
    what = ("Reads every recording in the list again where needed, checks them, and makes all the estimates new. ")
    need = [(rid, path) for rid, path, up in rows if not up]
    if not need:
        return what + "Everything is up to date now, so it only redoes the checks and the estimates."
    known, unknown = 0.0, []
    for rid, path in need:
        sec = _saved_seconds(out, rid, threshold)
        if sec is None and cache_status(path, cache_dir)["status"] != READY:
            try:
                sec = conversion_seconds(os.path.getsize(os.path.realpath(path)), cache_dir)
            except OSError:
                sec = None
        if sec is None:
            unknown.append(rid)
        else:
            known += sec
    n = len(need)
    text = what + f"{n} recording{'' if n == 1 else 's'} need{'s' if n == 1 else ''} to be read again"
    if not unknown:
        return text + f": usually about {time_text(known)} on this computer."
    if len(unknown) == n:
        return text + "; this computer has not timed them yet, so the time is not known."
    return (text + f": about {time_text(known)} on this computer, plus {len(unknown)} that "
            f"{'has' if len(unknown) == 1 else 'have'} not been timed yet.")
