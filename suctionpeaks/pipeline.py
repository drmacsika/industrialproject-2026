"""The full analysis of one recording, with timing for every stage."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .detect import CHUNK, Params, apply_plateaus, auto_class_bounds, classify_height, detect_range, segment_table, window_table
from .clusters import DEFAULT_GAP_MS, add_clusters
from .io import FS, Recording, open_recording
from .signal import block_baseline, find_plateaus


@dataclass
class Result:
    recording: Recording
    params: Params
    peaks: pd.DataFrame
    plateaus: pd.DataFrame
    windows: pd.DataFrame
    segments: pd.DataFrame = None
    bounds: tuple | None = None  # class limits used (low|middle, middle|high), or None when peaks are not named
    bounds_source: str = ""  # "set by you", "automatic, from this file's groups", or why there are none
    timings: dict = field(default_factory=dict)

    def summary(self) -> dict:
        v = self.peaks[self.peaks["valid"]]
        return {
            "file": self.recording.name,
            "duration_s": round(self.recording.duration, 1),
            "rows": self.recording.n,
            "threshold": self.params.threshold,
            "peaks_total": int(len(self.peaks)),
            "peaks_valid": int(len(v)),
            "peaks_in_plateaus": int((~self.peaks["valid"]).sum()),
            "peaks_confirmed_on_other_channel": int(v["confirmed"].sum()),
            "plateaus": int(len(self.plateaus)),
            "class_limits": list(self.bounds) if self.bounds else None,
            "class_limits_source": self.bounds_source,
            "total_area_valid": float(v["area"].sum()),
            "clusters_valid": int(v["cluster_head"].sum()) if "cluster_head" in v else None,
            "total_area_clusters": float(v.loc[v["cluster_head"], "area"].sum()) if "cluster_head" in v else None,
            "median_height_valid": float(v["height2"].median()) if len(v) else 0.0,
            "median_width_ms": float(v["width_ms"].median()) if len(v) else 0.0,
            "median_abs_delay_ms": float(v["delay_ms"].abs().median()) if len(v) else 0.0,
            "source_path": self.recording.source,
            "source_size": self.recording.source_size,
            "source_fingerprint": self.recording.source_fingerprint,
        }


def _memory_mb() -> float | None:
    try:
        import resource  # not available on Windows

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024.0 if os.uname().sysname != "Darwin" else r / (1024.0 * 1024.0)
    except Exception:
        try:
            import psutil

            return psutil.Process().memory_info().rss / 1e6
        except Exception:
            return None


def analyze(path: str, params: Params | None = None, cache_dir: str = "cache", log=print, progress=None) -> Result:
    """Open (and convert once if needed), then detect peaks over the whole recording in 30 s chunks."""
    p = params or Params()
    T: dict[str, float] = {}
    t_all = time.perf_counter()

    t = time.perf_counter()
    rec = open_recording(path, cache_dir, log)
    T["open_or_convert_s"] = time.perf_counter() - t
    if "convert_s" in rec.timings:
        T["convert_s"] = rec.timings["convert_s"]

    t = time.perf_counter()
    base = block_baseline(rec.blocks)
    plateaus = find_plateaus(rec.blocks, min_level=p.plateau_min_level)
    T["baseline_and_plateaus_s"] = time.perf_counter() - t

    t = time.perf_counter()
    parts = []
    for k, a in enumerate(range(0, rec.n, CHUNK)):
        parts.append(detect_range(rec, a, min(a + CHUNK, rec.n), p, base))
        if progress:
            progress(min(1.0, (a + CHUNK) / rec.n))
    peaks = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    T["detect_and_features_s"] = time.perf_counter() - t

    t = time.perf_counter()
    peaks = apply_plateaus(peaks, plateaus, p)
    peaks = add_clusters(peaks)  # detections closer than 50 ms are one blob; adds 'cluster' and 'cluster_head'
    pl = pd.DataFrame(
        [{"channel": x.channel, "start_s": x.start_s, "end_s": x.end_s, "duration_s": x.duration_s, "level": x.level} for x in plateaus]
    )
    segments = segment_table(peaks, p.segment_gap_s, bounds=None)  # numbers first
    if p.class_bounds is not None:
        bounds, source = p.class_bounds, "set by you"
    else:
        bounds = auto_class_bounds(segments)
        source = "automatic, from this file's groups" if bounds is not None else "none: fewer than three distinct groups of at least 5 peaks, so peaks are not named"
    if bounds is not None:  # name the peaks and the groups
        det_h = peaks["height2"] if p.detect_channel == 2 else peaks["height1"]
        peaks = peaks.assign(klass=classify_height(det_h.to_numpy(), bounds, p.threshold))
        segments = segment_table(peaks, p.segment_gap_s, bounds=bounds)
    windows = window_table(peaks, 15, 5, bounds=bounds)
    T["plateau_flags_and_windows_s"] = time.perf_counter() - t

    T["total_s"] = time.perf_counter() - t_all
    detect_time = T["baseline_and_plateaus_s"] + T["detect_and_features_s"] + T["plateau_flags_and_windows_s"]
    T["recording_seconds_per_second"] = rec.duration / max(detect_time, 1e-9)
    mem = _memory_mb()
    if mem is not None:
        T["peak_memory_mb"] = mem
    rec.timings.update(T)
    return Result(rec, p, peaks, pl, windows, segments, bounds, source, T)


def format_timings(res: Result) -> str:
    T = res.timings
    s = res.summary()
    lines = [
        f"File: {s['file']}   rows: {s['rows']:,}   recording length: {s['duration_s']} s",
    ]
    if "convert_s" in T:
        lines.append(f"  CSV -> binary conversion (one time):  {T['convert_s']:8.1f} s")
    lines += [
        f"  open / convert total:                 {T['open_or_convert_s']:8.1f} s",
        f"  baseline + plateau search:            {T['baseline_and_plateaus_s']:8.2f} s",
        f"  detection + per-peak features:        {T['detect_and_features_s']:8.2f} s",
        f"  plateau flags + 15-peak windows:      {T['plateau_flags_and_windows_s']:8.2f} s",
        f"  TOTAL:                                {T['total_s']:8.1f} s",
        f"  analysis speed: {T['recording_seconds_per_second']:,.0f} seconds of recording per second of computing",
    ]
    if "peak_memory_mb" in T:
        lines.append(f"  peak memory: {T['peak_memory_mb']:,.0f} MB")
    lines += [
        f"  peaks found: {s['peaks_total']}   valid: {s['peaks_valid']}   inside plateaus (dropped): {s['peaks_in_plateaus']}",
        f"  clusters among the valid peaks (detections closer than {DEFAULT_GAP_MS:g} ms merged): {s['clusters_valid']}",
        f"  plateaus found: {s['plateaus']}   median height: {s['median_height_valid']:.0f}   median width: {s['median_width_ms']:.1f} ms",
    ]
    if res.segments is not None and len(res.segments):
        lines.append("")
        lines.append(f"  Class limits: {res.bounds[0]:.0f} / {res.bounds[1]:.0f} ({res.bounds_source})" if res.bounds else f"  Class limits: {res.bounds_source}")
        gap = res.segments.attrs.get("gap_s")
        how = "set by you" if res.params.segment_gap_s is not None else "chosen automatically"
        lines.append(f"  Groups of peaks (quiet gap of more than {gap:.1f} s, {how}):" if gap is not None else "  Groups of peaks (no clear gap between groups, so one group):")
        lines.append(res.segments.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    if len(res.plateaus):
        lines.append("")
        lines.append("  Plateaus:")
        lines.append(res.plateaus.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    return "\n".join(lines)
