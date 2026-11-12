from __future__ import annotations

import os
import threading

import numpy as np
from fastapi import FastAPI, HTTPException

from .detect import Params, apply_plateaus, detect_range
from .io import BLOCK, FS
from .pipeline import analyze
from .signal import block_baseline, find_plateaus

KLASS_NAMES = {"peak": "peak", "high": "high", "middle": "middle", "low": "low", "below threshold": "not a peak"}


def create_app(data_dir: str = ".", cache_dir: str = "cache") -> FastAPI:
    """The viewer for a folder of recordings, without a manifest (serve --data-dir). It has the new page and the
    old routes /api/files, /api/open and /api/window, which answer as before."""
    from .viewer_api import create_viewer

    return create_viewer(data_dir=data_dir, cache_dir=cache_dir)


def add_legacy_routes(app: FastAPI, data_dir: str = ".", cache_dir: str = "cache") -> FastAPI:
    """The routes of the first viewer: /api/files (the .csv files of the folder), /api/open and /api/window."""
    state: dict = {}
    lock = threading.Lock()

    def list_files():
        out = []
        names = sorted(os.listdir(data_dir))
        stems = {os.path.splitext(f)[0] for f in names if f.lower().endswith(".csv")}
        for f in names:
            low = f.lower()
            stem = os.path.splitext(f)[0]
            if low.endswith(".csv"):
                ready = os.path.exists(os.path.join(cache_dir, stem + ".i16"))
            elif low.endswith(".i16") and stem not in stems:
                ready = True
            else:
                continue
            out.append({"name": f, "size_mb": round(os.path.getsize(os.path.join(data_dir, f)) / 1e6, 1), "ready": ready})
        return out

    def get(name: str):
        name = os.path.basename(name)
        if name in state:
            return state[name]
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            raise HTTPException(404, f"file not found: {name}")
        with lock:
            if name not in state:
                res = analyze(path, Params(), cache_dir, log=lambda *a: None)
                rec = res.recording
                state[name] = {"rec": rec, "base": block_baseline(rec.blocks), "plateaus": find_plateaus(rec.blocks), "bounds": res.bounds, "source": res.bounds_source}
        return state[name]

    @app.get("/api/files")
    def files():
        return list_files()

    @app.get("/api/open")
    def open_file(file: str):
        s = get(file)
        rec, blk = s["rec"], s["rec"].blocks
        nb = blk.shape[0]
        buckets = max(1, min(nb, 2400))
        per = max(1, nb // buckets)
        buckets = nb // per
        mn = blk[: buckets * per, :, 0].reshape(buckets, per, 2).min(axis=1)
        mx = blk[: buckets * per, :, 2].reshape(buckets, per, 2).max(axis=1)
        t = np.arange(buckets) * per * BLOCK / FS
        return {
            "name": rec.name,
            "rows": rec.n,
            "duration_s": rec.duration,
            "convert_s": rec.timings.get("convert_s"),
            "overview": {
                "t": t.round(3).tolist(),
                "min1": mn[:, 0].tolist(),
                "max1": mx[:, 0].tolist(),
                "min2": mn[:, 1].tolist(),
                "max2": mx[:, 1].tolist(),
            },
            "plateaus": [
                {"channel": p.channel, "start_s": p.start_s, "end_s": p.end_s, "level": p.level} for p in s["plateaus"]
            ],
        }

    @app.get("/api/window")
    def window(file: str, start: float = 0.0, length: float = 10.0, threshold: float = 85.0, low_max: float | None = None, mid_max: float | None = None, points: int = 3000):
        s = get(file)
        rec, base = s["rec"], s["base"]
        length = float(min(max(length, 0.02), 300.0))
        a = int(max(0.0, start) * FS)
        b = int(min(rec.duration, max(0.0, start) + length) * FS)
        if b - a < 50:
            raise HTTPException(400, "empty window")
        seg = np.asarray(rec.data[a:b])
        points = int(min(max(points, 200), 8000))
        bucket = max(1, (b - a) // points)
        m = (b - a) // bucket
        r = seg[: m * bucket].reshape(m, bucket, 2)
        mn, mx = r.min(axis=1), r.max(axis=1)
        t = (a + np.arange(m) * bucket + bucket / 2.0) / FS
        if low_max is not None and mid_max is not None:  # limits typed by the user override the automatic ones
            bounds, source = (low_max, mid_max), "set by you"
        else:
            bounds, source = s["bounds"], s["source"]
        p = Params(threshold=threshold, class_bounds=bounds)
        peaks = apply_plateaus(detect_range(rec, a, b, p, base), s["plateaus"], p)
        centres = (np.arange(base.shape[0]) + 0.5) * BLOCK / FS
        rows = []
        for pk in peaks.itertuples():
            b2 = float(np.interp(pk.time_s, centres, base[:, 1]))
            b1 = float(np.interp(pk.time_s, centres, base[:, 0]))
            if not pk.valid:
                label, why = "not a peak", "inside a plateau"
            elif not pk.confirmed:
                label, why = KLASS_NAMES.get(pk.klass, pk.klass), "not seen on the other channel"
            else:
                label, why = KLASS_NAMES.get(pk.klass, pk.klass), ""
            rows.append(
                {
                    "time_s": round(pk.time_s, 4),
                    "height2": round(float(pk.height2), 1),
                    "height1": round(float(pk.height1), 1),
                    "y2": round(b2 + float(pk.height2), 1),
                    "y1": round(b1 + float(pk.height1), 1),
                    "width_ms": round(float(pk.width_ms), 2),
                    "area": round(float(pk.area), 1),
                    "delay_ms": round(float(pk.delay_ms), 2),
                    "confirmed": bool(pk.confirmed),
                    "valid": bool(pk.valid),
                    "label": label,
                    "note": why,
                }
            )
        valid = peaks[peaks["valid"]]
        return {
            "start_s": a / FS,
            "end_s": b / FS,
            "t": t.round(4).tolist(),
            "min1": mn[:, 0].tolist(),
            "max1": mx[:, 0].tolist(),
            "min2": mn[:, 1].tolist(),
            "max2": mx[:, 1].tolist(),
            "peaks": rows,
            "plateaus": [
                {"channel": q.channel, "start_s": q.start_s, "end_s": q.end_s, "level": q.level}
                for q in s["plateaus"]
                if q.end_s >= a / FS and q.start_s <= b / FS
            ],
            "median_height": float(valid["height2"].median()) if len(valid) else None,
            "bounds": list(bounds) if bounds else None,
            "bounds_source": source,
        }

    return app
