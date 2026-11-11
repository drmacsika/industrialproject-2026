"""Reading recordings: CSV -> binary cache (one time), then instant memory-mapped access.

A recording is a two-column file (adc1, adc2) sampled at 50,000 rows per second.
The CSV is converted once, in chunks, to a raw int16 file with two columns per row
(the same layout the course template uses) plus a small sidecar file with the
minimum, median and maximum of every 0.1 s block. The sidecar makes the baseline,
the plateau search and the overview plot instant, even for a 7 GB recording.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FS = 50_000  # samples per second
BLOCK = 5_000  # samples per summary block (0.1 s)
_SUB = 5  # the block median is computed from every 5th sample (fast, accurate enough)
_CHUNK_ROWS = 40 * BLOCK * 20  # 4,000,000 rows; a multiple of BLOCK


@dataclass
class Recording:
    name: str
    path: str  # the binary cache
    data: np.memmap  # shape (n, 2), int16
    blocks: np.ndarray  # shape (nblocks, 2, 3): min, median, max per block
    timings: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.data.shape[0])

    @property
    def duration(self) -> float:
        return self.n / FS


def _block_stats(arr: np.ndarray) -> np.ndarray:
    """Per-block min, median, max for an (m, 2) int16 array (m may end in a partial block)."""
    m = arr.shape[0]
    nfull = m // BLOCK
    out = []
    if nfull:
        a = arr[: nfull * BLOCK].reshape(nfull, BLOCK, 2)
        mn = a.min(axis=1)
        mx = a.max(axis=1)
        md = np.median(a[:, ::_SUB, :], axis=1)
        out.append(np.stack([mn, md, mx], axis=2))
    if m % BLOCK:
        t = arr[nfull * BLOCK :]
        mn = t.min(axis=0)
        mx = t.max(axis=0)
        md = np.median(t[::_SUB], axis=0)
        out.append(np.stack([mn, md, mx], axis=1)[None, :, :])
    return np.concatenate(out, axis=0).astype(np.float32)


def _paths(src: str, cache_dir: str) -> tuple[str, str, str]:
    stem = os.path.splitext(os.path.basename(src))[0]
    base = os.path.join(cache_dir, stem)
    return base + ".i16", base + ".blocks.npy", base + ".meta.json"


def convert_csv(src: str, cache_dir: str = "cache", log=print) -> Recording:
    """Convert a CSV recording to the binary cache. Reuses an existing cache if it matches."""
    os.makedirs(cache_dir, exist_ok=True)
    bin_path, blk_path, meta_path = _paths(src, cache_dir)
    st = os.stat(src)
    sig = {"size": st.st_size, "mtime": int(st.st_mtime)}
    if os.path.exists(bin_path) and os.path.exists(blk_path) and os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("source") == sig:
            log(f"[io] cache found for {os.path.basename(src)}; skipping conversion")
            return open_binary(bin_path, name=os.path.basename(src))

    log(f"[io] converting {os.path.basename(src)} ({st.st_size / 1e6:,.0f} MB) to a binary cache...")
    t0 = time.perf_counter()
    blocks, rows = [], 0
    with open(bin_path, "wb") as out:
        for chunk in pd.read_csv(src, dtype=np.int16, chunksize=_CHUNK_ROWS):
            arr = np.ascontiguousarray(chunk.to_numpy(dtype=np.int16))
            arr.tofile(out)
            blocks.append(_block_stats(arr))
            rows += arr.shape[0]
    np.save(blk_path, np.concatenate(blocks, axis=0))
    secs = time.perf_counter() - t0
    with open(meta_path, "w") as f:
        json.dump({"source": sig, "rows": rows, "convert_seconds": secs}, f)
    log(f"[io] converted {rows:,} rows in {secs:.1f} s ({st.st_size / 1e6 / secs:,.0f} MB/s of CSV)")
    rec = open_binary(bin_path, name=os.path.basename(src))
    rec.timings["convert_s"] = secs
    rec.timings["convert_mb_s"] = st.st_size / 1e6 / secs
    return rec


def open_binary(bin_path: str, name: str | None = None) -> Recording:
    """Open a binary cache (raw int16, two columns per row). Rebuilds the block summary if missing."""
    flat = np.memmap(bin_path, dtype=np.int16, mode="r")
    data = flat[: (flat.shape[0] // 2) * 2].reshape(-1, 2)
    blk_path = os.path.splitext(bin_path)[0] + ".blocks.npy"
    if os.path.exists(blk_path):
        blocks = np.load(blk_path)
    else:
        parts = []
        step = 200 * BLOCK
        for s in range(0, data.shape[0], step):
            parts.append(_block_stats(np.asarray(data[s : s + step])))
        blocks = np.concatenate(parts, axis=0)
        np.save(blk_path, blocks)
    return Recording(name=name or os.path.basename(bin_path), path=bin_path, data=data, blocks=blocks)


def open_recording(path: str, cache_dir: str = "cache", log=print) -> Recording:
    """Open a CSV (converting once) or a binary cache (.i16 / raw .npy from the course template)."""
    low = path.lower()
    if low.endswith(".csv"):
        return convert_csv(path, cache_dir, log)
    return open_binary(path)
