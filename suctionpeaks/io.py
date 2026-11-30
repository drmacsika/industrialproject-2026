"""Reading recordings: CSV -> binary cache (one time), then instant memory-mapped access.

A recording is a two-column file (adc1, adc2) sampled at 50,000 rows per second.
The CSV is converted once, in chunks, to a raw int16 file with two columns per row
(the same layout the course template uses) plus a small sidecar file with the
minimum, median and maximum of every 0.1 s block. The sidecar makes the baseline,
the plateau search and the overview plot instant, even for a 7 GB recording.

The kind of a file is decided by its content (suctionpeaks.sniff), never by its ending. The cache is named after the real
file (links are followed) and is reused only when the real path, size, modification time (in nanoseconds) and a hash
of the first and last 1 MB all match. A different recording with the same name gets its own cache name.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .sniff import sniff_recording, strip_ending

FS = 50_000  # samples per second
BLOCK = 5_000  # samples per summary block (0.1 s)
_SUB = 5  # the block median is computed from every 5th sample (fast, accurate enough)
_CHUNK_ROWS = 40 * BLOCK * 20  # 4,000,000 rows; a multiple of BLOCK
_HASH_BYTES = 1024 * 1024  # the fingerprint of a file covers its first and its last 1 MB


class RecordingError(ValueError):
    """A file cannot be used as a recording. The message is written for the person running the program."""


@dataclass
class Recording:
    name: str
    path: str  # the binary cache
    data: np.memmap  # shape (n, 2), int16
    blocks: np.ndarray  # shape (nblocks, 2, 3): min, median, max per block
    timings: dict = field(default_factory=dict)
    source: str = ""  # real path of the opened file (links followed); "" when unknown
    source_size: int | None = None
    source_fingerprint: str = ""  # hash of the first and last 1 MB of that file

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


def _paths(stem: str, cache_dir: str) -> tuple[str, str, str]:
    base = os.path.join(cache_dir, stem)
    return base + ".i16", base + ".blocks.npy", base + ".meta.json"


def _fingerprint(real: str, size: int) -> str:
    """Hash of the first and the last 1 MB (the whole file when it is at most 2 MB)."""
    h = hashlib.sha256()
    with open(real, "rb") as f:
        h.update(f.read(_HASH_BYTES))
        if size > _HASH_BYTES:
            f.seek(max(_HASH_BYTES, size - _HASH_BYTES))
            h.update(f.read(_HASH_BYTES))
    return h.hexdigest()


def source_identity(path: str) -> tuple[str, int, str]:
    """(real path with links followed, size in bytes, fingerprint) of a file."""
    real = os.path.realpath(path)
    size = os.path.getsize(real)
    return real, size, _fingerprint(real, size)


def _signature(real: str) -> dict:
    st = os.stat(real)
    return {
        "real_path": real,
        "size": st.st_size,
        "mtime": int(st.st_mtime),  # whole seconds: what older caches recorded
        "mtime_ns": st.st_mtime_ns,
        "fingerprint": _fingerprint(real, st.st_size),
    }


def _read_meta(meta_path: str):
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else None
    except (OSError, ValueError):
        return None


def _write_meta(meta_path: str, meta: dict) -> None:
    tmp = meta_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    os.replace(tmp, meta_path)


def _judge(meta: dict, sig: dict, bin_path: str) -> tuple[str, str]:
    """Can the cache described by meta serve the file described by sig?

    Returns (verdict, why). Verdicts:
      reuse    same file, nothing changed
      upgrade  an older cache (no path recorded) with the same size and time: keep it, add the new fields
      moved    the same recording found at another path (same size and content): keep it, update the path
      rebuild  this cache belongs to this file but is out of date or incomplete: convert again into it
      other    this cache belongs to another recording: do not touch it
    """
    src = meta.get("source") or {}
    rows_ok = meta.get("rows") == os.path.getsize(bin_path) // 4
    incomplete = ("rebuild", "the cache is incomplete")
    old_path = src.get("real_path")
    if old_path is None:
        if src.get("size") == sig["size"] and src.get("mtime") == sig["mtime"]:
            return ("upgrade", "") if rows_ok else incomplete
        return "other", ""
    if old_path == sig["real_path"]:
        same_size_time = src.get("size") == sig["size"] and src.get("mtime_ns") == sig["mtime_ns"]
        if same_size_time and src.get("fingerprint") == sig["fingerprint"]:
            return ("reuse", "") if rows_ok else incomplete
        if same_size_time:
            return "rebuild", "the content changed although the size and time are the same"
        return "rebuild", "the file changed since it was converted"
    if src.get("size") == sig["size"] and src.get("fingerprint") == sig["fingerprint"]:
        return ("moved", "") if rows_ok else incomplete
    return "other", ""


def _unreadable(path: str, detail: str) -> str:
    return (f'The file "{path}" is not a recording this program can read: {detail}. A recording is a text file '
            f'with the first line adc1,adc2 (or none) and then two whole numbers on every line.')


def _attach(rec: Recording, real: str, size: int, fingerprint: str) -> Recording:
    rec.source, rec.source_size, rec.source_fingerprint = real, size, fingerprint
    return rec


def convert_csv(src: str, cache_dir: str = "cache", log=print, kind: str | None = None) -> Recording:
    """Convert a CSV recording to the binary cache. Reuses an existing cache only when it is safe (see _judge).

    kind is what sniff_recording said ("csv" or "csv-no-header"); when it is not given, the file is sniffed here."""
    if kind is None:
        kind, detail = sniff_recording(src, cache_dir)
        if kind == "cache":
            raise RecordingError(f'The file "{src}" is a converted binary file, not a CSV recording; '
                                 f'open it with analyze or use the original CSV.')
        if kind == "unknown":
            raise RecordingError(_unreadable(src, detail))
    if kind not in ("csv", "csv-no-header"):
        raise RecordingError(f'The file "{src}" is not a CSV recording (kind: {kind}).')

    real = os.path.realpath(src)
    sig = _signature(real)
    name = os.path.basename(src)
    stem = strip_ending(real)
    other_stem = f"{stem}_{hashlib.sha256(real.encode('utf-8')).hexdigest()[:8]}"
    owner = ""
    for cand in (stem, other_stem):
        bin_path, blk_path, meta_path = _paths(cand, cache_dir)
        meta = _read_meta(meta_path)
        if meta is None or not (os.path.exists(bin_path) and os.path.exists(blk_path)):
            verdict, why = "new", ""
        else:
            verdict, why = _judge(meta, sig, bin_path)
        if verdict != "other":
            break
        if cand == stem:
            owner = (meta.get("source") or {}).get("real_path") or "an older cache that did not record its file"
    else:
        raise RecordingError(f'The cache names "{stem}" and "{other_stem}" in "{cache_dir}" belong to other recordings, '
                             f'so "{real}" cannot be cached. Use --cache-dir with another folder.')
    if cand != stem:
        log(f'Note: the cache name "{stem}" is already used by another recording ({owner}). '
            f'This recording ("{real}") gets its own cache name "{cand}".')

    if verdict in ("reuse", "upgrade", "moved"):
        if verdict == "moved":
            log(f'Note: this recording was found at a new location ("{real}", before: "{meta["source"]["real_path"]}"); '
                f'size and content are the same, so its cache is reused.')
        if verdict != "reuse":
            _write_meta(meta_path, {**meta, "source": sig})
        log(f"[io] cache found for {name}; skipping conversion")
        return _attach(open_binary(bin_path, name=name), real, sig["size"], sig["fingerprint"])

    if why:
        log(f"Note: {why}; converting {name} again.")
    os.makedirs(cache_dir, exist_ok=True)
    log(f"[io] converting {name} ({sig['size'] / 1e6:,.0f} MB) to a binary cache...")
    t0 = time.perf_counter()
    blocks, rows = [], 0
    read_args = {} if kind == "csv" else {"header": None, "names": ["adc1", "adc2"]}  # no header: keep the first row
    with open(bin_path, "wb") as out:
        for chunk in pd.read_csv(src, dtype=np.int16, chunksize=_CHUNK_ROWS, **read_args):
            arr = np.ascontiguousarray(chunk.to_numpy(dtype=np.int16))
            arr.tofile(out)
            blocks.append(_block_stats(arr))
            rows += arr.shape[0]
    np.save(blk_path, np.concatenate(blocks, axis=0))
    secs = time.perf_counter() - t0
    _write_meta(meta_path, {"source": sig, "rows": rows, "convert_seconds": secs})
    log(f"[io] converted {rows:,} rows in {secs:.1f} s ({sig['size'] / 1e6 / secs:,.0f} MB/s of CSV)")
    rec = _attach(open_binary(bin_path, name=name), real, sig["size"], sig["fingerprint"])
    rec.timings["convert_s"] = secs
    rec.timings["convert_mb_s"] = sig["size"] / 1e6 / secs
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
    """Open a recording. What the file is is decided by its content (sniff_recording), never by its ending.

    A CSV (with or without header line, with or without an ending) is converted once; a converted binary file is
    opened as it is; anything else is an error (RecordingError) that says why."""
    kind, detail = sniff_recording(path, cache_dir)
    if kind in ("csv", "csv-no-header"):
        return convert_csv(path, cache_dir, log, kind=kind)
    if kind == "cache":
        return _attach(open_binary(path), *source_identity(path))
    raise RecordingError(_unreadable(path, detail))
