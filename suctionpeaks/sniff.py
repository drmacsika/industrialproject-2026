"""Recognise a recording by its content, not by its file name or ending.

    from suctionpeaks.sniff import sniff_recording
    kind, detail = sniff_recording("tumour_data/high_1gr_1")

Kinds
  csv            the first line is the header adc1,adc2 and the next lines are pairs of whole numbers (0 to 65535)
  csv-no-header  the first lines are pairs of whole numbers, with no header
  cache          a binary file (size a multiple of 4) with a converted-file sidecar (.meta.json or .blocks.npy)
                 next to it or in the cache folder
  unknown        anything else (a NumPy .npy file is always unknown); the detail says why and quotes the first line

Only the first 4 KB are read, so a 7 GB recording is recognised at once. Standard library only.
"""
from __future__ import annotations

import os
import re

HEAD_BYTES = 4096
MAX_DATA_LINES = 20
QUOTE_CHARS = 60
_BOM = b"\xef\xbb\xbf"
_NPY_MAGIC = b"\x93NUMPY"
_ENDING = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,4}$")


def strip_ending(name: str) -> str:
    """File name without a short ending such as .csv, .CSV or .i16.

    A dot followed by a space is not an ending, so '1. LONG_suction_...' is not cut at its first dot."""
    base = os.path.basename(name)
    m = _ENDING.search(base)
    return base[: m.start()] if m and m.start() > 0 else base


def _quote(line: str) -> str:
    line = line if len(line) <= QUOTE_CHARS else line[:QUOTE_CHARS] + "..."
    return '"' + line + '"'


def _number_pair(line: str) -> bool:
    parts = line.split(",")
    if len(parts) != 2:
        return False
    for p in parts:
        p = p.strip()
        if not p.isdigit() or not p.isascii() or int(p) > 65535:
            return False
    return True


def _as_text(head: bytes):
    """The head as text, or None when it is not readable text."""
    if b"\x00" in head:
        return None
    for cut in range(4):                 # the 4 KB cut may split a multi-byte character
        try:
            return head[: len(head) - cut].decode("utf-8")
        except UnicodeDecodeError:
            continue
    return None


def _has_cache_sidecar(path: str, cache_dir: str) -> bool:
    folder = os.path.dirname(os.path.abspath(path))
    stems = {os.path.basename(path), strip_ending(path)}
    for d in (folder, cache_dir):
        for s in stems:
            for side in (".meta.json", ".blocks.npy"):
                if os.path.exists(os.path.join(d, s + side)):
                    return True
    return False


def sniff_recording(path: str, cache_dir: str = "cache"):
    """(kind, detail) for one file, from its first 4 KB. See the module text for the kinds."""
    if not os.path.isfile(path):
        return "unknown", "not a file (missing, a folder, or a broken link)"
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(HEAD_BYTES)
    except OSError as e:
        return "unknown", f"cannot be read: {e}"
    if not head:
        return "unknown", "empty file"
    if head.startswith(_NPY_MAGIC):
        return "unknown", "a NumPy array file (.npy), not a recording"
    if head.startswith(_BOM):
        head = head[len(_BOM):]
    text = _as_text(head)
    if text is None:
        if size % 4 == 0 and _has_cache_sidecar(path, cache_dir):
            return "cache", f"binary file of {size} bytes with a converted-file sidecar"
        why = "binary, but no converted-file sidecar (.meta.json or .blocks.npy)" if size % 4 == 0 else \
            f"binary, and its size ({size} bytes) is not a multiple of 4"
        return "unknown", f"not readable text: {why}"

    lines = [ln[:-1] if ln.endswith("\r") else ln for ln in text.split("\n")]
    if size > HEAD_BYTES and len(lines) > 1:
        lines = lines[:-1]                                     # the last line may be cut by the 4 KB limit
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return "unknown", "only blank lines"
    first = lines[0]
    fields = [p.strip().lower() for p in first.split(",")]
    if fields == ["adc1", "adc2"]:
        kind, data, offset = "csv", lines[1:1 + MAX_DATA_LINES], 2
        if not data:
            return "unknown", f"header adc1,adc2 but no data lines; first line {_quote(first)}"
    elif _number_pair(first):
        kind, data, offset = "csv-no-header", lines[:1 + MAX_DATA_LINES], 1
    else:
        if len(fields) != 2:
            why = f"first line has {len(fields)} comma-separated fields, not 2"
        else:
            why = "first line is not the header adc1,adc2 and not two whole numbers"
        return "unknown", f"{why}; first line {_quote(first)}"
    for i, ln in enumerate(data):
        if not _number_pair(ln):
            return "unknown", (f"line {i + offset} is not two whole numbers from 0 to 65535 ({_quote(ln)}); "
                               f"first line {_quote(first)}")
    head_txt = "header adc1,adc2" if kind == "csv" else "no header"
    return kind, f"{head_txt}, {len(data)} data lines checked"
