"""Shared code for Task R (research only): a measure of amount that does not depend on brightness.

Nothing here changes the program. It imports the program's own functions (never edits them), reads the recordings
through suctionpeaks.io.open_recording only after checking that the cache will be reused as it is (so nothing is
written to cache/), and reads the analyze tables from the frozen copies in results_r/inputs/.

Main pieces
  load_rows(set_name)     the rows of one data set. The tumour set comes WITHOUT amount and sample (firewall).
  safe_open(row)          open a recording; refuses unless the cache verdict is "reuse".
  pass_windows(row, pad)  one time window per suction pass (the same windows for every candidate).
  load_signal(...)        adc1 and adc2 of a window minus a baseline (program or quiet line), plus the plateau mask.
  SyntheticRecording      a phantom-high recording made dimmer: baseline + alpha (signal - baseline) + flow noise.
  context(sig)            per-window quantities shared by all candidates (lag, H, isolated pulses, baseline rise).
  program_clusters(...)   the program's own detection and 50 ms clusters on a window (contract test, reference).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scipy.ndimage import percentile_filter, uniform_filter1d  # noqa: E402
from scipy.signal import fftconvolve, find_peaks  # noqa: E402

from suctionpeaks import io as spio  # noqa: E402
from suctionpeaks.clusters import add_clusters  # noqa: E402
from suctionpeaks.demo import BIG_PIECES_GROUPS, is_big_pieces  # noqa: E402
from suctionpeaks.detect import CHUNK, Params, apply_plateaus, detect_range  # noqa: E402
from suctionpeaks.signal import baseline_samples, block_baseline, find_plateaus, smooth  # noqa: E402
from suctionpeaks.sniff import strip_ending  # noqa: E402
from suctionpeaks.volume import pass_features, split_passes  # noqa: E402

FS = spio.FS
BLOCK = spio.BLOCK
R = os.path.join(ROOT, "results_r")
INPUTS = os.path.join(R, "inputs")
TABLES = os.path.join(R, "tables")
PICTURES = os.path.join(R, "pictures")
NOTES = os.path.join(R, "notes")
SCRIPTS = os.path.join(R, "scripts")
CACHE = os.path.join(ROOT, "cache")
FROZEN = os.path.join(R, "frozen_rules.json")
PREREG = os.path.join(R, "preregistration.md")

# ---- fixed choices (pre-registered in results_r/preregistration.md)
FLOOR = 40.0              # counts above baseline: in-flow artefact level (Big pieces zero and water groups)
PAD_S = 5.0               # padding of a pass window
PLATEAU_MARGIN_S = 0.5    # plateau mask = channel-2 plateaus +- this (as the program)
MERGE_GAP_MS = 50.0       # the program's cluster gap
MIN_DIST_MS = 5.0         # the program's minimum distance between detections
QUIET_S = 5.0             # length of the quiet stretches for the quiet-line baseline and the quiet noise
H_QUANTILE = 90.0         # H = this percentile of the heights of local maxima above FLOOR
ISO_SEARCH_MS = 100.0     # isolated pulse: falls below ISO_FOOT x height on both sides within this time
ISO_FOOT = 0.1
ISO_SUBPROM = 0.2         # ... and no other maximum inside with prominence >= this x height
MIN_ISO = 10              # fewer isolated pulses than this in a pass: pool the recording's passes
LAG_MAX_MS = 300.0        # cross-correlation search range for the transit lag
LAG_HP_MS = 50.0          # slow parts (moving average of this length) are removed before the cross-correlation
ALPHAS = (1.0, 0.5, 0.3)  # synthetic dimming factors
WATER = BIG_PIECES_GROUPS["water"][:2]
BIG_PIECES_ID = "Big pieces [15-high] [15-middle] [15-low] [15-zero] [water]"
GROUPS = ("phantom_high", "phantom_middle", "tumour_high")

# Sensitivity variants: (baseline, plateau mask on, padding s, shift of adc2 in counts)
VARIANTS = {
    "default": ("program", True, PAD_S, 0.0),
    "quiet": ("quiet", True, PAD_S, 0.0),
    "nomask": ("program", False, PAD_S, 0.0),
    "quiet_nomask": ("quiet", False, PAD_S, 0.0),
    "pad2": ("program", True, 2.0, 0.0),
    "pad10": ("program", True, 10.0, 0.0),
    "shift_p1": ("program", True, PAD_S, 1.0),
    "shift_m1": ("program", True, PAD_S, -1.0),
}
SETS = ("phantom", "bigpieces", "synthetic", "tumour")

# Every absolute level (counts) in common.py and in the families goes through lvl(), so that the contract test can scale
# the signal and all absolute levels together (contract.py): a correct implementation then gives the same values.
FLOOR_SCALE = 1.0


def lvl(x: float) -> float:
    return float(x) * FLOOR_SCALE


# ------------------------------------------------------------------ rows and tables
def all_rows() -> pd.DataFrame:
    return pd.read_csv(os.path.join(INPUTS, "rows.csv"), dtype={"first_pass_by_id": str}, keep_default_na=False,
                       na_values={"amount": [""]})


def load_rows(set_name: str) -> pd.DataFrame:
    """Rows of a data set. synthetic = phantom high. The tumour set has no amount and no sample (firewall)."""
    m = all_rows()
    if set_name == "phantom":
        return m[m["group"].isin(["phantom_high", "phantom_middle"])].reset_index(drop=True)
    if set_name == "synthetic":
        return m[m["group"] == "phantom_high"].reset_index(drop=True)
    if set_name == "bigpieces":
        return m[m["group"] == "bigpieces"].reset_index(drop=True)
    if set_name == "tumour":
        t = m[m["group"] == "tumour_high"].reset_index(drop=True)
        return t.drop(columns=["amount", "sample", "unit", "source"])
    raise ValueError(set_name)


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().eq("true")


def peaks_table(rid: str, threshold: int = 85, valid_only: bool = True) -> pd.DataFrame:
    """The frozen analyze table of a recording (valid detections only by default), sorted by time."""
    p = pd.read_csv(os.path.join(INPUTS, f"t{threshold}", f"{rid}_peaks.csv"))
    for c in ("confirmed", "in_plateau", "valid", "cluster_head"):
        if c in p.columns:
            p[c] = _bool(p[c])
    if valid_only:
        p = p[p["valid"]]
    return p.sort_values("time_s").reset_index(drop=True)


def summary_json(rid: str, threshold: int = 85) -> dict:
    with open(os.path.join(INPUTS, f"t{threshold}", f"{rid}_summary.json")) as f:
        return json.load(f)


# ------------------------------------------------------------------ opening recordings without writing anything
_OPEN = {}


def safe_open(row):
    """Open a recording through io.open_recording, only when its cache is reused exactly as it is."""
    path = os.path.join(ROOT, row["full_path"] if isinstance(row, dict) else row.full_path)
    if path in _OPEN:
        return _OPEN[path]
    real = os.path.realpath(path)
    sig = spio._signature(real)
    bin_path, blk_path, meta_path = spio._paths(strip_ending(real), CACHE)
    meta = spio._read_meta(meta_path)
    if meta is None or not (os.path.exists(bin_path) and os.path.exists(blk_path)):
        raise RuntimeError(f'refused: no complete cache for "{path}" (opening it would write to cache/)')
    verdict, why = spio._judge(meta, sig, bin_path)
    if verdict != "reuse":
        raise RuntimeError(f'refused: cache verdict for "{path}" is "{verdict}" (opening it would write to cache/)')
    rec = spio.open_recording(path, CACHE, log=lambda *a: None)
    _OPEN[path] = rec
    return rec


_BASE = {}
_PLATEAUS = {}


def base_blocks(rec) -> np.ndarray:
    key = id(rec)
    if key not in _BASE:
        _BASE[key] = block_baseline(rec.blocks)
    return _BASE[key]


def plateaus(rec) -> list:
    key = id(rec)
    if key not in _PLATEAUS:
        _PLATEAUS[key] = find_plateaus(rec.blocks, min_level=Params().plateau_min_level)
    return _PLATEAUS[key]


# ------------------------------------------------------------------ synthetic dimming
_NOISE = None


def water_noise() -> np.ndarray:
    """adc1 and adc2 minus the program baseline in the Big pieces water group (flowing water, no pieces)."""
    global _NOISE
    if _NOISE is None:
        rec = safe_open(load_rows("bigpieces").iloc[0])
        assert is_big_pieces(rec), "the Big pieces recording was not recognised by its content"
        a, b = int(WATER[0] * FS), min(rec.n, int(WATER[1] * FS))   # the water group runs to the end of the file
        raw = np.asarray(rec.data[a:b]).astype(np.float32)
        bb = base_blocks(rec)
        _NOISE = np.stack([raw[:, c] - baseline_samples(bb, a, b, c) for c in (0, 1)], axis=1)
    return _NOISE


class _SynthData:
    def __init__(self, s):
        self.s = s
        self.shape = (s.n, 2)

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("synthetic data supports plain row slices only")
        a, b, _ = key.indices(self.s.n)
        b = max(a, b)
        raw = np.asarray(self.s.rec.data[a:b]).astype(np.float32)
        nz = self.s.noise
        idx = np.arange(a, b) % len(nz)
        out = np.empty_like(raw)
        for c in (0, 1):
            bs = baseline_samples(self.s.base0, a, b, c)
            out[:, c] = bs + self.s.alpha * (raw[:, c] - bs) + nz[idx, c]
        return out


class SyntheticRecording:
    """baseline + alpha x (signal - baseline) + flow noise (Big pieces water group, repeated).

    The block summary is made the same way from the original one (min, median, max of each 0.1 s block), without the
    added noise; the plateau search and the program baseline then work on it as on a real recording."""

    def __init__(self, rec, alpha: float):
        self.rec, self.alpha, self.noise = rec, float(alpha), water_noise()
        self.name = f"{rec.name} (x{alpha:g})"
        self.base0 = base_blocks(rec)
        self.blocks = (self.base0[:, :, None] + self.alpha * (rec.blocks - self.base0[:, :, None])).astype(np.float32)
        self.n = rec.n
        self.data = _SynthData(self)

    @property
    def duration(self):
        return self.n / FS


# ------------------------------------------------------------------ pass windows
class Window(dict):
    """id, group, pass_no, t0, t1 (the window, s), b0, b1 (boundaries of the pass), core0, core1 (first and last
    valid detection at threshold 85)."""
    __getattr__ = dict.get


def pass_windows(row, pad: float = PAD_S, duration: float | None = None) -> list:
    rid = row["id"]
    if row["group"] == "bigpieces":
        return [Window(id=rid, group="bigpieces", pass_no=g, t0=a, t1=b, b0=a, b1=b, core0=a, core1=b, note="")
                for g, (a, b, _) in BIG_PIECES_GROUPS.items()]
    v85 = peaks_table(rid, 85)["time_s"].to_numpy()
    v20 = peaks_table(rid, 20)["time_s"].to_numpy()
    if duration is None:
        duration = summary_json(rid, 85)["rows"] / FS
    parts, note = split_passes(v85, int(row["passes"]))
    bounds = [0.0]
    for k in range(1, len(parts)):
        bounds.append(0.5 * (v85[parts[k - 1][-1]] + v85[parts[k][0]]))
    bounds.append(duration)
    out = []
    for k, ix in enumerate(parts):
        b0, b1 = bounds[k], bounds[k + 1]
        t = np.concatenate([v85[ix], v20[(v20 >= b0) & (v20 < b1)]])
        out.append(Window(id=rid, group=row["group"], pass_no=k + 1, t0=max(b0, float(t.min()) - pad),
                          t1=min(b1, float(t.max()) + pad), b0=b0, b1=b1, core0=float(v85[ix].min()),
                          core1=float(v85[ix].max()), note=note))
    return out


# ------------------------------------------------------------------ signals
class Signal:
    """Baseline-removed adc1 (x1) and adc2 (x2) of one window, float32, with the plateau mask (keep = True outside
    plateaus). Smoothed versions are cached: s2(ms), s1(ms)."""

    def __init__(self, rec, win, x1, x2, keep, i0, baseline, mask_on, shift, base_prog2=None, quiet2=None):
        self.rec, self.win, self.x1, self.x2, self.keep, self.i0 = rec, win, x1, x2, keep, i0
        self.baseline, self.mask_on, self.shift = baseline, mask_on, shift
        self.base_prog2, self.quiet2 = base_prog2, quiet2
        self.fs = FS
        self._s = {}

    @property
    def t0(self):
        return self.i0 / FS

    def time(self, idx):
        return (self.i0 + np.asarray(idx)) / FS

    def s2(self, ms: float = 2.0):
        k = ("s2", ms)
        if k not in self._s:
            self._s[k] = smooth(self.x2, ms)
        return self._s[k]

    def s1(self, ms: float = 2.0):
        k = ("s1", ms)
        if k not in self._s:
            self._s[k] = smooth(self.x1, ms)
        return self._s[k]

    @property
    def keep_s(self):
        return float(self.keep.sum()) / FS


QUIET_SEARCH_S = 30.0      # the quiet stretch is searched within this time outside the window


def quiet_stretch(rec, i0, i1, side: str):
    """(first block, end block) of the quietest QUIET_S on one side of the window: among the stretches (step 0.5 s)
    within QUIET_SEARCH_S outside the window that do not touch a channel-2 plateau, the one with the lowest mean block
    maximum of adc2. If less than 1 s is available outside, the first (or last) QUIET_S inside the window is used.
    Returns None when there is nothing at all."""
    nb = rec.blocks.shape[0]
    q = int(QUIET_S * FS / BLOCK)
    srch = int(QUIET_SEARCH_S * FS / BLOCK)
    b0, b1 = i0 // BLOCK, -(-i1 // BLOCK)
    lo, hi = (max(0, b0 - srch), b0) if side == "pre" else (min(nb, b1), min(nb, b1 + srch))
    if hi - lo < q // 5:
        return (b0, min(nb, b0 + q)) if side == "pre" else (max(0, b1 - q), min(nb, b1))
    mx = rec.blocks[:, 1, 2]
    bad = np.zeros(nb, bool)
    for pl in plateaus(rec):
        if pl.channel == 2:
            bad[max(0, int(pl.start_s * 10) - 5): min(nb, int(pl.end_s * 10) + 6)] = True
    L = min(q, hi - lo)
    best, best_v = None, np.inf
    for st in range(lo, hi - L + 1, 5):
        if bad[st:st + L].any():
            continue
        v = float(mx[st:st + L].mean())
        if v < best_v:
            best, best_v = (st, st + L), v
    if best is None:                          # every stretch touches a plateau: take the nearest one
        best = (hi - L, hi) if side == "pre" else (lo, lo + L)
    return best


def _quiet_line(rec, i0, i1, ch):
    """Straight line between the median block levels of the quiet stretches before and after the window."""
    med = rec.blocks[:, ch, 1]
    pre, post = quiet_stretch(rec, i0, i1, "pre"), quiet_stretch(rec, i0, i1, "post")
    lv = [float(np.median(med[a:b])) if b > a else None for a, b in (pre, post)]
    if lv[0] is None and lv[1] is None:
        raise RuntimeError("no quiet stretch around the window")
    lv0 = lv[0] if lv[0] is not None else lv[1]
    lv1 = lv[1] if lv[1] is not None else lv0
    t = np.arange(i0, i1, dtype=np.float64)
    return (lv0 + (lv1 - lv0) * (t - i0) / max(1, i1 - i0)).astype(np.float32)


def plateau_keep(rec, i0, i1) -> np.ndarray:
    keep = np.ones(i1 - i0, bool)
    for pl in plateaus(rec):
        if pl.channel != 2:
            continue
        a = int((pl.start_s - PLATEAU_MARGIN_S) * FS) - i0
        b = int((pl.end_s + PLATEAU_MARGIN_S) * FS) - i0
        a, b = max(0, a), min(i1 - i0, b)
        if b > a:
            keep[a:b] = False
    return keep


def load_signal(rec, win, variant: str = "default") -> Signal:
    baseline, mask_on, pad, shift = VARIANTS[variant]
    i0, i1 = int(round(win["t0"] * FS)), int(round(win["t1"] * FS))
    i0, i1 = max(0, i0), min(rec.n, i1)
    raw = np.asarray(rec.data[i0:i1]).astype(np.float32)
    bb = base_blocks(rec)
    prog2 = baseline_samples(bb, i0, i1, 1)
    quiet2 = _quiet_line(rec, i0, i1, 1)
    if baseline == "program":
        x1 = raw[:, 0] - baseline_samples(bb, i0, i1, 0)
        x2 = raw[:, 1] - prog2
    elif baseline == "quiet":
        x1 = raw[:, 0] - _quiet_line(rec, i0, i1, 0)
        x2 = raw[:, 1] - quiet2
    else:
        raise ValueError(baseline)
    if shift:
        x2 = x2 + np.float32(shift)
    keep = plateau_keep(rec, i0, i1) if mask_on else np.ones(i1 - i0, bool)
    return Signal(rec, win, x1.astype(np.float32), x2.astype(np.float32), keep, i0, baseline, mask_on, shift,
                  prog2, quiet2)


def scaled_signal(sig: Signal, factor: float) -> Signal:
    """A copy of a window with adc1 and adc2 multiplied by factor (for the contract test)."""
    return Signal(sig.rec, sig.win, sig.x1 * np.float32(factor), sig.x2 * np.float32(factor), sig.keep, sig.i0,
                  sig.baseline, sig.mask_on, sig.shift, sig.base_prog2, sig.quiet2)


def window_for_variant(row, win, variant):
    """The window of a pass for a variant (the padding variants change t0 and t1)."""
    pad = VARIANTS[variant][2]
    if pad == PAD_S or row["group"] == "bigpieces":
        return win
    return [w for w in pass_windows(row, pad) if w["pass_no"] == win["pass_no"]][0]


# ------------------------------------------------------------------ shared per-window quantities
def local_maxima(s: np.ndarray, keep: np.ndarray, height: float, distance_ms: float = MIN_DIST_MS, wlen_s: float = 0.4):
    """Local maxima of s at or above height (outside the plateau mask), with their prominence."""
    idx, props = find_peaks(s, height=height, distance=max(1, int(distance_ms * FS / 1000)), prominence=0,
                            wlen=int(wlen_s * FS) | 1)
    ok = keep[idx]
    return idx[ok], props["peak_heights"][ok], props["prominences"][ok]


def transit_lag(sig: Signal):
    """Signed lag (ms) of adc1 relative to adc2 (positive: adc1 later, the program's sign), from the
    cross-correlation of both channels with their slow parts (LAG_HP_MS moving average) removed; plateau samples are
    set to zero. Also the gain: least-squares slope of adc1(t + lag) on adc2(t) where adc2 > FLOOR."""
    dec = 10
    def prep(x):
        y = x - uniform_filter1d(x, int(LAG_HP_MS * FS / 1000), mode="nearest")
        y = np.where(sig.keep, y, 0.0)
        m = len(y) // dec
        return y[: m * dec].reshape(m, dec).mean(1)
    a2, a1 = prep(sig.x2), prep(sig.x1)
    if len(a2) < 100 or not np.any(a2) or not np.any(a1):
        return float("nan"), float("nan"), float("nan")
    a2 = a2 - a2.mean()
    a1 = a1 - a1.mean()
    cc = fftconvolve(a1, a2[::-1], mode="full")          # cc[k] = sum a1[t + L] a2[t], L = k - (n - 1)
    n = len(a2)
    L = int(LAG_MAX_MS / 1000 * FS / dec)
    mid = n - 1
    seg = cc[mid - L: mid + L + 1]
    k = int(np.argmax(seg))
    lag_ms = (k - L) * dec / FS * 1000.0
    peak = float(seg[k] / np.sqrt((a1 ** 2).sum() * (a2 ** 2).sum()))
    s = int(round(lag_ms / 1000 * FS))
    s2, s1 = sig.s2(2.0), sig.s1(2.0)
    i = np.arange(max(0, -s), min(len(s2), len(s2) - s))
    sel = i[(s2[i] > lvl(FLOOR)) & sig.keep[i]]
    gain = float((s1[sel + s] * s2[sel]).sum() / (s2[sel] ** 2).sum()) if len(sel) > 50 else float("nan")
    return lag_ms, peak, gain


def isolated_pulses(sig: Signal, H: float):
    """Isolated pulses of the 2 ms smoothed adc2: maxima above FLOOR that fall below ISO_FOOT x height on both sides
    within ISO_SEARCH_MS, have no higher sample and no other maximum with prominence >= ISO_SUBPROM x height in
    between, and lie outside the plateau mask. Returns a table: height, area (count s), area2 (count^2 s),
    width50 (ms), t_above_<f> (s) for f in 0.1, 0.25, 0.5 of H."""
    s = sig.s2(2.0)
    idx, hts, prom = local_maxima(s, sig.keep, lvl(FLOOR), MIN_DIST_MS)
    W = int(ISO_SEARCH_MS * FS / 1000)
    rows = []
    for j, (i, h) in enumerate(zip(idx, hts)):
        lo, hi = max(0, i - W), min(len(s), i + W + 1)
        left = s[lo:i + 1][::-1] < ISO_FOOT * h
        right = s[i:hi] < ISO_FOOT * h
        if not left.any() or not right.any():
            continue
        L = i - int(np.argmax(left))
        Rr = i + int(np.argmax(right))
        seg = s[L:Rr + 1]
        if seg.max() > h + 1e-3 or not sig.keep[L:Rr + 1].all():
            continue
        inside = (idx > L) & (idx < Rr) & (idx != i) & (prom >= ISO_SUBPROM * h)
        if inside.any():
            continue
        half = seg >= 0.5 * h
        r = dict(height=float(h), area=float(seg.sum() / FS), area2=float((seg.astype(np.float64) ** 2).sum() / FS),
                 width50=float(half.sum() / FS * 1000))
        for f in (0.1, 0.25, 0.5):
            r[f"t_above_{f:g}"] = float((seg > f * H).sum() / FS) if np.isfinite(H) else float("nan")
        rows.append(r)
    return pd.DataFrame(rows, columns=["height", "area", "area2", "width50", "t_above_0.1", "t_above_0.25",
                                       "t_above_0.5"])


def quiet_noise(rec, win, variant="default") -> float:
    """Robust spread (1.4826 MAD) of the 2 ms smoothed adc2 minus the program baseline in the quiet stretch before
    the window (quiet_stretch), or after it when there is less than 1 s of room before."""
    i0, i1 = int(win["t0"] * FS), int(win["t1"] * FS)
    st = quiet_stretch(rec, i0, i1, "pre")
    if st is None or st[0] * BLOCK >= i0 or (st[1] - st[0]) < 10:
        st = quiet_stretch(rec, i0, i1, "post")
        if st is None or st[1] * BLOCK <= i1:
            return float("nan")
    a, b = st[0] * BLOCK, min(rec.n, st[1] * BLOCK)
    if b - a < FS:
        return float("nan")
    x = np.asarray(rec.data[a:b])[:, 1].astype(np.float32)
    x = smooth(x - baseline_samples(base_blocks(rec), a, b, 1), 2.0)
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def table_items(row, win):
    """Per-pass quantities from the frozen threshold-85 table (program's own numbers): median head height,
    median |delay_ms| of the heads, median adc1/adc2 height ratio of the heads, n_clu."""
    if row["group"] == "bigpieces":
        return {}
    v = peaks_table(row["id"], 85)
    p = v[(v["time_s"] >= win["b0"]) & (v["time_s"] < win["b1"])]
    if len(p) == 0:
        return {}
    f = pass_features(p, MERGE_GAP_MS)
    t = p["time_s"].to_numpy()
    lab = np.concatenate([[0], np.cumsum(np.diff(t) > MERGE_GAP_MS / 1000.0)])
    heads = p.assign(_c=lab).loc[lambda d: d.groupby("_c")["height2"].idxmax()]
    return dict(n_clu85=int(f["n_clu"]), medH85=float(heads["height2"].median()),
                delay_abs_med85=float(heads["delay_ms"].abs().median()),
                h1h2_med85=float(np.median(heads["height1"] / heads["height2"])),
                frac_delay_censored=float(np.mean(heads["delay_ms"].abs() >= 24.5)))


def context(sig: Signal, row=None) -> dict:
    """Quantities shared by all candidates for one window and variant."""
    s = sig.s2(2.0)
    idx, hts, _ = local_maxima(s, sig.keep, lvl(FLOOR))
    H = float(np.percentile(hts, H_QUANTILE)) if len(hts) >= 5 else float("nan")
    lag_ms, xc_peak, gain = transit_lag(sig)
    iso = isolated_pulses(sig, H)
    c = dict(window_s=len(s) / FS, keep_s=sig.keep_s, plateau_frac=1.0 - sig.keep_s / max(1e-9, len(s) / FS),
             n_max_floor=int(len(hts)), H=H, lag_ms=lag_ms, lag_abs_ms=abs(lag_ms) if np.isfinite(lag_ms) else lag_ms,
             xcorr_peak=xc_peak, gain_xc=gain, n_iso=int(len(iso)))
    if len(iso):
        c.update(iso_area_med=float(iso["area"].median()), iso_area_mean=float(iso["area"].mean()),
                 iso_area2_mean=float(iso["area2"].mean()), iso_height_med=float(iso["height"].median()),
                 iso_width50_med=float(iso["width50"].median()))
        for f in (0.1, 0.25, 0.5):
            x = iso[f"t_above_{f:g}"]
            x = x[x > 0]
            c[f"tau_{f:g}"] = float(x.median()) if len(x) else float("nan")
    rise = sig.base_prog2 - sig.quiet2
    c.update(base_rise_med=float(np.median(rise)), base_rise_p90=float(np.percentile(rise, 90)))
    # check of the quiet line against a lower envelope (10th percentile of block medians over 10.5 s)
    med = sig.rec.blocks[:, 1, 1]
    env = percentile_filter(med, 10, size=105, mode="nearest")
    b0, b1 = sig.i0 // BLOCK, (sig.i0 + len(s)) // BLOCK
    centres = (np.arange(b0, b1) + 0.5) * BLOCK - sig.i0
    if len(centres):
        q = np.interp(centres, np.arange(len(s)), sig.quiet2)
        c["quiet_vs_lowenv_max"] = float(np.max(np.abs(q - env[b0:b1])))
    c["noise_quiet"] = quiet_noise(sig.rec, sig.win)
    if row is not None:
        # the program's own per-pass figures from the frozen threshold-85 table; for a synthetic (dimmed) window these
        # describe the original pass (dimming does not change the transit time)
        c.update(table_items(row, sig.win))
    return c


def pooled_iso(rec, row, wins, variant):
    """Isolated pulses of all passes of a recording together (fallback when a pass has fewer than MIN_ISO)."""
    parts = []
    for w in wins:
        sg = load_signal(rec, window_for_variant(row, w, variant), variant)
        c = context(sg)
        parts.append(isolated_pulses(sg, c["H"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


# ------------------------------------------------------------------ the program's own clusters on a window
def program_detections(rec, win, threshold: float) -> pd.DataFrame:
    """The program's detection (detect_range in its 30 s chunk grid, apply_plateaus) for the window [t0, t1)."""
    p = Params(threshold=float(threshold))
    bb = base_blocks(rec)
    i0, i1 = int(round(win["t0"] * FS)), int(round(win["t1"] * FS))
    parts = []
    for a in range((i0 // CHUNK) * CHUNK, i1, CHUNK):
        parts.append(detect_range(rec, a, min(a + CHUNK, rec.n), p, bb))
    peaks = pd.concat(parts, ignore_index=True)
    peaks = peaks[(peaks["time_s"] >= win["t0"]) & (peaks["time_s"] < win["t1"])]
    peaks = apply_plateaus(peaks, plateaus(rec), p)
    return add_clusters(peaks, MERGE_GAP_MS)


def program_clusters(rec, win, threshold: float, include_plateau: bool = False) -> dict:
    d = program_detections(rec, win, threshold)
    v = d if include_plateau else d[d["valid"]]
    v = v[(v["time_s"] >= win["b0"]) & (v["time_s"] < win["b1"])].sort_values("time_s")
    if len(v) == 0:
        return dict(n_clu=0, medH=float("nan"), n_det=0, sumh_clu=0.0, h_over_delay=0.0)
    f = pass_features(v.reset_index(drop=True), MERGE_GAP_MS)
    t = v["time_s"].to_numpy()
    lab = np.concatenate([[0], np.cumsum(np.diff(t) > MERGE_GAP_MS / 1000.0)])
    heads = v.reset_index(drop=True).assign(_c=lab)
    heads = heads.loc[heads.groupby("_c")["height2"].idxmax()]
    return dict(n_clu=int(f["n_clu"]), medH=float(heads["height2"].median()), n_det=int(len(v)),
                sumh_clu=float(f["sumh_clu"]), h_over_delay=float(f["h_over_delay"]))


# ------------------------------------------------------------------ hashes (firewall)
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_hashes() -> dict:
    out = {os.path.relpath(PREREG, R): sha256(PREREG)}
    for f in sorted(os.listdir(SCRIPTS)):
        if f.endswith(".py"):
            out[os.path.join("scripts", f)] = sha256(os.path.join(SCRIPTS, f))
    return out


def assert_frozen():
    """The tumour set may be run only after the phantom-only choice is frozen, with the same scripts."""
    if not os.path.exists(FROZEN):
        raise SystemExit("refused: the tumour set can only be run after evaluate.py select has frozen the rules")
    with open(FROZEN) as f:
        fr = json.load(f)
    now = code_hashes()
    changed = [k for k, v in fr["hashes"].items() if now.get(k) != v]
    added = [k for k in now if k not in fr["hashes"]]
    if changed or added:
        raise SystemExit("refused: scripts or the pre-registration changed after the freeze: "
                         + ", ".join(changed + added))
    return fr
