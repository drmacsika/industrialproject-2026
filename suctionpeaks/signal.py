from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .io import BLOCK, FS

BASELINE_BLOCKS = 105  # rolling median over 10.5 s of 0.1 s block medians
PLATEAU_REF_BLOCKS = 301  # plateaus are measured against a 30 s rolling median


def block_baseline(blocks: np.ndarray, win: int = BASELINE_BLOCKS) -> np.ndarray:
    """Baseline per block and channel: rolling median of the block medians. Shape (nblocks, 2)."""
    return median_filter(blocks[:, :, 1], size=(win, 1), mode="nearest").astype(np.float32)


def baseline_samples(base_blocks: np.ndarray, start: int, stop: int, ch: int) -> np.ndarray:
    """Baseline interpolated to every sample in [start, stop) for channel ch (0 or 1)."""
    centres = (np.arange(base_blocks.shape[0]) + 0.5) * BLOCK
    return np.interp(np.arange(start, stop), centres, base_blocks[:, ch]).astype(np.float32)


def smooth(x: np.ndarray, ms: float = 2.0) -> np.ndarray:
    """Moving-average smoothing over `ms` milliseconds."""
    n = max(1, int(round(ms * FS / 1000.0)))
    return uniform_filter1d(x.astype(np.float32), size=n, mode="nearest")


@dataclass
class Plateau:
    channel: int  # 1 or 2
    start_s: float
    end_s: float
    level: float  # median height above the baseline, ADC counts

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def find_plateaus(
    blocks: np.ndarray,
    min_level: tuple[float, float] = (50.0, 60.0),
    min_len_s: float = 0.4,
    max_len_s: float = 30.0,
    flatness: float = 0.35,
) -> list[Plateau]:
    """Find plateaus: stretches where the signal sits well above the baseline and stays flat.

    Typical cause: a fluorescent piece stuck near a sensor. A plateau is flagged on a channel when,
    for at least `min_len_s`, both the block median and the block minimum stay above the 30 s
    reference level (so dense bursts of peaks, whose minimum returns to baseline, are not flagged),
    and the level is flat in its middle part (spread of block medians below `flatness` times the level).
    """
    out: list[Plateau] = []
    nblk = blocks.shape[0]
    for ch in (0, 1):
        med = blocks[:, ch, 1]
        mn = blocks[:, ch, 0]
        ref = median_filter(med, size=PLATEAU_REF_BLOCKS, mode="nearest")
        dev = med - ref
        mindev = mn - ref
        lvl = min_level[ch]
        on = (dev >= lvl) & (mindev >= max(12.0, 0.25 * lvl))
        # bridge single-block gaps
        gaps = np.where(~on[1:-1] & on[:-2] & on[2:])[0] + 1
        on[gaps] = True
        i = 0
        while i < nblk:
            if not on[i]:
                i += 1
                continue
            j = i
            while j < nblk and on[j]:
                j += 1
            length = (j - i) * BLOCK / FS
            if min_len_s <= length <= max_len_s:
                seg = dev[i:j]
                k = max(1, int(0.2 * (j - i)))
                core = seg[k : len(seg) - k] if len(seg) > 2 * k else seg
                level = float(np.median(core))
                spread = float(np.percentile(core, 90) - np.percentile(core, 10))
                if level > 0 and spread <= flatness * level:
                    out.append(Plateau(ch + 1, i * BLOCK / FS, j * BLOCK / FS, level))
            i = j
    out.sort(key=lambda p: (p.start_s, p.channel))
    return out
