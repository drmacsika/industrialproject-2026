"""Tests for the demo: the built-in Big pieces groups apply only to the Big pieces recording, decided by content."""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from suctionpeaks.demo import (BIG_PIECES_ADC2_LEVEL, BIG_PIECES_ROWS, BIG_PIECES_ROWS_TOLERANCE, is_big_pieces,
                               run_demo)
from suctionpeaks.detect import Params
from suctionpeaks.io import BLOCK, FS

PEAK_TIMES = [4.0, 8.0, 12.0, 16.0, 20.0]
PEAK_HEIGHTS = [300, 500, 700, 400, 600]


def write_recording(path, seconds=30, seed=1):
    rng = np.random.default_rng(seed)
    n = seconds * FS
    t = np.arange(n) / FS
    a1 = 505 + rng.normal(0, 3, n)
    a2 = 675 + rng.normal(0, 3, n)
    for tp, h in zip(PEAK_TIMES, PEAK_HEIGHTS):
        a2 += h * np.exp(-0.5 * ((t - tp) / 0.0025) ** 2)
        a1 += 0.35 * h * np.exp(-0.5 * ((t - tp - 0.004) / 0.0025) ** 2)
    arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
    with open(path, "w", newline="") as f:
        f.write("adc1,adc2\r\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",", newline="\r\n")


def stub(rows, level):
    """Just enough of a recording for is_big_pieces: a row count and block summaries with this adc2 level."""
    blocks = np.zeros((20, 2, 3), dtype=np.float32)
    blocks[:, 1, 1] = level
    return SimpleNamespace(n=rows, blocks=blocks)


class IsBigPiecesTests(unittest.TestCase):
    def test_exact_match(self):
        self.assertTrue(is_big_pieces(stub(BIG_PIECES_ROWS, BIG_PIECES_ADC2_LEVEL)))

    def test_rows_inside_and_outside_the_tolerance(self):
        tol = BIG_PIECES_ROWS_TOLERANCE
        self.assertEqual(tol, BLOCK)
        self.assertTrue(is_big_pieces(stub(BIG_PIECES_ROWS - tol, 666)))
        self.assertTrue(is_big_pieces(stub(BIG_PIECES_ROWS + tol, 666)))
        self.assertFalse(is_big_pieces(stub(BIG_PIECES_ROWS - tol - 1, 666)))
        self.assertFalse(is_big_pieces(stub(BIG_PIECES_ROWS + tol + 1, 666)))

    def test_level_inside_and_outside_the_tolerance(self):
        self.assertTrue(is_big_pieces(stub(BIG_PIECES_ROWS, 656)))
        self.assertTrue(is_big_pieces(stub(BIG_PIECES_ROWS, 676)))
        self.assertFalse(is_big_pieces(stub(BIG_PIECES_ROWS, 600)))
        self.assertFalse(is_big_pieces(stub(BIG_PIECES_ROWS, 687)))

    def test_other_recordings_of_the_project_are_not_big_pieces(self):
        for rows, level in ((14_729_472, 612), (22_024_320, 678), (8_800_640, 687), (16_873_000, 625), (60 * FS, 675)):
            self.assertFalse(is_big_pieces(stub(rows, level)), (rows, level))

    def test_the_name_does_not_matter(self):
        rec = stub(BIG_PIECES_ROWS, 666)
        rec.name = "something_else.csv"
        self.assertTrue(is_big_pieces(rec))
        other = stub(1_000_000, 666)
        other.name = "Big pieces [15-high] [15-middle] [15-low] [15-zero] [water].csv"
        self.assertFalse(is_big_pieces(other))


class DemoGroupsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.csv = os.path.join(cls.tmp.name, "other_recording.csv")
        cls.cache = os.path.join(cls.tmp.name, "cache")
        write_recording(cls.csv)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def demo(self, name, **kw):
        out = os.path.join(self.tmp.name, name)
        text = run_demo(self.csv, out, Params(), None, self.cache, log=lambda *a: None, **kw)
        return out, text

    def test_other_recording_without_groups_skips_the_known_groups(self):
        out, text = self.demo("no_groups")
        self.assertIn("not the Big pieces reference", text)
        self.assertIn("Skipped", text)
        self.assertNotIn("middle", text.split("5. PLATEAU")[0].split("3. DETECTED")[1])   # no built-in group names
        for name in ("group_counts.csv", "threshold_sweep.csv", "fig3_detected_peaks.png", "fig4_threshold_sweep.png"):
            self.assertFalse(os.path.exists(os.path.join(out, name)), name)
        for name in ("fig1_raw_both_channels.png", "fig2_baseline_removal.png", "fig6_channel_delay.png", "peaks.csv",
                     "windows_of_15.csv", "demo_summary.txt"):
            self.assertTrue(os.path.exists(os.path.join(out, name)), name)

    def test_groups_given_by_the_user_are_used(self):
        out, text = self.demo("own_groups", groups={"all": (0.0, 30.0, 5)})
        self.assertNotIn("not the Big pieces reference", text)
        self.assertTrue(os.path.exists(os.path.join(out, "group_counts.csv")))
        self.assertTrue(os.path.exists(os.path.join(out, "threshold_sweep.csv")))
        self.assertIn("found 5", text)

    def test_big_pieces_groups_are_used_when_the_content_says_so(self):
        with mock.patch("suctionpeaks.demo.is_big_pieces", return_value=True):
            out, text = self.demo("as_big_pieces")
        self.assertNotIn("not the Big pieces reference", text)
        with open(os.path.join(out, "group_counts.csv")) as f:
            self.assertEqual([ln.split(",")[0] for ln in f.read().split()][1:], ["middle", "high", "low", "zero", "water"])


if __name__ == "__main__":
    unittest.main()
