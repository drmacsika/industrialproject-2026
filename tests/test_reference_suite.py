"""Automated tests. Run from the project folder:  python -m unittest discover -s tests -v

Most tests use a small synthetic recording with known peaks, so they need no data files.
Set SUCTIONPEAKS_REFERENCE to the Big pieces CSV to also run the real-data check
(15 / 15 / 15 / 0 / 0 peaks per group)."""
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from suctionpeaks import calibrate
from suctionpeaks.detect import Params
from suctionpeaks.io import FS, convert_csv, open_binary
from suctionpeaks.pipeline import analyze

PEAK_TIMES = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0, 49.3]  # the last one sits 0.3 s after the plateau
PEAK_HEIGHTS = [150, 300, 600, 900, 1200, 200, 400, 800, 1000, 250, 500]
PLATEAU = (46.0, 49.0)  # seconds, +200 counts on both channels, with flicker


def make_recording(path: str, seconds: int = 60, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    n = seconds * FS
    t = np.arange(n) / FS
    a1 = 505 + rng.normal(0, 3, n)
    a2 = 675 + rng.normal(0, 3, n)
    for tp, h in zip(PEAK_TIMES, PEAK_HEIGHTS):
        sigma = 0.0025  # about 6 ms wide at half height
        g2 = h * np.exp(-0.5 * ((t - tp) / sigma) ** 2)
        g1 = 0.35 * h * np.exp(-0.5 * ((t - tp - 0.004) / sigma) ** 2)  # adc1 smaller and 4 ms later
        a2 += g2
        a1 += g1
    m = (t >= PLATEAU[0]) & (t < PLATEAU[1])
    a2[m] += 200 + rng.normal(0, 40, m.sum())  # a flickering plateau would otherwise produce many false peaks
    a1[m] += 70 + rng.normal(0, 14, m.sum())
    arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
    with open(path, "w", newline="") as f:
        f.write("adc1,adc2\r\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",", newline="\r\n")


class SyntheticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.csv = os.path.join(cls.tmp.name, "synthetic.csv")
        cls.cache = os.path.join(cls.tmp.name, "cache")
        make_recording(cls.csv)
        cls.res = analyze(cls.csv, Params(threshold=85.0), cls.cache, log=lambda *a: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_conversion_roundtrip(self):
        rec = convert_csv(self.csv, self.cache, log=lambda *a: None)
        self.assertEqual(rec.n, 60 * FS)
        raw = np.loadtxt(self.csv, delimiter=",", skiprows=1, max_rows=1000, dtype=np.int16)
        self.assertTrue(np.array_equal(np.asarray(rec.data[:1000]), raw))
        self.assertEqual(rec.blocks.shape[0], 600)

    def test_cache_is_reused(self):
        messages = []
        convert_csv(self.csv, self.cache, log=messages.append)
        self.assertTrue(any("cache found" in m for m in messages))

    def test_all_real_peaks_found_and_nothing_else(self):
        v = self.res.peaks[self.res.peaks["valid"]]
        self.assertEqual(len(v), len(PEAK_TIMES))
        for tp, found in zip(PEAK_TIMES, np.sort(v["time_s"].to_numpy())):
            self.assertAlmostEqual(tp, found, delta=0.005)

    def test_heights_are_close_to_truth(self):
        v = self.res.peaks[self.res.peaks["valid"]].sort_values("time_s")
        for h, found in zip(PEAK_HEIGHTS, v["height2"]):
            self.assertAlmostEqual(h, found, delta=0.08 * h)

    def test_plateau_is_found_on_both_channels(self):
        pl = self.res.plateaus
        self.assertEqual(sorted(pl["channel"].tolist()), [1, 2])
        for r in pl.itertuples():
            self.assertAlmostEqual(r.start_s, PLATEAU[0], delta=0.3)
            self.assertAlmostEqual(r.end_s, PLATEAU[1], delta=0.3)

    def test_peaks_inside_plateau_are_dropped(self):
        inside = self.res.peaks[(self.res.peaks["time_s"] > PLATEAU[0]) & (self.res.peaks["time_s"] < PLATEAU[1])]
        self.assertGreater(len(inside), 0)  # the flicker is detected...
        self.assertFalse(inside["valid"].any())  # ...and dropped

    def test_channel_cross_check_and_delay(self):
        v = self.res.peaks[self.res.peaks["valid"]]
        self.assertTrue(v["confirmed"].all())
        self.assertAlmostEqual(float(v["delay_ms"].median()), 4.0, delta=0.5)

    def test_narrow_peak_next_to_plateau_is_kept(self):
        v = self.res.peaks[self.res.peaks["valid"]]
        self.assertTrue(((v["time_s"] - 49.3).abs() < 0.01).any())

    def test_segments_with_a_fixed_gap(self):
        from suctionpeaks.detect import segment_table

        sg = segment_table(self.res.peaks, 8.0)
        self.assertEqual(sg["n_peaks"].tolist(), [10, 1])  # 4..40 s, then 49.3 s (gap of more than 8 s)
        self.assertEqual(sg["class"].tolist(), ["", ""])  # no names without calibrated limits

    def test_auto_gap_finds_the_jump(self):
        from suctionpeaks.detect import auto_gap

        group = lambda t0: [t0 + 2.0 * i for i in range(10)]
        times = group(0) + group(80) + group(200)  # gaps inside groups 2 s, between groups 62 and 102 s
        gap = auto_gap(times)
        self.assertAlmostEqual(gap, (62 * 2) ** 0.5, delta=0.01)
        self.assertIsNone(auto_gap([2.0 * i for i in range(20)]))  # evenly spaced: no groups
        # one slightly longer pause inside a group (9.8 s vs 2 s) must not split it
        times = [75.0] + [84.7 + 2.0 * i for i in range(12)] + [208.0 + 2.0 * i for i in range(12)]
        self.assertGreater(auto_gap(times), 9.8)

    def test_named_segments_need_bounds(self):
        from suctionpeaks.detect import segment_table

        sg = segment_table(self.res.peaks, 8.0, bounds=(307.0, 703.0))
        self.assertTrue(set(sg["class"]) <= {"low", "middle", "high"})
        self.assertNotIn("", set(sg["class"]))

    def test_demo_runs_and_writes_figures(self):
        from suctionpeaks.demo import run_demo

        out = os.path.join(self.tmp.name, "demo")
        text = run_demo(self.csv, out, Params(), None, self.cache, {"all": (0.0, 60.0, 11)}, log=lambda *a: None)
        self.assertIn("DETECTED PEAKS PER GROUP", text)
        for name in ("fig1_raw_both_channels.png", "fig3_detected_peaks.png", "fig6_channel_delay.png", "group_counts.csv"):
            self.assertTrue(os.path.exists(os.path.join(out, name)), name)

    def test_sliding_windows(self):
        import pandas as pd

        from suctionpeaks.detect import window_table

        n = 45
        peaks = pd.DataFrame({"time_s": np.arange(n) * 1.0, "height2": np.arange(n) * 10.0 + 100, "valid": True, "confirmed": True})
        w = window_table(peaks, 15, 5)
        self.assertEqual(len(w), 7)  # starts 0, 5, ..., 30
        self.assertTrue((w["n_peaks"] == 15).all())
        self.assertEqual(float(w["t_end"].iloc[-1]), 44.0)  # the last peak is covered
        self.assertTrue(w["median_height"].is_monotonic_increasing)
        self.assertEqual(len(window_table(peaks, 15, 15)), 3)
        w3 = window_table(peaks.iloc[:11], 15, 5)
        self.assertEqual(len(w3), 1)
        self.assertFalse(bool(w3["complete"].iloc[0]))
        self.assertEqual(set(w["class"]), {""})  # no names without bounds

    def test_timing_keys(self):
        for k in ("open_or_convert_s", "detect_and_features_s", "total_s", "recording_seconds_per_second"):
            self.assertIn(k, self.res.timings)

    def test_server(self):
        from fastapi.testclient import TestClient

        from suctionpeaks.server import create_app

        c = TestClient(create_app(self.tmp.name, self.cache))
        self.assertEqual(c.get("/").status_code, 200)
        files = c.get("/api/files").json()
        self.assertEqual([f["name"] for f in files], ["synthetic.csv"])
        o = c.get("/api/open", params={"file": "synthetic.csv"}).json()
        self.assertAlmostEqual(o["duration_s"], 60.0, places=3)
        self.assertEqual(len(o["plateaus"]), 2)
        w = c.get("/api/window", params={"file": "synthetic.csv", "start": 0, "length": 30}).json()
        self.assertEqual(len(w["peaks"]), 7)  # peaks at 4..28 s
        self.assertEqual({p["label"] for p in w["peaks"]}, {"peak"})  # not calibrated: no names
        wn = c.get("/api/window", params={"file": "synthetic.csv", "start": 0, "length": 30, "low_max": 307, "mid_max": 703}).json()
        self.assertEqual({p["label"] for p in wn["peaks"]} - {"high", "middle", "low"}, set())
        w2 = c.get("/api/window", params={"file": "synthetic.csv", "start": 44, "length": 5.2}).json()
        self.assertTrue(all(p["label"] == "not a peak" for p in w2["peaks"]))
        self.assertEqual(c.get("/api/open", params={"file": "../x.csv"}).status_code, 404)


def make_groups_recording(path: str) -> None:
    """Three groups of 6 peaks (heights 200, 600, 1400) separated by long quiet gaps."""
    rng = np.random.default_rng(2)
    n = 120 * FS
    t = np.arange(n) / FS
    a1 = 505 + rng.normal(0, 3, n)
    a2 = 675 + rng.normal(0, 3, n)
    for t0, h in ((5.0, 200), (50.0, 600), (100.0, 1400)):
        for k in range(6):
            tp, sigma = t0 + 3.5 * k, 0.0025
            a2 += h * np.exp(-0.5 * ((t - tp) / sigma) ** 2)
            a1 += 0.35 * h * np.exp(-0.5 * ((t - tp - 0.004) / sigma) ** 2)
    arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
    with open(path, "w", newline="") as f:
        f.write("adc1,adc2\r\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",", newline="\r\n")


class AutoBoundsTests(unittest.TestCase):
    def table(self, medians, counts=None):
        import pandas as pd

        counts = counts or [10] * len(medians)
        return pd.DataFrame({"n_peaks": counts, "median_height": medians})

    def test_three_groups_give_geometric_means(self):
        from suctionpeaks.detect import auto_class_bounds

        lo, hi = auto_class_bounds(self.table([221.0, 804.0, 1390.0]))
        self.assertAlmostEqual(lo, (221.0 * 804.0) ** 0.5, places=6)
        self.assertAlmostEqual(hi, (804.0 * 1390.0) ** 0.5, places=6)

    def test_tiny_groups_are_ignored(self):
        from suctionpeaks.detect import auto_class_bounds

        a = auto_class_bounds(self.table([221.0, 804.0, 1390.0, 99.0], [17, 12, 13, 2]))
        b = auto_class_bounds(self.table([221.0, 804.0, 1390.0]))
        self.assertEqual(a, b)

    def test_strict_rules(self):
        from suctionpeaks.detect import auto_class_bounds

        self.assertIsNone(auto_class_bounds(self.table([300.0, 900.0])))  # two groups
        self.assertIsNone(auto_class_bounds(self.table([300.0, 900.0, 1500.0], [10, 10, 3])))  # one group too small
        self.assertIsNone(auto_class_bounds(self.table([1000.0, 1100.0, 250.0])))  # two medians within 1.4 x: not three levels
        self.assertIsNone(auto_class_bounds(self.table([])))

    def test_four_groups_with_two_high_levels(self):
        from suctionpeaks.detect import auto_class_bounds

        lo, hi = auto_class_bounds(self.table([200.0, 600.0, 1400.0, 1500.0]))
        self.assertAlmostEqual(lo, (200.0 * 600.0) ** 0.5, places=6)
        self.assertAlmostEqual(hi, (600.0 * 1400.0) ** 0.5, places=6)


class AutomaticNamesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.csv = os.path.join(cls.tmp.name, "groups.csv")
        cls.cache = os.path.join(cls.tmp.name, "cache")
        make_groups_recording(cls.csv)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_names_are_worked_out_automatically(self):
        res = analyze(self.csv, Params(threshold=85.0), self.cache, log=lambda *a: None)
        self.assertEqual(res.segments["n_peaks"].tolist(), [6, 6, 6])
        self.assertEqual(res.segments["class"].tolist(), ["low", "middle", "high"])
        self.assertIn("automatic", res.bounds_source)
        lo, hi = res.bounds
        self.assertAlmostEqual(lo, (200 * 600) ** 0.5, delta=15)
        self.assertAlmostEqual(hi, (600 * 1400) ** 0.5, delta=30)
        self.assertEqual(set(res.peaks["klass"]), {"low", "middle", "high"})
        self.assertEqual(set(res.windows["class"]) - {"low", "middle", "high"}, set())
        self.assertEqual(res.summary()["class_limits_source"], res.bounds_source)

    def test_your_own_limits_override(self):
        res = analyze(self.csv, Params(threshold=85.0, class_bounds=(100.0, 300.0)), self.cache, log=lambda *a: None)
        self.assertEqual(res.bounds, (100.0, 300.0))
        self.assertEqual(res.bounds_source, "set by you")
        self.assertEqual(res.segments["class"].tolist(), ["middle", "high", "high"])  # medians 200, 600, 1400

    def test_no_names_with_a_single_group(self):
        res = analyze(os.path.join(self.tmp.name, "groups.csv"), Params(threshold=85.0, segment_gap_s=1000.0), self.cache, log=lambda *a: None)
        self.assertIsNone(res.bounds)
        self.assertIn("none", res.bounds_source)
        self.assertEqual(set(res.peaks["klass"]), {"peak"})

    def test_viewer_shows_the_limits(self):
        from fastapi.testclient import TestClient

        from suctionpeaks.server import create_app

        c = TestClient(create_app(self.tmp.name, self.cache))
        self.assertEqual(c.get("/api/open", params={"file": "groups.csv"}).status_code, 200)
        w = c.get("/api/window", params={"file": "groups.csv", "start": 0, "length": 120}).json()
        labels = {p["label"] for p in w["peaks"]}
        self.assertEqual(labels, {"low", "middle", "high"})
        self.assertIn("automatic", w["bounds_source"])
        self.assertEqual(len(w["bounds"]), 2)
        w2 = c.get("/api/window", params={"file": "groups.csv", "start": 0, "length": 120, "low_max": 100, "mid_max": 300}).json()
        self.assertEqual(w2["bounds_source"], "set by you")


class CalibrationTests(unittest.TestCase):
    def test_last_year_table(self):
        r = calibrate.report()
        self.assertGreater(r["k_ml_per_normalised_area"], 0)
        self.assertLess(r["leave_one_out_rmse_ml"], 0.6)
        self.assertLess(r["leave_one_out_mean_abs_error_ml"], 0.4)


@unittest.skipUnless(os.environ.get("SUCTIONPEAKS_REFERENCE"), "set SUCTIONPEAKS_REFERENCE to the Big pieces CSV")
class ReferenceTests(unittest.TestCase):
    def test_big_pieces_counts(self):
        from suctionpeaks.demo import BIG_PIECES_GROUPS, group_counts

        with tempfile.TemporaryDirectory() as d:
            res = analyze(os.environ["SUCTIONPEAKS_REFERENCE"], Params(), d, log=lambda *a: None)
        gc = group_counts(res.peaks, BIG_PIECES_GROUPS)
        self.assertEqual(gc["found"].tolist(), [15, 15, 15, 0, 0])


if __name__ == "__main__":
    unittest.main()
