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

PEAK_TIMES = [4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0]
PEAK_HEIGHTS = [150, 300, 600, 900, 1200, 200, 400, 800, 1000, 250]
PLATEAU = (46.0, 49.0)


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
    a2[m] += 200 + rng.normal(0, 40, m.sum())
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

    def test_window_table(self):
        w = self.res.windows
        self.assertEqual(int(w["n_peaks"].sum()), len(PEAK_TIMES))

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
        self.assertEqual({p["label"] for p in w["peaks"]}, {"peak"})  # no calibrated limits: peaks get no names
        wn = c.get("/api/window", params={"file": "synthetic.csv", "start": 0, "length": 30, "low_max": 307, "mid_max": 703}).json()
        self.assertEqual({p["label"] for p in wn["peaks"]} - {"high", "middle", "low"}, set())  # limits typed by the user give names
        w2 = c.get("/api/window", params={"file": "synthetic.csv", "start": 44, "length": 5.2}).json()
        self.assertTrue(all(p["label"] == "not a peak" for p in w2["peaks"]))
        self.assertEqual(c.get("/api/open", params={"file": "../x.csv"}).status_code, 404)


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
