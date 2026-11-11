"""Tests for suctionpeaks.clusters and its use in analyze (new file; the existing tests are untouched)."""
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from suctionpeaks.clusters import add_clusters
from suctionpeaks.detect import Params
from suctionpeaks.pipeline import analyze, format_timings


class ClusterTable(unittest.TestCase):
    def test_close_detections_are_one_cluster_and_the_tallest_is_the_head(self):
        p = pd.DataFrame(dict(time_s=[1.000, 1.010, 1.020, 2.000, 3.000, 3.030, 5.0],
                              height2=[100, 300, 200, 150, 90, 80, 500],
                              valid=[True, True, True, True, True, True, False]))
        c = add_clusters(p, 50.0)
        self.assertEqual(c["cluster"].tolist(), [0, 0, 0, 1, 2, 2, -1])
        self.assertEqual(c["cluster_head"].tolist(), [False, True, False, True, True, False, False])

    def test_empty_and_all_invalid_tables(self):
        self.assertEqual(len(add_clusters(pd.DataFrame())), 0)
        p = pd.DataFrame(dict(time_s=[1.0, 2.0], height2=[1, 2], valid=[False, False]))
        c = add_clusters(p)
        self.assertFalse(c["cluster_head"].any())

    def test_does_not_change_the_input(self):
        p = pd.DataFrame(dict(time_s=[1.0, 1.01], height2=[1, 2], valid=[True, True]))
        add_clusters(p)
        self.assertEqual(list(p.columns), ["time_s", "height2", "valid"])


class InAnalyze(unittest.TestCase):
    def test_analyze_reports_clusters_and_keeps_the_old_numbers(self):
        # two real peaks 40 ms apart on a quiet recording: two detections, one cluster
        from suctionpeaks.io import FS
        rng = np.random.default_rng(5)
        n = 20 * FS
        t = np.arange(n) / FS
        a1 = 505 + rng.normal(0, 3, n)
        a2 = 675 + rng.normal(0, 3, n)
        for tp, h in [(5.000, 400), (5.040, 380), (12.0, 300)]:
            a2 += h * np.exp(-0.5 * ((t - tp) / 0.0025) ** 2)
            a1 += 0.35 * h * np.exp(-0.5 * ((t - tp - 0.004) / 0.0025) ** 2)
        with tempfile.TemporaryDirectory() as d:
            csv = os.path.join(d, "x.csv")
            arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
            with open(csv, "w", newline="") as f:
                f.write("adc1,adc2\r\n")
                np.savetxt(f, arr, fmt="%d", delimiter=",", newline="\r\n")
            res = analyze(csv, Params(threshold=85.0), os.path.join(d, "cache"), log=lambda *a: None)
        s = res.summary()
        self.assertEqual(s["peaks_valid"], 3)                 # the detector still reports every local maximum
        self.assertEqual(s["clusters_valid"], 2)              # ... and the new number merges the two close ones
        self.assertIn("cluster_head", res.peaks.columns)
        v = res.peaks[res.peaks["valid"]]
        self.assertAlmostEqual(s["total_area_clusters"], float(v.loc[v["cluster_head"], "area"].sum()))
        self.assertLess(s["total_area_clusters"], s["total_area_valid"])
        self.assertIn("clusters among the valid peaks", format_timings(res))
        json.dumps(s)                                         # summary must stay JSON serialisable


if __name__ == "__main__":
    unittest.main()
