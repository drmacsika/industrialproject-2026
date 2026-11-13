"""Tests for suctionpeaks.volume (new module; does not touch the existing tests)."""
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from suctionpeaks import volume as V

REAL_NAMES = [
    ("1. LONG_suction_HIGH_CONC_4ml_(and_3_times_resuction)", "high", 4.0, 4),
    ("2. suction_HIGH_CONC_4ml_(and_2_times_resuction)", "high", 4.0, 3),
    ("3. suction_HIGH_CONC_2ml_(and_2_times_resuction", "high", 2.0, 3),          # the instructors' name lacks the ")"
    ("4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", "high", 1.0, 3),
    ("5. suction_HIGH_CONC_1ml_and_no_resuction", "high", 1.0, 1),
    ("6. suction_MIDDLE_CONC_3ml_(and_no_resuction)", "middle", 3.0, 1),
    ("7. suction_MIDDLE_CONC_2ml_(and_1_times_resuction)", "middle", 2.0, 2),
    ("8. suction_MIDDLE_CONC_1ml_(and_no_resuction)", "middle", 1.0, 1),
    ("9. suction_MIDDLE_CONC_1ml_(and_no_resuction (2))", "middle", 1.0, 1),
]


def make_recording(rng, events_per_pass, passes, burst_s=200.0, pause_s=900.0, height=300.0):
    """Synthetic peaks table. Each event is 1 to 4 detections 6 to 20 ms apart (so raw counts differ from cluster counts)."""
    rows, t0 = [], 20.0
    for _ in range(passes):
        starts = np.sort(rng.uniform(t0, t0 + burst_s, events_per_pass))
        starts = np.maximum.accumulate(starts + np.arange(events_per_pass) * 0.2)      # keep events well apart (>= 0.2 s)
        for s in starts:
            h = height * rng.uniform(0.7, 1.3)
            for j in range(rng.integers(1, 5)):
                rows.append(dict(time_s=s + j * rng.uniform(0.006, 0.02), height2=h * (1.0 if j == 0 else 0.6),
                                 height1=h / 3, width_ms=5.0, area=h * 5, delay_ms=5.0, confirmed=True,
                                 in_plateau=False, valid=True, klass=""))
        t0 = starts[-1] + pause_s
    return pd.DataFrame(rows)


def write_set(folder, spec, rng, per_ml=100):
    """spec: list of (name, volume, passes). Writes <name>_peaks.csv and a _summary.json with threshold 85."""
    for name, vol, passes in spec:
        df = make_recording(rng, int(per_ml * vol), passes)
        df.to_csv(os.path.join(folder, name + "_peaks.csv"), index=False)
        with open(os.path.join(folder, name + "_summary.json"), "w") as f:
            json.dump({"threshold": 85.0}, f)


class NameAndSplit(unittest.TestCase):
    def test_parse_real_names(self):
        for name, conc, vol, passes in REAL_NAMES:
            info = V.parse_name(name + "_peaks")
            self.assertIsNotNone(info, name)
            self.assertEqual((info["conc"], info["volume"], info["passes"]), (conc, vol, passes), name)

    def test_parse_rejects_other_names(self):
        self.assertIsNone(V.parse_name("Big pieces [15-high] [15-middle] [15-low] [15-zero] [water]"))
        self.assertIsNone(V.parse_name("session_1_test_high_conc"))

    def test_split_at_longest_gaps(self):
        t = np.concatenate([np.linspace(10, 60, 50), np.linspace(900, 960, 50), np.linspace(1700, 1760, 50)])
        parts, note = V.split_passes(t, 3)
        self.assertEqual([len(p) for p in parts], [50, 50, 50])
        self.assertEqual(note, "")

    def test_split_warns_when_unclear(self):
        t = np.concatenate([np.linspace(10, 60, 50), np.linspace(100, 160, 50), np.linspace(900, 960, 50)])
        parts, note = V.split_passes(t, 3)                  # gaps 40 s and 740 s against an inner gap of about 1 s: clear
        self.assertEqual(note, "")
        t2 = np.concatenate([np.linspace(10, 60, 50), np.linspace(110, 160, 50), np.linspace(240, 290, 50)])
        parts2, note2 = V.split_passes(t2, 4)               # 4 passes asked but only 3 real bursts: not clear
        self.assertIn("not clear", note2)

    def test_single_pass(self):
        parts, note = V.split_passes(np.array([1.0, 2.0, 3.0]), 1)
        self.assertEqual(len(parts), 1)


class Features(unittest.TestCase):
    def test_clusters_merge_close_detections(self):
        p = pd.DataFrame(dict(time_s=[1.000, 1.010, 1.020, 2.000, 3.000, 3.030], height2=[100, 300, 200, 150, 90, 80],
                              delay_ms=[5, 10, 5, 4, 2, 2], valid=True))
        f = V.pass_features(p, 50.0)
        self.assertEqual(f["n_det"], 6)
        self.assertEqual(f["n_clu"], 3)                                    # {1.000, 1.010, 1.020}, {2.000}, {3.000, 3.030}
        self.assertAlmostEqual(f["sumh_clu"], 300 + 150 + 90)              # tallest detection of each cluster
        self.assertAlmostEqual(f["h_over_delay"], 300 / 10 + 150 / 4 + 90 / 2)

    def test_small_delay_is_floored(self):
        p = pd.DataFrame(dict(time_s=[1.0], height2=[100.0], delay_ms=[0.0], valid=True))
        self.assertAlmostEqual(V.pass_features(p, 50.0)["h_over_delay"], 100.0)


class FitAndCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rng = np.random.default_rng(3)
        spec = [("2. suction_HIGH_CONC_4ml_(and_2_times_resuction)", 4, 3),
                ("3. suction_HIGH_CONC_2ml_(and_2_times_resuction)", 2, 3),
                ("4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", 1, 3),
                ("5. suction_HIGH_CONC_1ml_and_no_resuction", 1, 1),
                ("6. suction_MIDDLE_CONC_3ml_(and_no_resuction)", 3, 1),
                ("8. suction_MIDDLE_CONC_1ml_(and_no_resuction)", 1, 1),
                ("9. suction_MIDDLE_CONC_1ml_(and_no_resuction (2))", 1, 1),
                ("7. suction_MIDDLE_CONC_2ml_(and_1_times_resuction)", 2, 2)]
        write_set(self.tmp.name, spec, self.rng)
        open(os.path.join(self.tmp.name, "Big pieces [15-high]_peaks.csv"), "w").write("time_s\n")   # must be skipped

    def tearDown(self):
        self.tmp.cleanup()

    def test_table_and_estimates(self):
        table, notes, thr = V.build_table([self.tmp.name], 50.0)
        self.assertEqual(thr, [85.0])
        self.assertEqual(len(table), 3 + 3 + 3 + 1 + 1 + 1 + 1 + 2)         # passes of the 8 known-volume files
        high = table[table.conc == "high"]
        # every pass of a file has volume*100 clusters, independent of how many detections each event made
        for r in high.itertuples():
            self.assertEqual(r.n_clu, int(100 * r.volume))
            self.assertGreaterEqual(r.n_det, r.n_clu)
        res, calib, summary = V.evaluate(table)
        row = summary[(summary.conc == "high") & (summary.feature == "n_clu")].iloc[0]
        self.assertAlmostEqual(row.k_per_ml, 100.0, delta=0.5)
        self.assertLess(row.loo_file_rmse, 0.05)
        self.assertLess(row.loo_volume_rmse, 0.05)

    def test_command_writes_outputs_and_predicts(self):
        out = os.path.join(self.tmp.name, "out")
        new = os.path.join(self.tmp.name, "new_peaks.csv")
        make_recording(np.random.default_rng(9), 300, 1).to_csv(new, index=False)     # 3 ml worth of events, one pass
        rc = V.main(["--results-dir", self.tmp.name, "--out", out, "--predict", new, "--passes", "1"])
        self.assertEqual(rc, 0)
        for f in ("volume_estimates.csv", "volume_summary.csv", "volume_calibration.json", "volume_estimate.png"):
            self.assertTrue(os.path.exists(os.path.join(out, f)), f)
        with open(os.path.join(out, "volume_calibration.json")) as f:
            cal = json.load(f)
        est, note = V.estimate_new(new, 1, cal, "high", 50.0)
        self.assertAlmostEqual(est.iloc[0].est_ml_n_clu, 3.0, delta=0.1)
        # predict-only run from the saved calibration
        self.assertEqual(V.main(["--out", out, "--predict", new, "--passes", "1"]), 0)

    def test_nested_results_layout_and_threshold_choice(self):
        """results/<recording>/t85/ and t50/ folders: default picks 85, --threshold 50 picks 50, newest copy wins."""
        root = os.path.join(self.tmp.name, "results")
        rng = np.random.default_rng(4)
        for name, vol, passes in [("2. suction_HIGH_CONC_4ml_(and_2_times_resuction)", 4, 3),
                                  ("4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", 1, 3)]:
            for thr in (85, 50):
                d = os.path.join(root, name, f"t{thr}")
                os.makedirs(d)
                make_recording(rng, int(100 * vol), passes).to_csv(os.path.join(d, name + "_peaks.csv"), index=False)
                with open(os.path.join(d, name + "_summary.json"), "w") as f:
                    json.dump({"threshold": float(thr)}, f)
        tables, notes = V.find_tables([root])
        self.assertEqual({thr for _, thr in tables}, {85.0})
        self.assertTrue(any("several thresholds" in n for n in notes))
        tables50, _ = V.find_tables([root], threshold=50)
        self.assertEqual({thr for _, thr in tables50}, {50.0})
        self.assertEqual(len(tables50), 2)
        table, _, thr = V.build_table([root], 50.0)
        self.assertEqual(thr, [85.0])
        self.assertEqual(len(table), 6)

    def test_no_tables_is_a_clear_failure(self):
        empty = tempfile.mkdtemp()
        self.assertEqual(V.main(["--results-dir", empty, "--out", os.path.join(empty, "o")]), 2)


if __name__ == "__main__":
    unittest.main()


class RetiredCommand(unittest.TestCase):
    """The old volume command is no longer in the README; without its saved calibration it points to run."""

    def test_predict_without_a_saved_calibration_points_to_run(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "results", "volume")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = V.main(["--out", out, "--predict", os.path.join(tmp, "new_peaks.csv")])
            self.assertEqual(rc, 2)
            self.assertFalse(os.path.exists(out))                    # no empty folder is made
        cal = os.path.join(out, "volume_calibration.json")
        self.assertEqual(buf.getvalue().strip(), f'There is no saved calibration at "{cal}"; use python -m '
                                                 'suctionpeaks run, which calibrates and estimates from manifest.csv.')
