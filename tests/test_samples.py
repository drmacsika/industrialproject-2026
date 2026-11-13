"""Tests for suctionpeaks.samples (new file; the existing tests are untouched)."""
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from suctionpeaks import samples as S
from suctionpeaks import volume as V


def make_table(rng, events, height=300.0, burst_s=100.0):
    """Synthetic peaks table: `events` well separated events, each one to four detections 6 to 20 ms apart."""
    starts = np.sort(rng.uniform(20.0, 20.0 + burst_s, events))
    starts = np.maximum.accumulate(starts + np.arange(events) * 0.2)
    rows = []
    for s in starts:
        h = height * rng.uniform(0.8, 1.2)
        for j in range(rng.integers(1, 5)):
            rows.append(dict(time_s=s + j * rng.uniform(0.006, 0.02), height2=h * (1.0 if j == 0 else 0.6), height1=h / 3,
                             width_ms=5.0, area=h * 5, delay_ms=5.0, confirmed=True, in_plateau=False, valid=True, klass=""))
    return pd.DataFrame(rows)


def write_results(root, stem, df, threshold=85):
    d = os.path.join(root, stem, f"t{threshold}")
    os.makedirs(d, exist_ok=True)
    df.to_csv(os.path.join(d, stem + "_peaks.csv"), index=False)
    with open(os.path.join(d, stem + "_summary.json"), "w") as f:
        json.dump({"threshold": float(threshold)}, f)


class Fixture(unittest.TestCase):
    PER_UNIT = 60            # clusters per gram of the synthetic "tumour"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "results")
        rng = np.random.default_rng(11)
        rows = []
        for sample, grams in [("a", 1), ("b", 1), ("c", 1), ("d", 2), ("e", 3)]:
            for kind in ("", "_resuc"):
                stem = f"tum_{sample}{kind}"
                write_results(self.root, stem, make_table(rng, int(self.PER_UNIT * grams), height=200.0))
                rows.append((stem, "tumour", grams, "g", sample))
        self.table = os.path.join(self.tmp.name, "samples.csv")
        pd.DataFrame(rows, columns=["file", "material", "amount", "unit", "sample"]).to_csv(self.table, index=False)

    def tearDown(self):
        self.tmp.cleanup()


class ReadTable(Fixture):
    def test_columns_and_suffixes(self):
        p = os.path.join(self.tmp.name, "t.csv")
        open(p, "w").write("File, Material ,Amount\nx_peaks.csv,tum,1.5\ny.csv,tum,2\n")
        df = S.read_samples(p)
        self.assertEqual(df["file"].tolist(), ["x", "y"])
        self.assertEqual(df["amount"].tolist(), [1.5, 2.0])
        self.assertEqual(df["sample"].tolist(), ["x", "y"])         # default: every file is its own sample
        self.assertEqual(df["passes"].tolist(), [1, 1])

    def test_missing_column_is_a_clear_error(self):
        p = os.path.join(self.tmp.name, "bad.csv")
        open(p, "w").write("file,material\nx,tum\n")
        with self.assertRaises(ValueError) as cm:
            S.read_samples(p)
        self.assertIn("amount", str(cm.exception))

    def test_missing_peaks_table_is_reported(self):
        p = os.path.join(self.tmp.name, "t.csv")
        open(p, "w").write("file,material,amount\nnot_there,tum,1\n")
        with self.assertRaises(FileNotFoundError) as cm:
            S.build_sample_table(S.read_samples(p), [self.root])
        self.assertIn("not_there", str(cm.exception))


class Calibration(Fixture):
    def test_line_and_leave_one_sample_out(self):
        df, notes, thr = S.build_sample_table(S.read_samples(self.table), [self.root], 50.0)
        self.assertEqual(thr, [85.0])
        self.assertEqual(len(df), 10)
        res, calib, summary, by_sample = S.evaluate_material(df)
        self.assertAlmostEqual(calib["n_clu"]["k_per_unit"], self.PER_UNIT, delta=1.0)
        row = summary[summary.feature == "n_clu"].iloc[0]
        self.assertLess(row.loo_sample_rmse_per_sample, 0.05)
        self.assertEqual(by_sample["recordings"].tolist(), [2, 2, 2, 2, 2])       # suction and re-suction of each sample

    def test_both_recordings_of_a_sample_are_left_out_together(self):
        df, _, _ = S.build_sample_table(S.read_samples(self.table), [self.root], 50.0)
        # make sample "e" (3 g) twice as bright; its own estimate must come from a line that never saw either of its files
        df.loc[df["sample"] == "e", "n_clu"] *= 2
        res, calib, summary, by_sample = S.evaluate_material(df)
        x, v, g = res["n_clu"].to_numpy(float), res["volume"].to_numpy(float), res["sample"].to_numpy()
        keep = g != "e"
        expected = x[~keep] / V.fit_slope(x[keep], v[keep])
        np.testing.assert_allclose(res.loc[~keep, "loo_n_clu"].to_numpy(), expected)

    def test_phantom_line_columns(self):
        cal = os.path.join(self.tmp.name, "phantom.json")
        json.dump({"calibration": {"high": {f: {"k_per_ml": 100.0} for f, _ in V.RUNGS}}}, open(cal, "w"))
        df, _, _ = S.build_sample_table(S.read_samples(self.table), [self.root], 50.0)
        df = S.add_phantom_line(df, cal)
        res, _, _, by_sample = S.evaluate_material(df)
        self.assertAlmostEqual(res["phantom_n_clu"].iloc[0], res["n_clu"].iloc[0] / 100.0)
        self.assertIn("phantom_n_clu", by_sample.columns)


class Command(Fixture):
    def test_command_writes_outputs_and_predicts(self):
        out = os.path.join(self.tmp.name, "out")
        rc = V.main(["--samples", self.table, "--results-dir", self.root, "--out", out,
                     "--phantom-calibration", os.path.join(self.tmp.name, "none.json")])
        self.assertEqual(rc, 0)
        for f in ("samples_estimates.csv", "samples_by_sample.csv", "samples_summary.csv", "samples_calibration.json",
                  "samples_estimate.png"):
            self.assertTrue(os.path.exists(os.path.join(out, f)), f)
        # a new 2 g tumour, suction and re-suction recorded separately
        rng = np.random.default_rng(99)
        newroot = os.path.join(self.tmp.name, "new")
        write_results(newroot, "new_1", make_table(rng, 120, height=200.0))
        write_results(newroot, "new_1_resuc", make_table(rng, 120, height=200.0))
        rc = V.main(["--predict", os.path.join(newroot, "new_1", "t85", "new_1_peaks.csv"),
                     "--predict", os.path.join(newroot, "new_1_resuc", "t85", "new_1_resuc_peaks.csv"),
                     "--material", "tumour", "--calibration", os.path.join(out, "samples_calibration.json")])
        self.assertEqual(rc, 0)
        # the plain-language outputs
        self.assertTrue(os.path.exists(os.path.join(out, "report.html")))
        self.assertTrue(os.path.exists(os.path.join(out, "estimate_new_1.txt")))
        txt = open(os.path.join(out, "estimate_new_1.txt")).read()
        self.assertIn("Estimated tumour amount:", txt)
        self.assertIn("Inside the range we calibrated", txt)

    def test_missing_calibration_for_predict(self):
        rc = V.main(["--predict", "x_peaks.csv", "--material", "nothing_here", "--calibration", os.path.join(self.tmp.name, "no.json")])
        self.assertEqual(rc, 2)

    def test_missing_table_is_a_clear_failure(self):
        p = os.path.join(self.tmp.name, "t.csv")
        open(p, "w").write("file,material,amount\nnot_there,tum,1\n")
        self.assertEqual(V.main(["--samples", p, "--results-dir", self.root, "--out", os.path.join(self.tmp.name, "o")]), 2)


class FigureLabels(unittest.TestCase):
    def test_x_label_is_the_amount_and_the_group_stays_in_the_title(self):
        from unittest import mock
        import matplotlib.figure
        seen = {}

        def keep(fig, *a, **k):
            seen.update(x=[ax.get_xlabel() for ax in fig.axes], title=fig._suptitle.get_text())

        res = pd.DataFrame(dict(file=["a", "b"], sample=["a", "b"], volume=[1.0, 2.0]))
        for feat, _ in V.RUNGS:
            res[feat] = [1.0, 2.0]
            res["loo_" + feat] = [1.1, 1.9]
        with mock.patch.object(matplotlib.figure.Figure, "savefig", keep):
            S.make_samples_figure(res, "tumour/high", "g", 50.0, [85.0], "unused.png")
        self.assertEqual(seen["x"], ["true amount, g"])
        self.assertIn("tumour/high", seen["title"])


if __name__ == "__main__":
    unittest.main()


class RetiredCommand(unittest.TestCase):
    def test_predict_without_the_default_calibration_points_to_run(self):
        import contextlib
        import io
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)                                            # the default path is relative: use an empty folder
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = V.main(["--predict", "x_peaks.csv", "--material", "tumour"])
                made = os.listdir(tmp)
            finally:
                os.chdir(here)
        self.assertEqual(rc, 2)
        self.assertEqual(made, [])
        cal = os.path.join("results", "volume_tumour", "samples_calibration.json")
        self.assertEqual(buf.getvalue().strip(), f'There is no saved calibration at "{cal}"; use python -m '
                                                 'suctionpeaks run, which calibrates and estimates from manifest.csv.')
