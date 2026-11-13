"""tools/score_labels.py on small synthetic marks and peaks tables (no real data needed)."""
import contextlib
import importlib.util
import io
import os
import tempfile
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("score_labels", os.path.join(ROOT, "tools", "score_labels.py"))
SL = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SL)


def detections(groups, valid=True):
    """A peaks table: each group is a list of detection times (s) closer than 50 ms."""
    rows = []
    for k, times in enumerate(groups):
        rows += [dict(time_s=t, height2=300.0, valid=valid, cluster=k if valid else -1) for t in times]
    return pd.DataFrame(rows)


class Score(unittest.TestCase):
    def test_counts_in_one_window(self):
        d = detections([[10.10, 10.12, 10.14], [10.50], [11.00, 11.03], [15.0]])   # 15.0 lies outside [10, 12)
        marks = [10.11, 10.13, 10.56, 11.08, 11.50, 9.0]                          # 9.0 lies outside too
        s = SL.score(marks, d, 10.0, 2.0, (50.0, 100.0))
        self.assertEqual((s["marks"], s["detections"], s["groups"]), (5, 6, 3))
        # 50 ms: group 1 holds 10.11 and 10.13; 10.56 is 60 ms after group 2; 11.08 is 50 ms after group 3
        self.assertEqual(s["by_tolerance"][50.0], (2, 3))
        # 100 ms: 10.56 is now inside group 2 as well
        self.assertEqual(s["by_tolerance"][100.0], (3, 4))

    def test_window_start_is_inside_and_end_is_outside(self):
        d = detections([[10.0], [12.0]])
        s = SL.score([10.0, 12.0], d, 10.0, 2.0, (50.0,))
        self.assertEqual((s["marks"], s["detections"], s["groups"]), (1, 1, 1))

    def test_invalid_detections_do_not_count(self):
        d = pd.concat([detections([[10.5]]), detections([[11.0]], valid=False)])
        self.assertEqual(SL.score([], d, 10.0, 2.0, (50.0,))["detections"], 1)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.labels = os.path.join(self.tmp.name, "rec_labels.csv")
        pd.DataFrame(dict(file=["rec.csv"] * 4, time_s=[10.1, 10.5, 11.0, 11.2],
                          label=["peak", "peak", "not_peak", "peak"])).to_csv(self.labels, index=False)
        self.peaks = os.path.join(self.tmp.name, "rec_peaks.csv")
        detections([[10.1, 10.12], [11.2]]).to_csv(self.peaks, index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_peak_marks_count_and_the_name_comes_from_the_file_column(self):
        self.assertEqual(list(SL.read_marks(self.labels)), [10.1, 10.5, 11.2])
        self.assertEqual(SL.recording_name(self.labels), "rec")

    def test_clusters_are_worked_out_when_the_column_is_missing(self):
        pd.DataFrame(dict(time_s=[10.1, 10.12, 11.2], height2=300.0, valid=True)).to_csv(self.peaks, index=False)
        d = SL.read_detections(self.peaks)
        self.assertEqual(d["cluster"].nunique(), 2)

    def test_command_and_markdown_page(self):
        page = os.path.join(self.tmp.name, "hand_check.md")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = SL.main([self.labels, self.peaks, "--start", "10", "--markdown", page,
                            "--note", "All marks were made by one person."])
        self.assertEqual(code, 0)
        self.assertIn("Tolerance 50 ms", out.getvalue())
        with open(page, encoding="utf-8") as f:
            text = f.read()
        for wanted in ("## Tolerance 50 ms", "## Tolerance 100 ms", "| rec | 10 to 20 s | 3 | 3 | 2 | 2 | 2 |",
                       "## What it shows", "peak groups", "## Caveats", "Only 1 window of 10 seconds was checked",
                       "The tolerances are stated above (50 ms and 100 ms)", "All marks were made by one person.",
                       "This is not a measure of how accurate the program is in general"):
            self.assertIn(wanted, text)

    def test_missing_file_is_a_plain_message(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = SL.main([os.path.join(self.tmp.name, "nope.csv"), self.peaks, "--start", "10"])
        self.assertEqual(code, 2)
        self.assertIn("There is no file", err.getvalue())


if __name__ == "__main__":
    unittest.main()
