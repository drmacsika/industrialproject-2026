"""Tests for suctionpeaks.summary and the plain-language outputs (new file; the existing tests are untouched)."""
import json
import os
import tempfile
import unittest
from html.parser import HTMLParser

import numpy as np
import pandas as pd

from suctionpeaks import summary as M
from suctionpeaks import volume as V


class Statement(unittest.TestCase):
    def test_in_range_statement_says_the_numbers(self):
        t = M.result_statement("tumour amount", "g", 2.02, 0.17, 0.26, (1.0, 3.0),
                               [("a", 141), ("a_resuc", 131)], [("peak heights", 2.2), ("heights and flow speed", 2.3)],
                               "Valid only for the same kind of tumour recorded with the same settings.")
        for phrase in ("RESULT", "Estimated tumour amount: 2.0 g", "Likely between 1.9 and 2.2 g", "typical error of this method: 0.17 g",
                       "largest error in our tests: 0.26 g", "Based on 2 recordings", "(1 to 3 g): yes", "Cross-check", "Valid only"):
            self.assertIn(phrase, t)

    def test_outside_range_is_flagged(self):
        t = M.result_statement("tumour amount", "g", 8.0, 0.17, 0.26, (1.0, 3.0), [("x", 500)], [], "v")
        self.assertIn(": NO.", t)
        self.assertIn("rough guess", t)
        self.assertIn("Based on 1 recording:", t)

    def test_edge_of_range_allows_for_the_typical_error(self):
        inside = M.result_statement("volume", "ml", 0.9, 0.2, 0.3, (1.0, 4.0), [("p", 99)], [], "v")
        self.assertIn("yes", inside)

    def test_plural_of_pass(self):
        t = M.result_statement("volume", "ml", 1.0, 0.1, 0.1, (1.0, 4.0), [("pass 1", 5), ("pass 2", 6), ("pass 3", 7)], [], "v", item="pass")
        self.assertIn("Based on 3 passes", t)
        self.assertNotIn("passs", t)

    def test_number_format(self):
        self.assertEqual(M.fmt(2.0, "g"), "2.0 g")
        self.assertEqual(M.fmt(0.66, "ml"), "0.66 ml")


class Page(unittest.TestCase):
    def test_report_is_self_contained_and_well_formed(self):
        with tempfile.TemporaryDirectory() as d:
            png = os.path.join(d, "f.png")
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            plt.figure(figsize=(2, 2))
            plt.plot([0, 1], [0, 1])
            plt.savefig(png)
            plt.close("all")
            path = os.path.join(d, "report.html")
            M.write_report(path, "Title <b>", "sub", "One sentence.", ["step one", "step two"], "Table", ["a", "b"],
                           [["x & y", "1"]], png, ["limit one"], "careful", "footer", "caption")
            text = open(path, encoding="utf-8").read()

            class P(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.tags = []

                def handle_starttag(self, tag, attrs):
                    self.tags.append(tag)

            p = P()
            p.feed(text)
            for tag in ("h1", "table", "img", "ol", "ul"):
                self.assertIn(tag, p.tags)
            self.assertIn("data:image/png;base64,", text)           # the picture is inside the file
            self.assertIn("Title &lt;b&gt;", text)                   # text is escaped
            self.assertIn("x &amp; y", text)


class LongNames(unittest.TestCase):
    NAME = "1. LONG_suction_HIGH_CONC_4ml_(and_3_times_resuction)"

    def test_long_name_is_cut_with_the_full_name_in_the_title(self):
        text = M._table(["Sample", "x"], [[self.NAME, "1.00"]])
        self.assertIn(f'<td title="{self.NAME}">{self.NAME[:32]}...</td><td>1.00</td>', text)

    def test_short_name_and_exactly_32_characters_are_unchanged(self):
        name = "x" * 32
        self.assertIn(f"<td>{name}</td>", M._table(["Sample"], [[name]]))
        self.assertNotIn("title=", M._table(["Sample"], [[name]]))

    def test_disagree_marker_is_kept_after_the_cut(self):
        text = M._table(["Sample"], [[self.NAME + " *"]])
        self.assertIn(f'<td title="{self.NAME}">{self.NAME[:32]}... *</td>', text)

    def test_title_is_escaped(self):
        name = 'a "quoted" name & more, longer than the limit'
        text = M._table(["Sample"], [[name]])
        self.assertIn('title="a &quot;quoted&quot; name &amp; more, longer than the limit"', text)


class ExtraFigures(unittest.TestCase):
    def test_second_figure_is_embedded_with_its_note(self):
        with tempfile.TemporaryDirectory() as d:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            png = os.path.join(d, "f.png")
            plt.figure(figsize=(2, 2))
            plt.plot([0, 1], [0, 1])
            plt.savefig(png)
            plt.close("all")
            one, two = os.path.join(d, "one.html"), os.path.join(d, "two.html")
            args = (["s"], "T", ["a"], [["1"]], png, ["limit"])
            M.write_report(one, "Title", "sub", "One.", *args)
            M.write_report(two, "Title", "sub", "One.", *args, extra_figures=[("Second", png, "Note under it.")])
            a, b = open(one, encoding="utf-8").read(), open(two, encoding="utf-8").read()
            self.assertEqual(a.count("data:image/png;base64,"), 1)
            self.assertEqual(b.count("data:image/png;base64,"), 2)
            self.assertIn("<h2>Second</h2>", b)
            self.assertIn("Note under it.", b)
            self.assertLess(b.index("<h2>Second</h2>"), b.index("<h2>Limits</h2>"))


class PhantomOutputs(unittest.TestCase):
    def test_volume_command_writes_report_and_plain_result(self):
        rng = np.random.default_rng(8)
        with tempfile.TemporaryDirectory() as d:
            root = os.path.join(d, "results")
            spec = [("2. suction_HIGH_CONC_4ml_(and_2_times_resuction)", 4, 3), ("3. suction_HIGH_CONC_2ml_(and_2_times_resuction)", 2, 3),
                    ("4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", 1, 3), ("5. suction_HIGH_CONC_1ml_and_no_resuction", 1, 1)]
            for name, vol, passes in spec:
                rows, t0 = [], 20.0
                for _ in range(passes):
                    starts = np.sort(rng.uniform(t0, t0 + 150, int(100 * vol)))
                    starts = np.maximum.accumulate(starts + np.arange(len(starts)) * 0.2)
                    for s in starts:
                        rows.append(dict(time_s=s, height2=300.0 * rng.uniform(0.8, 1.2), height1=100.0, width_ms=5.0, area=1500.0,
                                         delay_ms=5.0, confirmed=True, in_plateau=False, valid=True, klass=""))
                    t0 = starts[-1] + 900
                folder = os.path.join(root, name, "t85")
                os.makedirs(folder)
                pd.DataFrame(rows).to_csv(os.path.join(folder, name + "_peaks.csv"), index=False)
                json.dump({"threshold": 85.0}, open(os.path.join(folder, name + "_summary.json"), "w"))
            out = os.path.join(d, "out")
            self.assertEqual(V.main(["--results-dir", root, "--out", out]), 0)
            self.assertTrue(os.path.exists(os.path.join(out, "report.html")))
            cal = json.load(open(os.path.join(out, "volume_calibration.json")))
            self.assertIn("accuracy", cal)
            self.assertIn("volume_range", cal)
            # predict one new recording with 3 passes of 1 ml worth of events
            newp = os.path.join(d, "new_peaks.csv")
            rows = []
            t0 = 20.0
            for _ in range(3):
                for s in np.sort(rng.uniform(t0, t0 + 150, 100)):
                    rows.append(dict(time_s=s, height2=300.0, height1=100.0, width_ms=5.0, area=1500.0, delay_ms=5.0,
                                     confirmed=True, in_plateau=False, valid=True, klass=""))
                t0 += 1000
            pd.DataFrame(rows).sort_values("time_s").to_csv(newp, index=False)
            import contextlib
            import io
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = V.main(["--out", out, "--predict", newp, "--passes", "3"])
            self.assertEqual(rc, 0)
            printed = buf.getvalue()
            self.assertIn("RESULT", printed)
            self.assertIn("Estimated volume:", printed)
            self.assertIn("Based on 3 passes", printed)


if __name__ == "__main__":
    unittest.main()
