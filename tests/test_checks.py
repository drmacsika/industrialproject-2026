"""Tests for suctionpeaks.checks on small synthetic tables (no real data needed)."""
import contextlib
import io
import os
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from suctionpeaks import checks as C
from suctionpeaks.detect import auto_gap
from suctionpeaks.manifest import COLUMNS

CSV = "adc1,adc2\n" + "500,600\n" * 30


def peaks(bursts, per_burst, spacing=0.5, gap=100.0, height=300.0, start=10.0):
    """Valid detections: `bursts` groups of `per_burst` peaks `spacing` s apart (each peak its own cluster).
    `gap` is the pause between bursts; a list gives one pause per break."""
    gaps = gap if isinstance(gap, (list, tuple)) else [gap] * (bursts - 1)
    t, s = [], start
    for b in range(bursts):
        t.extend(s + spacing * np.arange(per_burst))
        if b < bursts - 1:
            s = t[-1] + gaps[b]
    n = len(t)
    return pd.DataFrame(dict(time_s=t, height2=np.full(n, float(height)), delay_ms=np.full(n, 5.0),
                             valid=np.ones(n, bool)))


def row(rid, material="phantom", conc="high", amount=None, unit="ml", passes=1, sample=None, source="instructor table"):
    role = "reference" if material == "reference" else ("estimate" if amount is None else "calibrate")
    return dict(id=rid, path=f"data/{rid}.csv", material=material, concentration=conc,
                amount=float("nan") if amount is None else float(amount), unit=unit, passes=passes,
                sample=sample or rid, source=source, notes="", row=0, full_path=f"/nowhere/{rid}.csv", kind="csv",
                role=role)


def table(*rows):
    return pd.DataFrame(list(rows))


def status(lines, wanted):
    return [x for x in lines if x.status == wanted]


class TablesTest(unittest.TestCase):
    def test_missing_tables(self):
        m = table(row("cal", amount=1), row("est"), row("ref", material="reference", conc="", unit=""),
                  row("ok", amount=1))
        lines = C.check_tables(m, {"ok": peaks(1, 5)}, "results", 85)
        self.assertEqual([(x.status, x.ids) for x in lines],
                         [("FAIL", ("cal",)), ("FAIL", ("est",)), ("WARN", ("ref",))])
        self.assertIn('python -m suctionpeaks analyze "data/cal.csv" --threshold 85', lines[0].text)
        self.assertIn(os.path.join("results", "cal", "t85", "cal_peaks.csv"), lines[0].text)

    def test_all_present(self):
        lines = C.check_tables(table(row("a", amount=1)), {"a": peaks(1, 5)}, "results", 85)
        self.assertEqual([x.status for x in lines], ["OK"])


class PassesTest(unittest.TestCase):
    def check(self, p, declared):
        return C.check_passes(table(row("r", amount=1, passes=declared)), {"r": p})[0]

    def test_clear_split_matches(self):
        x = self.check(peaks(3, 20), 3)
        self.assertEqual(x.status, "OK")
        self.assertIn("3 declared, 3 found; gaps used 100, 100 s; next gap 0.5 s", x.text)

    def test_more_bursts_than_declared(self):
        x = self.check(peaks(3, 20), 2)
        self.assertEqual(x.status, "WARN")
        self.assertIn("3 bursts found but 2 passes declared", x.text)

    def test_fewer_bursts_than_declared(self):
        x = self.check(peaks(2, 20), 3)
        self.assertEqual(x.status, "WARN")
        self.assertIn("2 bursts found but 3 passes declared", x.text)

    def test_split_not_clear(self):
        x = self.check(peaks(3, 20, gap=[100.0, 60.0]), 2)
        self.assertEqual(x.status, "WARN")
        self.assertIn("split is not clear", x.text)
        self.assertIn("gaps used 100 s; next gap 60 s", x.text)

    def test_single_pass(self):
        x = self.check(peaks(1, 30), 1)
        self.assertEqual(x.status, "OK")
        self.assertIn("1 declared, 1 found; no gap used; longest gap 0.5 s; auto_gap: no clear break", x.text)

    def test_bursts_follow_auto_gap(self):
        p = peaks(4, 15, gap=[200.0, 40.0, 90.0])
        t = p["time_s"].to_numpy()
        cut = auto_gap(t)
        self.assertEqual(C.bursts_found(t), (1 + int((np.diff(t) > cut).sum()), cut))
        self.assertEqual(C.bursts_found(t)[0], 4)


class ReplicatesTest(unittest.TestCase):
    def test_three_pass_and_one_pass_are_comparable(self):
        m = table(row("three", amount=2, passes=3), row("one", amount=2, passes=1))
        lines = C.check_replicates(m, {"three": peaks(3, 20), "one": peaks(1, 20)})
        self.assertEqual([x.status for x in lines], ["OK"])
        self.assertIn("three 10.0, one 10.0", lines[0].text)

    def test_outlier_warns(self):
        m = table(row("a", amount=2), row("b", amount=2), row("c", amount=2))
        lines = C.check_replicates(m, {"a": peaks(1, 20), "b": peaks(1, 22), "c": peaks(1, 40)})
        warn = status(lines, "WARN")
        self.assertEqual([x.ids for x in warn], [("c",)])
        self.assertIn("+82 percent from the median 11.0", warn[0].text)

    def test_tolerance_is_a_named_constant(self):
        self.assertEqual(C.REPLICATE_TOLERANCE, 0.30)

    def test_single_recording_not_compared(self):
        lines = C.check_replicates(table(row("a", amount=2)), {"a": peaks(1, 20)})
        self.assertEqual([x.status for x in lines], ["INFO"])


class LevelTest(unittest.TestCase):
    def test_outlier_and_group_comparison(self):
        m = table(row("p1", amount=1), row("p2", amount=1), row("p3", amount=1),
                  row("t1", material="tumour", unit="g", amount=1), row("t2", material="tumour", unit="g", amount=1))
        pk = {"p1": peaks(1, 10, height=240), "p2": peaks(1, 10, height=252), "p3": peaks(1, 10, height=400),
              "t1": peaks(1, 10, height=150), "t2": peaks(1, 10, height=162)}
        lines = C.check_level(m, pk)
        warn = status(lines, "WARN")
        self.assertEqual(len(warn), 1)
        self.assertIn("p3: median peak height 400 against the phantom/high group median 252 (+59 percent", warn[0].text)
        self.assertIn("Others in the group: p1 240, p2 252", warn[0].text)
        info = status(lines, "INFO")
        self.assertEqual(len(info), 1)
        self.assertIn("tumour/high peaks are 38 percent weaker than phantom/high (median peak height 156 against 252)",
                      info[0].text)


class LevelEstimateRowsTest(unittest.TestCase):
    def test_estimate_rows_are_not_in_the_median_and_are_compared_against_it(self):
        m = table(row("p1", amount=1), row("p2", amount=2), row("p3", amount=3), row("e1"), row("e2"))
        pk = {"p1": peaks(1, 10, height=240), "p2": peaks(1, 10, height=252), "p3": peaks(1, 10, height=260),
              "e1": peaks(1, 10, height=500), "e2": peaks(1, 10, height=340)}
        # with the rows to estimate in it, the median would be 260; without them it is 252
        lines = C.check_level(m, pk)
        warn = status(lines, "WARN")
        self.assertEqual([x.ids for x in warn], [("e1",)])
        self.assertEqual(warn[0].text, "e1: median peak height 500 against the phantom/high group median 252 "
                                       "(+98 percent; limit 40 percent). Others in the group: p1 240, p2 252, p3 260")
        ok = [x.text for x in status(lines, "OK")]
        self.assertIn("phantom/high: 3 recordings within 40 percent of the group median peak height 252 (240 to 260)", ok)
        self.assertTrue(any("1 recording(s) to estimate within 40 percent" in x and "e2 340" in x for x in ok), ok)

    def test_a_group_with_only_rows_to_estimate_is_not_compared(self):
        m = table(row("e1", material="tumour", unit="g"))
        lines = C.check_level(m, {"e1": peaks(1, 10, height=150)})
        self.assertEqual([x.status for x in lines], ["INFO"])
        self.assertIn("tumour/high: no recording with a known amount", lines[0].text)


class FitTest(unittest.TestCase):
    @staticmethod
    def group(counts, amounts, material="phantom"):
        m = table(*[row(f"s{i}", material=material, amount=a) for i, a in enumerate(amounts)])
        return m, {f"s{i}": peaks(1, n) for i, n in enumerate(counts)}

    def test_outlier_sample_warns(self):
        m, pk = self.group([20, 40, 60, 120], [1, 2, 3, 4])
        warn = status(C.check_fit(m, pk), "WARN")
        self.assertEqual([x.ids for x in warn], [("s3",)])
        self.assertIn("sample s3", warn[0].text)

    def test_small_error_does_not_warn(self):
        # sample s3 is 2.5 x worse than the others, but its error is only 5 percent of its amount
        m, pk = self.group([200, 400, 600, 840], [10, 20, 30, 40])
        lines = C.check_fit(m, pk)
        self.assertEqual([x.status for x in lines], ["OK"])
        ratio = float(re.search(r", ([\d.]+) x the other", lines[0].text).group(1))
        self.assertGreater(ratio, C.FIT_FACTOR)
        self.assertIn("(s3)", lines[0].text)

    def test_fewer_than_four_samples_skipped(self):
        m, pk = self.group([20, 40, 60], [1, 2, 3])
        lines = C.check_fit(m, pk)
        self.assertEqual([x.status for x in lines], ["INFO"])
        self.assertIn("skipped, only 3 sample(s)", lines[0].text)


class FitTieTest(unittest.TestCase):
    def test_two_samples_tied_for_the_largest_miss_are_both_named(self):
        m, pk = FitTest.group([20, 40, 60, 80], [1, 2, 3, 4])
        by_sample = pd.DataFrame(dict(sample=["s0", "s1", "s2", "s3"], true=[1.0, 2.0, 3.0, 4.0],
                                      loo_n_clu=[1.0, 2.0, 3.3, 3.7]))
        with mock.patch.object(C, "evaluate_material", lambda df: (None, None, None, by_sample)):
            lines = C.check_fit(m, pk)
        self.assertEqual([x.status for x in lines], ["OK"])
        self.assertIn("largest leave-one-sample-out miss 0.30 ml (s2 and s3)", lines[0].text)


class SourcesTest(unittest.TestCase):
    def test_one_line_per_material_and_source(self):
        rows = [row(f"t{i}", material="tumour", unit="g", amount=1, source="file name (unconfirmed)") for i in range(10)]
        rows += [row("p", amount=1, source="instructor table"), row("e", source="none"),
                 row("r", material="reference", conc="", unit="", source="none")]
        lines = C.check_sources(table(*rows))
        warn = status(lines, "WARN")
        self.assertEqual(len(warn), 2)
        self.assertEqual(warn[0].text, "10 tumour rows: facts not confirmed (source: file name (unconfirmed))")
        self.assertEqual(len(warn[0].ids), 10)
        self.assertEqual(warn[1].text, "1 phantom row: facts not confirmed (source: none)")
        self.assertFalse(any("reference" in x.text for x in lines))


class DuplicatesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, data):
        p = os.path.join(self.tmp.name, name)
        with open(p, "w") as f:
            f.write(data)
        return p

    def test_copy_is_reported_link_is_not(self):
        a = self.put("a.csv", CSV)
        b = self.put("b.csv", CSV)
        c = self.put("c.csv", CSV.replace("600", "601"))        # same size, other content
        link = os.path.join(self.tmp.name, "a_link.csv")
        os.symlink("a.csv", link)
        m = table(*[dict(row(i), full_path=p, path=os.path.basename(p))
                    for i, p in (("a", a), ("b", b), ("c", c), ("alink", link))])
        warn = status(C.check_duplicates(m), "WARN")
        self.assertEqual(sorted(x.ids for x in warn), [("a", "b"), ("b", "alink")])
        self.assertFalse(any(set(x.ids) == {"a", "alink"} for x in warn))

    def test_no_duplicates(self):
        m = table(dict(row("a"), full_path=self.put("a.csv", CSV)), dict(row("c"), full_path=self.put("c.csv", "x")))
        self.assertEqual([x.status for x in C.check_duplicates(m)], ["OK"])


class MainTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.results = os.path.join(self.root, "results")
        for rid, text in (("a", CSV), ("b", CSV.replace("500", "501"))):
            p = os.path.join(self.root, "data", rid)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(text)

    def tearDown(self):
        self.tmp.cleanup()

    def write_manifest(self, rows):
        p = os.path.join(self.root, "manifest.csv")
        with open(p, "w") as f:
            f.write(",".join(COLUMNS) + "\n" + "\n".join(rows) + "\n")
        return p

    def write_peaks(self, rid, df):
        d = os.path.join(self.results, rid, "t85")
        os.makedirs(d, exist_ok=True)
        df.to_csv(os.path.join(d, f"{rid}_peaks.csv"), index=False)

    def run_main(self, manifest):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = C.main(["--manifest", manifest, "--results-dir", self.results])
        return code, out.getvalue()

    def test_exit_codes_and_report(self):
        man = self.write_manifest(["a,data/a,phantom,high,1,ml,1,,file name (unconfirmed),",
                                   "b,data/b,reference,,,,1,,none,"])
        self.write_peaks("a", peaks(1, 20))
        code, out = self.run_main(man)
        self.assertEqual(code, 0)                                    # WARN only (b has no table, a unconfirmed)
        self.assertIn("WARN  a tables", out)
        report = os.path.join(self.results, "check_report.txt")
        with open(report) as f:
            text = f.read()
        self.assertIn("0 FAIL", text)
        self.assertIn("1 phantom row: facts not confirmed", text)
        self.assertIn("ids: a", text)

        man = self.write_manifest(["a,data/a,phantom,high,1,ml,1,,x,", "b,data/b,phantom,high,2,ml,1,,x,"])
        code, out = self.run_main(man)
        self.assertEqual(code, 1)                                    # b is to calibrate and has no table
        self.assertIn("FAIL  a tables", out)

    def test_broken_manifest_is_a_fail(self):
        code, out = self.run_main(self.write_manifest(["a,data/missing,phantom,high,1,ml,1,,x,"]))
        self.assertEqual(code, 1)
        self.assertIn("FAIL  manifest", out)


if __name__ == "__main__":
    unittest.main()


class SuctionOrderTest(unittest.TestCase):
    """Check i: first suction against re-suction, information only."""

    @staticmethod
    def with_order(m, orders):
        m = m.copy()
        m["suction_order"] = orders
        return m

    def test_one_info_line_when_both_kinds_exist(self):
        m = self.with_order(table(row("a", amount=1, unit="g"), row("b", amount=2, unit="g"),
                                  row("c", amount=1, unit="g")), ["first", "first", "re-suction"])
        lines = C.check_suction_order(m, {"a": peaks(1, 10), "b": peaks(1, 30), "c": peaks(1, 12)})
        self.assertEqual([(x.status, x.check) for x in lines], [("INFO", "i suction")])
        self.assertEqual(lines[0].text, "phantom/high: mean clusters per pass per g: first suction 12.5 "
                                        "(2 recordings), re-suction 12.0 (1 recordings); information only")

    def test_nothing_when_only_one_kind_or_no_column(self):
        m = table(row("a", amount=1), row("b", amount=2))
        pk = {"a": peaks(1, 10), "b": peaks(1, 20)}
        self.assertEqual(C.check_suction_order(m, pk), [])                       # no column
        self.assertEqual(C.check_suction_order(self.with_order(m, ["first", "first"]), pk), [])
        self.assertEqual(C.check_suction_order(self.with_order(m, ["re-suction", ""]), pk), [])

    def test_rows_to_estimate_are_left_out(self):
        m = self.with_order(table(row("a", amount=1), row("b")), ["first", "re-suction"])
        self.assertEqual(C.check_suction_order(m, {"a": peaks(1, 10), "b": peaks(1, 20)}), [])

    def test_it_is_part_of_the_run_checks_and_never_a_warning(self):
        m = self.with_order(table(row("a", amount=1), row("b", amount=1)), ["first", "re-suction"])
        with mock.patch.object(C, "load_peaks", return_value=({"a": peaks(1, 10), "b": peaks(1, 40)}, {})):
            lines = C.run_checks(m, "results", 85)
        self.assertEqual([x.status for x in lines if x.check == "i suction"], ["INFO"])
