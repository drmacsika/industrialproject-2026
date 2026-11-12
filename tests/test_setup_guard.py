"""Setup guard (suctionpeaks.setup_guard): the estimate guard, check h and the group-report sentence (synthetic tables).

The synthetic tables of make_table have height1 = height2 / 3 on every detection and a delay of +5 ms, so a group made
with add_group has the channel height ratio 1/3 and a positive delay. A test changes the ratio or the delay of chosen
recordings to make them look as if recorded with another setup.
"""
import math
import os
import unittest

import numpy as np
import pandas as pd

from suctionpeaks import checks as C
from suctionpeaks import run as R
from suctionpeaks import setup_guard as G
from test_checks import row, table
from test_estimate import EstimateProject
from test_samples import make_table

SETUP_WARNING = (r"^  WARNING: this sample's two sensor channels have a different height ratio \(0\.600 for this sample; "
                 r"0\.250 to 0\.417 for the calibration recordings\), so it may have been recorded with a different "
                 r"setup\. The setup is not confirmed\.$")
DELAY_INFO = ("  INFO: The delay direction is opposite to the calibration recordings. This alone does not show a "
              "different setup: the direction has also flipped between earlier sessions.")
HEADLINE = r"^  Estimated tumour amount: \d\.\d g \(NOT RELIABLE: the calibration may not apply\)$"


def detections(ratios, delays=None, height=300.0):
    """Valid detections, one cluster each (1 s apart), with the given adc1/adc2 ratio and delay per cluster."""
    n = len(ratios)
    delays = [5.0] * n if delays is None else delays
    h2 = np.full(n, height)
    return pd.DataFrame(dict(time_s=10.0 + np.arange(n), height2=h2, height1=h2 * np.asarray(ratios, float),
                             delay_ms=np.asarray(delays, float), valid=np.ones(n, bool)))


def with_setup(df, ratio=None, delay=None):
    out = df.copy()
    if ratio is not None:
        out["height1"] = out["height2"] * ratio
    if delay is not None:
        out["delay_ms"] = float(delay)
    return out


# -------------------------------------------------------------------- the functions
class Functions(unittest.TestCase):
    def test_ratio_is_the_median_over_the_cluster_heads(self):
        d = detections([0.2, 0.3, 0.9], delays=[-4.0, -6.0, 8.0])
        # a smaller detection 10 ms after the first one is in the same cluster and is not a head
        extra = pd.DataFrame(dict(time_s=[10.01], height2=[100.0], height1=[90.0], delay_ms=[50.0], valid=[True]))
        ratio, delay = G.recording_setup(pd.concat([d, extra], ignore_index=True))
        self.assertAlmostEqual(ratio, 0.3)
        self.assertAlmostEqual(delay, -4.0)

    def test_heads_with_height2_not_above_zero_are_ignored(self):
        d = detections([0.2, 0.4, 0.5])
        d.loc[2, "height2"] = 0.0
        self.assertAlmostEqual(G.recording_setup(d)[0], 0.3)

    def test_no_usable_head_or_missing_columns_give_nan(self):
        self.assertTrue(all(math.isnan(x) for x in G.recording_setup(detections([]))))
        self.assertTrue(all(math.isnan(x) for x in G.recording_setup(detections([0.2]).drop(columns="height1"))))

    def test_reference_range_and_outside(self):
        self.assertEqual(G.SETUP_MARGIN, 0.25)
        lo, hi = G.reference_range([0.2, 0.18, 0.21])
        self.assertAlmostEqual(lo, 0.18 * 0.75)
        self.assertAlmostEqual(hi, 0.21 * 1.25)
        self.assertFalse(G.outside(0.2, (lo, hi)))
        self.assertFalse(G.outside(lo, (lo, hi)))
        self.assertTrue(G.outside(0.35, (lo, hi)))
        self.assertTrue(G.outside(0.1, (lo, hi)))
        self.assertFalse(G.outside(float("nan"), (lo, hi)))
        self.assertFalse(G.outside(0.35, G.reference_range([])))

    def test_sample_ratio_is_the_mean_of_its_recordings(self):
        self.assertAlmostEqual(G.sample_ratio([0.32, 0.38, float("nan")]), 0.35)

    def test_opposite_to_all(self):
        self.assertTrue(G.opposite_to_all(10.0, [-5.0, -20.0]))
        self.assertFalse(G.opposite_to_all(10.0, [-5.0, 3.0]))
        self.assertFalse(G.opposite_to_all(0.0, [-5.0]))
        self.assertFalse(G.opposite_to_all(10.0, []))


# -------------------------------------------------------------------- the estimate guard
class EstimateGuard(EstimateProject):
    def unknown_setup(self, rid, ratio=None, delay=None, height=200.0, sample="", seed=9):
        self.unknown(rid, height=height, sample=sample, seed=seed)
        folder = os.path.join(self.out, rid, "t85")
        p = os.path.join(folder, f"{rid}_peaks.csv")
        with_setup(pd.read_csv(p), ratio, delay).to_csv(p, index=False)

    def run_one(self, rid, **kw):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown_setup(rid, **kw)
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        return out, self.block(rid).splitlines(), self.estimates().iloc[0]

    def test_a_ratio_inside_the_range_gives_no_flag(self):
        out, lines, est = self.run_one("inside", ratio=0.36)
        text = "\n".join(lines)
        for word in ("WARNING", "NOT RELIABLE", "INFO"):
            self.assertNotIn(word, text)
        self.assertNotIn("(setup differs)", out)
        self.assertFalse(bool(est["setup_differs"]))
        self.assertAlmostEqual(est["setup_ratio"], 0.36, places=4)

    def test_a_ratio_outside_the_range_gives_the_warning_and_the_headline(self):
        out, lines, est = self.run_one("other", ratio=0.6)
        self.assertEqual(lines[1], "RESULT")
        self.assertRegex(lines[2], HEADLINE)
        self.assertRegex(lines[3], SETUP_WARNING)
        self.assertNotIn("percent weaker", "\n".join(lines))
        self.assertRegex(out, r"    other \(tumour/high\): [^\n]*; inside the calibrated range: yes \(setup differs\)\n")
        self.assertTrue(bool(est["setup_differs"]))
        self.assertAlmostEqual(est["setup_range_low"], 0.25, places=3)
        self.assertAlmostEqual(est["setup_range_high"], 1 / 3 * 1.25, places=3)
        with open(os.path.join(self.out, "estimates", "report.html"), encoding="utf-8") as f:
            self.assertIn("other: WARNING: this sample&#x27;s two sensor channels have a different height ratio", f.read())

    def test_both_guards_give_one_headline_and_two_warnings(self):
        out, lines, est = self.run_one("both", ratio=0.6, height=80.0)
        self.assertRegex(lines[2], HEADLINE)
        self.assertEqual(sum("NOT RELIABLE" in x for x in lines), 1)
        self.assertRegex(lines[3], r"^  WARNING: this sample's peaks are \d+ percent weaker than the calibration samples")
        self.assertRegex(lines[4], SETUP_WARNING)
        self.assertEqual(sum(x.startswith("  WARNING:") for x in lines), 2)
        self.assertRegex(out, r"    both \(tumour/high\): [^\n]* \(level differs\) \(setup differs\)\n")
        self.assertTrue(bool(est["level_differs"]) and bool(est["setup_differs"]))

    def test_an_opposite_delay_adds_only_the_info_line(self):
        out, lines, est = self.run_one("flipped", delay=-5.0)
        self.assertIn(DELAY_INFO, lines)
        self.assertEqual(lines[3], DELAY_INFO)
        self.assertNotIn("NOT RELIABLE", lines[2])
        self.assertNotIn("WARNING", "\n".join(lines))
        self.assertNotIn("(setup differs)", out)
        self.assertFalse(bool(est["setup_differs"]))

    def test_the_info_line_follows_the_setup_warning(self):
        out, lines, est = self.run_one("away", ratio=0.6, delay=-5.0)
        self.assertRegex(lines[3], SETUP_WARNING)
        self.assertEqual(lines[4], DELAY_INFO)

    def test_the_csv_gets_the_setup_columns_after_the_existing_ones(self):
        out, lines, est = self.run_one("cols", ratio=0.6)
        self.assertEqual(list(self.estimates().columns)[-4:],
                         ["setup_ratio", "setup_range_low", "setup_range_high", "setup_differs"])
        self.assertEqual(list(self.estimates().columns)[:14],
                         ["sample", "group", "recordings", "unit", "estimate_clusters", "estimate_heights",
                          "estimate_heights_delay", "typical_error", "largest_error", "inside_range", "level_ratio",
                          "level_differs", "facts_unconfirmed", "known_amount"])

    def test_the_sample_ratio_is_the_mean_of_its_recordings(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown_setup("u_1", ratio=0.30, sample="unk", seed=11)
        self.unknown_setup("u_2", ratio=0.60, sample="unk", seed=12)
        self.write_manifest()
        self.run_cmd()
        est = self.estimates().iloc[0]
        self.assertAlmostEqual(est["setup_ratio"], 0.45, places=4)
        self.assertTrue(bool(est["setup_differs"]))


# -------------------------------------------------------------------- check h
class CheckH(unittest.TestCase):
    def test_leave_one_out_warns_the_odd_recording_and_lists_the_others(self):
        m = table(row("p1", amount=1), row("p2", amount=2), row("p3", amount=3), row("p4", amount=4))
        pk = {"p1": detections([0.20] * 5), "p2": detections([0.21] * 5), "p3": detections([0.19] * 5),
              "p4": detections([0.30] * 5)}
        lines = C.check_setup(m, pk)
        warn = [x for x in lines if x.status == "WARN"]
        self.assertEqual([x.ids for x in warn], [("p4",)])
        self.assertEqual(warn[0].text, "p4: channel height ratio 0.300 outside the range 0.143 to 0.263 of the other "
                                       "phantom/high calibration recordings (margin 25 percent; others: p1 0.200, "
                                       "p2 0.210, p3 0.190)")
        self.assertEqual([x.check for x in lines], ["h setup"] * len(lines))

    def test_with_the_odd_recording_in_the_range_all_are_ok(self):
        m = table(row("p1", amount=1), row("p2", amount=2), row("p3", amount=3))
        pk = {"p1": detections([0.20] * 5), "p2": detections([0.21] * 5), "p3": detections([0.24] * 5)}
        lines = C.check_setup(m, pk)
        self.assertEqual([x.status for x in lines], ["OK"])
        self.assertIn("phantom/high: 3 calibration recordings, each inside the range of the others", lines[0].text)

    def test_a_group_of_two_is_skipped_with_an_info_note(self):
        m = table(row("p1", amount=1), row("p2", amount=2), row("e1"))
        pk = {"p1": detections([0.20] * 5), "p2": detections([0.80] * 5), "e1": detections([0.9] * 5)}
        lines = C.check_setup(m, pk)
        self.assertEqual([x.status for x in lines], ["INFO"])
        self.assertEqual(lines[0].text, "phantom/high: skipped, only 2 calibration recording(s) with a channel height "
                                        "ratio (at least 3 are needed)")

    def test_estimate_rows_are_compared_and_not_part_of_the_range(self):
        m = table(row("p1", amount=1), row("p2", amount=2), row("p3", amount=3), row("e1"), row("e2"))
        pk = {"p1": detections([0.20] * 5), "p2": detections([0.21] * 5), "p3": detections([0.19] * 5),
              "e1": detections([0.35] * 5), "e2": detections([0.20] * 5)}
        lines = C.check_setup(m, pk)
        warn = [x for x in lines if x.status == "WARN"]
        self.assertEqual([x.ids for x in warn], [("e1",)])          # e1 is not in the range of p1 to p3 (and p1 to p3
        self.assertIn("e1 (to estimate): channel height ratio 0.350 outside the range 0.143 to 0.263", warn[0].text)
        ok = [x.text for x in lines if x.status == "OK"]               # are not judged against e1)
        self.assertIn("phantom/high: 3 calibration recordings, each inside the range of the others (channel height "
                      "ratios 0.190 to 0.210)", ok)
        self.assertTrue(any("1 recording(s) to estimate inside the range" in x and "e2 0.200" in x for x in ok), ok)

    def test_one_info_line_per_pair_of_groups_with_the_same_concentration(self):
        m = table(*[row(f"p{i}", amount=i) for i in (1, 2, 3)],
                  *[row(f"t{i}", material="tumour", unit="g", amount=i) for i in (1, 2, 3)],
                  *[row(f"m{i}", conc="middle", amount=i) for i in (1, 2, 3)])
        pk = {**{f"p{i}": detections([0.19] * 5, [-15.0] * 5) for i in (1, 2, 3)},
              **{f"t{i}": detections([0.35] * 5, [12.0] * 5) for i in (1, 2, 3)},
              **{f"m{i}": detections([0.19] * 5, [-15.0] * 5) for i in (1, 2, 3)}}
        info = [x.text for x in C.check_setup(m, pk) if x.status == "INFO"]
        self.assertEqual(info, ["tumour/high channel ratio 0.35 against 0.19 for phantom/high; delay direction opposite"])
        pk.update({f"t{i}": detections([0.35] * 5, [-12.0] * 5) for i in (1, 2, 3)})
        info = [x.text for x in C.check_setup(m, pk) if x.status == "INFO"]
        self.assertEqual(info, ["tumour/high channel ratio 0.35 against 0.19 for phantom/high; delay direction the same"])

    def test_part_of_run_checks(self):
        self.assertIn("check_setup(m, peaks)", open(C.__file__, encoding="utf-8").read())

    def test_tables_without_height1_do_not_break_the_checks(self):
        m = table(row("p1", amount=1), row("p2", amount=2), row("p3", amount=3))
        pk = {i: detections([0.2] * 5).drop(columns="height1") for i in ("p1", "p2", "p3")}
        self.assertEqual([x.status for x in C.check_setup(m, pk)], ["INFO"])


# -------------------------------------------------------------------- the group report sentence
SENTENCE = ("These recordings also differ from the phantom recordings in the channel height ratio (0.60 against 0.33)"
            "{}, so part of the difference may come from the setup, which is not confirmed.")


class ReportSentence(EstimateProject):
    def groups(self, ratio, delay=None):
        self.add_group("phantom", "high", "ml", [1, 2, 4], 110, seed=2)
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        for k in range(3):
            p = os.path.join(self.out, f"tumour_high_{k}_0", "t85", f"tumour_high_{k}_0_peaks.csv")
            with_setup(pd.read_csv(p), ratio, delay).to_csv(p, index=False)
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        return self.report("tumour_high"), self.report("phantom_high")

    def test_the_sentence_without_the_delay_clause(self):
        tumour, phantom = self.groups(0.6)
        self.assertIn("phantom/high recordings read these tumour/high samples", tumour)
        self.assertIn(SENTENCE.format(""), tumour)
        self.assertNotIn("channel height ratio", phantom)

    def test_the_sentence_with_the_delay_clause(self):
        tumour, phantom = self.groups(0.6, delay=-5.0)
        self.assertIn(SENTENCE.format(" and the delay direction"), tumour)
        self.assertNotIn("channel height ratio", phantom)

    def test_no_sentence_when_the_ratio_is_inside_the_phantom_range(self):
        tumour, _ = self.groups(None, delay=-5.0)
        self.assertIn("phantom/high recordings read these tumour/high samples", tumour)
        self.assertNotIn("channel height ratio", tumour)

    def test_setup_sentence_for(self):
        self.assertEqual(R.setup_sentence_for([(0.6, 5.0)] * 3, [(1 / 3, 5.0)] * 3), SENTENCE.format(""))
        self.assertEqual(R.setup_sentence_for([(0.6, -5.0)] * 3, [(1 / 3, 5.0)] * 3),
                         SENTENCE.format(" and the delay direction"))
        self.assertEqual(R.setup_sentence_for([(0.35, -5.0)] * 3, [(1 / 3, 5.0)] * 3), "")
        self.assertEqual(R.setup_sentence_for([], [(1 / 3, 5.0)]), "")


if __name__ == "__main__":
    unittest.main()
