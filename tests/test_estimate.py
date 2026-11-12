"""Estimates inside run, the estimate command, and the methods-agree note of the group report (synthetic tables)."""
import json
import os
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from suctionpeaks import cli, manifest, volume
from suctionpeaks import estimate as E
from suctionpeaks import run as R
from test_run import Project, capture, no_names
from test_samples import make_table

UNCONFIRMED = "file name (unconfirmed)"


class EstimateProject(Project):
    def unknown(self, rid, material="tumour", conc="high", events=120, height=200.0, passes=1, sample="", seed=9,
                amount="", unit="g", source="lab sheet"):
        """A recording to estimate (blank amount) with seeded results: `events` clusters in each pass."""
        rel = f"rec/{rid}.csv"
        self.tiny(rel, seed)
        rng = np.random.default_rng(seed)
        parts = []
        for p in range(passes):
            t = make_table(rng, events, height=height)
            t["time_s"] += p * 1000.0
            parts.append(t)
        self.seed_results(rid, rel, pd.concat(parts, ignore_index=True))
        self.row(rid, rel, material, conc, amount, unit, passes, sample or rid, source)

    def estimates(self):
        return pd.read_csv(os.path.join(self.out, "estimates", "estimates.csv"), dtype={"sample": str})

    def block(self, sample):
        with open(os.path.join(self.out, "estimates", E.safe_name(sample) + ".txt"), encoding="utf-8") as f:
            return f.read()

    def estimate_cmd(self, *ids, manifest_path=None):
        return capture(E.main, [*ids, "--manifest", manifest_path or self.manifest, "--out", self.out,
                                "--cache-dir", self.cache])


# -------------------------------------------------------------------- estimates inside run
class InsideRun(EstimateProject):
    def test_the_group_is_the_same_material_and_concentration(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.add_group("tumour", "middle", "g", [1, 2, 3], 30, seed=2)
        self.add_group("phantom", "middle", "ml", [1, 2, 3], 110, seed=3, )
        self.unknown("new", "tumour", "middle", events=60)
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        est = self.estimates()
        self.assertEqual(list(est["group"]), ["tumour/middle"])
        k = self.calibration("tumour_middle")["calibration"]["n_clu"]["k_per_unit"]
        self.assertAlmostEqual(est["estimate_clusters"].iloc[0], 60 / k, places=3)
        self.assertIn("  Estimated:\n    new (tumour/middle): ", out)

    def test_no_calibrated_group_gives_the_plain_reason_and_no_estimate(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("lump", "tumour", "middle")
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)                                   # estimates never change the exit code
        reason = "no calibration for tumour/middle; calibrated groups: tumour/high"
        self.assertIn(f"lump: no estimate: {reason}", out)
        self.assertIn(f"  Not estimated:\n    lump: {reason}\n", out)
        self.assertNotIn("RESULT", out)
        self.assertFalse(os.path.exists(os.path.join(self.out, "estimates")))

    def test_a_group_that_is_not_calibrated_says_why(self):
        self.add_group("tumour", "high", "g", [2, 2], 60, seed=1)        # one amount only
        self.unknown("lump", "tumour", "high")
        self.write_manifest()
        _, out, _ = self.run_cmd()
        self.assertIn("lump: no calibration for tumour/high (only one amount (2 g); at least 2 different amounts are "
                      "needed); calibrated groups: none", out)

    def test_weak_peaks_give_the_level_warning(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("weak", events=120, height=80.0)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        lines = self.block("weak").splitlines()
        self.assertEqual(lines[1], "RESULT")
        self.assertRegex(lines[2], r"^  Estimated tumour amount: \d\.\d g \(NOT RELIABLE: the calibration may not apply\)$")
        self.assertRegex(lines[3], r"^  WARNING: this sample's peaks are \d+ percent weaker than the calibration "
                                   r"samples, so the calibration may not apply\.$")
        self.assertRegex(out, r"    weak \(tumour/high\): .* \(level differs\)\n")
        est = self.estimates()
        self.assertTrue(bool(est["level_differs"].iloc[0]))
        self.assertTrue(0.3 < est["level_ratio"].iloc[0] < 0.5, est["level_ratio"].iloc[0])
        with open(os.path.join(self.out, "estimates", "report.html"), encoding="utf-8") as f:
            self.assertIn("weak: WARNING: this sample&#x27;s peaks are", f.read())

    def test_strong_peaks_say_stronger(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("strong", events=120, height=500.0)
        self.write_manifest()
        self.run_cmd()
        self.assertIn("percent stronger than the calibration samples", self.block("strong"))

    def test_normal_peaks_have_no_warning(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("normal", events=120, height=200.0)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        text = self.block("normal")
        for word in ("WARNING", "NOT RELIABLE"):
            self.assertNotIn(word, text)
        self.assertNotIn("(level differs)", out)
        self.assertFalse(bool(self.estimates()["level_differs"].iloc[0]))

    def test_outside_the_calibrated_range(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("big", events=480)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        self.assertIn("Inside the range we calibrated (1 to 3 g): NO.", self.block("big"))
        self.assertIn("so treat this as a rough guess, not a measurement.", self.block("big"))
        self.assertRegex(out, r"big \(tumour/high\): .*; inside the calibrated range: NO")
        self.assertFalse(bool(self.estimates()["inside_range"].iloc[0]))

    def test_unconfirmed_calibration_facts_add_a_line_and_a_suffix(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source=UNCONFIRMED)
        self.unknown("new")
        self.write_manifest()
        _, out, _ = self.run_cmd()
        self.assertIn(f"  The facts of the tumour/high calibration are not confirmed (source: {UNCONFIRMED}).\n",
                      self.block("new"))
        self.assertRegex(out, r"    new \(tumour/high\): [^\n]*; inside the calibrated range: yes \(facts unconfirmed\)\n")
        self.assertTrue(bool(self.estimates()["facts_unconfirmed"].iloc[0]))

    def test_both_suffixes_together(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source=UNCONFIRMED)
        self.unknown("weak", height=80.0)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        self.assertRegex(out, r"    weak \(tumour/high\): [^\n]* \(level differs\) \(facts unconfirmed\)\n")

    def test_confirmed_facts_have_no_unconfirmed_line(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source="weighed on the lab scale")
        self.unknown("new")
        self.write_manifest()
        _, out, _ = self.run_cmd()
        self.assertNotIn("not confirmed", self.block("new"))
        self.assertNotIn("(facts unconfirmed)", out)

    def test_mean_over_recordings_with_passes_from_the_manifest(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("u_1", events=120, passes=2, sample="unk", seed=11)     # 2 passes of 120 clusters each
        self.unknown("u_2", events=60, passes=1, sample="unk", seed=12)      # 1 pass of 60 clusters
        self.write_manifest()
        with mock.patch.object(volume, "parse_name", no_names), mock.patch.object(manifest, "parse_name", no_names):
            code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        cal = self.calibration("tumour_high")
        k = cal["calibration"]["n_clu"]["k_per_unit"]
        est = self.estimates()
        self.assertEqual(list(est["sample"]), ["unk"])
        self.assertAlmostEqual(est["estimate_clusters"].iloc[0], (120 / k + 60 / k) / 2, places=3)   # not (2+2+1)/3
        self.assertAlmostEqual(est["typical_error"].iloc[0],
                               cal["accuracy"]["n_clu"]["loo_sample_rmse_per_sample"], places=3)
        self.assertIn("Based on 2 recordings: u_1 (240 peak clusters), u_2 (60 peak clusters).", self.block("unk"))

    def test_a_single_pass_uses_the_error_of_one_recording(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, recordings_per_sample=2, seed=1)
        self.unknown("one")
        self.write_manifest()
        self.run_cmd()
        acc = self.calibration("tumour_high")["accuracy"]["n_clu"]
        self.assertAlmostEqual(self.estimates()["typical_error"].iloc[0], acc["loo_sample_rmse_per_recording"],
                               places=3)

    def test_files(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("a", sample="new/one")
        self.write_manifest()
        _, out, _ = self.run_cmd()
        folder = os.path.join(self.out, "estimates")
        self.assertEqual(sorted(os.listdir(folder)), ["estimate.png", "estimates.csv", "new_one.txt", "report.html"])
        self.assertIn(self.block("new/one").strip(), out)
        with open(os.path.join(folder, "report.html"), encoding="utf-8") as f:
            html = f.read()
        for text in ("Estimates on the calibration line", "new/one (tumour/high): estimated", "data:image/png;base64"):
            self.assertIn(text, html)
        self.assertEqual(list(self.estimates().columns),
                         ["sample", "group", "recordings", "unit", "estimate_clusters", "estimate_heights",
                          "estimate_heights_delay", "typical_error", "largest_error", "inside_range", "level_ratio",
                          "level_differs", "facts_unconfirmed", "known_amount", "setup_ratio", "setup_range_low",
                          "setup_range_high", "setup_differs"])
        self.assertIn(f'"{os.path.join(folder, "report.html")}"', out)

    def test_calibration_numbers_do_not_change_with_estimate_rows(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.write_manifest()
        self.run_cmd()
        before = {f: open(os.path.join(self.out, "calibration", "tumour_high", f)).read()
                  for f in ("estimates.csv", "by_sample.csv", "summary.csv")}
        self.unknown("new")
        self.write_manifest()
        self.run_cmd()
        for f, text in before.items():
            self.assertEqual(open(os.path.join(self.out, "calibration", "tumour_high", f)).read(), text, f)


# -------------------------------------------------------------------- the estimate command
class Command(EstimateProject):
    def test_a_whole_sample_is_estimated_with_the_saved_calibration(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("u_1", sample="unk", seed=11)
        self.unknown("u_2", sample="unk", seed=12)
        self.write_manifest()
        self.run_cmd()
        from_run = self.block("unk")
        code, out, _ = self.estimate_cmd("U_1")
        self.assertEqual(code, 0, out)
        self.assertIn("Note: an estimate is made for a whole sample, so it also uses u_2 (same sample).", out)
        self.assertIn("tumour/high: using the saved calibration", out)
        self.assertIn(from_run.strip(), out)
        self.assertEqual(self.block("unk"), from_run)

    def test_the_calibration_is_calculated_when_missing(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("new")
        self.write_manifest()
        code, out, _ = self.estimate_cmd("new")
        self.assertEqual(code, 0, out)
        self.assertIn("tumour/high: no saved calibration that matches the manifest, so it is calculated again", out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "calibration", "tumour_high", "calibration.json")))
        self.assertIn("RESULT", out)

    def test_the_calibration_is_calculated_again_when_the_manifest_changed(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("new")
        self.write_manifest()
        self.run_cmd()
        for r in self.rows:
            if r["amount"] == "3":
                r["amount"] = "4"
        self.write_manifest()
        _, out, _ = self.estimate_cmd("new")
        self.assertIn("calculated again", out)
        self.assertEqual(self.calibration("tumour_high")["amount_max"], 4.0)

    def test_a_known_amount_shows_the_difference_and_the_leave_out_estimate(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.write_manifest()
        self.run_cmd()
        code, out, _ = self.estimate_cmd("tumour_high_2_0")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"  known amount 3 g; estimate \d\.\d g; difference [+-]\d\.\d\d g\n")
        by = pd.read_csv(os.path.join(self.out, "calibration", "tumour_high", "by_sample.csv"))
        loo = float(by.loc[by["sample"] == "tumour_high_s2", "loo_n_clu"].iloc[0])
        self.assertIn("This sample is part of the calibration, so the difference above is smaller than for a new "
                      f"sample. Its leave-one-sample-out estimate is {loo:.1f} g", out)
        self.assertEqual(self.estimates()["known_amount"].iloc[0], 3.0)

    def test_no_group_exits_with_1(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("gel_1", material="gel", conc="high")
        self.write_manifest()
        code, out, _ = self.estimate_cmd("gel_1")
        self.assertEqual(code, 1)
        self.assertIn("gel_1: no estimate: no calibration for gel/high; calibrated groups: tumour/high", out)

    def test_unknown_id(self):
        self.add_group("tumour", "high", "g", [1, 2], 60, seed=1)
        self.write_manifest()
        code, _, err = self.estimate_cmd("nothing")
        self.assertEqual(code, 2)
        self.assertIn('Unknown id(s): "nothing"', err)

    def test_reachable_from_the_main_command(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("new")
        self.write_manifest()
        code, out, _ = capture(cli.main, ["estimate", "new", "--manifest", self.manifest, "--out", self.out,
                                          "--cache-dir", self.cache])
        self.assertEqual(code, 0, out)
        self.assertIn("RESULT", out)


# -------------------------------------------------------------------- methods-agree note
class MethodsAgree(EstimateProject):
    def scale_heights(self, rid, factor):
        p = os.path.join(self.out, rid, "t85", f"{rid}_peaks.csv")
        t = pd.read_csv(p)
        t["height2"] *= factor
        t.to_csv(p, index=False)

    def test_a_sample_whose_cross_checks_disagree_is_marked(self):
        # nine samples, so that one sample with twice the peak heights hardly moves the other samples' height lines
        # (they stay within 11 percent); its own heights estimate is twice the amount
        self.add_group("tumour", "high", "g", [1, 2, 3] * 3, 60, seed=1)
        self.scale_heights("tumour_high_1_0", 2.0)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        folder = os.path.join(self.out, "calibration", "tumour_high")
        html = self.report("tumour_high")
        self.assertIn("<td>tumour_high_s1 *</td>", html)
        self.assertIn("* The three methods disagree for: tumour_high_s1.", html)
        self.assertNotIn("<td>tumour_high_s0 *</td>", html)
        self.assertIn("Note: The three methods disagree for: tumour_high_s1.", out)
        files = {f: open(os.path.join(folder, f), "rb").read()
                 for f in ("estimates.csv", "by_sample.csv", "summary.csv", "calibration.json")}
        with mock.patch.object(R, "methods_disagree", lambda *a: []):
            code, _, _ = self.run_cmd()
        for f, data in files.items():
            self.assertEqual(open(os.path.join(folder, f), "rb").read(), data, f)   # information only
        self.assertNotIn("disagree", self.report("tumour_high"))

    def test_no_note_when_the_methods_agree(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        self.assertNotIn("disagree", self.report("tumour_high"))
        self.assertNotIn(" *</td>", self.report("tumour_high"))
        self.assertNotIn("disagree", out)

    def test_both_limits_must_be_passed(self):
        by = pd.DataFrame(dict(sample=["a", "b", "c", "d"], true=[1.0, 10.0, 1.0, 1.0],
                               loo_n_clu=[1.0, 10.0, 1.0, 1.0],
                               loo_sumh_clu=[1.4, 11.0, 1.1, 1.0],          # a: 0.4 > 0.3 and > 0.15; b: 1.0 < 1.5
                               loo_h_over_delay=[1.0, 10.0, 1.0, 0.8]))      # c: 0.1 < 0.3; d: 0.2 < 0.3
        self.assertEqual(R.methods_disagree(by, 0.1), ["a"])



class Figure(EstimateProject):
    def test_the_picture_is_written_with_short_labels(self):
        long_name = "a sample with a very long name that would run outside the plot"
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown(long_name, events=150, seed=9)
        self.write_manifest()
        self.run_cmd()
        m = manifest.read_manifest(self.manifest, self.cache)
        from suctionpeaks.checks import load_peaks
        peaks, _ = load_peaks(m, self.out, 85)
        cal = E.read_calibration(os.path.join(self.out, "calibration", "tumour_high"))
        done, _ = E.estimate_samples(m, [long_name], peaks, {"tumour/high": cal}, ["tumour/high"])
        path = os.path.join(self.root, "figure.png")
        labels = E.make_estimate_figure(done, path)
        self.assertTrue(os.path.getsize(path) > 1000)
        self.assertEqual(len(labels), 1)
        self.assertLessEqual(len(labels[0]), E.LABEL_MAX)
        self.assertEqual(labels[0], long_name[:E.LABEL_MAX - 3] + "...")
        self.assertIn(long_name, done[0]["block"])                       # the full name stays in the text
        self.assertTrue(os.path.exists(os.path.join(self.out, "estimates", "estimate.png")))   # the run drew it too

    def test_short_label(self):
        self.assertEqual(E.short_label("short"), "short")
        self.assertEqual(E.short_label("x" * E.LABEL_MAX), "x" * E.LABEL_MAX)
        self.assertEqual(len(E.short_label("x" * 100)), E.LABEL_MAX)


if __name__ == "__main__":
    unittest.main()
