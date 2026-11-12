"""The run command: manifest -> analyse -> checks -> calibration, with every fact from the manifest."""
import contextlib
import csv
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from suctionpeaks import cli, manifest, volume
from suctionpeaks import run as R
from suctionpeaks.io import source_identity
from test_cli_results import write_recording
from test_samples import make_table

COLUMNS = manifest.COLUMNS
NOTICE = "This command reads facts from file names. Prefer: python -m suctionpeaks run"


def capture(fn, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = fn(*args)
    return code, out.getvalue(), err.getvalue()


def no_names(*_a, **_k):
    raise AssertionError("parse_name was called: a file name was read for facts")


class Project(unittest.TestCase):
    """A temporary project folder: recordings, manifest.csv, out/ and cache/."""

    @classmethod
    def setUpClass(cls):
        cls._shared = tempfile.TemporaryDirectory()
        cls.recording = os.path.join(cls._shared.name, "rec.csv")      # a real recording, analysed by some tests
        write_recording(cls.recording)

    @classmethod
    def tearDownClass(cls):
        cls._shared.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.manifest = os.path.join(self.root, "manifest.csv")
        self.out = os.path.join(self.root, "out")
        self.cache = os.path.join(self.root, "cache")
        self.rows = []

    def tearDown(self):
        self.tmp.cleanup()

    # ---------------------------------------------------------------- building the project
    def tiny(self, rel, seed):
        """A small file that is a recording by content (its peaks tables are written by seed_results)."""
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rng = np.random.default_rng(seed)
        with open(path, "w") as f:
            f.write("adc1,adc2\n")
            for a, b in rng.integers(400, 900, size=(40, 2)):
                f.write(f"{a},{b}\n")
        return path

    def real(self, rel):
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copyfile(self.recording, path)
        return path

    def row(self, rid, rel, material="tumour", conc="high", amount="", unit="g", passes="1", sample="", source="lab sheet",
            notes=""):
        self.rows.append(dict(id=rid, path=rel, material=material, concentration=conc, amount=str(amount), unit=unit,
                              passes=str(passes), sample=sample, source=source, notes=notes))

    def write_manifest(self, rows=None, path=None):
        with open(path or self.manifest, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows if rows is not None else self.rows)

    def seed_results(self, rid, rel, peaks, threshold=85):
        """Results as analyze would leave them, made from this very file (so run finds them up to date)."""
        folder = os.path.join(self.out, rid, f"t{threshold}")
        os.makedirs(folder, exist_ok=True)
        peaks.to_csv(os.path.join(folder, f"{rid}_peaks.csv"), index=False)
        real, size, fingerprint = source_identity(os.path.join(self.root, rel))
        with open(os.path.join(folder, f"{rid}_summary.json"), "w") as f:
            json.dump({"threshold": float(threshold), "source_path": real, "source_size": size,
                       "source_fingerprint": fingerprint}, f)

    def add_group(self, material, conc, unit, amounts, per_unit, source="lab sheet", passes=1, recordings_per_sample=1,
                  seed=0, notes=None, prefix=None):
        """A calibration group with seeded results. amounts: one per sample."""
        rng = np.random.default_rng(seed)
        prefix = prefix or f"{material}_{conc}"
        k = 0
        for s, amount in enumerate(amounts):
            for j in range(recordings_per_sample):
                rid = f"{prefix}_{s}_{j}"
                rel = f"rec/{rid}.csv"
                self.tiny(rel, seed * 1000 + k)
                parts = []
                for p in range(passes):
                    t = make_table(rng, int(per_unit * amount), height=200.0)
                    t["time_s"] += p * 1000.0
                    parts.append(t)
                self.seed_results(rid, rel, pd.concat(parts, ignore_index=True))
                note = notes[k] if notes else ""
                self.row(rid, rel, material, conc, amount, unit, passes, f"{prefix}_s{s}", source, note)
                k += 1

    def run_cmd(self, *extra, manifest_path=None):
        args = ["--manifest", manifest_path or self.manifest, "--out", self.out, "--cache-dir", self.cache, *extra]
        return capture(R.main, args)

    def calibration(self, folder):
        with open(os.path.join(self.out, "calibration", folder, "calibration.json")) as f:
            return json.load(f)

    def report(self, folder):
        with open(os.path.join(self.out, "calibration", folder, "report.html"), encoding="utf-8") as f:
            return f.read()


# -------------------------------------------------------------------- 1. manifest first
class ManifestFirst(Project):
    def test_inconsistent_amount_within_a_sample_stops_with_the_plain_message_and_writes_nothing(self):
        self.tiny("rec/a.csv", 1)
        self.tiny("rec/b.csv", 2)
        self.row("a", "rec/a.csv", amount=1, sample="s1")
        self.row("b", "rec/b.csv", amount=2, sample="s1")
        self.write_manifest()
        code, out, err = self.run_cmd()
        self.assertEqual(code, 2)
        self.assertIn('sample "s1" has different amounts', err)
        self.assertFalse(os.path.exists(self.out))

    def test_no_manifest(self):
        code, _, err = self.run_cmd()
        self.assertEqual(code, 2)
        self.assertIn("No manifest", err)

    def test_unknown_only_id_stops(self):
        self.tiny("rec/a.csv", 1)
        self.row("a", "rec/a.csv")
        self.write_manifest()
        code, _, err = self.run_cmd("--only", "zzz")
        self.assertEqual(code, 2)
        self.assertIn('Unknown id(s) for --only: "zzz"', err)
        self.assertFalse(os.path.exists(self.out))


# -------------------------------------------------------------------- 2. analysis
class Analysis(Project):
    def test_results_are_named_by_id_and_equal_analyze_on_the_same_file(self):
        self.real("rec/some.name with space.csv")
        self.row("alpha", "rec/some.name with space.csv")          # no amount: "to estimate", analysed
        self.write_manifest()
        with mock.patch.object(volume, "parse_name", no_names), mock.patch.object(manifest, "parse_name", no_names):
            code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        folder = os.path.join(self.out, "alpha", "t85")
        for name in ("peaks.csv", "plateaus.csv", "windows_of_15.csv", "segments.csv", "summary.json"):
            self.assertTrue(os.path.exists(os.path.join(folder, f"alpha_{name}")), name)
        with open(os.path.join(folder, "alpha_summary.json")) as f:
            mine = json.load(f)
        other = os.path.join(self.root, "other")
        code, _, _ = capture(cli.main, ["analyze", os.path.join(self.root, "rec/some.name with space.csv"), "--out", other,
                                        "--cache-dir", self.cache])
        self.assertEqual(code, 0)
        with open(os.path.join(other, "some.name with space", "t85", "some.name with space_summary.json")) as f:
            theirs = json.load(f)
        for key in ("peaks_valid", "clusters_valid", "peaks_total", "source_fingerprint", "threshold"):
            self.assertEqual(mine[key], theirs[key], key)
        self.assertIn("1 analysed, 0 up to date", out)

    def test_second_run_is_up_to_date_and_force_analyses_again(self):
        self.real("rec/a.csv")
        self.row("a", "rec/a.csv")
        self.write_manifest()
        self.run_cmd()
        summary = os.path.join(self.out, "a", "t85", "a_summary.json")
        before = os.stat(summary).st_mtime_ns
        code, out, _ = self.run_cmd()
        self.assertEqual(code, 0)
        self.assertIn('"a": up to date', out)
        self.assertIn("0 analysed, 1 up to date", out)
        self.assertEqual(os.stat(summary).st_mtime_ns, before)
        code, out, _ = self.run_cmd("--force")
        self.assertIn("1 analysed, 0 up to date", out)

    def test_changed_content_or_other_threshold_is_not_up_to_date(self):
        path = self.real("rec/a.csv")
        self.row("a", "rec/a.csv")
        self.write_manifest()
        self.run_cmd()
        write_recording(path, seed=7)                                 # same name, other content
        _, out, _ = self.run_cmd()
        self.assertIn("1 analysed, 0 up to date", out)
        _, out, _ = self.run_cmd("--threshold", "50")
        self.assertIn("1 analysed, 0 up to date", out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "a", "t50", "a_summary.json")))

    def test_a_failure_is_reported_and_the_others_continue(self):
        self.real("rec/bad.csv")
        self.real("rec/good.csv")
        self.row("bad", "rec/bad.csv")
        self.row("good", "rec/good.csv")
        self.write_manifest()
        real = cli.write_analysis

        def broken(file, out_dir, stem, *a, **k):
            if stem == "bad":
                raise RuntimeError("broken on purpose")
            return real(file, out_dir, stem, *a, **k)

        with mock.patch.object(cli, "write_analysis", broken):
            code, out, _ = self.run_cmd()
        self.assertNotEqual(code, 0)
        self.assertIn('"bad": FAILED', out)
        self.assertIn("broken on purpose", out)
        self.assertIn("1 analysed, 0 up to date, 0 reference not analysed, 1 failed", out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "good", "t85", "good_summary.json")))

    def test_only_analyses_the_named_rows(self):
        self.real("rec/a.csv")
        self.real("rec/b.csv")
        self.row("a", "rec/a.csv")
        self.row("b", "rec/b.csv")
        self.write_manifest()
        _, out, _ = self.run_cmd("--only", "A")                     # case does not matter
        self.assertIn("1 analysed", out)
        self.assertIn("1 not selected (--only)", out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "a", "t85")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "b")))

    def test_reference_rows_are_skipped_unless_named(self):
        self.real("rec/ref.csv")
        self.row("ref", "rec/ref.csv", material="reference", conc="", unit="")
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertIn("reference, not analysed", out)
        self.assertIn("0 analysed, 0 up to date, 1 reference not analysed", out)
        self.assertFalse(os.path.exists(os.path.join(self.out, "ref")))
        self.assertFalse(os.path.exists(self.cache))                  # nothing converted
        code, out, _ = self.run_cmd("--only", "ref")
        self.assertIn("1 analysed", out)
        self.assertTrue(os.path.exists(os.path.join(self.out, "ref", "t85", "ref_summary.json")))
        _, out, _ = self.run_cmd()                                   # now it has results: up to date
        self.assertIn("0 analysed, 1 up to date, 0 reference not analysed", out)


# -------------------------------------------------------------------- 3. checks and 4. calibration
class Calibration(Project):
    TUMOUR = [1, 1, 1, 2, 3]

    def test_same_numbers_as_the_samples_command_on_the_same_tables(self):
        self.add_group("tumour", "high", "g", self.TUMOUR, 60, recordings_per_sample=2, seed=1)
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        folder = os.path.join(self.out, "calibration", "tumour_high")
        self.assertEqual(sorted(os.listdir(folder)), sorted(R.CALIBRATION_FILES))
        self.assertTrue(os.path.exists(os.path.join(self.out, "check_report.txt")))
        table = os.path.join(self.root, "samples.csv")
        pd.DataFrame([dict(file=r["id"], material="tumour", amount=r["amount"], unit="g", sample=r["sample"])
                      for r in self.rows]).to_csv(table, index=False)
        other = os.path.join(self.root, "samples_out")
        code, sout, _ = capture(volume.main, ["--samples", table, "--results-dir", self.out, "--threshold", "85", "--out",
                                              other, "--phantom-calibration", os.path.join(self.root, "none.json")])
        self.assertEqual(code, 0, sout)
        for mine, theirs in (("summary.csv", "samples_summary.csv"), ("by_sample.csv", "samples_by_sample.csv"),
                             ("estimates.csv", "samples_estimates.csv")):
            a = pd.read_csv(os.path.join(folder, mine))
            b = pd.read_csv(os.path.join(other, theirs))
            pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12)
        with open(os.path.join(other, "samples_calibration.json")) as f:
            theirs = json.load(f)
        mine = self.calibration("tumour_high")
        self.assertEqual(mine["calibration"], theirs["calibration"])
        self.assertEqual(mine["accuracy"], theirs["accuracy"])
        for key in ("amount_min", "amount_max", "unit", "material"):
            self.assertEqual(mine[key], theirs[key])

    def test_facts_come_from_the_manifest_never_from_names(self):
        # the names say 4 ml, high concentration, 3 passes; the manifest says otherwise and wins
        rng = np.random.default_rng(3)
        for s, amount in enumerate([1, 2, 3]):
            rid = f"x{s}_HIGH_CONC_4ml_(and_2_times_resuction)"
            rel = f"rec/{rid}.csv"
            self.tiny(rel, s)
            self.seed_results(rid, rel, make_table(rng, 50 * amount))
            self.row(rid, rel, "gel", "low", amount, "g", 1, f"g{s}")
        self.write_manifest()
        with mock.patch.object(volume, "parse_name", no_names), mock.patch.object(manifest, "parse_name", no_names):
            code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        cal = self.calibration("gel_low")
        self.assertEqual((cal["amount_min"], cal["amount_max"], cal["unit"]), (1.0, 3.0, "g"))
        self.assertEqual(set(cal["passes"].values()), {1})
        est = pd.read_csv(os.path.join(self.out, "calibration", "gel_low", "estimates.csv"))
        self.assertEqual(est["pass_no"].max(), 1)
        self.assertEqual(sorted(est["volume"]), [1, 2, 3])

    def test_groups_that_do_not_qualify_are_listed_with_the_reason(self):
        self.add_group("one", "high", "g", [1], 50, seed=1)                          # one sample
        self.add_group("same", "high", "g", [2, 2], 50, seed=2)                      # one amount
        self.add_group("hole", "high", "g", [1, 2], 50, seed=3)                      # a table is missing
        shutil.rmtree(os.path.join(self.out, "hole_high_1_0"))
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertIn("one/high: only 1 sample with a known amount", out)
        self.assertIn("same/high: only one amount (2 g)", out)
        self.assertIn("hole/high: no peaks table for: hole_high_1_0", out)
        self.assertFalse(os.path.exists(os.path.join(self.out, "calibration")))
        self.assertEqual(code, 1)                                    # the missing table is a FAIL in the checks

    def test_phantom_comparison_when_the_phantom_line_of_the_same_concentration_exists(self):
        self.add_group("tumour", "high", "g", self.TUMOUR, 60, seed=1)
        self.add_group("phantom", "high", "ml", [1, 2, 4], 110, seed=2)
        self.add_group("tumour", "middle", "g", [1, 2], 30, seed=3, prefix="tm")
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        by = pd.read_csv(os.path.join(self.out, "calibration", "tumour_high", "by_sample.csv"))
        self.assertIn("phantom_n_clu", by.columns)
        ph = self.calibration("phantom_high")["calibration"]["n_clu"]["k_per_unit"]
        est = pd.read_csv(os.path.join(self.out, "calibration", "tumour_high", "estimates.csv"))
        np.testing.assert_allclose(est["phantom_n_clu"], est["n_clu"] / ph, atol=1e-3)
        self.assertEqual(self.calibration("tumour_high")["phantom_comparison"], "phantom/high")
        self.assertIn("phantom/high recordings read these tumour/high samples", self.report("tumour_high"))
        by = pd.read_csv(os.path.join(self.out, "calibration", "tumour_middle", "by_sample.csv"))
        self.assertNotIn("phantom_n_clu", by.columns)
        self.assertIn("no phantom/middle line in this run", out)

    def test_report_notes_come_from_the_manifest(self):
        notes = ["disc measured <4.3 ml> with a caliper", "", "shared", "shared"]
        self.add_group("phantom", "high", "ml", [1, 2, 3, 4], 110, seed=2, notes=notes)
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.write_manifest()
        self.run_cmd()
        html = self.report("phantom_high")
        self.assertIn("Note from manifest.csv (phantom_high_0_0): disc measured &lt;4.3 ml&gt; with a caliper", html)
        self.assertIn("Note from manifest.csv (phantom_high_2_0, phantom_high_3_0): shared", html)
        plain = self.report("tumour_high")
        for text in ("caliper", "4.86", "1.02", "Note from"):
            self.assertNotIn(text, plain)

    def test_note_on_every_row_is_shown_once_without_ids(self):
        self.add_group("tumour", "high", "g", [1, 2], 60, seed=1, notes=["same tissue batch"] * 2)
        self.write_manifest()
        self.run_cmd()
        self.assertEqual(self.report("tumour_high").count("Note from manifest.csv: same tissue batch"), 1)

    def test_single_pass_group_sentence(self):
        self.add_group("tumour", "high", "g", self.TUMOUR, 60, recordings_per_sample=2, seed=1)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        e = self.calibration("tumour_high")["accuracy"]["n_clu"]
        from suctionpeaks.summary import fmt
        sentence = (f"tumour/high: 5 samples, 1 to 3 g, typical error {fmt(e['loo_sample_rmse_per_sample'], 'g')} "
                    f"(largest {fmt(e['loo_sample_worst_per_sample'], 'g')})")
        self.assertIn("    " + sentence + "\n", out)
        self.assertNotIn("one suction pass", out)

    def test_multi_pass_group_gives_both_error_levels(self):
        self.add_group("phantom", "high", "ml", [1, 2, 4, 3], 110, passes=2, seed=2)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        e = self.calibration("phantom_high")["accuracy"]["n_clu"]
        from suctionpeaks.summary import fmt
        sentence = (f"phantom/high: 4 recordings, 1 to 4 ml; one suction pass is typically off by "
                    f"{fmt(e['loo_sample_rmse_per_recording'], 'ml')}, a whole recording (all its passes) by "
                    f"{fmt(e['loo_sample_rmse_per_sample'], 'ml')} (largest {fmt(e['loo_sample_worst_per_sample'], 'ml')})")
        self.assertIn("    " + sentence + "\n", out)
        html = self.report("phantom_high")
        self.assertIn("one suction pass was typically off by", html)
        self.assertIn("a whole recording (all its passes)", html)
        self.assertIn("The number of passes of each recording comes from the manifest", html)
        est = pd.read_csv(os.path.join(self.out, "calibration", "phantom_high", "estimates.csv"))
        self.assertEqual(len(est), 8)

    def test_multi_pass_group_with_several_recordings_per_sample_names_samples(self):
        self.add_group("phantom", "high", "ml", [1, 2, 3], 110, passes=2, recordings_per_sample=2, seed=2)
        self.write_manifest()
        _, out, _ = self.run_cmd()
        self.assertIn("phantom/high: 3 samples, 1 to 3 ml; one suction pass is typically off by", out)
        self.assertIn("a whole sample (all its recordings and passes)", out)

    def test_unconfirmed_source_shows_the_warning_and_the_suffix(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source="file name (unconfirmed)")
        self.write_manifest()
        _, out, _ = self.run_cmd()
        html = self.report("tumour_high")
        self.assertIn("class='warn'>" + R.UNCONFIRMED_WARNING, html)
        self.assertIn("Source of the facts: file name (unconfirmed).", html)
        self.assertRegex(out, r"    tumour/high: .* \(facts unconfirmed\)\n")
        cal = self.calibration("tumour_high")
        self.assertEqual(cal["sources"], ["file name (unconfirmed)"])
        self.assertFalse(cal["facts_confirmed"])

    def test_blank_or_none_source_counts_as_unconfirmed(self):
        self.add_group("tumour", "high", "g", [1, 2], 60, seed=1, source="none")
        self.add_group("gel", "high", "g", [1, 2], 60, seed=2, source="")
        self.write_manifest()
        _, out, _ = self.run_cmd()
        self.assertIn(R.UNCONFIRMED_WARNING, self.report("tumour_high"))
        self.assertIn(R.UNCONFIRMED_WARNING, self.report("gel_high"))
        self.assertEqual(self.calibration("gel_high")["sources"], ["blank"])

    def test_confirmed_source_has_no_warning_and_no_suffix(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source="weighed on the lab scale")
        self.write_manifest()
        _, out, _ = self.run_cmd()
        html = self.report("tumour_high")
        self.assertNotIn(R.UNCONFIRMED_WARNING, html)
        self.assertNotIn("class='warn'", html)
        self.assertIn("Source of the facts: weighed on the lab scale.", html)
        self.assertNotIn("facts unconfirmed", out)
        self.assertTrue(self.calibration("tumour_high")["facts_confirmed"])

    def test_checks_run_on_the_new_results(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertIn("OK    a tables      all 3 recordings have a peaks table at threshold 85", out)
        self.assertRegex(out, r"  Checks: \d+ OK, \d+ WARN, 0 FAIL")
        with open(os.path.join(self.out, "check_report.txt")) as f:
            self.assertIn(f'against "{self.out}" at threshold 85', f.read())


class CountAgainstAmount(Project):
    """The second figure of a group report: peak clusters per pass against the true amount, and its sentence."""

    def expected_sentence(self, folder, unit):
        k = self.calibration(folder)["calibration"]["n_clu"]["k_per_unit"]
        by = pd.read_csv(os.path.join(self.out, "calibration", folder, "by_sample.csv"), dtype={"sample": str})
        miss = {s: abs(c - k * t) / (k * t) * 100 for s, c, t in zip(by["sample"], by["clusters"], by["true"])}
        largest = max(miss.values())
        names = " and ".join(s for s, x in miss.items() if abs(x - largest) < 1e-6)
        return (f"Peak clusters per pass against amount: the line is clusters = K x amount (K = {k:.0f} per {unit}). "
                f"The sample means lie within {largest:.0f} percent of the line (largest miss: {names}). "
                "The line was fitted on these same samples.")

    def test_figure_file_and_sentence_in_the_report(self):
        self.add_group("tumour", "high", "g", [1, 1, 2, 3], 60,
                       recordings_per_sample=2, seed=4)
        self.add_group("phantom", "high", "ml", [1, 2, 4], 110, passes=2, seed=5)
        self.write_manifest()
        code, out, _ = self.run_cmd()
        self.assertEqual(code, 0, out)
        for folder, unit in (("tumour_high", "g"), ("phantom_high", "ml")):
            self.assertTrue(os.path.exists(os.path.join(self.out, "calibration", folder, R.COUNT_FIGURE)), folder)
            html = self.report(folder)
            self.assertIn(self.expected_sentence(folder, unit), html)
            self.assertEqual(html.count("data:image/png;base64,"), 2)           # both figures are inside the page
            self.assertIn("<h2>Peak clusters against amount</h2>", html)
            for word in ("linear", "proves"):
                self.assertNotIn(word, html.lower())

    def test_sentence_names_every_sample_that_ties_for_the_largest_miss(self):
        by = pd.DataFrame(dict(sample=["a", "b", "c"], true=[1.0, 2.0, 3.0], clusters=[110.0, 180.0, 303.0]))
        self.assertEqual(R.count_sentence(by, 100.0, "ml"),
                         "Peak clusters per pass against amount: the line is clusters = K x amount (K = 100 per ml). "
                         "The sample means lie within 10 percent of the line (largest miss: a and b). The line was "
                         "fitted on these same samples.")

    def test_figure_axes(self):
        import matplotlib.figure
        seen = {}

        def keep(fig, *a, **k):
            ax = fig.axes[0]
            seen.update(x=ax.get_xlabel(), y=ax.get_ylabel(), title=ax.get_title(), n=len(ax.collections),
                        line=ax.lines[0].get_xydata().tolist())

        res = pd.DataFrame(dict(file=["a", "a", "b"], sample=["a", "a", "b"], volume=[1.0, 1.0, 2.0],
                                n_clu=[90.0, 110.0, 205.0]))
        by = pd.DataFrame(dict(sample=["a", "b"], true=[1.0, 2.0], clusters=[100.0, 205.0]))
        with mock.patch.object(matplotlib.figure.Figure, "savefig", keep):
            R.make_count_figure(res, by, 101.0, "gel/low", "g", os.path.join(self.root, "x.png"))
        self.assertEqual(seen["x"], "true amount, g")
        self.assertEqual(seen["y"], "peak clusters per pass")
        self.assertIn("gel/low", seen["title"])
        self.assertEqual(seen["n"], 2)                                          # small points and large points
        self.assertEqual(seen["line"][0], [0.0, 0.0])                           # through zero ...
        self.assertAlmostEqual(seen["line"][1][1] / seen["line"][1][0], 101.0)  # ... with the calibration slope


class SourceLine(Project):
    def test_unconfirmed_source_is_in_the_warning_box_only(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source="file name (unconfirmed)")
        self.write_manifest()
        self.run_cmd()
        html = self.report("tumour_high")
        self.assertEqual(html.count("Source of the facts"), 1)
        box = html.split("class='warn'>", 1)[1].split("</p>", 1)[0]
        self.assertEqual(box, R.UNCONFIRMED_WARNING + " Source of the facts: file name (unconfirmed).")
        limits = html.split("<h2>Limits</h2>", 1)[1]
        self.assertNotIn("Source of the facts", limits)

    def test_confirmed_source_stays_in_limits(self):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source="weighed on the lab scale")
        self.write_manifest()
        self.run_cmd()
        html = self.report("tumour_high")
        self.assertEqual(html.count("Source of the facts"), 1)
        self.assertIn("<li>Source of the facts: weighed on the lab scale.</li>", html.split("<h2>Limits</h2>", 1)[1])


class Helpers(unittest.TestCase):
    def test_group_folder_name(self):
        self.assertEqual(R.group_folder_name("tumour", "high"), "tumour_high")
        self.assertEqual(R.group_folder_name("tumour", ""), "tumour")
        self.assertEqual(R.group_folder_name("a/b c", "x"), "a_b_c_x")
        self.assertEqual(R.group_folder_name("..", ""), "_")


# -------------------------------------------------------------------- entry points and notices
class EntryPoints(Project):
    def test_manifest_and_checks_are_reachable_from_the_main_command(self):
        self.add_group("tumour", "high", "g", [1, 2], 60, seed=1)
        self.write_manifest()
        code, out, _ = capture(cli.main, ["manifest", "validate", "--manifest", self.manifest])
        self.assertEqual(code, 0)
        self.assertIn("is valid: 2 recordings", out)
        code, out, _ = capture(cli.main, ["checks", "--manifest", self.manifest, "--results-dir", self.out])
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(self.out, "check_report.txt")))
        code, out, _ = capture(cli.main, ["run", "--manifest", self.manifest, "--out", self.out, "--cache-dir", self.cache])
        self.assertEqual(code, 0, out)
        self.assertIn("SUMMARY", out)

    def test_help_lists_the_new_commands(self):
        code, out, _ = capture(lambda: _exit_code(cli.main, ["-h"]))
        for name in ("run", "manifest", "checks", "analyze"):
            self.assertIn(name, out)

    def test_volume_and_samples_commands_print_the_notice(self):
        empty = os.path.join(self.root, "empty")
        os.makedirs(empty)
        _, out, _ = capture(volume.main, ["--results-dir", empty, "--out", os.path.join(self.root, "v")])
        self.assertIn(NOTICE, out)
        self.add_group("tumour", "high", "g", [1, 2], 60, seed=1)
        table = os.path.join(self.root, "samples.csv")
        pd.DataFrame([dict(file=r["id"], material="tumour", amount=r["amount"], unit="g", sample=r["sample"])
                      for r in self.rows]).to_csv(table, index=False)
        _, out, _ = capture(volume.main, ["--samples", table, "--results-dir", self.out, "--out", os.path.join(self.root, "s"),
                                          "--phantom-calibration", os.path.join(self.root, "none.json")])
        self.assertEqual(out.count(NOTICE), 1)


def _exit_code(fn, argv):
    try:
        return fn(argv)
    except SystemExit as e:
        return e.code


if __name__ == "__main__":
    unittest.main()
