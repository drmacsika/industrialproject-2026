"""Tests for the commands: results folders, collisions between recordings with the same name, links, bad files.
Small synthetic recordings in temporary folders; the real data and results/ are never touched."""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from suctionpeaks.cli import main
from suctionpeaks.io import FS, source_identity

PEAK_TIMES = [3.0, 6.0, 9.0]
PEAK_HEIGHTS = [300, 500, 700]


def write_recording(path, seconds=12, seed=1):
    rng = np.random.default_rng(seed)
    n = seconds * FS
    t = np.arange(n) / FS
    a1 = 505 + rng.normal(0, 3, n)
    a2 = 675 + rng.normal(0, 3, n)
    for tp, h in zip(PEAK_TIMES, PEAK_HEIGHTS):
        a2 += h * np.exp(-0.5 * ((t - tp) / 0.0025) ** 2)
        a1 += 0.35 * h * np.exp(-0.5 * ((t - tp - 0.004) / 0.0025) ** 2)
    arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write("adc1,adc2\r\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",", newline="\r\n")


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.cache = os.path.join(self.d, "cache")
        self.out = os.path.join(self.d, "results")

    def tearDown(self):
        self.tmp.cleanup()

    def p(self, *parts):
        return os.path.join(self.d, *parts)

    def analyze(self, path, out=None):
        return run("analyze", path, "--cache-dir", self.cache, "--out", out or self.out)

    def summary_path(self, stem, out=None):
        return os.path.join(out or self.out, stem, "t85", f"{stem}_summary.json")

    def summary(self, stem, out=None):
        with open(self.summary_path(stem, out)) as f:
            return json.load(f)

    def read(self, path):
        with open(path, "rb") as f:
            return f.read()

    def test_summary_records_which_file_it_came_from(self):
        write_recording(self.p("one", "rec.csv"))
        code, _, _ = self.analyze(self.p("one", "rec.csv"))
        self.assertEqual(code, 0)
        real, size, fingerprint = source_identity(self.p("one", "rec.csv"))
        s = self.summary("rec")
        self.assertEqual((s["source_path"], s["source_size"], s["source_fingerprint"]), (real, size, fingerprint))
        self.assertEqual(s["peaks_valid"], len(PEAK_TIMES))

    def test_analysing_the_same_file_again_is_fine(self):
        write_recording(self.p("one", "rec.csv"))
        self.assertEqual(self.analyze(self.p("one", "rec.csv"))[0], 0)
        self.assertEqual(self.analyze(self.p("one", "rec.csv"))[0], 0)

    def test_file_without_ending_and_with_a_dot_space_in_its_name_keeps_its_full_name(self):
        write_recording(self.p("7. sample_one"))
        code, _, _ = self.analyze(self.p("7. sample_one"))
        self.assertEqual(code, 0)
        self.assertEqual(os.listdir(self.out), ["7. sample_one"])
        self.assertEqual(self.summary("7. sample_one")["peaks_valid"], len(PEAK_TIMES))

    def test_same_name_from_a_different_recording_stops_and_changes_nothing(self):
        write_recording(self.p("one", "rec.csv"), seed=1)
        write_recording(self.p("two", "rec.csv"), seed=2, seconds=13)
        self.assertEqual(self.analyze(self.p("one", "rec.csv"))[0], 0)
        folder = os.path.join(self.out, "rec", "t85")
        before = {f: self.read(os.path.join(folder, f)) for f in os.listdir(folder)}
        code, out, err = self.analyze(self.p("two", "rec.csv"))
        self.assertEqual(code, 2)
        self.assertIn(os.path.realpath(self.p("one", "rec.csv")), err)
        self.assertIn(os.path.realpath(self.p("two", "rec.csv")), err)
        self.assertIn("--out", err)
        self.assertIn("or move the old folder out of the way first.", err)
        self.assertEqual({f: self.read(os.path.join(folder, f)) for f in os.listdir(folder)}, before)
        self.assertEqual([f for f in os.listdir(self.cache) if f.endswith(".i16")], ["rec.i16"])  # stopped before converting

    def test_same_name_with_other_content_works_with_another_out_folder(self):
        write_recording(self.p("one", "rec.csv"), seed=1)
        write_recording(self.p("two", "rec.csv"), seed=2, seconds=13)
        self.analyze(self.p("one", "rec.csv"))
        code, _, _ = self.analyze(self.p("two", "rec.csv"), out=self.p("results2"))
        self.assertEqual(code, 0)
        self.assertEqual(len([f for f in os.listdir(self.cache) if f.endswith(".i16")]), 2)
        self.assertEqual(self.summary("rec", self.p("results2"))["source_path"], os.path.realpath(self.p("two", "rec.csv")))
        self.assertEqual(self.summary("rec")["source_path"], os.path.realpath(self.p("one", "rec.csv")))

    def test_same_recording_at_a_new_location_is_not_a_collision(self):
        write_recording(self.p("one", "rec.csv"))
        os.makedirs(self.p("two"))
        shutil.copyfile(self.p("one", "rec.csv"), self.p("two", "rec.csv"))
        self.assertEqual(self.analyze(self.p("one", "rec.csv"))[0], 0)
        code, out, err = self.analyze(self.p("two", "rec.csv"))
        self.assertEqual(code, 0, err)
        self.assertIn("same recording as before", out)
        self.assertEqual(self.summary("rec")["source_path"], os.path.realpath(self.p("two", "rec.csv")))
        self.assertEqual(len([f for f in os.listdir(self.cache) if f.endswith(".i16")]), 1)   # one shared cache

    def test_summary_from_before_these_keys_existed_is_overwritten(self):
        write_recording(self.p("one", "rec.csv"))
        self.analyze(self.p("one", "rec.csv"))
        s = self.summary("rec")
        for k in ("source_path", "source_size", "source_fingerprint"):
            del s[k]
        with open(self.summary_path("rec"), "w") as f:
            json.dump(s, f)
        write_recording(self.p("two", "rec.csv"), seed=2, seconds=13)
        code, _, _ = self.analyze(self.p("two", "rec.csv"))
        self.assertEqual(code, 0)
        self.assertEqual(self.summary("rec")["source_path"], os.path.realpath(self.p("two", "rec.csv")))

    def test_a_link_and_its_target_use_the_same_results_folder_and_cache(self):
        write_recording(self.p("rec"))
        os.symlink("rec", self.p("rec.csv"))
        code1, _, err1 = self.analyze(self.p("rec.csv"))
        code2, _, err2 = self.analyze(self.p("rec"))
        self.assertEqual((code1, code2), (0, 0), err1 + err2)
        self.assertEqual(os.listdir(self.out), ["rec"])
        self.assertEqual([f for f in os.listdir(self.cache) if f.endswith(".i16")], ["rec.i16"])
        self.assertEqual(self.summary("rec")["source_path"], os.path.realpath(self.p("rec")))
        self.assertEqual(self.summary("rec")["peaks_valid"], len(PEAK_TIMES))

    def test_file_that_is_not_a_recording_stops_with_the_reason(self):
        with open(self.p("notes"), "w") as f:
            f.write("time,value\n1,2\n")
        code, out, err = self.analyze(self.p("notes"))
        self.assertEqual(code, 2)
        self.assertIn('"time,value"', err)
        self.assertNotIn("Traceback", err)
        self.assertFalse(os.path.exists(self.out))           # no empty results folder either

    def test_convert_command_refuses_a_file_that_is_not_a_recording(self):
        with open(self.p("notes"), "w") as f:
            f.write("a,b,c\n1,2,3\n")
        code, out, err = run("convert", self.p("notes"), "--cache-dir", self.cache)
        self.assertEqual(code, 2)
        self.assertIn("3 comma-separated fields", err)

    def test_convert_command_works_for_a_file_without_ending(self):
        write_recording(self.p("rec"))
        code, out, err = run("convert", self.p("rec"), "--cache-dir", self.cache)
        self.assertEqual(code, 0, err)
        self.assertIn(f"rows: {12 * FS:,}", out)


if __name__ == "__main__":
    unittest.main()
