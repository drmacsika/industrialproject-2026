"""Tests for suctionpeaks.strips (new file; the existing tests are untouched)."""
import contextlib
import csv
import io
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from suctionpeaks import strips
from suctionpeaks.detect import Params
from suctionpeaks.io import FS
from suctionpeaks.pipeline import analyze
from suctionpeaks.signal import block_baseline


def make_two_burst_recording(path, seconds=200, seed=2):
    rng = np.random.default_rng(seed)
    n = seconds * FS
    t = np.arange(n) / FS
    a1 = 505 + rng.normal(0, 3, n)
    a2 = 675 + rng.normal(0, 3, n)
    times = list(np.arange(10, 40, 1.5)) + list(np.arange(130, 150, 2.0))      # two bursts, a long pause between
    for k, tp in enumerate(times):
        h = 300 + 40 * (k % 5)
        a2 += h * np.exp(-0.5 * ((t - tp) / 0.0025) ** 2)
        a1 += 0.35 * h * np.exp(-0.5 * ((t - tp - 0.004) / 0.0025) ** 2)
    arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
    with open(path, "w", newline="") as f:
        f.write("adc1,adc2\r\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",", newline="\r\n")
    return times


class PickWindows(unittest.TestCase):
    def test_busiest_windows_in_time_order(self):
        times = [1, 2, 3, 4, 65, 66, 130, 190, 191, 192, 193, 194]
        self.assertEqual(strips.pick_windows(times, 0.0, 200.0, 60.0, 2), [0.0, 180.0])
        self.assertEqual(strips.pick_windows(times, 0.0, 200.0, 60.0, 10), [0.0, 60.0, 120.0, 180.0])   # only 4 windows exist

    def test_single_window(self):
        self.assertEqual(strips.pick_windows([5.0, 6.0], 5.0, 6.0, 60.0, 4), [5.0])


class Pictures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.csv = os.path.join(cls.tmp.name, "two_bursts.csv")
        cls.times = make_two_burst_recording(cls.csv)
        cls.cache = os.path.join(cls.tmp.name, "cache")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_panel_has_the_same_scale(self):
        res = analyze(self.csv, Params(threshold=85.0), self.cache, log=lambda *a: None)
        base = block_baseline(res.recording.blocks)
        fig = strips.draw_page(res, base, [0.0, 60.0, 120.0], 60.0, 2500.0, "x")
        spans = {round(ax.get_xlim()[1] - ax.get_xlim()[0], 6) for ax in fig.axes}
        ylims = {tuple(ax.get_ylim()) for ax in fig.axes}
        self.assertEqual(spans, {60.0})
        self.assertEqual(ylims, {(-100.0, 2500.0)})

    def test_pictures_per_pass(self):
        out = os.path.join(self.tmp.name, "out")
        paths = strips.make_strips(self.csv, out, window_s=60.0, count=2, passes=2, cache_dir=self.cache, log=lambda *a: None)
        self.assertEqual(len(paths), 2)
        for p in paths:
            self.assertTrue(os.path.exists(p) and os.path.getsize(p) > 5000, p)
            self.assertIn("two_bursts_pass", os.path.basename(p))

    def test_command_runs(self):
        out = os.path.join(self.tmp.name, "out2")
        rc = strips.main([self.csv, "--out", out, "--cache-dir", self.cache, "--count", "3"])
        self.assertEqual(rc, 0)
        self.assertTrue(os.path.exists(os.path.join(out, "two_bursts", "strips", "two_bursts_strips.png")))


def _capture(fn, argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = fn(argv)
    return code, out.getvalue()


class ById(unittest.TestCase):
    """python -m suctionpeaks strips ID: file and passes from the manifest, pictures in <out>/<id>/strips/."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        os.makedirs(os.path.join(cls.root, "rec"))
        cls.csv = os.path.join(cls.root, "rec", "a file name (that says nothing).csv")
        make_two_burst_recording(cls.csv)
        cls.cache = os.path.join(cls.root, "cache")
        cls.manifest = os.path.join(cls.root, "manifest.csv")
        from suctionpeaks.manifest import COLUMNS

        with open(cls.manifest, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerow(dict(id="two", path="rec/a file name (that says nothing).csv", material="tumour",
                            concentration="high", amount="", unit="g", passes="2", sample="two", source="lab sheet",
                            notes=""))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_passes_from_the_manifest_and_the_id_in_folder_names_and_titles(self):
        out = os.path.join(self.root, "out_by_id")
        with mock.patch.object(strips, "draw_page", wraps=strips.draw_page) as draw:
            code, text = _capture(strips.main_by_id, ["two", "--manifest", self.manifest, "--out", out,
                                                      "--cache-dir", self.cache, "--count", "2"])
        self.assertEqual(code, 0, text)
        folder = os.path.join(out, "two", "strips")
        self.assertEqual(sorted(os.listdir(folder)), ["two_pass1_strips.png", "two_pass2_strips.png"])
        self.assertEqual([c.args[5] for c in draw.call_args_list], ["two, pass 1 of 2", "two, pass 2 of 2"])
        self.assertIn('"two": "rec/a file name (that says nothing).csv", 2 pass(es) from the manifest', text)
        self.assertNotIn(strips.OLD_COMMAND_NOTE, text)

    def test_unknown_id(self):
        code, text = _capture(strips.main_by_id, ["nope", "--manifest", self.manifest, "--out",
                                                  os.path.join(self.root, "x"), "--cache-dir", self.cache])
        self.assertEqual(code, 2)
        self.assertIn('Unknown id(s): "nope"', text)

    def test_reachable_from_the_main_command(self):
        from suctionpeaks import cli

        out = os.path.join(self.root, "out_cli")
        code, text = _capture(cli.main, ["strips", "two", "--manifest", self.manifest, "--out", out,
                                         "--cache-dir", self.cache, "--count", "1"])
        self.assertEqual(code, 0, text)
        self.assertTrue(os.path.exists(os.path.join(out, "two", "strips", "two_pass2_strips.png")))

    def test_the_old_command_is_unchanged_apart_from_one_note(self):
        out = os.path.join(self.root, "out_old")
        with mock.patch.object(strips, "draw_page", wraps=strips.draw_page) as draw:
            code, text = _capture(strips.main, [self.csv, "--passes", "2", "--out", out, "--cache-dir", self.cache,
                                                "--count", "2"])
        self.assertEqual(code, 0, text)
        self.assertEqual(text.count(strips.OLD_COMMAND_NOTE), 1)
        self.assertTrue(text.startswith(strips.OLD_COMMAND_NOTE + "\n"))
        stem = "a file name (that says nothing)"
        self.assertEqual(sorted(os.listdir(os.path.join(out, stem, "strips"))),
                         [f"{stem}_pass1_strips.png", f"{stem}_pass2_strips.png"])
        self.assertEqual([c.args[5] for c in draw.call_args_list],
                         [f"{stem}.csv, pass 1 of 2", f"{stem}.csv, pass 2 of 2"])

    def test_run_makes_pictures_only_with_the_option(self):
        from suctionpeaks import run

        out = os.path.join(self.root, "out_run")
        args = ["--manifest", self.manifest, "--out", out, "--cache-dir", self.cache]
        code, text = _capture(run.main, args)
        self.assertEqual(code, 0, text)
        self.assertFalse(os.path.exists(os.path.join(out, "two", "strips")))
        self.assertNotIn("Pictures", text)
        code, text = _capture(run.main, args + ["--pictures"])
        self.assertEqual(code, 0, text)
        self.assertEqual(sorted(os.listdir(os.path.join(out, "two", "strips"))),
                         ["two_pass1_strips.png", "two_pass2_strips.png"])
        self.assertRegex(text, r"  Pictures: 2 pictures of 1 recordings in [0-9.]+ s")


if __name__ == "__main__":
    unittest.main()
