"""The made-up example (tools/make_example.py and example/manifest.csv), in temporary folders only."""
import csv
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "example", "manifest.csv")


def load_maker():
    spec = importlib.util.spec_from_file_location("make_example", os.path.join(ROOT, "tools", "make_example.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MK = load_maker()


def digests(folder: str) -> dict:
    out = {}
    for name in sorted(os.listdir(folder)):
        with open(os.path.join(folder, name), "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    return out


class Generator(unittest.TestCase):
    def test_the_same_bytes_on_every_run(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            MK.make_example(a)
            MK.make_example(b)
            first, second = digests(os.path.join(a, "data")), digests(os.path.join(b, "data"))
        self.assertEqual(len(first), len(MK.RECORDINGS))
        self.assertEqual(first, second)

    def test_small_short_recordings(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = MK.make_example(tmp)
            total = sum(size for _, size in written)
            with open(written[0][0]) as f:
                self.assertEqual(f.readline(), "adc1,adc2\n")
        self.assertLess(total, 15_000_000)
        for name, counts, seed in MK.RECORDINGS:
            _, seconds = MK.peak_times(counts, np.random.default_rng(seed))
            self.assertLess(seconds, 20, name)                       # a few seconds each

    def test_the_manifest_describes_the_recordings(self):
        with open(MANIFEST, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["path"] for r in rows], ["data/" + name for name, _, _ in MK.RECORDINGS])
        for r, (name, counts, _) in zip(rows, MK.RECORDINGS):
            self.assertEqual(int(r["passes"]), len(counts), name)
            self.assertEqual((r["material"], r["concentration"], r["unit"]), ("phantom", "high", "ml"))
            self.assertEqual(r["source"], "made up for the example")
        amounts = [r["amount"] for r in rows]
        self.assertEqual(sorted(a for a in amounts if a), ["1", "2", "3", "4"])
        blank = [r["id"] for r in rows if not r["amount"]]
        self.assertEqual(blank, list(MK.TRUTH))                      # one recording to predict
        self.assertTrue(any("." not in r["path"].split("/")[-1] for r in rows))   # one file with no ending
        self.assertTrue(any(int(r["passes"]) > 1 for r in rows))     # one with several suction passes


class RunOnTheExample(unittest.TestCase):
    """python -m suctionpeaks run on a temporary copy of the example: exit 0 and the expected sentences."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        folder = cls.tmp.name
        shutil.copyfile(MANIFEST, os.path.join(folder, "manifest.csv"))
        MK.make_example(folder)
        cls.out = os.path.join(folder, "results")
        p = subprocess.run([sys.executable, "-m", "suctionpeaks", "run", "--manifest",
                            os.path.join(folder, "manifest.csv"), "--out", cls.out, "--cache-dir",
                            os.path.join(folder, "cache")], cwd=ROOT, capture_output=True, text=True)
        cls.code, cls.text = p.returncode, p.stdout + p.stderr

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exit_code_and_no_failed_check(self):
        self.assertEqual(self.code, 0, self.text[-2000:])
        self.assertIn("Recordings: 5 analysed, 0 up to date, 0 reference not analysed, 0 failed", self.text)
        self.assertIn(" 0 WARN, 0 FAIL", self.text)

    def test_calibrated_and_predicted(self):
        self.assertIn("phantom/high: 4 recordings, 1 to 4 ml; one suction pass is typically off by", self.text)
        self.assertIn("Estimated phantom amount: 2.5 ml", self.text)
        self.assertIn("Inside the range we calibrated (1 to 4 ml): yes.", self.text)
        self.assertNotIn("NOT RELIABLE", self.text)

    def test_the_prediction_is_within_15_percent_of_the_truth(self):
        with open(os.path.join(self.out, "estimates", "estimates.csv"), newline="") as f:
            est = {r["sample"]: float(r["estimate_clusters"]) for r in csv.DictReader(f)}
        for sample, truth in MK.TRUTH.items():
            self.assertLessEqual(abs(est[sample] - truth), 0.15 * truth, sample)

    def test_every_made_up_peak_is_one_cluster(self):
        import json
        for name, counts, _ in MK.RECORDINGS:
            rid = os.path.splitext(name)[0]
            with open(os.path.join(self.out, rid, "t85", f"{rid}_summary.json")) as f:
                self.assertEqual(json.load(f)["clusters_valid"], sum(counts), rid)


if __name__ == "__main__":
    unittest.main()
