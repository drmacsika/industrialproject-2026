"""The web viewer (suctionpeaks.viewer_api): every route, in a temporary project made of synthetic recordings. The real
data, results/, cache/ and manifest.csv are never touched, and no name or size of the real data is expected here."""
import contextlib
import csv
import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from suctionpeaks import cli
from suctionpeaks import estimate as E
from suctionpeaks import viewer_data as V
from suctionpeaks.checks import load_peaks
from suctionpeaks.io import FS, convert_csv
from suctionpeaks.viewer_api import FOLDER_REASON, KNOWN_AMOUNT_HELP, VIEWER_SOURCE, create_viewer, guard_sentence
from suctionpeaks.viewer_jobs import JobRunner
from test_estimate import EstimateProject

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(ROOT, "suctionpeaks", "static")
SIG_PEAKS = [(2.0, 300), (2.02, 200), (3.0, 400), (4.0, 500), (14.0, 300), (15.0, 600), (16.0, 350)]
SIG_PLATEAU = (8.0, 11.0)


def make_signal(path, seconds=20, seed=3, peaks=SIG_PEAKS, plateau=SIG_PLATEAU):
    """A synthetic recording. By default: two bursts (two passes, 10 s apart), a pair of detections 20 ms apart (one
    cluster) and a plateau on both channels."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    a1 = 505 + rng.normal(0, 3, n)
    a2 = 675 + rng.normal(0, 3, n)
    for tp, h in peaks:
        a2 += h * np.exp(-0.5 * ((t - tp) / 0.0025) ** 2)
        a1 += 0.35 * h * np.exp(-0.5 * ((t - tp - 0.004) / 0.0025) ** 2)
    if plateau:
        m = (t >= plateau[0]) & (t < plateau[1])
        a2[m] += 200 + rng.normal(0, 40, m.sum())
        a1[m] += 70 + rng.normal(0, 14, m.sum())
    arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write("adc1,adc2\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",")


def bursts(starts, n=4, gap=0.3, height=400):
    """Peaks for make_signal: n peaks gap seconds apart in a burst at each start."""
    return [(s + i * gap, height + 50 * (i % 3)) for s in starts for i in range(n)]


def wait(c, job, timeout=120):
    t0 = time.time()
    while True:
        j = c.get(f"/api/jobs/{job['id']}").json()["job"]
        if j["state"] != "running":
            return j
        if time.time() - t0 > timeout:
            raise AssertionError(f"job {job['id']} did not finish")
        time.sleep(0.05)


def tree(root, skip=()):
    """{relative path: (size, mtime_ns)} of every file under root, without the folders in skip."""
    out = {}
    for d, dirs, files in os.walk(root):
        rel_d = os.path.relpath(d, root)
        if any(rel_d == s or rel_d.startswith(s + os.sep) for s in skip):
            continue
        for f in files:
            p = os.path.join(d, f)
            st = os.lstat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    return out


class Viewer(EstimateProject):
    """A project with a tumour/high group of seeded results, a sample to estimate, and three synthetic recordings:
    "sig" (20 s, two passes), a small one-pass recording and a larger three-pass recording."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.signal = os.path.join(cls._shared.name, "sig.csv")
        make_signal(cls.signal)
        cls.small = os.path.join(cls._shared.name, "small.csv")
        make_signal(cls.small, seconds=5, seed=5, peaks=bursts([1.5]), plateau=None)
        cls.large = os.path.join(cls._shared.name, "large.csv")
        make_signal(cls.large, seconds=60, seed=6, peaks=bursts([5, 25, 45], n=6), plateau=None)

    def setUp(self):
        super().setUp()
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("new_1", events=120, seed=9)
        self.copy(self.signal, "rec/sig.csv")
        self.row("sig", "rec/sig.csv", material="phantom", conc="low", amount="", unit="ml", passes="2", sample="sig")
        self.write_manifest()

    def copy(self, src, rel):
        dst = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        return dst

    def client(self, **kw):
        self.app = create_viewer(self.manifest, self.out, self.cache)
        return TestClient(self.app, **kw)

    def calibrate(self):
        code, out, err = self.run_cmd()
        self.assertIn(code, (0, 1), out + err)

    def open_id(self, c, rid):
        d = c.post(f"/api/recordings/{rid}/open").json()
        if d["ready"]:
            return d["result"]
        j = wait(c, d["job"])
        self.assertEqual(j["state"], "done", j["message"])
        return j["result"]

    def open_sig(self, c):
        return self.open_id(c, "sig")


# -------------------------------------------------------------------- the page
class Page(unittest.TestCase):
    def html(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = TestClient(create_viewer(data_dir=tmp, cache_dir=os.path.join(tmp, "cache")))
            return c.get("/").text

    def test_home_picker_and_three_cards(self):
        html = self.html()
        for label in ("Suction signal viewer", "Pick a recording (type to search)", ">Open<",
                      "Any recording works. The first time one is opened it is converted to a fast copy; after that it "
                      "opens at once.", "See the peaks", "Estimate the volume", "Predict a tumour size",
                      "Pick a recording first.", "See more information about this",
                      "Peaks that overlap are counted as one group, so a person may count more peaks by eye.", "Update all results"):
            self.assertIn(label, html)
        self.assertIn('role="combobox"', html)
        self.assertIn('role="listbox"', html)
        self.assertIn('aria-expanded="false"', html)
        self.assertNotIn("Run everything", html)

    def test_card_words_and_notes(self):
        html = self.html()
        self.assertIn("How much was sucked up, worked out from the peaks it finds.", html)
        self.assertNotIn("worked out from the number of peaks", html)
        self.assertIn("A delay of -25.00 or 25.00 ms means the delay is beyond what the program can measure; it stops "
                      "at 25 ms.", html)
        self.assertIn('class="hint setup-line"', html)
        with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as f:
            js = f.read()
        self.assertIn('"peak groups (one marker per group)"', js)
        self.assertNotIn("one per cluster", js)
        for hook in ('q("volume", ".main .setup-line"), d.setup_line', 'q("volume", ".more .loo-line"), d.loo_line',
                     'q("size", ".main .setup-line"), d.setup_line'):
            self.assertIn(hook, js)

    def test_picker_and_form_in_the_script(self):
        with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as f:
            js = f.read()
        for part in ('"option"', "aria-activedescendant", "aria-selected", '"ArrowDown"', '"ArrowUp"', '"Enter"',
                     '"Escape"', '"Tab"', "New files found", "Tell the program about this recording",
                     "leave empty if unknown: it will be predicted", "How many suction passes",
                     "The same sample as another recording?", "/prepare?for=", "history.replaceState"):
            self.assertIn(part, js)
        with open(os.path.join(STATIC, "style.css"), encoding="utf-8") as f:
            css = f.read()
        self.assertIn(":focus-visible", css)
        self.assertIn("position: sticky", css)

    def test_no_internet_needed(self):
        for name in ("index.html", "app.js", "style.css"):
            with open(os.path.join(STATIC, name), encoding="utf-8") as f:
                text = f.read()
            self.assertNotRegex(text, r"https?://", name)
        with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
            self.assertIn('src="/static/vendor/plotly-2.35.2.min.js"', f.read())

    def test_vendored_plotly_is_served_and_matches_its_readme(self):
        path = os.path.join(STATIC, "vendor", "plotly-2.35.2.min.js")
        with open(path, "rb") as f:
            data = f.read()
        self.assertTrue(data.startswith(b"/**\n* plotly.js v2.35.2"))
        with open(os.path.join(STATIC, "vendor", "README.md"), encoding="utf-8") as f:
            readme = f.read()
        self.assertIn(hashlib.sha256(data).hexdigest(), readme)
        self.assertTrue(os.path.exists(os.path.join(STATIC, "vendor", "LICENSE")))
        with tempfile.TemporaryDirectory() as tmp:
            c = TestClient(create_viewer(data_dir=tmp, cache_dir=os.path.join(tmp, "cache")))
            r = c.get("/static/vendor/plotly-2.35.2.min.js")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.content), len(data))

    def test_only_svg_traces(self):
        with open(os.path.join(STATIC, "app.js"), encoding="utf-8") as f:
            js = f.read()
        self.assertNotIn("scattergl", js)
        self.assertNotRegex(js, r'type:\s*"[a-z0-9]*gl"')              # no WebGL trace type of any kind
        self.assertEqual(set(re.findall(r'type:\s*"([a-z]+)"', js)) - {"rect"}, {"scatter"})
        self.assertNotIn("Plotly.newPlot", js)          # redraws use Plotly.react

    def test_javascript_syntax(self):
        node = shutil.which("node") or next(iter(sorted(glob.glob(os.path.expanduser("~/.nvm/versions/node/*/bin/node")))), None)
        if not node:
            self.skipTest("node is not installed")
        r = subprocess.run([node, "--check", os.path.join(STATIC, "app.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_no_name_from_our_own_data(self):
        """The page, the smoke test, the checklist and the viewer section of the README name no recording of the real
        manifest (ids, samples or file names), so they work the same for anyone's recordings."""
        path = os.path.join(ROOT, "manifest.csv")
        if not os.path.exists(path):
            self.skipTest("no manifest.csv in the project folder")
        names = set()
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                names.update({row["id"], row["sample"], V.strip_ending(os.path.basename(row["path"]))})
        names = {n for n in names if len(n) >= 3 and not n.isdigit()}   # a bare number cannot be searched for
        texts = {}
        for p in glob.glob(os.path.join(STATIC, "*")):
            if os.path.isfile(p):
                with open(p, encoding="utf-8") as f:
                    texts[os.path.relpath(p, ROOT)] = f.read()
        for rel in ("tools/viewer_checklist.md", "tools/viewer_smoke.py"):
            with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
                texts[rel] = f.read()
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        start = readme.index("## The web page")
        end = readme.find("\n## ", start + 5)
        texts["README.md (the web page)"] = readme[start:end if end > 0 else None]
        for where, text in texts.items():
            for n in names:
                self.assertIsNone(re.search(r"(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])", text),
                                  f"{where} names \"{n}\" from the real data")


# -------------------------------------------------------------------- the picker's list
class Recordings(Viewer):
    def status(self, c, rid):
        return next(r for r in c.get("/api/recordings").json()["recordings"] if r["id"] == rid)

    def test_status_follows_the_cache(self):
        c = self.client()
        self.assertEqual(self.status(c, "sig")["status"], "not converted")
        self.open_sig(c)
        self.assertEqual(self.status(c, "sig")["status"], "ready")
        p = os.path.join(self.root, "rec", "sig.csv")                    # same size, other content
        with open(p, "r+b") as f:
            f.seek(-3, os.SEEK_END)
            last = f.read(1)
            f.seek(-3, os.SEEK_END)
            f.write(b"1" if last != b"1" else b"2")
        st = os.stat(p)
        self.assertEqual(self.status(c, "sig")["status"], "out of date")
        self.assertEqual(os.stat(p).st_size, st.st_size)

    def test_status_agrees_with_convert_csv(self):
        p = os.path.join(self.root, "rec", "sig.csv")
        expect = {"not converted": "[io] converting", "ready": "[io] cache found", "out of date": "converting sig.csv again"}
        for step in range(3):
            if step == 2:
                with open(p, "a") as f:
                    f.write("500,600\n")
            status = V.cache_status(p, self.cache)["status"]
            lines = []
            convert_csv(p, self.cache, log=lines.append)
            self.assertTrue(any(expect[status] in x for x in lines), (status, lines))

    def test_files_not_in_the_manifest(self):
        rec = os.path.join(self.root, "rec")
        with open(os.path.join(rec, "sig.csv"), "rb") as f:
            head = f.read(4000)
        with open(os.path.join(rec, "no_ending"), "wb") as f:              # a recording without an ending
            f.write(head[: head.rindex(b"\n") + 1])
        with open(os.path.join(rec, "notes.txt"), "w") as f:
            f.write("time,value\n1,2,3\n")
        os.symlink("sig.csv", os.path.join(rec, "link_to_sig.csv"))          # a link to a listed file
        with open(os.path.join(rec, ".hidden"), "wb") as f:
            f.write(head[:200])
        d = self.client().get("/api/recordings").json()
        self.assertEqual([u["name"] for u in d["unlisted"]], ["no_ending"])
        u = d["unlisted"][0]
        self.assertEqual(u["tag"], "not described")
        for key in ("real", "path", "id"):                                 # no path and no id until it is described
            self.assertNotIn(key, u)
        self.assertTrue(u["token"])

    def test_tags_are_material_and_amount(self):
        c = self.client()
        tags = {r["id"]: r["tag"] for r in c.get("/api/recordings").json()["recordings"]}
        self.assertEqual(tags["new_1"], "tumour, amount unknown")
        self.assertEqual(tags["tumour_high_0_0"], "tumour, 1 g")
        self.assertEqual(tags["sig"], "phantom, amount unknown")

    def test_row_fields(self):
        r = self.status(self.client(), "new_1")
        self.assertEqual(r["amount"], "to estimate")
        self.assertEqual(r["group"], "tumour/high")
        self.assertTrue(r["results_up_to_date"])

    def test_form_choices(self):
        d = self.client().get("/api/recordings").json()
        self.assertIn("tumour", d["materials"])
        self.assertIn("g", d["units"])
        self.assertIn("new_1", [s["sample"] for s in d["samples"]])


class Speed(unittest.TestCase):
    def test_measured_on_this_computer_or_not_known(self):
        with tempfile.TemporaryDirectory() as cache:
            self.assertIsNone(V.conversion_speed(cache))
            note = V.conversion_note(2_000_000_000, cache)
            self.assertIn("not converted a recording yet, so the time is not known", note)
            self.assertNotRegex(note, r"\d+ minute")
            for i, (mb, secs) in enumerate(((100, 2.0), (300, 2.0), (500, 2.0))):   # 50, 150, 250 MB/s
                with open(os.path.join(cache, f"r{i}.meta.json"), "w") as f:
                    json.dump({"convert_seconds": secs, "source": {"size": mb * 1e6}}, f)
            with open(os.path.join(cache, "fast.meta.json"), "w") as f:              # under 1 s: not counted
                json.dump({"convert_seconds": 0.2, "source": {"size": 1e9}}, f)
            self.assertAlmostEqual(V.conversion_speed(cache), 150.0)
            self.assertEqual(V.conversion_note(int(18e9), cache),
                             "First time only: about 2 minutes for 18.0 GB (measured on this computer).")
            self.assertEqual(V.conversion_note(int(3e9), cache),
                             "First time only: less than a minute for 3.0 GB (measured on this computer).")


# -------------------------------------------------------------------- Open
class OpenJob(Viewer):
    def test_first_open_converts_and_saves_at_85_only(self):
        c = self.client()
        res = self.open_sig(c)
        self.assertTrue(res["converted"])
        self.assertTrue(res["saved"])
        self.assertFalse(res["up_to_date"])
        self.assertEqual(res["rows"], 20 * FS)
        self.assertAlmostEqual(res["duration_s"], 20.0)
        self.assertEqual(res["file_size_bytes"], os.path.getsize(os.path.join(self.root, "rec", "sig.csv")))
        self.assertGreater(res["seconds"], 0)
        self.assertIn("(first time only)", res["sentence"])
        self.assertTrue(res["sentence"].startswith("Opened "))
        self.assertRegex(res["short"], r"^Opened \d+ (KB|MB) in .+ \(first time only\)$")
        self.assertEqual(os.listdir(os.path.join(self.out, "sig")), ["t85"])
        self.assertTrue(os.path.exists(os.path.join(self.out, "sig", "t85", "sig_peaks.csv")))

    def test_second_open_reads_the_results(self):
        c = self.client()
        self.open_sig(c)
        c2 = self.client()                                                 # a new viewer: nothing in memory
        with mock.patch("suctionpeaks.cli.write_analysis", side_effect=AssertionError("must not analyse")):
            res = self.open_sig(c2)
        self.assertTrue(res["up_to_date"])
        self.assertFalse(res["converted"])
        self.assertFalse(res["saved"])
        self.assertIn("(results already up to date)", res["sentence"])
        self.assertNotIn("first time", res["short"])
        again = c2.post("/api/recordings/sig/open").json()                # open already: answered at once
        self.assertTrue(again["ready"])

    def test_progress_reaches_the_end(self):
        c = self.client()
        d = c.post("/api/recordings/sig/open").json()
        j = wait(c, d["job"])
        self.assertEqual(j["progress"], 1.0)
        self.assertEqual(j["state"], "done")
        self.assertEqual(c.get("/api/jobs/current").json()["job"]["id"], j["id"])

    def test_one_job_at_a_time(self):
        c = self.client()
        gate = threading.Event()
        self.app.state.viewer.jobs.start("test", "a long job", lambda job: gate.wait(10) and {})
        try:
            r = c.post("/api/recordings/sig/open")
            self.assertEqual(r.status_code, 409)
            self.assertIn("Another job is running: a long job", r.json()["error"])
            self.assertEqual(c.post("/api/run").status_code, 409)
            self.assertEqual(c.post("/api/recordings/new_1/prepare", params={"for": "volume"}).status_code, 409)
        finally:
            gate.set()

    def test_a_file_that_cannot_be_analysed_gives_a_plain_message(self):
        c = self.client()
        other = os.path.join(self.out, "sig", "t85")
        os.makedirs(other)
        with open(os.path.join(other, "sig_summary.json"), "w") as f:     # results of another recording
            json.dump({"source_path": "/elsewhere/sig.csv", "source_size": 1, "source_fingerprint": "x",
                       "threshold": 85.0}, f)
        j = wait(c, c.post("/api/recordings/sig/open").json()["job"])
        self.assertEqual(j["state"], "failed")
        self.assertIn("different recording", j["message"])
        self.assertNotIn("Traceback", j["message"])


# -------------------------------------------------------------------- card 2: see the peaks
class Peaks(Viewer):
    def setUp(self):
        super().setUp()
        self.c = self.client()
        self.open_sig(self.c)

    def window(self, **q):
        r = self.c.get("/api/recordings/sig/window", params=q)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_overview_starts_at_the_first_peak(self):
        o = self.c.get("/api/recordings/sig/overview").json()
        self.assertLessEqual(len(o["envelope"]["t"]) * 2, V.OVERVIEW_POINTS)
        self.assertAlmostEqual(o["first_peak_s"], 2.0, delta=0.005)
        self.assertEqual(len(o["passes"]), 2)                             # passes from the manifest
        self.assertLess(o["passes"][0]["end_s"], SIG_PLATEAU[0])
        self.assertGreater(o["passes"][1]["start_s"], SIG_PLATEAU[1])
        self.assertTrue(any(p["channel"] == 2 and p["start_s"] < 9.5 < p["end_s"] for p in o["plateaus"]))
        s = json.load(open(os.path.join(self.out, "sig", "t85", "sig_summary.json")))
        self.assertEqual(o["counts"]["peaks_valid"], s["peaks_valid"])
        self.assertEqual(o["counts"]["clusters_valid"], s["clusters_valid"])
        self.assertEqual(o["passes_in_manifest"], 2)
        self.assertEqual(o["counts_note"], "")

    def test_headline_is_the_saved_number_of_peak_clusters(self):
        o = self.c.get("/api/recordings/sig/overview").json()
        s = json.load(open(os.path.join(self.out, "sig", "t85", "sig_summary.json")))
        self.assertEqual(o["headline_count"], s["clusters_valid"])
        self.assertEqual(o["headline"], f"{s['clusters_valid']} peak groups in this recording")
        self.assertNotIn("cluster", o["headline"])

    def test_counts_note_without_a_summary(self):
        os.remove(os.path.join(self.out, "sig", "t85", "sig_summary.json"))
        o = self.c.get("/api/recordings/sig/overview").json()
        self.assertIsNone(o["counts"])
        self.assertEqual(o["counts_note"], "No results for this recording yet: pick it and press Open.")
        self.assertEqual(o["headline"], "The number of peak groups is not known yet.")

    def test_point_limits_and_lengths(self):
        for length in (120, 0.05):
            w = self.window(start=1.0, length=length)
            self.assertLessEqual(len(w["signal"]["t"]), V.WINDOW_POINTS)
        self.assertAlmostEqual(self.window(start=0, length=500)["length_s"], 20.0)   # at most the recording
        self.assertAlmostEqual(self.window(start=0, length=0.001)["length_s"], 0.05, places=4)
        w = self.window(start=1.0, length=0.05)
        self.assertTrue(w["signal"]["every_sample"])
        self.assertEqual(len(w["signal"]["t"]), int(0.05 * FS))

    def test_at_85_the_window_shows_the_saved_table(self):
        w = self.window(start=1.0, length=5.0, threshold=85)
        saved = pd.read_csv(os.path.join(self.out, "sig", "t85", "sig_peaks.csv"))
        heads = saved[saved["valid"] & saved["cluster_head"] & (saved["time_s"] >= w["start_s"]) & (saved["time_s"] < w["end_s"])]
        self.assertEqual([c["time_s"] for c in w["clusters"]], [round(t, 4) for t in heads["time_s"]])
        self.assertEqual([c["cluster"] for c in w["clusters"]], list(heads["cluster"]))
        self.assertEqual(w["note"], "")
        self.assertEqual(w["n_clusters"], 3)                               # 2.0 and 2.02 s are one cluster
        self.assertEqual(w["n_valid"], 4)
        self.assertEqual(w["sentence"], "3 peak clusters in this window; 4 detections merged into them.")

    def test_another_threshold_detects_again_in_the_window_only(self):
        before = tree(self.root, skip=("cache",))
        w = self.window(start=1.0, length=5.0, threshold=350)
        self.assertEqual(w["n_valid"], 2)                                  # only the 400 and 500 peaks
        self.assertTrue(w["ids_local"])
        self.assertIn("threshold 350", w["note"])
        self.assertEqual(w["clusters"][0]["cluster"], 0)
        self.window(start=0.0, length=20.0, threshold=50)
        self.assertEqual(tree(self.root, skip=("cache",)), before)         # a threshold change never writes

    def test_detections_inside_a_plateau_are_marked_and_not_counted(self):
        w = self.window(start=7.0, length=5.0, threshold=85)
        self.assertGreater(w["in_plateau"]["total"], 0)
        self.assertEqual(w["n_clusters"], 0)
        self.assertIn("inside a plateau (grey) are not counted", w["sentence"])

    def test_channel_choice(self):
        w1 = self.window(start=3.5, length=1.0, channel=1)
        w2 = self.window(start=3.5, length=1.0, channel=2)
        self.assertEqual((w1["channel"], w2["channel"]), (1, 2))
        self.assertLess(max(w1["signal"]["y"]), max(w2["signal"]["y"]))   # adc1 is the smaller channel

    def test_bad_numbers_give_a_plain_message(self):
        r = self.c.get("/api/recordings/sig/window", params={"start": "x"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("error", r.json())
        r = self.c.get("/api/recordings/sig/window", params={"threshold": -5})
        self.assertIn("threshold", r.json()["error"])

    def test_not_open_yet(self):
        r = self.c.get("/api/recordings/new_1/window")
        self.assertEqual(r.status_code, 409)
        self.assertIn("press Open", r.json()["error"])


class SmallAndLarge(Viewer):
    """A small one-pass recording and a larger recording with three suction passes."""

    def setUp(self):
        super().setUp()
        self.copy(self.small, "rec/one_pass.csv")
        self.copy(self.large, "rec/three_passes.csv")
        self.row("one_pass", "rec/one_pass.csv", material="phantom", conc="low", unit="ml", passes="1", sample="a")
        self.row("three_passes", "rec/three_passes.csv", material="phantom", conc="low", unit="ml", passes="3",
                 sample="b")
        self.write_manifest()

    def test_each_opens_with_its_passes_and_headline(self):
        c = self.client()
        for rid, passes, seconds in (("one_pass", 1, 5.0), ("three_passes", 3, 60.0)):
            res = self.open_id(c, rid)
            self.assertAlmostEqual(res["duration_s"], seconds)
            o = c.get(f"/api/recordings/{rid}/overview").json()
            self.assertEqual(len(o["passes"]), passes, rid)
            s = json.load(open(os.path.join(self.out, rid, "t85", f"{rid}_summary.json")))
            self.assertEqual(o["headline"], V.peaks_headline(s["clusters_valid"]))
            self.assertGreater(s["clusters_valid"], 0)
        big = os.path.getsize(os.path.join(self.root, "rec", "three_passes.csv"))
        self.assertGreater(big, os.path.getsize(os.path.join(self.root, "rec", "one_pass.csv")))


# -------------------------------------------------------------------- a file that is not in the manifest
class NewFile(Viewer):
    def setUp(self):
        super().setUp()
        self.copy(self.small, "rec/found_later")                          # no ending, no manifest row
        self.c = self.client()
        self.token = self.c.get("/api/recordings").json()["unlisted"][0]["token"]

    def open_new(self):
        d = self.c.post(f"/api/new/{self.token}/open").json()
        if d["ready"]:
            return d["result"]
        j = wait(self.c, d["job"])
        self.assertEqual(j["state"], "done", j["message"])
        return j["result"]

    def test_open_and_see_the_peaks_without_writing(self):
        with open(self.manifest, "rb") as f:
            manifest = f.read()
        before = tree(self.root, skip=("cache",))
        res = self.open_new()
        self.assertTrue(res["new"])
        self.assertFalse(res["saved"])
        o = self.c.get(f"/api/new/{self.token}/overview").json()
        self.assertGreater(o["headline_count"], 0)
        self.assertEqual(o["headline"], V.peaks_headline(o["headline_count"]))
        self.assertEqual(len(o["passes"]), 1)
        w = self.c.get(f"/api/new/{self.token}/window", params={"start": 1.0, "length": 2.0}).json()
        self.assertGreater(w["n_clusters"], 0)
        self.c.get(f"/api/new/{self.token}/window", params={"start": 1.0, "length": 2.0, "threshold": 300})
        self.assertEqual(tree(self.root, skip=("cache",)), before)        # nothing written for a new file
        with open(self.manifest, "rb") as f:
            self.assertEqual(f.read(), manifest)

    def test_tokens_only(self):
        for url in ("/api/new/" + "0" * 20 + "/open", "/api/new/..%2Fmanifest.csv/open", "/api/new/%2Fetc%2Fpasswd/open"):
            r = self.c.post(url)
            self.assertEqual(r.status_code, 404, url)
            self.assertIn("error", r.json())
        r = self.c.get(f"/api/new/{self.token}/overview")
        self.assertEqual(r.status_code, 409)
        self.assertIn("press Open", r.json()["error"])

    def test_after_the_form_it_has_an_id_and_opens_with_results(self):
        self.open_new()
        r = self.c.post("/api/manifest/add", json={"token": self.token, "material": "phantom", "concentration": "low",
                                                   "unit": "ml", "passes": "1"})
        self.assertEqual(r.status_code, 200, r.text)
        rid = r.json()["id"]
        self.assertEqual(rid, "found_later")
        self.assertEqual(self.c.get("/api/recordings").json()["unlisted"], [])
        res = self.open_id(self.c, rid)
        self.assertTrue(res["saved"])
        self.assertTrue(os.path.exists(os.path.join(self.out, rid, "t85", f"{rid}_peaks.csv")))


# -------------------------------------------------------------------- the form (manifest.add_rows)
class Add(Viewer):
    def setUp(self):
        super().setUp()
        with open(os.path.join(self.root, "rec", "sig.csv"), "rb") as f:
            head = f.read(4000)
        with open(os.path.join(self.root, "rec", "tumour_B"), "wb") as f:
            f.write(head[: head.rindex(b"\n") + 1])
        self.c = self.client()
        self.token = self.c.get("/api/recordings").json()["unlisted"][0]["token"]
        with open(self.manifest, "rb") as f:
            self.original = f.read()

    def test_add_appends_one_row(self):
        r = self.c.post("/api/manifest/add", json={"token": self.token, "material": "tumour", "concentration": "high",
                                                   "sample": "B"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("Added \"tumour_B\"", r.json()["sentence"])
        with open(self.manifest, "rb") as f:
            now = f.read()
        self.assertTrue(now.startswith(self.original))
        self.assertEqual(now[len(self.original):].count(b"\n"), 1)
        row = next(x for x in self.c.get("/api/recordings").json()["recordings"] if x["id"] == "tumour_B")
        self.assertEqual(row["amount"], "to estimate")
        self.assertEqual(row["tag"], "tumour, amount unknown")
        self.assertIn(VIEWER_SOURCE, now.decode())
        self.assertEqual(self.c.get("/api/recordings").json()["unlisted"], [])

    def test_the_same_sample_as_another_recording(self):
        r = self.c.post("/api/manifest/add", json={"token": self.token, "material": "tumour", "concentration": "high",
                                                   "sample": "new_1"})
        self.assertEqual(r.status_code, 200, r.text)
        s = {x["sample"]: x["ids"] for x in self.c.get("/api/recordings").json()["samples"]}
        self.assertEqual(s["new_1"], ["new_1", "tumour_B"])

    def test_a_bad_amount_is_refused_and_nothing_changes(self):
        r = self.c.post("/api/manifest/add", json={"token": self.token, "material": "tumour", "amount": "lots",
                                                   "unit": "g"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("is not a number", r.json()["error"])
        r = self.c.post("/api/manifest/add", json={"token": self.token, "material": ""})
        self.assertIn("\"What is it\" is empty", r.json()["error"])
        self.assertNotIn("--", r.json()["error"])
        with open(self.manifest, "rb") as f:
            self.assertEqual(f.read(), self.original)

    def test_unknown_token_and_a_path_field_are_refused(self):
        r = self.c.post("/api/manifest/add", json={"token": "0" * 20, "material": "tumour"})
        self.assertEqual(r.status_code, 404)
        r = self.c.post("/api/manifest/add", json={"token": self.token, "material": "tumour", "path": "/etc/passwd"})
        self.assertEqual(r.status_code, 400)
        self.assertIn('the field "path" is not allowed', r.json()["error"])
        with open(self.manifest, "rb") as f:
            self.assertEqual(f.read(), self.original)


# -------------------------------------------------------------------- refusals and errors
class Refusals(Viewer):
    def test_no_path_from_the_browser(self):
        c = self.client()
        before = tree(self.root, skip=("cache", "out"))
        r = c.get("/api/recordings/nope/overview")
        self.assertEqual(r.json()["error"], "There is no recording with the id \"nope\" in the manifest.")
        for url in ("/api/recordings/..%2Fmanifest.csv/overview", "/api/recordings/%2Fetc%2Fpasswd/open",
                    "/api/recordings/nope/window", "/api/recordings/..%2F..%2Frec%2Fsig.csv/overview",
                    "/api/recordings/..%2Fmanifest.csv/volume", "/api/recordings/%2Fetc%2Fpasswd/predict",
                    "/api/recordings/..%2Fmanifest.csv/prepare"):
            r = c.post(url) if url.endswith(("/open", "/predict", "/prepare")) else c.get(url)
            self.assertEqual(r.status_code, 404, url)
            self.assertIn("error", r.json())
            self.assertNotIn("Traceback", r.text)
        for url in ("/results/..%2Fmanifest.csv", "/results/%2E%2E/manifest.csv", "/results/..%2F..%2Fetc%2Fpasswd"):
            r = c.get(url)
            self.assertEqual(r.status_code, 404, url)
            self.assertNotIn("id,path", r.text)
        self.assertEqual(tree(self.root, skip=("cache", "out")), before)

    def test_manifest_problems_are_full_sentences(self):
        self.row("ghost", "rec/ghost.csv", sample="ghost")
        self.write_manifest()
        r = self.client().get("/api/recordings")
        self.assertEqual(r.status_code, 400)
        self.assertRegex(r.json()["error"], r'row \d+ \(id ghost\): the file "rec/ghost\.csv" does not exist\. '
                                            r'Correct the manifest and reload the page\.$')
        self.assertNotIn("does not exist Correct", r.json()["error"])

    def test_removed_routes_are_gone(self):
        c = self.client()
        for method, url in (("get", "/api/calibration"), ("get", "/api/predict/samples"), ("post", "/api/predict")):
            r = getattr(c, method)(url)
            self.assertIn(r.status_code, (404, 405), url)
            self.assertIn("error", r.json())

    def test_unexpected_errors_are_plain(self):
        c = self.client()
        with mock.patch.object(self.app.state.viewer, "rows", side_effect=RuntimeError("boom")), \
                contextlib.redirect_stderr(io.StringIO()):
            r = c.get("/api/recordings")
        self.assertEqual(r.status_code, 500)
        self.assertIn("Something went wrong on the server (RuntimeError: boom)", r.json()["error"])
        self.assertNotIn("Traceback", r.text)

    def test_a_manifest_problem_is_plain(self):
        self.rows[0]["passes"] = "two"
        self.write_manifest()
        r = self.client().get("/api/recordings")
        self.assertEqual(r.status_code, 400)
        self.assertIn("passes \"two\" is not a whole number", r.json()["error"])

    def test_missing_results_index(self):
        r = self.client().get("/results/index.html")
        self.assertEqual(r.status_code, 404)
        self.assertIn("There is no results index yet", r.text)

    def test_a_bad_purpose_is_refused(self):
        r = self.client().post("/api/recordings/new_1/prepare", params={"for": "../x"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("volume or size", r.json()["error"])


# -------------------------------------------------------------------- card 3: estimate the volume
class Volume(Viewer):
    """A phantom/high group with three passes per recording and the tumour/high group, both calibrated."""

    def setUp(self):
        super().setUp()
        self.add_group("phantom", "high", "ml", [1, 2, 3], 100, passes=3, seed=4)
        self.unknown("blank_ml", material="phantom", conc="high", events=200, passes=3, unit="ml", seed=12)
        self.write_manifest()
        self.calibrate()
        self.c = self.client()

    def volume(self, rid):
        r = self.c.get(f"/api/recordings/{rid}/volume")
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def direct(self, rid, group):
        from suctionpeaks.manifest import read_manifest
        m = read_manifest(self.manifest, self.cache)
        peaks, _ = load_peaks(m, self.out, 85)
        cal = E.read_calibration(os.path.join(self.out, "calibration", group))
        return E.estimate_one(rid, m[m["id"] == rid], peaks, cal)

    def test_one_pass_with_a_known_amount(self):
        d = self.volume("tumour_high_0_0")
        self.assertEqual(d["state"], "ready")
        want = self.direct("tumour_high_0_0", "tumour_high")["estimate"]["n_clu"]
        self.assertAlmostEqual(d["estimate"], want)
        self.assertEqual(d["sentence"], f"Estimated amount: {E.fmt(want, 'g')}")       # g is not a volume
        self.assertEqual(d["per_pass"], "")
        self.assertEqual(d["known_line"], f"Known amount: 1 g; difference: {want - 1:+.2f} g")

    def test_several_passes(self):
        d = self.volume("phantom_high_1_0")
        want = self.direct("phantom_high_1_0", "phantom_high")["estimate"]["n_clu"]
        self.assertTrue(d["sentence"].startswith("Estimated volume: "))
        self.assertTrue(d["sentence"].endswith(" ml"))
        self.assertEqual(len(d["per_pass_values"]), 3)
        self.assertAlmostEqual(float(np.mean(d["per_pass_values"])), want)            # the same arithmetic
        self.assertEqual(d["per_pass"], "per suction pass: " + ", ".join(E.fmt(x) for x in d["per_pass_values"]) + " ml")
        self.assertTrue(d["known_line"].startswith("Known amount: 2 ml; difference: "))

    def test_no_amount(self):
        d = self.volume("blank_ml")
        self.assertEqual(d["state"], "ready")
        self.assertEqual(d["known_line"], "")
        self.assertEqual(len(d["per_pass_values"]), 3)
        self.assertEqual((d["setup_line"], d["loo_line"]), ("", ""))

    def test_a_calibration_recording_says_so_and_shows_its_left_out_estimate(self):
        from suctionpeaks.viewer_api import CALIBRATION_NOTE
        self.assertEqual(CALIBRATION_NOTE, "This recording was used to set up the method, so the difference is "
                                           "smaller than for a new recording.")
        d = self.volume("phantom_high_1_0")
        self.assertEqual(d["setup_line"], CALIBRATION_NOTE)
        with open(os.path.join(self.out, "calibration", "phantom_high", "estimates.csv"), newline="") as f:
            loo = np.mean([float(r["loo_n_clu"]) for r in csv.DictReader(f) if r["file"] == "phantom_high_1_0"])
        self.assertEqual(d["loo_line"], "Estimated without this recording's sample in the method (leave one sample "
                                        f"out): {E.fmt(loo, 'ml')}; difference: {loo - 2:+.2f} ml")

    def test_more_information(self):
        m = self.volume("phantom_high_1_0")["more"]
        self.assertTrue(m["group_sentence"].startswith("phantom/high: "))
        self.assertEqual(m["report"], "/results/calibration/phantom_high/report.html")
        self.assertEqual(self.c.get(m["report"]).status_code, 200)
        self.assertTrue(m["checks"])
        self.assertTrue(all(re.search(r"(?<![A-Za-z0-9_])phantom_high_1_0(?![A-Za-z0-9_])", x) for x in m["checks"]))
        self.assertIn("Everything is up to date now", m["update"])
        self.assertTrue(m["index"])

    def test_a_reference_row_and_a_kind_without_known_amounts(self):
        self.copy(self.small, "rec/ref.csv")
        self.row("ref", "rec/ref.csv", material="reference", conc="", amount="", unit="", sample="ref")
        self.write_manifest()
        ref = self.volume("ref")
        self.assertEqual(ref["state"], "none")
        self.assertTrue(ref["reason"].startswith("No volume is estimated for this recording because it is marked as "
                                                 "a reference."))
        self.assertIn("A volume is worked out by comparing", ref["reason"])
        self.assertTrue(ref["reason"].endswith(KNOWN_AMOUNT_HELP))
        d = self.volume("sig")
        self.assertEqual(d["reason"], "There are no recordings of phantom (low concentration) with a known amount, so "
                                      "there is nothing to compare this recording with yet.\n" + KNOWN_AMOUNT_HELP)

    def test_a_group_that_can_never_be_calibrated_says_why_without_a_job(self):
        self.add_group("tumour", "middle", "g", [2, 2], 60, seed=7)
        self.unknown("lump", conc="middle", seed=13)
        self.write_manifest()
        d = self.volume("lump")
        self.assertEqual(d["state"], "none")
        self.assertIn("only one amount (2 g)", d["reason"])
        self.assertTrue(self.c.post("/api/recordings/lump/prepare", params={"for": "volume"}).json()["ready"])


class Checks(unittest.TestCase):
    def test_check_lines_by_whole_word(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "check_report.txt")
            with open(p, "w") as f:
                f.write("Checks of \"m.csv\"\n\n"
                        "OK    b passes      a_1: 1 declared, 1 found\n"
                        "WARN  b passes      a_1_again: 1 declared, 2 found\n"
                        "                    ids: a_1_again\n"
                        "OK    c replicates  group 2 ml: 2 recordings (a_1 3.0, b 3.1)\n")
            self.assertEqual(V.check_lines(p, "a_1"), ["OK    b passes      a_1: 1 declared, 1 found",
                                                      "OK    c replicates  group 2 ml: 2 recordings (a_1 3.0, b 3.1)"])
            self.assertEqual(V.check_lines(p, "a_1_again"), ["WARN  b passes      a_1_again: 1 declared, 2 found\n"
                                                            "                    ids: a_1_again"])
            self.assertEqual(V.check_lines(os.path.join(tmp, "none.txt"), "a_1"), [])

    def test_update_sentence_uses_the_times_of_this_computer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "out")
            os.makedirs(os.path.join(out, "x", "t85"))
            with open(os.path.join(out, "x", "t85", "x_summary.json"), "w") as f:
                json.dump({"timings": {"total_s": 75.0}}, f)
            cache = os.path.join(tmp, "cache")
            self.assertIn("Everything is up to date now", V.update_sentence([("x", "x.csv", True)], out, 85, cache))
            self.assertTrue(V.update_sentence([("x", "x.csv", False)], out, 85, cache)
                            .endswith("1 recording needs to be read again: usually about 1 min 15 s on this computer."))
            text = V.update_sentence([("x", "x.csv", False), ("y", os.path.join(tmp, "y.csv"), False)], out, 85,
                                     cache)
            self.assertTrue(text.endswith("2 recordings need to be read again: about 1 min 15 s on this computer, plus "
                                          "1 that has not been timed yet."), text)


# -------------------------------------------------------------------- preparing by itself
class Prepare(Viewer):
    def setUp(self):
        super().setUp()
        self.add_group("phantom", "high", "ml", [1, 2, 3], 80, seed=4)
        self.write_manifest()
        self.c = self.client()

    def prepare(self, rid, purpose="volume"):
        d = self.c.post(f"/api/recordings/{rid}/prepare", params={"for": purpose}).json()
        if d.get("ready"):
            return d
        j = wait(self.c, d["job"])
        self.assertEqual(j["state"], "done", j["message"] + "\n".join(j["log"]))
        return j

    def why(self, rid="new_1"):
        d = self.c.get(f"/api/recordings/{rid}/volume").json()
        self.assertEqual(d["state"], "prepare", d)
        return d["why"]

    def test_first_time_only_and_the_same_code_as_run(self):
        from suctionpeaks import run as R

        self.assertEqual(self.why(), "Preparing the volume estimate; first time only")
        with mock.patch.object(R, "analyse_rows", wraps=R.analyse_rows) as a, \
                mock.patch.object(R, "calibrate_groups", wraps=R.calibrate_groups) as cg:
            j = self.prepare("new_1")
        self.assertEqual(j["result"]["purpose"], "volume")
        self.assertEqual(cg.call_count, 1)
        self.assertEqual(cg.call_args.kwargs["only"], {("tumour", "high"), ("phantom", "high")})   # its phantom line
        self.assertEqual(a.call_count, 0)                                  # every needed row was up to date
        self.assertEqual(self.c.get("/api/recordings/new_1/volume").json()["state"], "ready")
        self.assertTrue(self.c.post("/api/recordings/new_1/prepare", params={"for": "volume"}).json()["ready"])

    def test_reasons_in_plain_words(self):
        self.prepare("new_1")
        path = os.path.join(self.out, "calibration", "tumour_high", "calibration.json")
        with open(path) as f:
            original = json.load(f)
        changed = dict(original, thresholds=[50.0])
        with open(path, "w") as f:
            json.dump(changed, f)
        self.assertEqual(self.why(), "Preparing the volume estimate: it was made with another peak threshold")
        with open(path, "w") as f:
            json.dump(original, f)
        self.assertEqual(self.c.get("/api/recordings/new_1/volume").json()["state"], "ready")
        peaks = os.path.join(self.out, "tumour_high_0_0", "t85", "tumour_high_0_0_peaks.csv")
        later = os.path.getmtime(path) + 60
        os.utime(peaks, (later, later))
        self.assertEqual(self.why(), "Preparing the volume estimate: a recording has changed since it was made")
        self.prepare("new_1")
        self.rows[0]["passes"] = "2"
        self.write_manifest()
        self.assertEqual(self.why(), "Preparing the volume estimate: the list of recordings has changed since it was made")
        d = self.c.post("/api/recordings/new_1/predict").json()
        self.assertEqual(d, {"state": "prepare", "why": "Preparing the size prediction: the list of recordings has "
                                                        "changed since it was made"})

    def test_a_recording_that_was_not_read_yet(self):
        self.prepare("new_1")
        self.copy(self.small, "rec/late.csv")
        self.row("late", "rec/late.csv", sample="late")
        self.write_manifest()
        self.assertEqual(self.why("late"), "Preparing the volume estimate: this recording has not been read yet")
        from suctionpeaks import run as R
        with mock.patch.object(R, "calibrate_groups", side_effect=AssertionError("not needed")), \
                mock.patch.object(R, "analyse_rows", wraps=R.analyse_rows) as a:
            j = self.prepare("late")
        self.assertEqual(a.call_args.kwargs["only"], ["late"])
        self.assertTrue(any("1 of 1 recordings read" in j["stage"] or "late" in x for x in j["log"]))
        self.assertTrue(os.path.exists(os.path.join(self.out, "late", "t85", "late_peaks.csv")))
        self.assertIn(self.c.get("/api/recordings/late/volume").json()["state"], ("ready", "none"))


# -------------------------------------------------------------------- card 4: predict a size
class Predict(Viewer):
    def setUp(self):
        super().setUp()
        self.calibrate()
        self.c = self.client()

    def predict(self, rid):
        for _ in range(3):
            r = self.c.post(f"/api/recordings/{rid}/predict")
            self.assertEqual(r.status_code, 200, r.text)
            d = r.json()
            if d["state"] != "prepare":
                return d
            p = self.c.post(f"/api/recordings/{rid}/prepare", params={"for": "size"}).json()
            if not p.get("ready"):
                j = wait(self.c, p["job"])
                self.assertEqual(j["state"], "done", j["message"])
        raise AssertionError("still not ready after preparing")

    def direct(self, sample):
        from suctionpeaks.manifest import read_manifest
        m = read_manifest(self.manifest, self.cache)
        peaks, _ = load_peaks(m, self.out, 85)
        cal = E.read_calibration(os.path.join(self.out, "calibration", "tumour_high"))
        done, _ = E.estimate_samples(m, [sample], peaks, {"tumour/high": cal}, ["tumour/high"])
        return done[0]

    def test_the_answer_is_the_estimate_command_answer(self):
        r = self.predict("new_1")
        self.assertEqual(r["state"], "ready")
        want = self.direct("new_1")
        self.assertEqual(r["block"], want["block"])
        x, t = want["estimate"]["n_clu"], want["typical"]
        self.assertAlmostEqual(r["estimate"], x)
        self.assertEqual(r["headline"], f"Predicted size: {E.fmt(x, 'g')} (likely between {E.fmt(max(0, x - t))} and "
                                        f"{E.fmt(x + t, 'g')})")
        self.assertFalse(r["not_reliable"])
        self.assertEqual(r["warnings"], [])
        self.assertEqual((r["known_line"], r["loo_line"], r["guard_sentence"], r["unconfirmed_line"]), ("", "", "", ""))
        self.assertEqual(r["in_range"], want["in_range"])
        folder = os.path.join(self.out, "viewer")
        with open(os.path.join(folder, "predict_new_1.txt"), encoding="utf-8") as f:
            self.assertEqual(f.read(), want["block"] + "\n")
        self.assertTrue(os.path.exists(os.path.join(folder, "predict_new_1.png")))
        self.assertEqual(self.c.get(r["figure"]).status_code, 200)
        self.assertEqual(self.c.get(r["text_file"]).text, want["block"] + "\n")

    def test_the_whole_sample_of_the_recording(self):
        self.unknown("new_1b", events=110, seed=10, sample="new_1")
        self.write_manifest()
        a, b = self.predict("new_1"), self.predict("new_1b")
        self.assertEqual(a["ids"], ["new_1", "new_1b"])
        self.assertEqual(a["headline"], b["headline"])

    def test_predict_writes_only_its_two_files(self):
        before = tree(self.out, skip=("viewer",))
        self.predict("new_1")
        self.assertEqual(tree(self.out, skip=("viewer",)), before)
        self.assertEqual(sorted(os.listdir(os.path.join(self.out, "viewer"))), ["predict_new_1.png", "predict_new_1.txt"])

    def test_a_level_guard_makes_it_not_reliable_and_says_why(self):
        self.unknown("strong", events=120, height=600.0, seed=11)
        self.write_manifest()
        r = self.predict("strong")
        self.assertTrue(r["not_reliable"])
        self.assertTrue(r["headline"].endswith(" (not reliable)"))
        self.assertRegex(r["guard_sentence"], r"^This sample's peaks are \d+ percent stronger than in the samples the "
                                              r"method was made from, so the answer may be wrong\.$")
        self.assertTrue(any("stronger than the calibration samples" in w for w in r["warnings"]))
        self.assertIn("NOT RELIABLE", r["block"])
        self.assertEqual(r["unconfirmed_line"], "")

    def test_unconfirmed_facts_add_only_the_grey_line(self):
        """Unconfirmed facts are not a guard: no "(not reliable)", one grey line, the warning stays in the details."""
        self.rows = []
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source="file name (unconfirmed)")
        self.unknown("new_1", events=120, seed=9)
        self.write_manifest()
        self.calibrate()
        r = self.predict("new_1")
        self.assertFalse(r["not_reliable"])
        self.assertFalse(r["headline"].endswith("(not reliable)"))
        self.assertEqual(r["unconfirmed_line"], "Based on tumour weights that are not confirmed.")
        self.assertEqual(r["guard_sentence"], "")
        self.assertTrue(any("not confirmed" in w for w in r["warnings"]))

    def test_a_known_amount_shows_the_difference_and_the_left_out_estimate(self):
        r = self.predict("tumour_high_1_0")
        x = r["estimate"]
        self.assertEqual(r["known_line"], f"Known amount: 2 g; difference: {x - 2:+.2f} g")
        self.assertIsNotNone(r["loo"])
        self.assertEqual(r["loo_line"], f"Estimated without this sample in the method (leave one sample out): "
                                        f"{E.fmt(r['loo'], 'g')}; difference: {r['loo'] - 2:+.2f} g")
        from suctionpeaks.viewer_api import CALIBRATION_NOTE
        self.assertEqual(r["setup_line"], CALIBRATION_NOTE)
        self.assertEqual(self.predict("new_1")["setup_line"], "")        # a sample to predict: no such line

    def test_no_calibration_gives_one_sentence(self):
        r = self.predict("sig")
        self.assertEqual(r, {"state": "none", "reason": "There are no recordings of phantom (low concentration) with a "
                             "known amount, so there is nothing to compare this recording with yet.\n"
                             + KNOWN_AMOUNT_HELP})

    def test_a_recording_without_results_is_analysed_first(self):
        self.copy(self.small, "rec/late.csv")
        self.row("late", "rec/late.csv", sample="late")
        self.write_manifest()
        self.assertEqual(self.c.post("/api/recordings/late/predict").json()["state"], "prepare")
        r = self.predict("late")
        self.assertTrue(os.path.exists(os.path.join(self.out, "late", "t85", "late_peaks.csv")))
        self.assertIn(r["state"], ("ready", "none"))

    def test_unknown_recording(self):
        r = self.c.post("/api/recordings/nope/predict")
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"], "There is no recording with the id \"nope\" in the manifest.")


# -------------------------------------------------------------------- Update all results (the old Run everything)
class UpdateAll(Viewer):
    def test_update_all_results_job(self):
        c = self.client()
        d = c.post("/api/run").json()
        j = wait(c, d["job"], timeout=300)
        self.assertEqual(j["state"], "done", j["message"] + "\n".join(j["log"]))
        self.assertEqual(j["title"], "Update all results")
        log = "\n".join(j["log"])
        self.assertIn("SUMMARY", log)
        self.assertIn("[ 1/", log)
        self.assertIn(j["result"]["exit_code"], (0, 1))
        self.assertTrue(os.path.exists(os.path.join(self.out, "index.html")))
        self.assertTrue(os.path.exists(os.path.join(self.out, "calibration", "tumour_high", "calibration.json")))
        later = c.get(f"/api/jobs/{j['id']}", params={"since": j["next"]}).json()["job"]
        self.assertEqual(later["log"], [])                                 # the log is sent once
        self.assertEqual(c.get("/results/index.html").status_code, 200)
        self.assertIn("The last update took", c.get("/api/recordings/new_1/volume").json()["more"]["update"])


# -------------------------------------------------------------------- folder mode and the command line
class FolderAndCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        make_signal(os.path.join(self.root, "recordings", "no_ending"), seconds=3)

    def tearDown(self):
        self.tmp.cleanup()

    def test_folder_mode_lists_by_content(self):
        from suctionpeaks.server import create_app

        c = TestClient(create_app(os.path.join(self.root, "recordings"), os.path.join(self.root, "cache")))
        d = c.get("/api/recordings").json()
        self.assertEqual(d["mode"], "folder")
        self.assertEqual([r["id"] for r in d["recordings"]], ["no_ending"])
        self.assertEqual(d["recordings"][0]["tag"], "not described")
        self.assertEqual(c.get("/api/files").json(), [])                  # the old route lists .csv files only, as before
        self.assertEqual(c.get("/api/recordings/no_ending/volume").json(), {"state": "none", "reason": FOLDER_REASON})
        self.assertEqual(c.post("/api/recordings/no_ending/predict").json(), {"state": "none", "reason": FOLDER_REASON})
        r = c.post("/api/run")
        self.assertEqual(r.status_code, 400)
        self.assertIn("needs a manifest", r.json()["error"])
        j = wait(c, c.post("/api/recordings/no_ending/open").json()["job"])
        self.assertEqual(j["state"], "done", j["message"])
        self.assertFalse(os.path.exists(os.path.join(self.root, "results")))   # folder mode writes no results
        o = c.get("/api/recordings/no_ending/overview").json()
        self.assertEqual(o["headline"], V.peaks_headline(o["headline_count"]))

    def serve(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("uvicorn.run") as run, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["serve", *argv])
        return code, run, out.getvalue() + err.getvalue()

    def test_serve_with_a_manifest(self):
        m = os.path.join(self.root, "manifest.csv")
        with open(m, "w") as f:
            f.write("id,path,material,concentration,amount,unit,passes,sample,source,notes\n"
                    "a,recordings/no_ending,tumour,high,,,1,a,lab,\n")
        code, run, text = self.serve("--manifest", m, "--out", os.path.join(self.root, "out"), "--port", "8123")
        self.assertEqual(code, 0, text)
        app = run.call_args.args[0]
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(run.call_args.kwargs["port"], 8123)
        self.assertEqual(app.state.viewer.mode, "manifest")
        self.assertIn("http://127.0.0.1:8123", text)

    def test_serve_old_data_dir_option(self):
        code, run, text = self.serve("--data-dir", os.path.join(self.root, "recordings"))
        self.assertEqual(code, 0, text)
        self.assertEqual(run.call_args.args[0].state.viewer.mode, "folder")

    def test_serve_listens_on_this_computer_only(self):
        code, run, text = self.serve("--host", "0.0.0.0", "--data-dir", self.root)
        self.assertEqual(code, 2)
        self.assertIn("listens on 127.0.0.1 only", text)
        run.assert_not_called()
        code, run, _ = self.serve("--host", "localhost", "--data-dir", self.root)
        self.assertEqual(code, 0)
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")

    def test_serve_without_a_manifest(self):
        cwd = os.getcwd()
        os.chdir(self.root)
        try:
            code, run, text = self.serve()
        finally:
            os.chdir(cwd)
        self.assertEqual(code, 2)
        self.assertIn("No manifest at \"manifest.csv\"", text)


# -------------------------------------------------------------------- small parts
class Parts(unittest.TestCase):
    def test_open_sentences(self):
        made_up = dict(file_size_bytes=123_000_000, rows=1_000_000, duration_s=100.0, seconds=4.2)
        self.assertEqual(V.open_short(dict(made_up, converted=True)), "Opened 123 MB in 4 s (first time only)")
        self.assertEqual(V.open_short(made_up), "Opened 123 MB in 4 s")
        self.assertTrue(V.open_sentence(dict(made_up, converted=True)).startswith("Opened 123 MB in 4 s (first time only). "))
        self.assertEqual(V.open_sentence(dict(made_up, up_to_date=True)),
                         "Opened in 4 s (results already up to date). 123 MB, 1,000,000 rows, 1 min 40 s of recording.")

    def test_headline_and_tags(self):
        self.assertEqual(V.peaks_headline(0), "No peak groups in this recording")
        self.assertEqual(V.peaks_headline(1), "1 peak group in this recording")
        self.assertEqual(V.peaks_headline(1234), "1,234 peak groups in this recording")
        self.assertEqual(V.peaks_headline(None), "The number of peak groups is not known yet.")
        self.assertEqual(V.recording_tag("tumour", 2.0, "g", "calibrate"), "tumour, 2 g")
        self.assertEqual(V.recording_tag("tumour", float("nan"), "g", "estimate"), "tumour, amount unknown")
        self.assertEqual(V.recording_tag("reference", float("nan"), "", "reference"), "reference")
        self.assertEqual(V.recording_tag("", float("nan"), "", "reference"), "not described")

    def test_guard_sentence(self):
        self.assertEqual(guard_sentence(dict(level_differs=False, setup_differs=False, level_ratio=1.0)), "")
        self.assertEqual(guard_sentence(dict(level_differs=True, setup_differs=False, level_ratio=0.5)),
                         "This sample's peaks are 50 percent weaker than in the samples the method was made from, so "
                         "the answer may be wrong.")
        self.assertEqual(guard_sentence(dict(level_differs=False, setup_differs=True, level_ratio=1.0)),
                         "This sample's two sensor channels compare differently than in those samples (it may have "
                         "been recorded with another setup), so the answer may be wrong.")
        both = guard_sentence(dict(level_differs=True, setup_differs=True, level_ratio=1.5))
        self.assertEqual(both.count("."), 1)                                           # one sentence
        self.assertIn("50 percent stronger", both)
        self.assertIn(", and its two sensor channels", both)

    def test_jobs_keep_their_log_and_fail_plainly(self):
        from suctionpeaks.viewer_jobs import JobError

        runner = JobRunner()

        def fn(job):
            job.log("one\ntwo")
            raise JobError("it stopped, in plain words")
        job = runner.start("t", "test", fn)
        while job.state == "running":
            time.sleep(0.01)
        d = job.to_dict()
        self.assertEqual((d["state"], d["message"], d["log"]), ("failed", "it stopped, in plain words", ["one", "two"]))
        self.assertEqual(job.to_dict(since=1)["log"], ["two"])

    def test_run_stages(self):
        from suctionpeaks.viewer_api import run_stage

        self.assertEqual(run_stage('[ 3/12] "x": up to date')[0], "Analysing recording 3 of 12")
        self.assertEqual(run_stage("SUMMARY")[0], "Writing the summary")
        self.assertIsNone(run_stage("anything else"))

    def test_envelope_keeps_the_extremes(self):
        blocks = np.zeros((10_000, 2, 3), dtype=np.float32)
        blocks[1234, 1, 2] = 999
        blocks[4321, 0, 0] = -5
        e = V.envelope(blocks)
        self.assertLessEqual(len(e["t"]) * 2, V.OVERVIEW_POINTS)
        self.assertEqual(max(e["max2"]), 999)
        self.assertEqual(min(e["min1"]), -5)


class MarkerLimit(unittest.TestCase):
    def test_at_most_3000_markers_per_trace(self):
        class Rec:
            n, duration = 20 * FS, 20.0
            data = np.zeros((20 * FS, 2), dtype=np.int16)
        t = np.linspace(0.001, 19.9, 5000)
        peaks = pd.DataFrame(dict(time_s=t, height2=100.0, height1=30.0, width_ms=5.0, delay_ms=2.0, valid=True,
                                  cluster=np.arange(5000), cluster_head=True))
        base = np.zeros((200, 2))
        w = V.window(Rec(), base, [], peaks, 0, 20, 85, 2, 85)
        self.assertEqual(len(w["heads"]["t"]), V.MARKER_LIMIT)
        self.assertEqual(w["heads"]["total"], 5000)
        self.assertTrue(any("Showing 3000 of 5000 cluster heads" in x for x in w["caps"]))
        self.assertEqual(len(w["clusters"]), V.MARKER_LIMIT)


if __name__ == "__main__":
    unittest.main()
