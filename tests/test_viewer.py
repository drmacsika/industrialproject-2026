"""The web viewer (suctionpeaks.viewer_api): every route, in a temporary project. The real data, results/ and
manifest.csv are never touched."""
import contextlib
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
from suctionpeaks.viewer_api import VIEWER_SOURCE, create_viewer
from suctionpeaks.viewer_jobs import JobRunner
from test_estimate import EstimateProject

STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "suctionpeaks", "static")
SIG_PEAKS = [(2.0, 300), (2.02, 200), (3.0, 400), (4.0, 500), (14.0, 300), (15.0, 600), (16.0, 350)]
SIG_PLATEAU = (8.0, 11.0)


def make_signal(path, seconds=20, seed=3):
    """A recording with two bursts (two passes, 10 s apart), a pair of detections 20 ms apart (one cluster) and a
    plateau on both channels."""
    rng = np.random.default_rng(seed)
    n = seconds * FS
    t = np.arange(n) / FS
    a1 = 505 + rng.normal(0, 3, n)
    a2 = 675 + rng.normal(0, 3, n)
    for tp, h in SIG_PEAKS:
        a2 += h * np.exp(-0.5 * ((t - tp) / 0.0025) ** 2)
        a1 += 0.35 * h * np.exp(-0.5 * ((t - tp - 0.004) / 0.0025) ** 2)
    m = (t >= SIG_PLATEAU[0]) & (t < SIG_PLATEAU[1])
    a2[m] += 200 + rng.normal(0, 40, m.sum())
    a1[m] += 70 + rng.normal(0, 14, m.sum())
    arr = np.stack([a1, a2], axis=1).round().astype(np.int16)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write("adc1,adc2\n")
        np.savetxt(f, arr, fmt="%d", delimiter=",")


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
    """A project with a calibrated tumour/high group, a sample to estimate and one real recording ("sig")."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.signal = os.path.join(cls._shared.name, "sig.csv")
        make_signal(cls.signal)

    def setUp(self):
        super().setUp()
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        self.unknown("new_1", events=120, seed=9)
        os.makedirs(os.path.join(self.root, "rec"), exist_ok=True)
        shutil.copyfile(self.signal, os.path.join(self.root, "rec", "sig.csv"))
        self.row("sig", "rec/sig.csv", material="phantom", conc="low", amount="", unit="ml", passes="2", sample="sig")
        self.write_manifest()

    def client(self, **kw):
        self.app = create_viewer(self.manifest, self.out, self.cache)
        return TestClient(self.app, **kw)

    def calibrate(self):
        code, out, err = self.run_cmd()
        self.assertIn(code, (0, 1), out + err)

    def open_sig(self, c):
        d = c.post("/api/recordings/sig/open").json()
        if d["ready"]:
            return d["result"]
        j = wait(c, d["job"])
        self.assertEqual(j["state"], "done", j["message"])
        return j["result"]


# -------------------------------------------------------------------- the page
class Page(unittest.TestCase):
    def test_page_has_the_four_steps_and_the_intro(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = TestClient(create_viewer(data_dir=tmp, cache_dir=os.path.join(tmp, "cache")))
            html = c.get("/").text
        for label in ("1 Open a recording", "2 See the peaks", "3 Estimate the volume", "4 Predict a tumour size",
                      "All results", "This page does four things."):
            self.assertIn(label, html)
        self.assertIn('href="/results/index.html"', html)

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


# -------------------------------------------------------------------- 1 open a recording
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
        self.assertNotIn("real", d["unlisted"][0])                         # no path is sent to the browser
        self.assertNotIn("path", d["unlisted"][0])

    def test_row_fields(self):
        r = self.status(self.client(), "new_1")
        self.assertEqual(r["amount"], "to estimate")
        self.assertEqual(r["group"], "tumour/high")
        self.assertTrue(r["results_up_to_date"])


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


# -------------------------------------------------------------------- 2 see the peaks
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

    def test_counts_note_without_a_summary(self):
        os.remove(os.path.join(self.out, "sig", "t85", "sig_summary.json"))
        o = self.c.get("/api/recordings/sig/overview").json()
        self.assertIsNone(o["counts"])
        self.assertEqual(o["counts_note"], "No results for this recording yet: press Open in step 1.")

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
        self.assertIn("press Open", r.json()["error"].replace("Press", "press"))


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


# -------------------------------------------------------------------- add to the manifest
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
        self.assertIn(VIEWER_SOURCE, now.decode())
        self.assertEqual(self.c.get("/api/recordings").json()["unlisted"], [])

    def test_a_bad_amount_is_refused_and_nothing_changes(self):
        r = self.c.post("/api/manifest/add", json={"token": self.token, "material": "tumour", "amount": "lots",
                                                   "unit": "g"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("is not a number", r.json()["error"])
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
                    "/api/recordings/nope/window", "/api/recordings/..%2F..%2Frec%2Fsig.csv/overview"):
            r = c.post(url) if url.endswith("/open") else c.get(url)
            self.assertEqual(r.status_code, 404, url)
            self.assertIn("error", r.json())
            self.assertNotIn("Traceback", r.text)
        for url in ("/results/..%2Fmanifest.csv", "/results/%2E%2E/manifest.csv", "/results/..%2F..%2Fetc%2Fpasswd"):
            r = c.get(url)
            self.assertEqual(r.status_code, 404, url)
            self.assertNotIn("id,path", r.text)
        self.assertEqual(tree(self.root, skip=("cache", "out")), before)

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


# -------------------------------------------------------------------- 3 estimate the volume
class Calibration(Viewer):
    def test_groups_reports_and_age(self):
        self.calibrate()
        c = self.client()
        d = c.get("/api/calibration").json()
        g = {x["name"]: x for x in d["groups"]}
        self.assertTrue(g["tumour/high"]["calibrated"])
        self.assertTrue(g["tumour/high"]["matches"])
        self.assertEqual(g["tumour/high"]["report"], "/results/calibration/tumour_high/report.html")
        self.assertEqual(g["tumour/high"]["missing_figures"], [])
        r = c.get(g["tumour/high"]["report"])
        self.assertEqual(r.status_code, 200)
        self.assertIn("calibration report", r.text)
        self.assertEqual(d["age"], [])
        self.assertTrue(d["index"])
        future = time.time() + 60
        os.utime(self.manifest, (future, future))
        age = c.get("/api/calibration").json()["age"]
        self.assertEqual(len(age), 1)
        self.assertIn("older than \"manifest.csv\"", age[0])

    def test_before_any_run(self):
        d = self.client().get("/api/calibration").json()
        self.assertEqual(d["age"], ["There are no results yet. Press Run everything."])
        self.assertFalse(d["groups"][0]["calibrated"])
        self.assertIn("not been calibrated yet", d["groups"][0]["reason"])

    def test_run_everything_job(self):
        c = self.client()
        d = c.post("/api/run").json()
        j = wait(c, d["job"], timeout=300)
        self.assertEqual(j["state"], "done", j["message"] + "\n".join(j["log"]))
        log = "\n".join(j["log"])
        self.assertIn("SUMMARY", log)
        self.assertIn("[ 1/", log)
        self.assertIn(j["result"]["exit_code"], (0, 1))
        self.assertTrue(os.path.exists(os.path.join(self.out, "index.html")))
        self.assertTrue(os.path.exists(os.path.join(self.out, "calibration", "tumour_high", "calibration.json")))
        later = c.get(f"/api/jobs/{j['id']}", params={"since": j["next"]}).json()["job"]
        self.assertEqual(later["log"], [])                                 # the log is sent once
        self.assertEqual(c.get("/results/index.html").status_code, 200)


# -------------------------------------------------------------------- 4 predict a tumour size
class Predict(Viewer):
    def setUp(self):
        super().setUp()
        self.calibrate()
        self.c = self.client()

    def predict(self, sample):
        r = self.c.post("/api/predict", json={"sample": sample})
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        if "job" in d:
            j = wait(self.c, d["job"])
            self.assertEqual(j["state"], "done", j["message"])
            return j["result"]
        return d["result"]

    def direct(self, sample):
        from suctionpeaks.manifest import read_manifest
        m = read_manifest(self.manifest, self.cache)
        peaks, _ = load_peaks(m, self.out, 85)
        cal = E.read_calibration(os.path.join(self.out, "calibration", "tumour_high"))
        done, _ = E.estimate_samples(m, [sample], peaks, {"tumour/high": cal}, ["tumour/high"])
        return done[0]

    def test_samples_without_an_amount_come_first(self):
        s = self.c.get("/api/predict/samples").json()["samples"]
        self.assertEqual(s[0]["sample"], "new_1")
        self.assertTrue(s[0]["blank"])
        self.assertIn("sig", [x["sample"] for x in s])

    def test_the_answer_is_the_estimate_command_answer(self):
        r = self.predict("new_1")
        want = self.direct("new_1")
        self.assertEqual(r["block"], want["block"])
        x, t = want["estimate"]["n_clu"], want["typical"]
        self.assertAlmostEqual(r["estimate"], x)
        self.assertEqual(r["headline"], f"Predicted size: {E.fmt(x, 'g')} (likely between {E.fmt(max(0, x - t))} and "
                                        f"{E.fmt(x + t, 'g')})")
        self.assertFalse(r["not_reliable"])
        self.assertEqual(r["warnings"], [])
        self.assertEqual(r["known_line"], "")
        self.assertEqual(r["in_range"], want["in_range"])
        folder = os.path.join(self.out, "viewer")
        with open(os.path.join(folder, "predict_new_1.txt"), encoding="utf-8") as f:
            self.assertEqual(f.read(), want["block"] + "\n")
        self.assertTrue(os.path.exists(os.path.join(folder, "predict_new_1.png")))
        self.assertEqual(self.c.get(r["figure"]).status_code, 200)
        self.assertEqual(self.c.get(r["text_file"]).text, want["block"] + "\n")

    def test_predict_does_not_touch_the_estimates_of_the_run(self):
        before = tree(os.path.join(self.out, "estimates"))
        self.predict("new_1")
        self.assertEqual(tree(os.path.join(self.out, "estimates")), before)

    def test_a_level_warning_makes_it_not_reliable(self):
        self.unknown("strong", events=120, height=600.0, seed=11)
        self.write_manifest()
        r = self.predict("strong")
        self.assertTrue(r["not_reliable"])
        self.assertTrue(r["headline"].endswith("(not reliable)"))
        self.assertTrue(any("stronger than the calibration samples" in w for w in r["warnings"]))
        self.assertIn("NOT RELIABLE", r["block"])

    def test_unconfirmed_facts_make_it_not_reliable(self):
        self.rows = []
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1, source="file name (unconfirmed)")
        self.unknown("new_1", events=120, seed=9)
        self.write_manifest()
        self.calibrate()
        r = self.predict("new_1")
        self.assertTrue(r["headline"].endswith("(not reliable)"))
        self.assertTrue(any("not confirmed" in w for w in r["warnings"]))

    def test_a_known_amount_shows_the_difference(self):
        r = self.predict("tumour_high_s2")
        x = r["estimate"]
        self.assertEqual(r["known_line"], f"Known amount: 3 g; difference: {x - 3:+.2f} g")

    def test_no_calibration_gives_one_sentence(self):
        r = self.predict("sig")
        self.assertTrue(r["reason"].startswith("No prediction for \"sig\": no calibration for phantom/low"))
        self.assertIn("no recordings of phantom/low with a known amount", r["reason"])

    def test_a_calibration_that_no_longer_matches(self):
        self.rows[0]["passes"] = "2"
        self.write_manifest()
        r = self.predict("new_1")
        self.assertIn("does not match the manifest any more", r["reason"])

    def test_a_recording_without_results_is_analysed_first(self):
        shutil.copyfile(os.path.join(self.root, "rec", "sig.csv"), os.path.join(self.root, "rec", "late.csv"))
        self.row("late", "rec/late.csv", sample="late")
        self.write_manifest()
        d = self.c.post("/api/predict", json={"sample": "late"}).json()
        self.assertIn("job", d)
        j = wait(self.c, d["job"])
        self.assertEqual(j["state"], "done", j["message"])
        self.assertTrue(os.path.exists(os.path.join(self.out, "late", "t85", "late_peaks.csv")))
        self.assertTrue("headline" in j["result"] or "reason" in j["result"])

    def test_unknown_sample(self):
        r = self.c.post("/api/predict", json={"sample": "nope"})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(r.json()["error"], "There is no sample \"nope\" in the manifest.")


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
        self.assertEqual(c.get("/api/files").json(), [])                  # the old route lists .csv files only, as before
        self.assertTrue(c.get("/api/calibration").json()["needs_manifest"])
        r = c.post("/api/predict", json={"sample": "x"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("needs a manifest", r.json()["error"])
        j = wait(c, c.post("/api/recordings/no_ending/open").json()["job"])
        self.assertEqual(j["state"], "done", j["message"])
        self.assertFalse(os.path.exists(os.path.join(self.root, "results")))   # folder mode writes no results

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
        big = dict(file_size_bytes=7_594_201_725, rows=843_652_992, duration_s=16873.06, seconds=72.4)
        self.assertTrue(V.open_sentence(dict(big, converted=True)).startswith("Opened 7.6 GB in 1 min 12 s (first time only). "))
        self.assertEqual(V.open_sentence(dict(big, seconds=4.2, up_to_date=True)),
                         "Opened in 4 s (results already up to date). 7.6 GB, 843,652,992 rows, 4 h 41 min of recording.")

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


if __name__ == "__main__":
    unittest.main()
