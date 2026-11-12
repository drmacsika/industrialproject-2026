#!/usr/bin/env python3
"""Smoke test of the web viewer in a real browser (headless Google Chrome or Chromium), with no installs.

Run from the project folder, with the virtual environment on:

    python tools/viewer_smoke.py [--manifest manifest.csv] [--out results] [--recording ID] [--sample SAMPLE]

What it does
  1. Starts the viewer on a free port of 127.0.0.1, in this process.
  2. Opens the recording (default: the first row of the manifest) through the API, as the Open button does.
  3. Loads each of the four steps in headless Chrome and checks the page that the browser built:
       tab 1: the recordings table has one row per manifest row
       tab 2: the window sentence "... peak clusters in this window ..." is shown, and two plots are drawn
       tab 3: one section per calibration group
       tab 4: the sample list is filled, and the prediction of --sample (default: the first sample) is shown
     and that the browser reported no JavaScript error.
  4. Saves a screenshot of each step to <out>/viewer/smoke/tab1.png ... tab4.png.
It prints one PASS or FAIL line per check and exits with 1 if any check fails. Without Chrome it prints SKIP and
exits with 0. It writes only what the viewer itself writes (Open at threshold 85 when results are not up to date, and
the prediction files in <out>/viewer/) and the screenshots.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CHROMES = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
           "/Applications/Chromium.app/Contents/MacOS/Chromium", "google-chrome", "chromium", "chromium-browser"]
BUDGET_MS = 15000


def find_chrome():
    for c in CHROMES:
        path = c if os.path.isabs(c) else shutil.which(c)
        if path and os.path.exists(path):
            return path
    return None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(base, method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"error": json.loads(e.read().decode()).get("error", str(e)), "status": e.code}


def chrome(binary, profile, url, extra):
    cmd = [binary, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
           "--no-default-browser-check", f"--user-data-dir={profile}", "--window-size=1400,1900",
           f"--virtual-time-budget={BUDGET_MS}", "--enable-logging=stderr", "--v=0", *extra, url]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180)


def js_errors(stderr: str) -> list:
    return [ln.strip() for ln in stderr.splitlines()
            if "CONSOLE" in ln and re.search(r"Uncaught|TypeError|ReferenceError|SyntaxError", ln)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Smoke test of the web viewer in headless Chrome.")
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--recording", default=None, help="manifest id to open (default: the first row)")
    ap.add_argument("--sample", default=None, help="sample to predict on tab 4 (default: the first in the list)")
    a = ap.parse_args(argv)
    binary = find_chrome()
    if not binary:
        print("SKIP  no Google Chrome or Chromium found; nothing was tested")
        return 0

    import uvicorn

    from suctionpeaks.viewer_api import create_viewer

    port = free_port()
    server = uvicorn.Server(uvicorn.Config(create_viewer(a.manifest, a.out, a.cache_dir), host="127.0.0.1", port=port,
                                           log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    results = []

    def check(label, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f": {detail}" if detail else ""))

    recs = call(base, "GET", "/api/recordings")
    if "error" in recs:
        check("the recordings list", False, recs["error"])
        return 1
    rid = a.recording or recs["recordings"][0]["id"]
    t0 = time.time()
    d = call(base, "POST", f"/api/recordings/{urllib.parse.quote(rid, safe='')}/open")
    if d.get("error"):
        check(f"open \"{rid}\"", False, d["error"])
        return 1
    if not d.get("ready"):
        job = d["job"]
        while job["state"] == "running":
            time.sleep(0.5)
            job = call(base, "GET", f"/api/jobs/{job['id']}")["job"]
        check(f"open \"{rid}\"", job["state"] == "done", job.get("message") or job["result"]["sentence"])
    else:
        check(f"open \"{rid}\"", True, d["result"]["sentence"] + " (it was open already)")
    print(f"      (open took {time.time() - t0:.1f} s)")
    samples = call(base, "GET", "/api/predict/samples").get("samples", [])
    sample = a.sample or (samples[0]["sample"] if samples else "")
    groups = call(base, "GET", "/api/calibration").get("groups", [])

    shots = os.path.join(a.out, "viewer", "smoke")
    os.makedirs(shots, exist_ok=True)
    screenshots_ok = True
    with tempfile.TemporaryDirectory() as profile:
        pages = {"1": "#tab1", "2": "#tab2:" + urllib.parse.quote(rid, safe=""), "3": "#tab3",
                 "4": "#tab4:" + urllib.parse.quote(sample, safe="") if sample else "#tab4"}
        for n, frag in pages.items():
            url = base + "/" + frag
            dom = chrome(binary, profile, url, ["--dump-dom"])
            html = dom.stdout
            errs = js_errors(dom.stderr)
            check(f"tab {n}: no JavaScript error", not errs, "; ".join(errs[:3]))
            if n == "1":
                body = html.split('id="rec-table"', 1)[-1].split("<tbody>", 1)[-1].split("</tbody>", 1)[0]
                rows = body.count("<tr>")
                check("tab 1: one table row per recording", rows == len(recs["recordings"]),
                      f"{rows} rows, {len(recs['recordings'])} in the manifest")
            elif n == "2":
                m = re.search(r'id="win-sentence"[^>]*>([^<]*)<', html)
                sentence = m.group(1) if m else ""
                check("tab 2: the window sentence", "peak clusters in this window" in sentence
                      or "peak cluster in this window" in sentence, sentence or "empty")
                layers = html.count('class="main-svg"')
                check("tab 2: both plots drawn", layers >= 2, f"{layers} plot layers")
            elif n == "3":
                found = html.count('class="group"')
                check("tab 3: one section per group", found == len(groups), f"{found} sections, {len(groups)} groups")
            elif n == "4":
                check("tab 4: the sample list is filled", html.count("<option") >= len(samples) > 0,
                      f"{len(samples)} samples")
                if sample:
                    m = re.search(r'id="headline"[^>]*>([^<]*)<', html)
                    r = re.search(r'id="reason"[^>]*>([^<]*)<', html)
                    text = (m.group(1) if m else "") or (r.group(1) if r else "")
                    check(f"tab 4: the prediction of \"{sample}\"", text.startswith("Predicted size:")
                          or text.startswith("No prediction"), text or "empty")
            png = os.path.join(shots, f"tab{n}.png")             # a screenshot of an earlier smoke test is replaced
            before = os.path.getmtime(png) if os.path.exists(png) else None
            shot = chrome(binary, profile, url, [f"--screenshot={os.path.abspath(png)}"])
            made = os.path.exists(png) and os.path.getsize(png) > 1000 and os.path.getmtime(png) != before
            screenshots_ok &= made
            print(f"      screenshot tab {n}: {png if made else 'not made (' + shot.stderr.strip()[-200:] + ')'}")
    server.should_exit = True
    print(f"\n{sum(results)} of {len(results)} checks passed." + ("" if screenshots_ok else " Some screenshots were not made."))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
