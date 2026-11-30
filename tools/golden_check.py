#!/usr/bin/env python3
"""Golden check: do the commands still give the numbers we trust?

Run from the project folder, with the virtual environment on:

    python tools/golden_check.py

What it does
  1. Runs  python -m suctionpeaks analyze FILE --threshold 85  for every recording below, into a temporary folder.
  2. Reads peaks_valid and clusters_valid from each *_summary.json and compares them with the expected numbers.
  3. Runs the volume command and the samples command (tumour_samples.csv) on those temporary results and compares
     the slopes and the leave-out errors.
  4. File opener and cache checks, on copies of the smallest phantom recording in temporary folders (own temporary
     cache and results, never cache/ or results/):
       (a) a copy with its ending removed gives the same valid peaks and clusters as the original;
       (b) a file that is not a recording makes analyze stop with a non-zero exit and the reason in the message;
       (c) two different recordings with the same name in two folders do not overwrite each other's cache or results.
  5. The run command (python -m suctionpeaks run, driven by manifest.csv), into the temporary folder:
       (a) it gives the same valid peaks and clusters for every phantom and tumour recording, and the same phantom/high
           and tumour/high slopes and errors as above (the reference recording is analysed with --only);
       (b) a second run finds every recording up to date and takes under 15 seconds;
       (c) a copy of the manifest with an inconsistent amount within one sample stops run with the plain message;
       (d) index.html exists in the temporary --out, names every recording that is not a reference, and every link in
           it points to a file or folder that exists;
       (e) count_vs_amount.png exists in every calibration group folder.
  6. Estimates and manifest add, into the temporary folder:
       (a) hold-out: a copy of the manifest where high_2gr and high_2gr_resuc have no amount (sample "unknown2") and
           one extra row with material tumour and concentration middle. run calibrates tumour/high on the other 8
           recordings and estimates unknown2 (estimate, cross-checks, typical error, level ratio); the tumour/middle
           row gets the plain reason and no estimate;
       (b) the estimate command gives the same estimate for high_2gr on that copy, and for high_3gr on the real
           manifest (a known amount) it prints the known amount, the estimate and the difference;
       (c) manifest add on a byte copy of manifest.csv keeps every existing byte and adds exactly one line, and the
           result is valid; manifest.csv itself is not changed by this check.
  7. Setup guard (adc1/adc2 height ratio, suctionpeaks/setup_guard.py), into the temporary folder:
       (a) the estimate of high_3gr on the real manifest has no setup warning;
       (b) a copy of the manifest where high_2gr and high_2gr_resuc are material phantom, concentration high, with a
           blank amount and unit and sample "unknown3": unknown3 is estimated with the phantom/high calibration and its
           RESULT shows the setup warning (ratio near 0.35 against a range of about 0.14 to 0.26) and the NOT RELIABLE
           headline; the block is printed;
       (c) in the run of step 5, the tumour/high group report has the setup sentence and the phantom reports do not;
       (d) the check h lines of the run of step 5 are printed; the phantom groups have no WARN.
  8. The example (tools/make_example.py), in the temporary folder: the recordings are made twice and are the same
     byte for byte, they total under 15 MB, run on example/manifest.csv exits 0 with no FAIL, finds every made-up peak
     as one cluster, calibrates phantom/high, and predicts sample_to_predict within 15 percent of the made-up truth
     (2.5 ml), with no NOT RELIABLE.
  9. Hand check (tools/score_labels.py): the four windows marked by hand in research/labels/, scored against the peaks
     tables of step 1, give the numbers in HAND_CHECK (marks, detections, peak groups, groups holding a mark and marks
     inside a group, at 50 ms).
It prints one PASS or FAIL line per check and exits with 1 if any check fails (0 if all pass).
Nothing is written to results/. The cache in cache/ is only read (as long as the recordings are unchanged); the very
first run after the file-opener change adds a few fields to each meta.json there, and nothing else.

Tolerances: counts must be exact, slopes within 0.1 percent, errors, estimates and level ratios within 0.01.
The expected numbers below are the reference results at threshold 85 (November 2026).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THRESHOLD = 85
SLOPE_REL_TOL = 0.001   # 0.1 percent
ERROR_ABS_TOL = 0.01

# (recording, expected valid peaks, expected clusters); paths are relative to the project folder
PHANTOMS = [
    ("data/1. LONG_suction_HIGH_CONC_4ml_(and_3_times_resuction).csv", 4842, 1827),
    ("data/2. suction_HIGH_CONC_4ml_(and_2_times_resuction).csv", 2972, 1350),
    ("data/3. suction_HIGH_CONC_2ml_(and_2_times_resuction.csv", 1758, 676),
    ("data/4. suction_HIGH_CONC_1ml_(and_2_times_resuction).csv", 756, 377),
    ("data/5. suction_HIGH_CONC_1ml_and_no_resuction.csv", 276, 103),
    ("data/6. suction_MIDDLE_CONC_3ml_(and_no_resuction).csv", 919, 109),
    ("data/7. suction_MIDDLE_CONC_2ml_(and_1_times_resuction).csv", 418, 156),
    ("data/8. suction_MIDDLE_CONC_1ml_(and_no_resuction).csv", 236, 34),
    ("data/9. suction_MIDDLE_CONC_1ml_(and_no_resuction (2)).csv", 175, 35),
]
REFERENCE = [
    ("data/Big pieces [15-high] [15-middle] [15-low] [15-zero] [water].csv", 45, 45),
]
TUMOURS = [
    ("tumour_data/high_1gr_1.csv", 666, 66),
    ("tumour_data/high_1gr_1_resuc.csv", 171, 75),
    ("tumour_data/high_1gr_2.csv", 749, 82),
    ("tumour_data/high_1gr_2_resuc.csv", 621, 86),
    ("tumour_data/high_1gr_3.csv", 268, 75),
    ("tumour_data/high_1gr_3_resuc.csv", 664, 67),
    ("tumour_data/high_2gr.csv", 1566, 141),
    ("tumour_data/high_2gr_resuc.csv", 526, 131),
    ("tumour_data/high_3gr.csv", 1337, 212),
    ("tumour_data/high_3gr_resuc.csv", 737, 177),
]
FEATURES = ("n_clu", "sumh_clu", "h_over_delay")
FEATURE_TEXT = {"n_clu": "clusters", "sumh_clu": "heights", "h_over_delay": "heights/delay"}
# phantom high line: slope per ml, and leave-one-file-out RMSE per pass (ml)
PHANTOM_SLOPES = {"n_clu": 113.59, "sumh_clu": 47111.13, "h_over_delay": 3718.99}
PHANTOM_ERRORS = {"n_clu": 0.44, "sumh_clu": 0.35, "h_over_delay": 0.31}
# tumour line: slope per g, and leave-one-sample-out RMSE per sample (g)
TUMOUR_SLOPES = {"n_clu": 67.56, "sumh_clu": 22683.81, "h_over_delay": 2711.60}
TUMOUR_ERRORS = {"n_clu": 0.17, "sumh_clu": 0.20, "h_over_delay": 0.21}
SAMPLES_TABLE = "tumour_samples.csv"
MANIFEST = "manifest.csv"
SECOND_RUN_MAX_S = 15.0
BAD_SAMPLE = ("high_1gr_1_resuc", "2", "1gr_1")   # (id, wrong amount, its sample) for the inconsistent manifest copy
# 6. hold-out: these rows lose their amount and become one sample to estimate
HOLDOUT_IDS = ("high_2gr", "high_2gr_resuc")
HOLDOUT_SAMPLE = "unknown2"
HOLDOUT_RECORDINGS = 8                              # tumour/high is calibrated on the other 8 recordings (4 samples)
HOLDOUT_SLOPE = 67.42                               # clusters per g of that line
HOLDOUT_EXPECTED = {"estimate_clusters": 2.017, "estimate_heights": 2.313, "estimate_heights_delay": 2.271,
                    "typical_error": 0.251, "level_ratio": 1.014}
NO_GROUP_ID = "golden_tumour_middle"                # a row in a group without a calibration
NO_GROUP_TEXT = ("no calibration for tumour/middle; calibrated groups: phantom/high, phantom/middle, tumour/high")
KNOWN_ID, KNOWN_SAMPLE, KNOWN_ESTIMATE = "high_3gr", "3gr", 2.879   # estimate command on a row with a known amount
# 7. setup guard: these rows become phantom/high rows to estimate (sample SETUP_SAMPLE)
SETUP_IDS = ("high_2gr", "high_2gr_resuc")
SETUP_SAMPLE = "unknown3"
SETUP_RATIO = (0.30, 0.40)                          # the sample's channel height ratio lies in here (about 0.35)
SETUP_RANGE_LOW, SETUP_RANGE_HIGH = (0.12, 0.16), (0.24, 0.28)   # the phantom/high range is about 0.14 to 0.26
SETUP_WARNING = "WARNING: this sample's two sensor channels have a different height ratio"
SETUP_SENTENCE = "These recordings also differ from the phantom recordings in the channel height ratio"
# 8. the example
EXAMPLE_MANIFEST = "example/manifest.csv"
EXAMPLE_MAX_BYTES = 15_000_000
EXAMPLE_TOLERANCE = 0.15                            # the prediction lies within 15 percent of the made-up truth
# 9. hand check: (labels file, recording of step 1, window start in s,
#    (marks, detections, peak groups, groups holding a mark at 50 ms, marks inside a group at 50 ms)); 10 s windows
HAND_CHECK = [
    ("research/labels/4. suction_HIGH_CONC_1ml_(and_2_times_resuction)_labels.csv",
     "4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", 200, (19, 19, 12, 12, 18)),
    ("research/labels/4. suction_HIGH_CONC_1ml_(and_2_times_resuction)_labels.csv",
     "4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", 60, (21, 33, 18, 18, 21)),
    ("research/labels/high_2gr_labels.csv", "high_2gr", 113, (26, 240, 14, 14, 18)),
    ("research/labels/8. suction_MIDDLE_CONC_1ml_(and_no_resuction)_labels.csv",
     "8. suction_MIDDLE_CONC_1ml_(and_no_resuction)", 45, (21, 123, 11, 10, 18)),
]


class Checks:
    def __init__(self):
        self.rows = []  # (ok, name, expected, actual)

    def add(self, ok: bool, name: str, expected: str, actual: str) -> None:
        self.rows.append((ok, name, expected, actual))

    def count(self, name, expected, actual):
        self.add(actual == expected, name, str(expected), str(actual))

    def slope(self, name, expected, actual):
        ok = actual is not None and abs(actual - expected) <= SLOPE_REL_TOL * abs(expected)
        self.add(ok, name, f"{expected:.2f} (+-0.1%)", "missing" if actual is None else f"{actual:.4f}")

    def error(self, name, expected, actual):
        ok = actual is not None and abs(actual - expected) <= ERROR_ABS_TOL
        self.add(ok, name, f"{expected:.2f} (+-{ERROR_ABS_TOL:g})", "missing" if actual is None else f"{actual:.4f}")

    def fail(self, name, expected, why):
        self.add(False, name, expected, why)

    @property
    def failed(self) -> int:
        return sum(1 for r in self.rows if not r[0])


def run(args: list[str]) -> tuple[int, str]:
    """Run 'python <args>' in the project folder; return (exit code, combined output)."""
    p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def last_lines(text: str, n: int = 3) -> str:
    return " | ".join(line.strip() for line in text.strip().splitlines()[-n:])


def analyze_all(groups, tmp: str, checks: Checks) -> dict:
    """Analyse every recording; returns {group name: list of recordings that failed}."""
    failed = {}
    total = sum(len(items) for _, items in groups)
    i = 0
    for group, items in groups:
        failed[group] = []
        for path, exp_peaks, exp_clusters in items:
            i += 1
            stem = os.path.splitext(os.path.basename(path))[0]
            print(f"  [{i:2d}/{total}] {path} ...", end="", flush=True)
            if not os.path.exists(os.path.join(ROOT, path)):
                print(" not found")
                checks.fail(f"{stem}: recording", "exists", "NOT FOUND")
                failed[group].append(stem)
                continue
            t0 = time.perf_counter()
            code, out = run(["-m", "suctionpeaks", "analyze", path, "--threshold", str(THRESHOLD), "--out", tmp])
            summary = os.path.join(tmp, stem, f"t{THRESHOLD}", f"{stem}_summary.json")
            if code != 0 or not os.path.exists(summary):
                print(f" analyze failed (exit {code})")
                checks.fail(f"{stem}: analyze", "exit 0", f"exit {code}: {last_lines(out)}")
                failed[group].append(stem)
                continue
            print(f" {time.perf_counter() - t0:.0f} s")
            with open(summary, encoding="utf-8") as f:
                s = json.load(f)
            checks.count(f"{stem}: valid peaks", exp_peaks, s.get("peaks_valid"))
            checks.count(f"{stem}: clusters", exp_clusters, s.get("clusters_valid"))
    return failed


def read_summary(folder: str, stem: str):
    path = os.path.join(folder, stem, f"t{THRESHOLD}", f"{stem}_summary.json")
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def opener_checks(checks: Checks, tmp: str) -> None:
    """The file opener and the cache, on copies of the smallest phantom recording (temporary folders only)."""
    import shutil

    path, exp_peaks, exp_clusters = PHANTOMS[4]          # recording 5, about 31 MB
    src = os.path.join(ROOT, path)
    if not os.path.exists(src):
        for name in ("(a) copy without ending", "(b) not a recording", "(c) same name, two folders"):
            checks.fail(f"opener {name}", "run", f"{path} not found")
        return
    base = os.path.join(tmp, "opener")
    t = ["--threshold", str(THRESHOLD)]

    # (a) the same recording with its ending removed
    d = os.path.join(base, "a")
    os.makedirs(d)
    copy = os.path.join(d, "phantom_no_ending")
    shutil.copyfile(src, copy)
    code, out = run(["-m", "suctionpeaks", "analyze", copy, *t, "--cache-dir", os.path.join(d, "cache"),
                     "--out", os.path.join(d, "out")])
    s = read_summary(os.path.join(d, "out"), "phantom_no_ending")
    checks.count("opener (a) no ending: exit code", 0, code)
    checks.count("opener (a) no ending: valid peaks", exp_peaks, None if s is None else s.get("peaks_valid"))
    checks.count("opener (a) no ending: clusters", exp_clusters, None if s is None else s.get("clusters_valid"))

    # (b) a file that is not a recording
    d = os.path.join(base, "b")
    os.makedirs(d)
    bad = os.path.join(d, "not_a_recording")
    with open(bad, "w", encoding="utf-8") as f:
        f.write("time,value\n1,2\n3,4\n")
    code, out = run(["-m", "suctionpeaks", "analyze", bad, *t, "--cache-dir", os.path.join(d, "cache"),
                     "--out", os.path.join(d, "out")])
    checks.add(code != 0, "opener (b) not a recording: exit code", "non-zero", str(code))
    checks.add('"time,value"' in out, "opener (b) not a recording: message has the sniff detail",
               'first line "time,value"', last_lines(out, 1)[:100])
    checks.add(not os.path.exists(os.path.join(d, "cache")), "opener (b) not a recording: nothing converted",
               "no cache folder", "no cache folder" if not os.path.exists(os.path.join(d, "cache")) else "cache created")

    # (c) the same name in two folders, with different content (the second is the first cut by about 10 MB)
    d = os.path.join(base, "c")
    one, two = os.path.join(d, "one", "same_name"), os.path.join(d, "two", "same_name")
    os.makedirs(os.path.dirname(one))
    os.makedirs(os.path.dirname(two))
    shutil.copyfile(src, one)
    with open(src, "rb") as f:
        data = f.read()
    data = data[: len(data) - 10_000_000]
    with open(two, "wb") as f:
        f.write(data[: data.rfind(b"\n") + 1])
    cache, out1, out2 = os.path.join(d, "cache"), os.path.join(d, "out1"), os.path.join(d, "out2")
    code1, _ = run(["-m", "suctionpeaks", "analyze", one, *t, "--cache-dir", cache, "--out", out1])
    s1 = read_summary(out1, "same_name")

    def metas() -> dict:
        found = {}
        for m in sorted(os.listdir(cache)):
            if m.endswith(".meta.json"):
                with open(os.path.join(cache, m), encoding="utf-8") as f:
                    found[m] = f.read()
        return found

    before = metas()
    code2, msg2 = run(["-m", "suctionpeaks", "analyze", two, *t, "--cache-dir", cache, "--out", out1])  # same results folder
    s1_after = read_summary(out1, "same_name")
    checks.count("opener (c) first recording: valid peaks", exp_peaks, None if s1 is None else s1.get("peaks_valid"))
    checks.add(code1 == 0 and code2 != 0, "opener (c) same results folder: second one is stopped", "exit 0, then non-zero",
               f"exit {code1}, then {code2}")
    checks.add(os.path.realpath(one) in msg2 and os.path.realpath(two) in msg2,
               "opener (c) same results folder: message names both paths", "both paths", last_lines(msg2, 1)[:100])
    checks.add(s1 is not None and s1 == s1_after, "opener (c) first results are not overwritten", "unchanged",
               "unchanged" if s1 is not None and s1 == s1_after else "changed")
    code3, _ = run(["-m", "suctionpeaks", "analyze", two, *t, "--cache-dir", cache, "--out", out2])
    s2 = read_summary(out2, "same_name")
    after = metas()
    kept = all(after.get(k) == v for k, v in before.items())
    paths = sorted(json.loads(v)["source"]["real_path"] for v in after.values())
    checks.add(code3 == 0 and s2 is not None and s1 is not None and s2.get("source_path") == os.path.realpath(two)
               and s2.get("rows") != s1.get("rows"), "opener (c) second recording analysed on its own", "exit 0, own data",
               f"exit {code3}")
    checks.add(len(after) == 2 and kept and paths == sorted([os.path.realpath(one), os.path.realpath(two)]),
               "opener (c) cache: two entries, the first one unchanged", "2 entries", f"{len(after)} entries, first kept: {kept}")


def check_line(checks: Checks, label: str, cal_path: str, slopes: dict, errors: dict, slope_of, error_of,
               slope_unit: str, error_text: str) -> None:
    try:
        with open(cal_path, encoding="utf-8") as f:
            cal = json.load(f)
    except Exception as e:
        for feat in FEATURES:
            checks.fail(f"{label} slope, {FEATURE_TEXT[feat]}", f"{slopes[feat]:.2f}", f"no calibration file ({e})")
            checks.fail(f"{label} {error_text}, {FEATURE_TEXT[feat]}", f"{errors[feat]:.2f}", "no calibration file")
        return
    for feat in FEATURES:
        try:
            k = float(slope_of(cal, feat))
        except Exception:
            k = None
        checks.slope(f"{label} slope per {slope_unit}, {FEATURE_TEXT[feat]}", slopes[feat], k)
    for feat in FEATURES:
        try:
            e = float(error_of(cal, feat))
        except Exception:
            e = None
        checks.error(f"{label} {error_text}, {FEATURE_TEXT[feat]}", errors[feat], e)


def run_command_checks(checks: Checks, tmp: str) -> None:
    """The run command on the real manifest, into a temporary folder (the real cache is only read)."""
    import csv
    import re

    sys.path.insert(0, ROOT)
    from suctionpeaks.sniff import strip_ending

    out = os.path.join(tmp, "run")
    t = ["--threshold", str(THRESHOLD), "--out", out]
    code, text = run(["-m", "suctionpeaks", "run", *t])
    checks.count("run: exit code", 0, code)
    for path, exp_peaks, exp_clusters in PHANTOMS + TUMOURS:
        rid = strip_ending(path)
        s = read_summary(out, rid)
        checks.count(f"run: {rid}: valid peaks", exp_peaks, None if s is None else s.get("peaks_valid"))
        checks.count(f"run: {rid}: clusters", exp_clusters, None if s is None else s.get("clusters_valid"))
    check_line(checks, "run phantom/high", os.path.join(out, "calibration", "phantom_high", "calibration.json"),
               PHANTOM_SLOPES, PHANTOM_ERRORS,
               lambda c, f: c["calibration"][f]["k_per_unit"],
               lambda c, f: c["accuracy"][f]["loo_sample_rmse_per_recording"],   # one sample = one recording: per pass
               "ml", "LOFO RMSE per pass")
    check_line(checks, "run tumour/high", os.path.join(out, "calibration", "tumour_high", "calibration.json"),
               TUMOUR_SLOPES, TUMOUR_ERRORS,
               lambda c, f: c["calibration"][f]["k_per_unit"],
               lambda c, f: c["accuracy"][f]["loo_sample_rmse_per_sample"],
               "g", "LOSO RMSE per sample")

    for path, exp_peaks, exp_clusters in REFERENCE:
        rid = strip_ending(path)
        code, _ = run(["-m", "suctionpeaks", "run", *t, "--only", rid])
        s = read_summary(out, rid)
        checks.count(f"run --only: {rid[:30]}: exit code", 0, code)
        checks.count(f"run --only: {rid[:30]}: valid peaks", exp_peaks, None if s is None else s.get("peaks_valid"))
        checks.count(f"run --only: {rid[:30]}: clusters", exp_clusters, None if s is None else s.get("clusters_valid"))

    n_expected = len(PHANTOMS) + len(TUMOURS) + len(REFERENCE)
    t0 = time.perf_counter()
    code, text = run(["-m", "suctionpeaks", "run", *t])
    secs = time.perf_counter() - t0
    m = re.search(r"Recordings: (\d+) analysed, (\d+) up to date, \d+ reference not analysed, (\d+) failed", text)
    found = "no summary line" if m is None else f"{m.group(1)} analysed, {m.group(2)} up to date, {m.group(3)} failed"
    checks.add(code == 0 and m is not None and (m.group(1), m.group(2), m.group(3)) == ("0", str(n_expected), "0"),
               "run again: every recording up to date", f"0 analysed, {n_expected} up to date, 0 failed", found)
    checks.add(secs < SECOND_RUN_MAX_S, "run again: time", f"under {SECOND_RUN_MAX_S:g} s", f"{secs:.1f} s")
    index_checks(checks, out)

    bad_id, bad_amount, bad_sample = BAD_SAMPLE
    bad_manifest = os.path.join(tmp, "manifest_inconsistent.csv")
    with open(os.path.join(ROOT, MANIFEST), newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    for r in rows:
        r["path"] = os.path.join(ROOT, r["path"])           # the copy lives elsewhere: absolute paths
        if r["id"] == bad_id:
            r["amount"] = bad_amount
    with open(bad_manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    bad_out = os.path.join(tmp, "run_bad")
    code, text = run(["-m", "suctionpeaks", "run", "--manifest", bad_manifest, "--out", bad_out])
    checks.count("run, inconsistent manifest: exit code", 2, code)
    wanted = f'sample "{bad_sample}" has different amounts'
    checks.add(wanted in text, "run, inconsistent manifest: plain message", wanted,
               next((line.strip() for line in text.splitlines() if "different amounts" in line), last_lines(text, 1))[:100])
    checks.add(not os.path.exists(bad_out), "run, inconsistent manifest: nothing written", "no out folder",
               "no out folder" if not os.path.exists(bad_out) else "out folder created")


def index_checks(checks: Checks, out: str) -> None:
    """5 (d) and (e): the results index page and the count-against-amount figures of the run into `out`."""
    import html
    import re
    from urllib.parse import unquote

    index = os.path.join(out, "index.html")
    try:
        with open(index, encoding="utf-8") as f:
            text = f.read()
    except OSError:
        text = None
    checks.add(text is not None, "run: index.html exists", "exists", "exists" if text is not None else "missing")
    with open(os.path.join(ROOT, MANIFEST), newline="", encoding="utf-8-sig") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["material"].strip().lower() != "reference"]
    missing = [i for i in ids if text is None or html.escape(i) not in text]
    checks.add(not missing, "run: index.html names every non-reference id", f"{len(ids)} ids",
               "all there" if not missing else "missing: " + ", ".join(missing)[:80])
    links = re.findall(r'(?:href|src)="([^"]*)"', text or "")
    broken = [x for x in links if x.startswith("/") or "://" in x
              or not os.path.exists(os.path.join(out, *unquote(html.unescape(x)).rstrip("/").split("/")))]
    checks.add(bool(links) and not broken, "run: index.html links point to existing files", "all relative, all exist",
               f"{len(links)} links, all exist" if links and not broken else f"{len(links)} links, broken: "
               + ", ".join(broken)[:60])
    cal = os.path.join(out, "calibration")
    groups = sorted(os.listdir(cal)) if os.path.isdir(cal) else []
    no_fig = [g for g in groups if not os.path.isfile(os.path.join(cal, g, "count_vs_amount.png"))]
    checks.add(bool(groups) and not no_fig, "run: count_vs_amount.png in every group folder",
               "in every group", f"{len(groups)} groups, all have it" if groups and not no_fig
               else "missing in: " + (", ".join(no_fig) or "no groups"))


def read_csv_rows(path: str) -> list:
    try:
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def estimate_checks(checks: Checks, tmp: str) -> None:
    """6. Estimates (hold-out and a group without calibration), the estimate command, and manifest add."""
    import shutil

    run_out = os.path.join(tmp, "run")
    out = os.path.join(tmp, "run_holdout")
    os.makedirs(out)
    if os.path.isdir(run_out):                       # the analysed tables of step 5: nothing is analysed twice
        for name in os.listdir(run_out):
            if name != "calibration" and os.path.isdir(os.path.join(run_out, name)):
                shutil.copytree(os.path.join(run_out, name), os.path.join(out, name))
    with open(os.path.join(ROOT, MANIFEST), newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    by_id = {r["id"]: r for r in rows}
    for r in rows:
        r["path"] = os.path.join(ROOT, r["path"])           # the copy lives elsewhere: absolute paths
        if r["id"] in HOLDOUT_IDS:
            r["amount"], r["sample"] = "", HOLDOUT_SAMPLE
    rows.append(dict(by_id[HOLDOUT_IDS[0]], id=NO_GROUP_ID, concentration="middle", amount="", sample=NO_GROUP_ID,
                     source="entered by user (unconfirmed)", notes=""))
    holdout = os.path.join(tmp, "manifest_holdout.csv")
    with open(holdout, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # (a) hold-out run
    t = ["--threshold", str(THRESHOLD), "--out", out, "--manifest", holdout]
    code, text = run(["-m", "suctionpeaks", "run", *t])
    checks.count("holdout run: exit code", 0, code)
    try:
        with open(os.path.join(out, "calibration", "tumour_high", "calibration.json"), encoding="utf-8") as f:
            cal = json.load(f)
        n_rec, slope = len(cal["recordings"]), float(cal["calibration"]["n_clu"]["k_per_unit"])
    except Exception:
        n_rec, slope = None, None
    checks.count("holdout run: tumour/high calibrated on", HOLDOUT_RECORDINGS, n_rec)
    checks.slope("holdout run: tumour/high slope per g, clusters", HOLDOUT_SLOPE, slope)
    est = {r["sample"]: r for r in read_csv_rows(os.path.join(out, "estimates", "estimates.csv"))}
    row = est.get(HOLDOUT_SAMPLE, {})
    for key, expected in HOLDOUT_EXPECTED.items():
        value = float(row[key]) if key in row else None
        checks.error(f"holdout {HOLDOUT_SAMPLE}: {key}", expected, value)
    checks.add(row.get("inside_range") == "True" and row.get("level_differs") == "False",
               f"holdout {HOLDOUT_SAMPLE}: inside range, level not different", "True, False",
               f"{row.get('inside_range')}, {row.get('level_differs')}")
    checks.add(NO_GROUP_TEXT in text and NO_GROUP_ID not in est, "holdout run: tumour/middle row not estimated",
               "plain reason, no estimate", "as expected" if NO_GROUP_TEXT in text and NO_GROUP_ID not in est
               else next((x.strip() for x in text.splitlines() if NO_GROUP_ID in x), "no reason printed")[:100])

    # (b) the estimate command
    code, text = run(["-m", "suctionpeaks", "estimate", HOLDOUT_IDS[0], *t])
    checks.count("estimate command, holdout: exit code", 0, code)
    row = {r["sample"]: r for r in read_csv_rows(os.path.join(out, "estimates", "estimates.csv"))}.get(HOLDOUT_SAMPLE, {})
    checks.error(f"estimate command, holdout: {HOLDOUT_SAMPLE}", HOLDOUT_EXPECTED["estimate_clusters"],
                 float(row["estimate_clusters"]) if row else None)
    checks.add("using the saved calibration" in text, "estimate command, holdout: saved calibration used",
               "saved", "saved" if "using the saved calibration" in text else last_lines(text, 1)[:100])
    code, text = run(["-m", "suctionpeaks", "estimate", KNOWN_ID, "--threshold", str(THRESHOLD), "--out", run_out])
    checks.count(f"estimate command, {KNOWN_ID}: exit code", 0, code)
    line = next((x.strip() for x in text.splitlines() if x.strip().startswith("known amount")), "")
    checks.add(line.startswith("known amount 3 g; estimate ") and "; difference " in line,
               f"estimate command, {KNOWN_ID}: known amount line", "known amount 3 g; estimate ...", line[:100])
    row = {r["sample"]: r for r in read_csv_rows(os.path.join(run_out, "estimates", "estimates.csv"))}.get(KNOWN_SAMPLE, {})
    checks.error(f"estimate command, {KNOWN_ID}: estimate", KNOWN_ESTIMATE,
                 float(row["estimate_clusters"]) if row else None)
    no_warning = SETUP_WARNING not in text and row.get("setup_differs") == "False"
    checks.add(no_warning, f"setup (a) estimate {KNOWN_ID}: no setup warning", "no warning, setup_differs False",
               "as expected" if no_warning else f"setup_differs {row.get('setup_differs')}")

    # (c) manifest add on a byte copy (links to the real data folders; the real manifest.csv is never written)
    d = os.path.join(tmp, "add")
    os.makedirs(d)
    for name in ("data", "tumour_data"):
        os.symlink(os.path.join(ROOT, name), os.path.join(d, name))
    copy = os.path.join(d, MANIFEST)
    shutil.copyfile(os.path.join(ROOT, MANIFEST), copy)
    with open(copy, "rb") as f:
        original = f.read()
    code, text = run(["-m", "suctionpeaks", "manifest", "add", os.path.join(d, "tumour_data", HOLDOUT_IDS[0]),
                      "--material", "tumour", "--concentration", "high", "--id", "golden_added", "--manifest", copy])
    with open(copy, "rb") as f:
        after = f.read()
    checks.count("manifest add: exit code", 0, code)
    checks.add(after.startswith(original), "manifest add: existing rows byte for byte", f"first {len(original)} bytes",
               "identical" if after.startswith(original) else "changed")
    extra = after[len(original):]
    ending = b"\r\n" if b"\r\n" in original else b"\n"
    one = extra.count(b"\n") == 1 and extra.endswith(ending) and extra.startswith(b"golden_added,tumour_data/high_2gr,")
    checks.add(one, "manifest add: one new line, same line ending", "1 line", extra.decode(errors="replace").strip()[:60])
    code, _ = run(["-m", "suctionpeaks", "manifest", "validate", "--manifest", copy])
    checks.count("manifest add: the result is valid", 0, code)


def setup_checks(checks: Checks, tmp: str) -> None:
    """7. The setup guard: (b) the unknown3 case on a manifest copy, (c) the group reports and (d) the check h lines of
    the run of step 5. (a) is in estimate_checks."""
    import re
    import shutil

    run_out = os.path.join(tmp, "run")
    out = os.path.join(tmp, "run_setup")
    os.makedirs(out)
    if os.path.isdir(run_out):                       # the analysed tables of step 5: nothing is analysed twice
        for name in os.listdir(run_out):
            if name not in ("calibration", "estimates") and os.path.isdir(os.path.join(run_out, name)):
                shutil.copytree(os.path.join(run_out, name), os.path.join(out, name))
    with open(os.path.join(ROOT, MANIFEST), newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    for r in rows:
        r["path"] = os.path.join(ROOT, r["path"])           # the copy lives elsewhere: absolute paths
        if r["id"] in SETUP_IDS:
            r.update(material="phantom", concentration="high", amount="", unit="", sample=SETUP_SAMPLE)
    copy = os.path.join(tmp, "manifest_setup.csv")
    with open(copy, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # (b) unknown3 with the phantom/high calibration
    code, text = run(["-m", "suctionpeaks", "run", "--threshold", str(THRESHOLD), "--out", out, "--manifest", copy])
    checks.count("setup (b) run on the copy: exit code", 0, code)
    try:
        with open(os.path.join(out, "estimates", SETUP_SAMPLE + ".txt"), encoding="utf-8") as f:
            block = f.read().rstrip("\n")
    except OSError:
        block = ""
    print(f"Setup guard, the {SETUP_SAMPLE} case (phantom/high calibration):")
    print(block or "(no RESULT block)")
    row = {r["sample"]: r for r in read_csv_rows(os.path.join(out, "estimates", "estimates.csv"))}.get(SETUP_SAMPLE, {})
    try:
        ratio, lo, hi = (float(row[k]) for k in ("setup_ratio", "setup_range_low", "setup_range_high"))
    except (KeyError, ValueError):
        ratio = lo = hi = float("nan")
    checks.add(row.get("group") == "phantom/high", f"setup (b) {SETUP_SAMPLE}: estimated with phantom/high",
               "phantom/high", str(row.get("group")))
    checks.add(SETUP_RATIO[0] <= ratio <= SETUP_RATIO[1], f"setup (b) {SETUP_SAMPLE}: channel height ratio",
               f"{SETUP_RATIO[0]:g} to {SETUP_RATIO[1]:g}", f"{ratio:.3f}")
    checks.add(SETUP_RANGE_LOW[0] <= lo <= SETUP_RANGE_LOW[1] and SETUP_RANGE_HIGH[0] <= hi <= SETUP_RANGE_HIGH[1],
               f"setup (b) {SETUP_SAMPLE}: phantom/high range", "about 0.14 to 0.26", f"{lo:.3f} to {hi:.3f}")
    lines = block.splitlines()
    headline = lines[2] if len(lines) > 2 else ""
    checks.add(row.get("setup_differs") == "True" and SETUP_WARNING in block,
               f"setup (b) {SETUP_SAMPLE}: setup warning", "warning, setup_differs True",
               f"setup_differs {row.get('setup_differs')}, warning {'shown' if SETUP_WARNING in block else 'missing'}")
    checks.add(headline.endswith("(NOT RELIABLE: the calibration may not apply)"),
               f"setup (b) {SETUP_SAMPLE}: NOT RELIABLE headline", "NOT RELIABLE", headline.strip()[:60])

    # (c) the group reports of the real run
    reports = {}
    for g in ("tumour_high", "phantom_high", "phantom_middle"):
        try:
            with open(os.path.join(run_out, "calibration", g, "report.html"), encoding="utf-8") as f:
                reports[g] = f.read()
        except OSError:
            reports[g] = None
    has = {g: (t is not None and SETUP_SENTENCE in t) for g, t in reports.items()}
    checks.add(has["tumour_high"], "setup (c) tumour/high report: setup sentence", "present",
               "present" if has["tumour_high"] else ("no report" if reports["tumour_high"] is None else "missing"))
    checks.add(reports["phantom_high"] is not None and reports["phantom_middle"] is not None
               and not has["phantom_high"] and not has["phantom_middle"],
               "setup (c) phantom reports: no setup sentence", "absent",
               "absent" if not (has["phantom_high"] or has["phantom_middle"]) else "present")
    if reports["tumour_high"]:
        m = re.search(re.escape(SETUP_SENTENCE) + r"[^<]*", reports["tumour_high"])
        if m:
            print("Setup sentence in the tumour/high report: " + m.group(0).replace("&#x27;", "'"))

    # (d) check h lines of the real run
    try:
        with open(os.path.join(run_out, "check_report.txt"), encoding="utf-8") as f:
            report = f.read().splitlines()
    except OSError:
        report = []
    h = [x for x in report if "h setup" in x]
    print("Check h lines of the run on the real manifest:")
    for x in h:
        print("  " + x)
    phantom_warn = [x for x in h if x.startswith("WARN") and ("phantom/" in x.split("calibration recordings")[0]
                                                              and "(to estimate)" not in x)]
    checks.add(bool(h) and not phantom_warn, "setup (d) check h: no WARN for the phantom groups", "none",
               f"{len(h)} h lines, {len(phantom_warn)} phantom WARN")


def load_tool(name: str):
    """A module from tools/ (tools/ is not a package)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def example_checks(checks: Checks, tmp: str) -> None:
    """8. The made-up example in a temporary folder (its own cache and results)."""
    import hashlib
    import shutil

    mk = load_tool("make_example")
    folders = [os.path.join(tmp, "example"), os.path.join(tmp, "example_again")]
    hashes = []
    for folder in folders:
        os.makedirs(folder)
        shutil.copyfile(os.path.join(ROOT, EXAMPLE_MANIFEST), os.path.join(folder, "manifest.csv"))
        code, out = run([os.path.join(ROOT, "tools", "make_example.py"), "--folder", folder])
        checks.count(f"example: make_example exit code ({os.path.basename(folder)})", 0, code)
        found = {}
        data = os.path.join(folder, "data")
        for name in sorted(os.listdir(data)) if os.path.isdir(data) else []:
            with open(os.path.join(data, name), "rb") as f:
                found[name] = hashlib.sha256(f.read()).hexdigest()
        hashes.append(found)
    checks.add(bool(hashes[0]) and hashes[0] == hashes[1], "example: the same bytes on every run", "identical",
               "identical" if hashes[0] and hashes[0] == hashes[1] else "different")
    data = os.path.join(folders[0], "data")
    total = sum(os.path.getsize(os.path.join(data, n)) for n in os.listdir(data)) if os.path.isdir(data) else 0
    checks.add(0 < total < EXAMPLE_MAX_BYTES, "example: total size", f"under {EXAMPLE_MAX_BYTES / 1e6:g} MB",
               f"{total / 1e6:.1f} MB")

    folder = folders[0]
    out = os.path.join(folder, "results")
    code, text = run(["-m", "suctionpeaks", "run", "--manifest", os.path.join(folder, "manifest.csv"), "--out", out,
                      "--cache-dir", os.path.join(folder, "cache")])
    checks.count("example: run exit code", 0, code)
    checks.add(" 0 FAIL" in text, "example: run has no FAIL check", "0 FAIL",
               next((x.strip() for x in text.splitlines() if x.strip().startswith("Checks:")), "no checks line")[:60])
    for name, counts, _ in mk.RECORDINGS:
        rid = os.path.splitext(name)[0]
        s = read_summary(out, rid)
        checks.count(f"example: {rid}: clusters", sum(counts), None if s is None else s.get("clusters_valid"))
    checks.add("phantom/high: 4 recordings, 1 to 4 ml" in text, "example: phantom/high calibrated",
               "4 recordings, 1 to 4 ml", next((x.strip() for x in text.splitlines() if "phantom/high: 4 recordings, 1 to" in x),
                                               "not calibrated")[:60])
    for sample, truth in mk.TRUTH.items():
        row = {r["sample"]: r for r in read_csv_rows(os.path.join(out, "estimates", "estimates.csv"))}.get(sample, {})
        try:
            value = float(row["estimate_clusters"])
        except (KeyError, ValueError):
            value = None
        ok = value is not None and abs(value - truth) <= EXAMPLE_TOLERANCE * truth
        checks.add(ok, f"example: {sample} prediction", f"{truth:g} ml +-{EXAMPLE_TOLERANCE * 100:g}%",
                   "missing" if value is None else f"{value:.3f} ml")
    checks.add("NOT RELIABLE" not in text, "example: no NOT RELIABLE", "absent",
               "absent" if "NOT RELIABLE" not in text else "present")


def hand_check_checks(checks: Checks, tmp: str) -> None:
    """9. The four hand-marked windows against the peaks tables of step 1."""
    sl = load_tool("score_labels")
    for labels, stem, start, expected in HAND_CHECK:
        name = f"hand check {stem[:12]} at {start} s"
        peaks = os.path.join(tmp, stem, f"t{THRESHOLD}", f"{stem}_peaks.csv")
        if not (os.path.exists(os.path.join(ROOT, labels)) and os.path.exists(peaks)):
            checks.fail(name, "/".join(map(str, expected)), "labels or peaks table missing")
            continue
        s = sl.score(sl.read_marks(os.path.join(ROOT, labels)), sl.read_detections(peaks), start, 10.0, (50.0,))
        got = (s["marks"], s["detections"], s["groups"], *s["by_tolerance"][50.0])
        checks.add(got == expected, name + " (50 ms)", "/".join(map(str, expected)), "/".join(map(str, got)))


def main(argv=None) -> int:
    argparse.ArgumentParser(prog="python tools/golden_check.py",
                            description="Compare the program's results with the trusted reference numbers. "
                                        "Exits with 1 if any check fails.").parse_args(argv)
    checks = Checks()
    t_start = time.perf_counter()
    with open(os.path.join(ROOT, MANIFEST), "rb") as f:
        manifest_bytes = f.read()
    with tempfile.TemporaryDirectory(prefix="golden_check_") as tmp:
        print(f"Analysing {len(PHANTOMS) + len(REFERENCE) + len(TUMOURS)} recordings at threshold {THRESHOLD} "
              f"into a temporary folder:")
        failed = analyze_all([("phantom", PHANTOMS), ("reference", REFERENCE), ("tumour", TUMOURS)], tmp, checks)

        print("Volume command (phantoms) ...")
        vol_out = os.path.join(tmp, "volume")
        vol_cal = os.path.join(vol_out, "volume_calibration.json")
        if failed["phantom"]:
            why = "not run: analyze failed for " + ", ".join(failed["phantom"])
            for feat in FEATURES:
                checks.fail(f"phantom high slope per ml, {FEATURE_TEXT[feat]}", f"{PHANTOM_SLOPES[feat]:.2f}", why)
                checks.fail(f"phantom high LOFO RMSE per pass, {FEATURE_TEXT[feat]}", f"{PHANTOM_ERRORS[feat]:.2f}", why)
        else:
            code, out = run(["-m", "suctionpeaks.volume", "--results-dir", tmp, "--threshold", str(THRESHOLD),
                             "--out", vol_out])
            if code != 0:
                checks.fail("volume command", "exit 0", f"exit {code}: {last_lines(out)}")
            check_line(checks, "phantom high", vol_cal, PHANTOM_SLOPES, PHANTOM_ERRORS,
                       lambda c, f: c["calibration"]["high"][f]["k_per_ml"],
                       lambda c, f: c["accuracy"]["high"][f]["loo_pass_rmse"],
                       "ml", "LOFO RMSE per pass")

        print("Samples command (tumours) ...")
        if failed["tumour"]:
            why = "not run: analyze failed for " + ", ".join(failed["tumour"])
            for feat in FEATURES:
                checks.fail(f"tumour slope per g, {FEATURE_TEXT[feat]}", f"{TUMOUR_SLOPES[feat]:.2f}", why)
                checks.fail(f"tumour LOSO RMSE per sample, {FEATURE_TEXT[feat]}", f"{TUMOUR_ERRORS[feat]:.2f}", why)
        else:
            tum_out = os.path.join(tmp, "volume_tumour")
            args = ["-m", "suctionpeaks.volume", "--samples", SAMPLES_TABLE, "--results-dir", tmp,
                    "--threshold", str(THRESHOLD), "--out", tum_out]   # explicit --out: never write to results/
            if os.path.exists(vol_cal):
                args += ["--phantom-calibration", vol_cal]
            code, out = run(args)
            if code != 0:
                checks.fail("samples command", "exit 0", f"exit {code}: {last_lines(out)}")
            check_line(checks, "tumour", os.path.join(tum_out, "samples_calibration.json"), TUMOUR_SLOPES,
                       TUMOUR_ERRORS,
                       lambda c, f: c["calibration"][f]["k_per_unit"],
                       lambda c, f: c["accuracy"][f]["loo_sample_rmse_per_sample"],
                       "g", "LOSO RMSE per sample")

        print("Run command (manifest.csv) ...")
        run_command_checks(checks, tmp)

        print("Estimates and manifest add (temporary copies) ...")
        estimate_checks(checks, tmp)

        print("Setup guard (temporary copies) ...")
        setup_checks(checks, tmp)

        print("File opener and cache checks (temporary copies) ...")
        opener_checks(checks, tmp)

        print("The example (temporary folder) ...")
        example_checks(checks, tmp)

        print("Hand check (research/labels/) ...")
        hand_check_checks(checks, tmp)

    with open(os.path.join(ROOT, MANIFEST), "rb") as f:
        same = f.read() == manifest_bytes
    checks.add(same, f"{MANIFEST} itself unchanged", "unchanged", "unchanged" if same else "CHANGED")

    width = max(len(r[1]) for r in checks.rows)
    print()
    print(f"{'':4}  {'check':<{width}}  {'expected':<18}  actual")
    for ok, name, exp, act in checks.rows:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {exp:<18}  {act}")
    n = len(checks.rows)
    print(f"\n{n} checks, {n - checks.failed} passed, {checks.failed} failed "
          f"({time.perf_counter() - t_start:.0f} s). LOFO = leave one file out, LOSO = leave one sample out.")
    return 1 if checks.failed else 0


if __name__ == "__main__":
    sys.exit(main())
