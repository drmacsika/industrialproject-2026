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
       (c) a copy of the manifest with an inconsistent amount within one sample stops run with the plain message.
It prints one PASS or FAIL line per check and exits with 1 if any check fails (0 if all pass).
Nothing is written to results/. The cache in cache/ is only read (as long as the recordings are unchanged); the very
first run after the file-opener change adds a few fields to each meta.json there, and nothing else.

Tolerances: counts must be exact, slopes within 0.1 percent, errors within 0.01.
The expected numbers below are the reference results at threshold 85 (November 2026).
"""
from __future__ import annotations

import argparse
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
            with open(summary) as f:
                s = json.load(f)
            checks.count(f"{stem}: valid peaks", exp_peaks, s.get("peaks_valid"))
            checks.count(f"{stem}: clusters", exp_clusters, s.get("clusters_valid"))
    return failed


def read_summary(folder: str, stem: str):
    path = os.path.join(folder, stem, f"t{THRESHOLD}", f"{stem}_summary.json")
    try:
        with open(path) as f:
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
    with open(bad, "w") as f:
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
                with open(os.path.join(cache, m)) as f:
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
        with open(cal_path) as f:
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


def main(argv=None) -> int:
    argparse.ArgumentParser(prog="python tools/golden_check.py",
                            description="Compare the program's results with the trusted reference numbers. "
                                        "Exits with 1 if any check fails.").parse_args(argv)
    checks = Checks()
    t_start = time.perf_counter()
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

        print("File opener and cache checks (temporary copies) ...")
        opener_checks(checks, tmp)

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
