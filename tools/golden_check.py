#!/usr/bin/env python3
"""Golden check: do the commands still give the numbers we trust?

Run from the project folder, with the virtual environment on:

    python tools/golden_check.py

What it does
  1. Runs  python -m suctionpeaks analyze FILE --threshold 85  for every recording below, into a temporary folder.
  2. Reads peaks_valid and clusters_valid from each *_summary.json and compares them with the expected numbers.
  3. Runs the volume command and the samples command (tumour_samples.csv) on those temporary results and compares
     the slopes and the leave-out errors.
It prints one PASS or FAIL line per check and exits with 1 if any check fails (0 if all pass).
Nothing is written to results/. The cache in cache/ is only read (as long as the recordings are unchanged).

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
