#!/usr/bin/env python3
"""Applies the changes below to the existing files of the suctionpeaks project.

Run from the project folder:   python apply_patch.py

REQUIRED edits (exact find and replace, each find text must occur exactly once): suctionpeaks/pipeline.py and
suctionpeaks/cli.py. If one cannot be applied, NOTHING is changed and the message tells you which one.
README.md: the Commands cheat sheet and the Tumours section are APPENDED (work with any README). Four small README
corrections are tried the first time and skipped, with a note, if your README has different text there.
Before a file is changed, a copy is saved under patch_backup/ (same relative path). Running it twice is safe.
"""
import os
import shutil
import sys

PIPELINE = [('from .io import FS, Recording, open_recording\n', 'from .clusters import DEFAULT_GAP_MS, add_clusters\nfrom .io import FS, Recording, open_recording\n'), ('    peaks = apply_plateaus(peaks, plateaus, p)\n', "    peaks = apply_plateaus(peaks, plateaus, p)\n    peaks = add_clusters(peaks)  # detections closer than 50 ms are one blob; adds 'cluster' and 'cluster_head'\n"), ('            "total_area_valid": float(v["area"].sum()),\n', '            "total_area_valid": float(v["area"].sum()),\n            "clusters_valid": int(v["cluster_head"].sum()) if "cluster_head" in v else None,\n            "total_area_clusters": float(v.loc[v["cluster_head"], "area"].sum()) if "cluster_head" in v else None,\n'), ('        f"  peaks found: {s[\'peaks_total\']}   valid: {s[\'peaks_valid\']}   inside plateaus (dropped): {s[\'peaks_in_plateaus\']}",\n', '        f"  peaks found: {s[\'peaks_total\']}   valid: {s[\'peaks_valid\']}   inside plateaus (dropped): {s[\'peaks_in_plateaus\']}",\n        f"  clusters among the valid peaks (detections closer than {DEFAULT_GAP_MS:g} ms merged): {s[\'clusters_valid\']}",\n')]

CLI = [('        os.makedirs(a.out, exist_ok=True)\n        res = analyze(a.file, _params(a), a.cache_dir)\n        stem = os.path.splitext(os.path.basename(a.file))[0]\n', '        stem = os.path.splitext(os.path.basename(a.file))[0]\n        a.out = os.path.join(a.out, stem, f"t{a.threshold:g}")  # results/<recording>/t<threshold>/\n        os.makedirs(a.out, exist_ok=True)\n        res = analyze(a.file, _params(a), a.cache_dir)\n'), ('        text = run_demo(a.file, a.out, _params(a), a.plateau_file, a.cache_dir, groups)\n        print(text)\n        print(f"\\nfigures and tables written to {a.out}/")\n', '        out_dir = os.path.join(a.out, os.path.splitext(os.path.basename(a.file))[0], "demo")  # results/<recording>/demo/\n        text = run_demo(a.file, out_dir, _params(a), a.plateau_file, a.cache_dir, groups)\n        print(text)\n        print(f"\\nfigures and tables written to {out_dir}/")\n'), ('        s.add_argument("--out", default="results")\n', '        s.add_argument("--out", default="results", help="root results folder (default results): analyze writes <out>/<recording>/t<threshold>/, demo writes <out>/<recording>/demo/")\n')]

README_OPTIONAL = [('8. **Volume.** `suctionpeaks/calibrate.py`: area divided by concentration (high 4.86 C, middle 1.02 C), straight\n   line through zero to ml, tested with leave-one-out.\n', "9. **Clusters.** Detections closer than 50 ms are marked as one cluster (`cluster` and `cluster_head` in the peaks\n   table; `clusters_valid` and `total_area_clusters` in the summary). A dense blob of overlapping pieces makes several\n   local maxima; counting clusters does not count the blob several times and does not count its area several times.\n10. **Volume from last year's table (older).** `suctionpeaks/calibrate.py`: area divided by concentration (high 4.86 C,\n   middle 1.02 C), straight line through zero to ml, tested with leave-one-out. It is not applied to our own detections.\n11. **Volume from our own recordings.** `python -m suctionpeaks.volume`, see the Commands cheat sheet at the end and `VOLUME.md`.\n"), ('25 tests: synthetic recording', '45 tests (25 for the original program, the rest for the volume command, clusters and strips): synthetic recording'), ("Not verified: the viewer page in a real browser (its JavaScript passes a syntax check and the API is tested);\na 7 GB file (extrapolated, not run); volume estimation on your own detections (the calibration code is tested\non last year's published table only, because the known-volume recordings were not available);\nthe cross-check cannot confirm a peak that sits exactly at the end of a plateau on the other channel.\n", 'Also verified, on the known-volume recordings (MacBook Pro M1 Pro): the 7.6 GB recording converts in 48 s and is\nanalysed in about 26 s (about 650 times real time, 2 to 3 GB of memory); count-based volume estimates for high\nconcentration, with a whole file left out of its own calibration, have an RMSE of 0.31 to 0.44 ml (see `VOLUME.md`).\n\nNot verified: the viewer zoom and polish (the page loads and the overview and file list work in a real browser);\nvolumes above 4 ml and real tissue; the cross-check cannot confirm a peak that sits exactly at the end of a plateau\non the other channel.\n'), ('## Next steps (status at the time of writing)\n\n1. Run every known-volume recording through `analyze`, collect the peak, plateau and segment tables, and estimate\n   volume with `suctionpeaks/calibrate.py` (area per pass, divided by concentration; compare the first pass only\n   against all passes added up; leave-one-out testing).\n2. Detect overlapping (merged) peaks; today two peaks closer than 5 ms count once.\n3. Choose the threshold per file for sessions with a different gain.\n4. Hand-label a few windows of the 2high and small-pieces recordings (`tools/label_viewer.py`) to measure accuracy\n   beyond the reference recording.\n5. Test the viewer in a real browser and polish it (zoom to a peak, show passes).\n6. Run the 7 GB recording (convert first, about 3.3 GB of free disk) and record the timing block.\n7. Check the README from scratch on a clean machine.\n', '## Next steps (status at the time of writing)\n\n1. Apply the volume calibration to the unknown tumour recordings and report each estimate as inside or outside the\n   calibrated range (1 to 4 ml).\n2. Hand-label a few windows (`tools/label_viewer.py`) of a known-volume recording and of the 2high and small-pieces\n   recordings, to measure how many detections and how many clusters match what a person sees.\n3. Detect overlapping (merged) pieces one by one; today a cluster counts a blob, not the pieces inside it.\n4. Choose the threshold per file for sessions with a different gain.\n5. Polish the viewer (zoom, start at the first peak, show passes).\n6. Check the README from scratch on a clean machine.\n')]

CHEAT_MARKER = "## Commands cheat sheet"
README_BLOCKS = [('## Commands cheat sheet', '## Commands cheat sheet\n\nAll commands below were run and work. Run them from the project folder with the virtual environment on. Put the\nrecordings in `data/`. Put quotes around file names (they contain spaces and brackets).\n\n**Where the results go.** Everything is written under one folder, `results/`, in a folder named after the recording:\n\n    results/<recording name>/t85/       tables and overview picture from analyze (t85 = threshold 85)\n    results/<recording name>/strips/    equal-scale pictures\n    results/<recording name>/demo/      demo figures\n    results/volume/                     volume estimate (all known-volume recordings together)\n\n`--out` changes the root folder (default `results`). The converted copies of the recordings are in `cache/`.\n\n| I want to | Command | What I get |\n|---|---|---|\n| Convert a big CSV once (optional, `analyze` does it by itself) | `python -m suctionpeaks convert "data/FILE.csv"` | a fast binary copy in `cache/`, so later commands start at once |\n| Find the peaks in a recording | `python -m suctionpeaks analyze "data/FILE.csv"` | tables and an overview picture in `results/FILE/t85/`; the terminal shows timing, peak and cluster counts, groups and plateaus |\n| Same with another threshold | `python -m suctionpeaks analyze "data/FILE.csv" --threshold 50` | the same in `results/FILE/t50/` |\n| Pictures I can read (same time span and y range in every panel) | `python -m suctionpeaks.strips "data/FILE.csv" --passes 3` | `results/FILE/strips/`, one picture per suction pass (passes = re-suctions + 1) |\n| Volume estimate from all known-volume recordings | `python -m suctionpeaks.volume` | `results/volume/`: figure, tables and calibration; reads `results/*/t85/` |\n| Volume of one new recording | `python -m suctionpeaks.volume --predict "results/NEW/t85/NEW_peaks.csv" --passes 1` | the estimated volume in ml for each pass |\n| The six demo figures | `python -m suctionpeaks demo "data/Big pieces [15-high] [15-middle] [15-low] [15-zero] [water].csv"` | six figures in `results/<name>/demo/` |\n| Look at a recording in the browser | `python -m suctionpeaks serve --data-dir data` | open http://127.0.0.1:8000 |\n| Mark peaks by hand | `python tools/label_viewer.py "data/FILE.csv" --start 30 --window 10` | `FILE_labels.csv` |\n| Run the tests | `python -m unittest discover -s tests` | a summary of passed and failed tests |\n\n### Typical sequence for the known-volume recordings\n\n    for f in data/[1-9].*.csv; do python -m suctionpeaks analyze "$f"; done\n    python -m suctionpeaks.volume\n\nThe first line analyses the nine recordings (file 1 is 7.6 GB; its first conversion takes about a minute, then the cache\nis used). The second line makes the volume estimate in `results/volume/`.\n\n### Which command reads what\n\n| Command | Reads | Uses the cache? |\n|---|---|---|\n| `convert` | the CSV | writes it |\n| `analyze`, `strips`, `demo`, `serve` | the CSV | yes: converts on first use, then reuses it (as long as the CSV is unchanged) |\n| `volume` | only the `*_peaks.csv` tables from `analyze` | no, it never opens a recording |\n| `tools/label_viewer.py` | the CSV | its own separate converted file, next to where you run it |\n'), ('## Tumours and other materials', '## Tumours and other materials\n\nA calibration made on one material does not carry over to another. On our data the phantom line applied to the tumour\nrecordings reads 35 to 40 percent low, because their peaks are weaker and wider. So each material gets its own line,\nmade from recordings of that material with known amounts.\n\n1. Put the recordings in a folder and give them a `.csv` ending. The program treats a file without `.csv` as an\n   already converted binary file. If the names have no ending, make links (nothing is copied or renamed):\n\n       for f in tumour_data/high_*; do case "$f" in *.csv) ;; *) [ -e "$f.csv" ] || ln -s "$(basename "$f")" "$f.csv";; esac; done\n\n2. Analyse them:\n\n       for f in tumour_data/*.csv; do python -m suctionpeaks analyze "$f"; done\n\n3. Write a small table of the known samples, one row per recording (`tumour_samples.csv` in the project folder):\n\n       file,material,amount,unit,sample\n       high_1gr_1,tumour,1,g,1gr_1\n       high_1gr_1_resuc,tumour,1,g,1gr_1\n\n   `sample` ties together the recordings of one physical sample (suction and re-suction). They are always left out\n   together when the error is measured.\n\n4. Calibrate:\n\n       python -m suctionpeaks.volume --samples tumour_samples.csv\n\n   This writes `results/volume_tumour/` (figure, tables, calibration). If `results/volume/volume_calibration.json`\n   exists, it also shows the phantom line applied to the same recordings.\n\n5. Estimate a new tumour from its recordings (for example suction and re-suction):\n\n       python -m suctionpeaks.volume --predict results/NEW/t85/NEW_peaks.csv --predict results/NEW_resuc/t85/NEW_resuc_peaks.csv --material tumour\n\nWhat it shows (tumours, high concentration, threshold 85, 5 samples): with one whole sample left out each time, the\nerror is about 0.17 to 0.21 g (worst 0.26 to 0.35 g). This holds only for the same kind of tissue recorded with the\nsame settings, and only inside the calibrated range (1 to 3 g).\n'), ('## Reading the results (plain language)', '## Reading the results (plain language)\n\nEvery calibration run ends with one plain sentence ("In plain words: ...") and writes `report.html` next to the figure:\na one-page report that opens in any browser, can be sent as one file and printed. Every estimate of a new recording ends\nwith a RESULT block that says the number, how far off it can be, whether it lies inside the calibrated range, and a\ncross-check:\n\n    ======================================================================\n    RESULT\n      Estimated tumour amount: 2.0 g\n      Likely between 1.8 and 2.2 g (typical error of this method: 0.17 g; largest error in our tests: 0.26 g).\n      Based on 2 recordings: high_2gr (141 peak clusters), high_2gr_resuc (131 peak clusters).\n      Inside the range we calibrated (1 to 3 g): yes.\n      Cross-check with the other ways of measuring: 2.2 g (peak heights) and 2.2 g (heights and flow speed).\n      Valid only for the same kind of tumour recorded with the same settings.\n    ======================================================================\n\nFor tumours the block is also saved as `estimate_<recording>.txt` in `results/volume_tumour/`. A calibration file made\nbefore this feature existed has no error figures; run the calibration once again\n(`python -m suctionpeaks.volume` and `python -m suctionpeaks.volume --samples tumour_samples.csv`).\n')]


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def apply_edits(path, edits, text):
    for i, (old, new) in enumerate(edits, 1):
        n = text.count(old)
        if n != 1:
            return None, f"edit {i} for {path} cannot be applied: the text to replace occurs {n} times (expected 1): {old[:80]!r}"
        text = text.replace(old, new)
    return text, ""


def main() -> int:
    for p in ("suctionpeaks/pipeline.py", "suctionpeaks/cli.py", "README.md"):
        if not os.path.exists(p):
            print(f"STOP: {p} not found. Run this from the suctionpeaks project folder. Nothing was changed.")
            return 2
    plan, report = {}, []

    pipe = read("suctionpeaks/pipeline.py")
    if "add_clusters" in pipe:
        report.append("pipeline.py: already patched, skipped")
    else:
        new, err = apply_edits("suctionpeaks/pipeline.py", PIPELINE, pipe)
        if err:
            print("STOP:", err, "\nNothing was changed. Send me this message.")
            return 2
        plan["suctionpeaks/pipeline.py"] = new
        report.append("pipeline.py: 4 edits (clusters in the summary and the console report)")

    cli = read("suctionpeaks/cli.py")
    if "t{a.threshold:g}" in cli:
        report.append("cli.py: already patched, skipped")
    else:
        new, err = apply_edits("suctionpeaks/cli.py", CLI, cli)
        if err:
            print("STOP:", err, "\nNothing was changed. Send me this message.")
            return 2
        plan["suctionpeaks/cli.py"] = new
        report.append("cli.py: 3 edits (results go to results/<recording>/t<threshold>/ and results/<recording>/demo/)")

    rd = read("README.md")
    first_time = CHEAT_MARKER not in rd
    notes = []
    if first_time:
        skipped = []
        for i, edit in enumerate(README_OPTIONAL, 1):
            if rd.count(edit[0]) == 1:
                rd = rd.replace(edit[0], edit[1])
            else:
                skipped.append(i)
        if skipped:
            notes.append(f"{len(skipped)} small correction(s) skipped because your README has different text there")
    appended = []
    for marker, block in README_BLOCKS:
        if marker not in rd:
            rd = rd.rstrip("\n") + "\n\n" + block
            appended.append(marker.lstrip("# "))
    if appended:
        plan["README.md"] = rd
        report.append("README.md: appended " + ", ".join(appended) + ("; " + "; ".join(notes) if notes else ""))
    else:
        report.append("README.md: all sections already there, skipped")

    for path, text in plan.items():
        backup = os.path.join("patch_backup", path)
        os.makedirs(os.path.dirname(backup), exist_ok=True)
        shutil.copy2(path, backup)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    for line in report:
        print(line)
    if plan:
        print("originals saved under patch_backup/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
