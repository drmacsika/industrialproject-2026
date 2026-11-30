"""Volume estimate from the peak tables of known-volume recordings.

Reads the ``*_peaks.csv`` tables that ``python -m suctionpeaks analyze`` already wrote, does not touch the
recordings, and does not change any other module.

What it does
  1. Reads concentration, volume and number of re-suctions from the recording's file name.
  2. Splits each recording into its suction passes (passes = re-suctions + 1) at its longest quiet gaps.
  3. Counts, for every pass, peak CLUSTERS: detections closer than ``--merge-gap-ms`` (default 50 ms) are one
     cluster, because a dense blob of overlapping pieces makes several local maxima.
  4. Three features per pass, in a ladder: (a) number of clusters, (b) summed height of the cluster maxima,
     (c) summed height divided by the absolute channel delay of each cluster maximum.
  5. Fits a straight line through zero (feature = k x volume) separately for each concentration, and reports
     leave-one-file-out and leave-one-volume-out errors in ml.
  6. Writes a table, a calibration file and a figure; can also turn a new peaks table into a volume estimate.

Run:  python -m suctionpeaks.volume          (reads results/*/t85/*_peaks.csv, writes results/volume/)
Other materials (tumours): python -m suctionpeaks.volume --samples tumour_samples.csv   (see samples.py)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

from .summary import fmt, result_statement, write_report

DEFAULT_GAP_MS = 50.0
MIN_DELAY_MS = 1.0          # delays smaller than this are floored so that a near-zero delay cannot blow up a ratio
RUNGS = (
    ("n_clu", "(a) clusters"),
    ("sumh_clu", "(b) + peak height"),
    ("h_over_delay", "(c) + channel delay"),
)
FEATURE_TEXT = {
    "n_clu": "number of clusters",
    "sumh_clu": "sum of cluster heights",
    "h_over_delay": "sum of cluster heights / |delay|",
}


# ------------------------------------------------------------------ file names and passes
def parse_name(name: str):
    """Concentration, volume (ml) and passes from a recording or table name, or None if it does not look like one.

    Works on the instructors' names, for example
    ``2. suction_HIGH_CONC_4ml_(and_2_times_resuction)`` (3 passes) and
    ``9. suction_MIDDLE_CONC_1ml_(and_no_resuction (2))`` (1 pass).
    """
    s = os.path.basename(name)
    conc = re.search(r"(HIGH|MIDDLE)_CONC", s, re.I)
    vol = re.search(r"(\d+(?:\.\d+)?)\s*ml", s, re.I)
    if not conc or not vol:
        return None
    n = re.search(r"(\d+)_times_resuction", s, re.I)
    resuctions = int(n.group(1)) if n else 0
    num = re.match(r"\s*(\d+)\.", s)
    return dict(conc=conc.group(1).lower(), volume=float(vol.group(1)), passes=resuctions + 1,
                number=int(num.group(1)) if num else None)


def split_passes(times: np.ndarray, n_pass: int):
    """Split sorted detection times into n_pass groups at the n_pass-1 longest gaps.

    Returns (list of index arrays, note). The note is a text when the split is not clear: the smallest gap
    that was used is less than 3 times the largest gap that was not used.
    """
    n = len(times)
    if n_pass <= 1 or n < 2:
        return [np.arange(n)], ""
    gaps = np.diff(times)
    order = np.argsort(gaps)[::-1]
    used = order[: n_pass - 1]
    cuts = np.sort(used) + 1
    note = ""
    if len(order) > n_pass - 1:
        smallest_used = gaps[used].min()
        largest_unused = gaps[order[n_pass - 1]]
        if smallest_used < 3 * largest_unused:
            note = (f"split is not clear: shortest gap used {smallest_used:.0f} s, "
                    f"longest gap not used {largest_unused:.0f} s")
    return np.split(np.arange(n), cuts), note


# ------------------------------------------------------------------ features
def pass_features(p: pd.DataFrame, gap_ms: float) -> dict:
    """Features of one pass. p holds the valid detections of that pass, sorted by time."""
    t = p["time_s"].to_numpy()
    label = np.concatenate([[0], np.cumsum(np.diff(t) > gap_ms / 1000.0)])
    q = p.assign(_c=label)
    rep = q.loc[q.groupby("_c")["height2"].idxmax()]            # tallest detection of each cluster
    delay = np.maximum(rep["delay_ms"].abs().to_numpy(), MIN_DELAY_MS)
    return dict(n_det=len(p), n_clu=int(len(rep)), sumh_clu=float(rep["height2"].sum()),
                h_over_delay=float((rep["height2"].to_numpy() / delay).sum()),
                t_start=float(t[0]), t_end=float(t[-1]))


def read_valid(path: str) -> pd.DataFrame:
    p = pd.read_csv(path)
    return p[p["valid"]].sort_values("time_s").reset_index(drop=True)


def table_threshold(peaks_path: str):
    """Threshold the table was made with, read from the matching _summary.json, or None."""
    sj = peaks_path[: -len("_peaks.csv")] + "_summary.json"
    try:
        with open(sj, encoding="utf-8") as f:
            return float(json.load(f)["threshold"])
    except Exception:
        return None


def find_tables(dirs, threshold=None):
    """All *_peaks.csv tables under the given folders (searched recursively, so the results/<recording>/t85/ layout
    and the older flat folders both work). Returns (list of (path, threshold), notes).

    threshold: keep only tables made with this threshold. When it is None and tables from several thresholds are found,
    85 is used if present. When the same recording and threshold appear twice, the newest file is used.
    """
    notes = []
    found = {}
    for d in dirs:
        for path in glob.glob(os.path.join(d, "**", "*_peaks.csv"), recursive=True):
            thr = table_threshold(path)
            key = (os.path.basename(path), thr)
            if key not in found or os.path.getmtime(path) > os.path.getmtime(found[key]):
                found[key] = path
    have = sorted({t for (_, t) in found if t is not None})
    if threshold is None and len(have) > 1:
        threshold = 85.0 if 85.0 in have else have[0]
        notes.append("tables for several thresholds found (" + ", ".join(f"{t:g}" for t in have)
                     + f"); using {threshold:g}. Choose another with --threshold.")
    out = [(path, thr) for (_, thr), path in sorted(found.items(), key=lambda kv: kv[1])
           if threshold is None or thr is None or abs(thr - threshold) < 1e-9]
    return out, notes


def build_table(results_dirs, gap_ms: float = DEFAULT_GAP_MS, threshold=None):
    """One row per pass for every known-volume peaks table found. Returns (DataFrame, notes, thresholds used)."""
    rows, thresholds = [], set()
    tables, notes = find_tables(results_dirs, threshold)
    for path, thr in tables:
        stem = os.path.basename(path)[: -len("_peaks.csv")]
        info = parse_name(stem)
        if info is None:
            continue                                   # reference recordings and others are not known-volume files
        if thr is not None:
            thresholds.add(thr)
        v = read_valid(path)
        if len(v) == 0:
            notes.append(f"skipped (no valid peaks): {stem}")
            continue
        parts, note = split_passes(v["time_s"].to_numpy(), info["passes"])
        if note:
            notes.append(f"{stem}: {note}")
        for k, ix in enumerate(parts):
            f = pass_features(v.iloc[ix], gap_ms)
            rows.append(dict(file=stem, number=info["number"], conc=info["conc"], volume=info["volume"],
                             pass_no=k + 1, **f))
    if len(thresholds) > 1:
        notes.append("WARNING: the tables were made with different thresholds: " + ", ".join(f"{t:g}" for t in sorted(thresholds)))
    return pd.DataFrame(rows), notes, sorted(thresholds)


# ------------------------------------------------------------------ fitting
def fit_slope(x: np.ndarray, v: np.ndarray) -> float:
    """Slope k of feature = k x volume, straight line through zero."""
    return float((x * v).sum() / (v * v).sum())


def loo_estimates(df: pd.DataFrame, feat: str, by: str) -> np.ndarray:
    """Estimated volume of every row when its whole file (by='file') or whole volume (by='volume') is left out."""
    x = df[feat].to_numpy(float)
    v = df["volume"].to_numpy(float)
    g = df[by].to_numpy()
    est = np.full(len(df), np.nan)
    for i in range(len(df)):
        keep = g != g[i]
        if keep.sum() >= 1 and np.unique(v[keep]).size >= 1 and (v[keep] ** 2).sum() > 0:
            est[i] = x[i] / fit_slope(x[keep], v[keep])
    return est


def _stats(est, true):
    e = est - true
    ok = ~np.isnan(e)
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    e = e[ok]
    return float(np.sqrt((e ** 2).mean())), float(np.abs(e).mean()), float(np.abs(e).max())


def evaluate(table: pd.DataFrame):
    """Fit and leave-out errors. Returns (table with estimates, calibration dict, summary DataFrame)."""
    out = table.copy()
    calib, rows = {}, []
    for conc in ("high", "middle"):
        m = out["conc"] == conc
        sub = out[m]
        if sub.empty:
            continue
        calib[conc] = {}
        n_files = sub["file"].nunique()
        n_vols = sub["volume"].nunique()
        for feat, _ in RUNGS:
            k = fit_slope(sub[feat].to_numpy(float), sub["volume"].to_numpy(float))
            calib[conc][feat] = dict(k_per_ml=k, points=int(len(sub)), files=int(n_files))
            out.loc[m, "est_" + feat] = sub[feat].to_numpy(float) / k            # fitted on all points
            if n_files >= 2:
                est = loo_estimates(sub, feat, "file")
                out.loc[m, "loo_" + feat] = est
                a = _stats(est, sub["volume"].to_numpy(float))
            else:
                a = (float("nan"),) * 3
            if n_vols >= 2:
                b = _stats(loo_estimates(sub, feat, "volume"), sub["volume"].to_numpy(float))
            else:
                b = (float("nan"),) * 3
            rows.append(dict(conc=conc, feature=feat, points=len(sub), files=n_files, volumes=n_vols,
                             k_per_ml=k, loo_file_rmse=a[0], loo_file_mae=a[1], loo_file_worst=a[2],
                             loo_volume_rmse=b[0], loo_volume_worst=b[2]))
    return out, calib, pd.DataFrame(rows)


def estimate_new(peaks_csv: str, passes: int, calibration: dict, conc: str = "high", gap_ms: float = DEFAULT_GAP_MS):
    """Volume estimate (ml) per pass of a new recording from its peaks table, using a saved calibration."""
    v = read_valid(peaks_csv)
    parts, note = split_passes(v["time_s"].to_numpy(), passes)
    cal = calibration["calibration"][conc]
    rows = []
    for k, ix in enumerate(parts):
        f = pass_features(v.iloc[ix], gap_ms)
        r = dict(pass_no=k + 1, t_start=f["t_start"], t_end=f["t_end"], n_clu=f["n_clu"])
        for feat, _ in RUNGS:
            r["est_ml_" + feat] = f[feat] / cal[feat]["k_per_ml"]
        rows.append(r)
    return pd.DataFrame(rows), note


# ------------------------------------------------------------------ figure
def make_figure(res: pd.DataFrame, summary: pd.DataFrame, gap_ms: float, thresholds, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    col = {"high": "#C0392B", "middle": "#2C6FBB"}
    mk = {1: "o", 2: "s", 3: "^", 4: "D"}
    top = float(np.nanmax([res["volume"].max(), 1.0])) * 1.25
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2), sharex=True, sharey=True)
    for ax, (feat, title) in zip(axs, RUNGS):
        ax.plot([0, top], [0, top], color="k", ls=":", lw=1.6, zorder=1)
        lines = []
        for conc in ("high", "middle"):
            m = res[res["conc"] == conc]
            if m.empty or "loo_" + feat not in m:
                continue
            for r in m.itertuples():
                est = getattr(r, "loo_" + feat)
                if np.isnan(est):
                    continue
                x = r.volume + (r.pass_no - 2.5) * 0.045
                ax.scatter(x, est, s=70, marker=mk.get(r.pass_no, "o"), color=col[conc], edgecolor="white",
                           linewidth=0.6, zorder=3)
            s = summary[(summary.conc == conc) & (summary.feature == feat)]
            if len(s):
                lines.append(f"{conc} {s.iloc[0].loo_file_rmse:.2f} ml")
        ax.set_title(title + "\nleave-one-file-out RMSE: " + ", ".join(lines), fontsize=11)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("true volume, ml")
        ax.set_xticks(sorted(res["volume"].unique()))
    axs[0].set_ylabel("estimated volume, ml (each file left out of its own calibration)")
    leg = [Line2D([], [], marker="o", ls="", color=col["high"], label="high 4.86 C"),
           Line2D([], [], marker="o", ls="", color=col["middle"], label="middle 1.02 C")]
    leg += [Line2D([], [], marker=mk[i], ls="", color="grey", label=f"pass {i}" + (" (first suction)" if i == 1 else ""))
            for i in (1, 2, 3, 4)]
    leg += [Line2D([], [], ls=":", color="k", label="1:1 line")]
    axs[2].legend(handles=leg, loc="lower right", fontsize=8, framealpha=0.9)
    thr = f"threshold {thresholds[0]:g}, " if len(thresholds) == 1 else ""
    fig.suptitle(f"Estimated against true volume, one point per suction pass. {thr}detections closer than "
                 f"{gap_ms:g} ms merged into one cluster", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=130, bbox_inches="tight", pad_inches=0.2)      # keeps the x label inside the picture
    plt.close(fig)


# ------------------------------------------------------------------ command line
def _clean(x):
    x = float(x)
    return None if np.isnan(x) else x


def accuracy_table(res: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Error figures per concentration and feature: for one pass, and for the mean of all passes of a recording."""
    acc = {}
    for r in summary.itertuples():
        m = res[res["conc"] == r.conc]
        g = m.groupby("file").agg(true=("volume", "first"), est=("loo_" + r.feature, "mean"))
        e = (g["est"] - g["true"]).to_numpy(float)
        ok = ~np.isnan(e)
        acc.setdefault(r.conc, {})[r.feature] = dict(
            loo_pass_rmse=_clean(r.loo_file_rmse), loo_pass_worst=_clean(r.loo_file_worst),
            loo_recording_rmse=_clean(np.sqrt((e[ok] ** 2).mean())) if ok.any() else None,
            loo_recording_worst=_clean(np.abs(e[ok]).max()) if ok.any() else None)
    return acc


def _write_volume_report(path, res, summary, calib, acc, gap_ms, thresholds, figure):
    hi = res[res["conc"] == "high"]
    a = acc["high"]["n_clu"]
    vols = ", ".join(f"{x:g}" for x in sorted(hi["volume"].unique()))
    one = (f"We calibrated on {len(hi)} suction passes from {hi['file'].nunique()} high-concentration phantom recordings "
           f"({vols} ml). Estimating one pass from a line that never saw its recording was typically off by "
           f"{fmt(a['loo_pass_rmse'], 'ml')}. Averaging all passes of a recording brings the typical error down to "
           f"{fmt(a['loo_recording_rmse'], 'ml')} (largest miss {fmt(a['loo_recording_worst'], 'ml')}).")
    k = calib["high"]["n_clu"]["k_per_ml"]
    steps = ["Split the recording into its suction passes at the long pauses (passes = re-suctions + 1, read from the file name).",
             f"Count the peak clusters in each pass. Detections closer than {gap_ms:g} ms count as one cluster.",
             f"Divide by {k:.0f} clusters per ml (the slope of the straight line through zero fitted on the phantoms).",
             "Average the passes of one recording for a steadier estimate. Two cross-check methods use the heights, and the "
             "heights divided by the flow speed (channel delay)."]
    g = res.groupby("file", sort=False).agg(number=("number", "first"), conc=("conc", "first"), true=("volume", "first"),
                                            est=("loo_n_clu", "mean"), passes=("pass_no", "max")).reset_index()
    headers = ["Recording", "Concentration", "True volume (ml)", "Estimated, mean of passes", "Difference", "Passes"]
    rows = [[f"file {int(r.number)}" if pd.notna(r.number) else r.file[:30], r.conc, f"{r.true:g}", f"{r.est:.2f}",
             f"{r.est - r.true:+.2f}", int(r.passes)] for r in g.itertuples()]
    warning = ""
    if "middle" in calib:
        warning = ("Middle concentration rests on only a few recordings and changes a lot with the method used, so treat its "
                   "numbers as indicative.")
    limits = ["Valid for the phantoms (high 4.86 C, middle 1.02 C) recorded with the same settings. A line made on one material "
              "does not carry over to another: see the tumour report.",
              f"Calibrated range for high concentration: {hi['volume'].min():g} to {hi['volume'].max():g} ml. Estimates outside it "
              "are extrapolation.",
              "The nominal volumes are used as the truth. The 4 ml disc measured about 4.3 ml with a caliper.",
              "Each estimate in the table was made with a line that did not include that recording."]
    thr = f"threshold {thresholds[0]:g}" if len(thresholds) == 1 else "several thresholds"
    write_report(path, "Phantom volume from peak counts: calibration report",
                 "Suction-tube fluorescence signal. Estimate from the number of peaks in each suction pass.", one, steps,
                 "Result for each calibration recording", headers, rows, figure, limits, warning,
                 f"Settings: {thr}, merge gap {gap_ms:g} ms.",
                 "Each point is one suction pass (the marker shows which pass). Every point was estimated without its own "
                 "recording in the calibration.")


def _print_predictions(a, cal) -> None:
    for pth in a.predict:
        est, note = estimate_new(pth, a.passes, cal, a.conc, cal.get("merge_gap_ms", a.merge_gap_ms))
        print(f"\nEstimated volume for {os.path.basename(pth)} ({a.passes} pass(es), {a.conc} line):")
        print(est.round(2).to_string(index=False))
        if note:
            print("Note:", note)
        acc = cal.get("accuracy", {}).get(a.conc, {}).get("n_clu")
        rng = cal.get("volume_range", {}).get(a.conc)
        if acc and acc.get("loo_pass_rmse") is not None:
            one_pass = len(est) < 2 or acc.get("loo_recording_rmse") is None
            typical = acc["loo_pass_rmse"] if one_pass else acc["loo_recording_rmse"]
            worst = acc["loo_pass_worst"] if one_pass else acc["loo_recording_worst"]
            cross = [("peak heights", float(est["est_ml_sumh_clu"].mean())),
                     ("heights and flow speed", float(est["est_ml_h_over_delay"].mean()))]
            text = result_statement("volume", "ml", float(est["est_ml_n_clu"].mean()), typical, worst, tuple(rng) if rng else None,
                                    [(f"pass {int(r.pass_no)}", int(r.n_clu)) for r in est.itertuples()], cross,
                                    f"Valid for {a.conc}-concentration phantoms recorded with the same settings.", item="pass")
            print("\n" + text)
        else:
            print("(This calibration file has no error figures. Run  python -m suctionpeaks.volume  again to get the "
                  "plain-language result.)")


# This older command is no longer described in the README; python -m suctionpeaks run replaces it.
RETIRED_SENTENCE = ('There is no saved calibration at "{path}"; use python -m suctionpeaks run, which calibrates and '
                    'estimates from manifest.csv.')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m suctionpeaks.volume",
                                 description="Volume estimate from the peak tables of known-volume recordings.")
    ap.add_argument("--results-dir", action="append", default=[],
                    help="folder searched (recursively) for *_peaks.csv tables from 'analyze'; repeat for several "
                         "folders (default: results)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="use only tables made with this threshold (default: 85 when several are found)")
    ap.add_argument("--merge-gap-ms", type=float, default=DEFAULT_GAP_MS,
                    help="detections closer than this are one cluster (default 50)")
    ap.add_argument("--out", default=os.path.join("results", "volume"), help="folder for the table, calibration and figure (default results/volume)")
    ap.add_argument("--predict", metavar="PEAKS_CSV", action="append", default=[],
                    help="estimate the volume of a new recording from its peaks table (repeat for several recordings)")
    ap.add_argument("--samples", metavar="TABLE", help="CSV table of known samples (file, material, amount, unit, sample): "
                    "calibrate any material, for example tumours, see suctionpeaks/samples.py")
    ap.add_argument("--material", help="with --predict: use the calibration of this material (made with --samples)")
    ap.add_argument("--phantom-calibration", help="with --samples: phantom calibration json to compare with "
                    "(default results/volume/volume_calibration.json)")
    ap.add_argument("--passes", type=int, default=1, help="number of suction passes in the --predict recording")
    ap.add_argument("--conc", choices=("high", "middle"), default="high", help="calibration line used by --predict")
    ap.add_argument("--calibration", help="calibration json from an earlier run (for --predict)")
    a = ap.parse_args(argv)

    if a.samples:
        from .samples import run
        return run(a)
    if a.predict and a.material:
        from .samples import run_predict
        return run_predict(a)

    cal_path = a.calibration or os.path.join(a.out, "volume_calibration.json")
    if a.predict and not a.calibration and not a.results_dir and not os.path.exists(cal_path):
        print(RETIRED_SENTENCE.format(path=cal_path))
        return 2
    os.makedirs(a.out, exist_ok=True)

    if a.predict and not a.results_dir and os.path.exists(cal_path):
        with open(cal_path, encoding="utf-8") as f:
            cal = json.load(f)
        _print_predictions(a, cal)
        return 0

    print("This command reads facts from file names. Prefer: python -m suctionpeaks run")
    dirs = a.results_dir or ["results"]
    table, notes, thresholds = build_table(dirs, a.merge_gap_ms, a.threshold)
    for n in notes:
        print("Note:", n)
    if table.empty:
        print("No known-volume peaks tables found under " + ", ".join(dirs)
              + " (names must contain HIGH_CONC or MIDDLE_CONC and e.g. 4ml). Run 'analyze' on the recordings first.")
        return 2

    res, calib, summary = evaluate(table)
    print(f"\nPasses (merge gap {a.merge_gap_ms:g} ms):")
    show = res[["file", "conc", "volume", "pass_no", "t_start", "t_end", "n_det", "n_clu"]].copy()
    show["file"] = [f"file {int(n)}" if pd.notna(n) else str(f)[:30] for n, f in zip(res["number"], res["file"])]
    print(show.round(1).to_string(index=False))
    print("\nLine through zero per concentration, and errors in ml when a whole file / a whole volume is left out:")
    s = summary.copy()
    s["feature"] = s["feature"].map(FEATURE_TEXT)
    print(s.round(2).to_string(index=False))

    res.round(3).to_csv(os.path.join(a.out, "volume_estimates.csv"), index=False)
    summary.round(4).to_csv(os.path.join(a.out, "volume_summary.csv"), index=False)
    acc = accuracy_table(res, summary)
    vrange = {c: [float(g["volume"].min()), float(g["volume"].max())] for c, g in res.groupby("conc")}
    with open(os.path.join(a.out, "volume_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(dict(merge_gap_ms=a.merge_gap_ms, thresholds=thresholds, results_dirs=dirs, volume_range=vrange,
                       accuracy=acc, calibration=calib), f, indent=2)
    make_figure(res, summary, a.merge_gap_ms, thresholds, os.path.join(a.out, "volume_estimate.png"))
    report_note = ""
    if "high" in acc and acc["high"]["n_clu"]["loo_pass_rmse"] is not None:
        try:
            _write_volume_report(os.path.join(a.out, "report.html"), res, summary, calib, acc, a.merge_gap_ms, thresholds,
                                 os.path.join(a.out, "volume_estimate.png"))
            report_note = ", report.html"
        except Exception as e:                                   # the report must never stop the calibration
            print("Note: could not write report.html:", e)
        h = acc["high"]["n_clu"]
        print(f"\nIn plain words: calibrated on the high-concentration phantoms. Estimating one suction pass was typically off by "
              f"{fmt(h['loo_pass_rmse'], 'ml')}; averaging all passes of a recording, by {fmt(h['loo_recording_rmse'], 'ml')} "
              f"(largest miss {fmt(h['loo_recording_worst'], 'ml')}).")
    print(f"Wrote volume_estimates.csv, volume_summary.csv, volume_calibration.json and volume_estimate.png{report_note} to {a.out}/")

    if a.predict:
        _print_predictions(a, dict(calibration=calib, merge_gap_ms=a.merge_gap_ms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
