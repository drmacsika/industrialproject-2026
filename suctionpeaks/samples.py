"""Calibration on any set of known samples (tumours, other materials), from a small table.

Why: a calibration made on one material does not carry over to another. On our data the phantom line applied to the
tumour recordings reads about 35 to 40 percent low, because their peaks are weaker and wider. So each material needs
its own line, made from recordings of that material with known amounts.

You give a table (CSV) with one row per recording:

    file,material,amount,unit,sample
    high_1gr_1,tumour,1,g,1gr_1
    high_1gr_1_resuc,tumour,1,g,1gr_1        <- re-suction of the same sample: same "sample" id

  file      name of the recording (as in results/<file>/t85/<file>_peaks.csv; ".csv" or "_peaks.csv" may be left on)
  material  name of the calibration group; each material gets its own line
  amount    the known amount (the same number for every recording of the same sample)
  unit      g or ml, only used in the printout (optional)
  sample    one physical sample; its recordings are always left out together (optional: default = the file name)
  passes    suction passes inside the recording (optional, default 1)

Same features as ``suctionpeaks.volume``: (a) clusters, (b) + summed height, (c) + height divided by channel delay,
a line through zero per feature, and errors when a whole sample / a whole amount is left out.

Run:  python -m suctionpeaks.volume --samples tumour_samples.csv
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .summary import fmt, result_statement, write_report
from .volume import (DEFAULT_GAP_MS, FEATURE_TEXT, RUNGS, _stats, find_tables, fit_slope, loo_estimates,
                     pass_features, read_valid, split_passes)

DEFAULT_VOLUME_OUT = os.path.join("results", "volume")


# ------------------------------------------------------------------ table of known samples
def read_samples(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, skipinitialspace=True)
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in ("file", "material", "amount") if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: the table needs the columns file, material, amount (missing: {', '.join(missing)})")
    df = df.dropna(subset=["file"]).copy()
    for c in df.columns:
        df[c] = df[c].str.strip()
    df["file"] = df["file"].str.replace(r"(_peaks)?\.csv$", "", regex=True)
    df["amount"] = df["amount"].astype(float)
    df["unit"] = df["unit"].fillna("") if "unit" in df.columns else ""
    df["sample"] = df["sample"].fillna(df["file"]) if "sample" in df.columns else df["file"]
    df["passes"] = df["passes"].fillna("1").astype(int) if "passes" in df.columns else 1
    return df.reset_index(drop=True)


def build_sample_table(samples: pd.DataFrame, dirs, gap_ms: float = DEFAULT_GAP_MS, threshold=None):
    """One row per pass of every recording in the table. The column 'volume' holds the true amount (so that the
    functions of suctionpeaks.volume can be reused). Returns (DataFrame, notes, thresholds used)."""
    tables, notes = find_tables(dirs, threshold)
    by_stem = {os.path.basename(p)[: -len("_peaks.csv")]: (p, t) for p, t in tables}
    missing = [f for f in samples["file"].unique() if f not in by_stem]
    if missing:
        raise FileNotFoundError("no peaks table found for: " + ", ".join(missing) + " (looked under " + ", ".join(dirs)
                                + "). Run 'analyze' on these recordings first.")
    rows, used = [], set()
    for r in samples.itertuples():
        path, thr = by_stem[r.file]
        if thr is not None:
            used.add(thr)
        v = read_valid(path)
        if len(v) == 0:
            notes.append(f"skipped (no valid peaks): {r.file}")
            continue
        parts, note = split_passes(v["time_s"].to_numpy(), r.passes)
        if note:
            notes.append(f"{r.file}: {note}")
        for k, ix in enumerate(parts, 1):
            f = pass_features(v.iloc[ix], gap_ms)
            rows.append(dict(file=r.file, material=r.material, sample=r.sample, unit=r.unit, volume=r.amount,
                             pass_no=k, **f))
    return pd.DataFrame(rows), notes, sorted(used)


# ------------------------------------------------------------------ fitting
def evaluate_material(df: pd.DataFrame):
    """Line through zero per feature plus leave-one-sample-out and leave-one-amount-out estimates.

    Returns (per-recording table, calibration dict, summary table, per-sample table)."""
    res = df.copy()
    amount = res["volume"].to_numpy(float)
    n_samples, n_amounts = res["sample"].nunique(), res["volume"].nunique()
    calib, rows = {}, []
    for feat, _ in RUNGS:
        x = res[feat].to_numpy(float)
        k = fit_slope(x, amount)
        calib[feat] = dict(k_per_unit=k, points=int(len(res)), samples=int(n_samples))
        res["est_" + feat] = x / k
        res["loo_" + feat] = loo_estimates(res, feat, "sample") if n_samples >= 2 else np.nan
        res["looa_" + feat] = loo_estimates(res, feat, "volume") if n_amounts >= 2 else np.nan
    for feat, _ in RUNGS:
        a = _stats(res["loo_" + feat].to_numpy(float), amount)
        b = _stats(res["looa_" + feat].to_numpy(float), amount)
        sm = res.groupby("sample", sort=False).agg(true=("volume", "first"), est=("loo_" + feat, "mean"))
        c = _stats(sm["est"].to_numpy(float), sm["true"].to_numpy(float))
        rows.append(dict(feature=feat, k_per_unit=calib[feat]["k_per_unit"], recordings=len(res), samples=n_samples,
                         amounts=n_amounts, loo_sample_rmse_per_recording=a[0], loo_sample_worst_per_recording=a[2],
                         loo_sample_rmse_per_sample=c[0], loo_sample_worst_per_sample=c[2],
                         loo_amount_rmse_per_recording=b[0], loo_amount_worst_per_recording=b[2]))
    agg = {"true": ("volume", "first"), "recordings": ("file", "nunique")}
    for feat, _ in RUNGS:
        agg["clusters" if feat == "n_clu" else feat] = (feat, "mean")
        agg["loo_" + feat] = ("loo_" + feat, "mean")
        if "phantom_" + feat in res.columns:
            agg["phantom_" + feat] = ("phantom_" + feat, "mean")
    by_sample = res.groupby("sample", sort=False).agg(**agg).reset_index()
    return res, calib, pd.DataFrame(rows), by_sample


def add_phantom_line(res: pd.DataFrame, calibration_json: str, conc: str = "high") -> pd.DataFrame:
    """Columns phantom_<feature>: the phantom line (ml per feature unit) applied to these recordings."""
    with open(calibration_json, encoding="utf-8") as f:
        cal = json.load(f)["calibration"][conc]
    out = res.copy()
    for feat, _ in RUNGS:
        out["phantom_" + feat] = out[feat].to_numpy(float) / cal[feat]["k_per_ml"]
    return out


# ------------------------------------------------------------------ figure
def make_samples_figure(res: pd.DataFrame, material: str, unit: str, gap_ms: float, thresholds, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"n_clu": "#2F6F5E", "sumh_clu": "#C97C3D", "h_over_delay": "#1B2A4A"}
    mk = {"n_clu": "o", "sumh_clu": "s", "h_over_delay": "^"}
    panels = []
    if "phantom_n_clu" in res.columns:
        panels.append(("phantom_", f"Phantom line applied to the {material} recordings\\n(ml-equivalent)"))
    panels.append(("loo_", f"{material}-only line, one sample left out at a time\\n({unit or 'amount'})"))
    top = float(res["volume"].max()) * 1.35
    fig, axs = plt.subplots(1, len(panels), figsize=(5.6 * len(panels) + 0.6, 5.4), sharex=True, sharey=True, squeeze=False)
    for ax, (pre, title) in zip(axs[0], panels):
        ax.plot([0, top], [0, top], "k:", lw=1.6, zorder=1)
        for j, (feat, lab) in enumerate(RUNGS):
            off = (j - 1) * 0.02 * top
            ax.scatter(res["volume"] + off, res[pre + feat], s=22, color=col[feat], alpha=0.35, marker=mk[feat], zorder=2)
            m = res.groupby("sample", sort=False).agg(g=("volume", "first"), e=(pre + feat, "mean"))
            ax.scatter(m["g"] + off, m["e"], s=85, color=col[feat], marker=mk[feat], edgecolor="white", linewidth=0.7,
                       zorder=3, label=lab)
        ax.set_title(title.replace("\\n", "\n"), fontsize=11)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xticks(sorted(res["volume"].unique()))
        ax.set_xlabel(f"true amount, {unit or 'units'}")                 # the group name is in the title
    axs[0][0].set_ylabel("estimated amount")
    axs[0][-1].legend(loc="lower right", fontsize=9, title="large = mean of the sample's recordings,\nsmall = each recording",
                      title_fontsize=8)
    thr = f"threshold {thresholds[0]:g}, " if len(thresholds) == 1 else ""
    fig.suptitle(f"{material}: {thr}detections closer than {gap_ms:g} ms merged into one cluster", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=130, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ------------------------------------------------------------------ commands (called from suctionpeaks.volume)
def run(a) -> int:
    """--samples TABLE: calibrate every material in the table."""
    print("This command reads facts from file names. Prefer: python -m suctionpeaks run")
    samples = read_samples(a.samples)
    dirs = a.results_dir or ["results"]
    try:
        table, notes, thresholds = build_sample_table(samples, dirs, a.merge_gap_ms, a.threshold)
    except FileNotFoundError as e:
        print(e)
        return 2
    for n in notes:
        print("Note:", n)
    if table.empty:
        print("No usable recordings in the table.")
        return 2
    phantom_json = getattr(a, "phantom_calibration", None) or os.path.join("results", "volume", "volume_calibration.json")
    have_phantom = os.path.exists(phantom_json)
    if not have_phantom:
        print(f"Note: no phantom calibration at {phantom_json}; the comparison with the phantom line is left out.")
    for material, df in table.groupby("material", sort=False):
        units = {u for u in df["unit"].unique() if u}
        unit = units.pop() if len(units) == 1 else ""
        df = df.reset_index(drop=True)
        if have_phantom:
            df = add_phantom_line(df, phantom_json, getattr(a, "conc", "high"))
        res, calib, summary, by_sample = evaluate_material(df)
        out = a.out if a.out != DEFAULT_VOLUME_OUT else os.path.join("results", f"volume_{material}")
        os.makedirs(out, exist_ok=True)
        print(f"\n=== {material}: {len(res)} recordings, {res['sample'].nunique()} samples, "
              f"amounts {', '.join(f'{x:g}' for x in sorted(res['volume'].unique()))} {unit} ===")
        show = res[["file", "sample", "volume", "pass_no", "n_det", "n_clu"]].copy()
        print(show.round(1).to_string(index=False))
        print(f"\nLine through zero ({unit or 'amount'}), and errors when a whole sample / a whole amount is left out:")
        s = summary.copy()
        s["feature"] = s["feature"].map(FEATURE_TEXT)
        print(s.round(2).to_string(index=False))
        cols = ["sample", "true", "recordings", "clusters", "loo_n_clu", "loo_sumh_clu", "loo_h_over_delay"]
        cols += [c for c in ("phantom_n_clu", "phantom_sumh_clu", "phantom_h_over_delay") if c in by_sample.columns]
        print("\nPer sample (mean over its recordings; loo_* = tumour-only line without this sample, phantom_* = phantom line):")
        print(by_sample[cols].round(2).to_string(index=False))
        res.round(3).to_csv(os.path.join(out, "samples_estimates.csv"), index=False)
        by_sample.round(3).to_csv(os.path.join(out, "samples_by_sample.csv"), index=False)
        summary.round(4).to_csv(os.path.join(out, "samples_summary.csv"), index=False)
        accuracy = {r.feature: dict(loo_sample_rmse_per_recording=float(r.loo_sample_rmse_per_recording),
                                    loo_sample_worst_per_recording=float(r.loo_sample_worst_per_recording),
                                    loo_sample_rmse_per_sample=float(r.loo_sample_rmse_per_sample),
                                    loo_sample_worst_per_sample=float(r.loo_sample_worst_per_sample))
                    for r in summary.itertuples()}
        with open(os.path.join(out, "samples_calibration.json"), "w", encoding="utf-8") as f:
            json.dump(dict(material=material, unit=unit, merge_gap_ms=a.merge_gap_ms, thresholds=thresholds,
                           results_dirs=dirs, amount_min=float(res["volume"].min()), amount_max=float(res["volume"].max()),
                           accuracy=accuracy, calibration=calib), f, indent=2)
        make_samples_figure(res, material, unit, a.merge_gap_ms, thresholds, os.path.join(out, "samples_estimate.png"))
        try:
            _write_samples_report(os.path.join(out, "report.html"), material, unit, res, by_sample, calib, accuracy,
                                  a.merge_gap_ms, thresholds, os.path.join(out, "samples_estimate.png"))
            report_note = ", report.html"
        except Exception as e:                                   # the report must never stop the calibration
            report_note = ""
            print("Note: could not write report.html:", e)
        e_ = accuracy["n_clu"]
        print(f"\nIn plain words: calibrated on {res['sample'].nunique()} {material} samples. With each sample left out and then "
              f"estimated, the estimate was typically off by {fmt(e_['loo_sample_rmse_per_sample'], unit)} "
              f"(largest miss {fmt(e_['loo_sample_worst_per_sample'], unit)}).")
        print(f"Wrote samples_estimates.csv, samples_by_sample.csv, samples_summary.csv, samples_calibration.json and "
              f"samples_estimate.png{report_note} to {out}/")
    return 0


def _write_samples_report(path, material, unit, res, by_sample, calib, accuracy, gap_ms, thresholds, figure):
    n_s, n_a = res["sample"].nunique(), res["volume"].nunique()
    amounts = ", ".join(f"{x:g}" for x in sorted(res["volume"].unique()))
    e = accuracy["n_clu"]
    one = (f"We calibrated the method on {n_s} {material} samples ({amounts} {unit}). When each sample was left out and then "
           f"estimated from the others, the estimate was typically off by {fmt(e['loo_sample_rmse_per_sample'], unit)}; "
           f"the largest miss was {fmt(e['loo_sample_worst_per_sample'], unit)}.")
    k = calib["n_clu"]["k_per_unit"]
    steps = [f"Count the peak clusters in the recording. Detections closer than {gap_ms:g} ms count as one cluster, because "
             "overlapping pieces make one blob.",
             f"Divide by {k:.0f} clusters per {unit or 'unit'}: the slope of the straight line through zero fitted on the "
             f"{n_s} calibration samples.",
             f"The result is the estimated amount in {unit or 'the unit of the calibration'}. Two cross-check methods use the heights "
             "of the clusters, and the heights divided by the flow speed (channel delay), in the same way.",
             "If a sample has several recordings (for example suction and re-suction), their estimates are averaged."]
    headers = ["Sample", f"True amount ({unit})", "Estimated, clusters", "Difference", "Cross-check: heights",
               "Cross-check: heights and delay"]
    rows = [[r["sample"], f"{r['true']:g}", f"{r['loo_n_clu']:.2f}", f"{r['loo_n_clu'] - r['true']:+.2f}",
             f"{r['loo_sumh_clu']:.2f}", f"{r['loo_h_over_delay']:.2f}"] for _, r in by_sample.iterrows()]
    warning = ""
    if "phantom_n_clu" in by_sample.columns:
        ratio = float((by_sample["phantom_n_clu"] / by_sample["true"]).mean())
        pct = (1 - ratio) * 100
        warning = (f"The calibration made on the known-volume phantoms read these {material} samples about {abs(pct):.0f}% "
                   f"{'low' if pct > 0 else 'high'}. A calibration is only valid for the material it was made on.")
    limits = [f"Valid only for the same kind of {material} recorded with the same settings.",
              f"Calibrated range: {res['volume'].min():g} to {res['volume'].max():g} {unit}. Estimates outside it are extrapolation.",
              f"Only {n_s} samples at {n_a} different amounts were used, so the error figures are rough.",
              "Each estimate in the table was made with a line that did not include that sample."]
    thr = f"threshold {thresholds[0]:g}" if len(thresholds) == 1 else "several thresholds"
    write_report(path, f"{material.capitalize()} amount from peak counts: calibration report",
                 "Suction-tube fluorescence signal. Estimate from the number of peaks.", one, steps,
                 "Result for each calibration sample", headers, rows, figure, limits, warning,
                 f"Settings: {thr}, merge gap {gap_ms:g} ms. Recordings: {', '.join(sorted(res['file'].unique()))}.",
                 "Large markers: the mean for one sample; small markers: each recording. Every point was estimated "
                 "without its own sample in the calibration.")


def run_predict(a) -> int:
    """--predict PEAKS_CSV [--predict ...] --material NAME: estimate with a saved material calibration."""
    cal_path = a.calibration or os.path.join("results", f"volume_{a.material}", "samples_calibration.json")
    if not os.path.exists(cal_path):
        if not a.calibration:                       # the default file of the retired command
            from .volume import RETIRED_SENTENCE
            print(RETIRED_SENTENCE.format(path=cal_path))
        else:
            print(f"No calibration for '{a.material}' at {cal_path}. Run 'python -m suctionpeaks.volume --samples TABLE' first.")
        return 2
    with open(cal_path, encoding="utf-8") as f:
        cal = json.load(f)
    gap = cal.get("merge_gap_ms", a.merge_gap_ms)
    rows = []
    for pth in a.predict:
        v = read_valid(pth)
        parts, note = split_passes(v["time_s"].to_numpy(), a.passes)
        if note:
            print("Note:", note)
        for k, ix in enumerate(parts, 1):
            f = pass_features(v.iloc[ix], gap)
            r = dict(recording=os.path.basename(pth)[: -len("_peaks.csv")], pass_no=k, clusters=f["n_clu"])
            for feat, _ in RUNGS:
                r["est_" + feat] = f[feat] / cal["calibration"][feat]["k_per_unit"]
            rows.append(r)
    out = pd.DataFrame(rows)
    unit = cal.get("unit", "")
    acc = cal.get("accuracy", {}).get("n_clu")
    if acc:
        n_rec = out["recording"].nunique()
        typical = acc["loo_sample_rmse_per_sample"] if n_rec >= 2 else acc["loo_sample_rmse_per_recording"]
        worst = acc["loo_sample_worst_per_sample"] if n_rec >= 2 else acc["loo_sample_worst_per_recording"]
        est = float(out["est_n_clu"].mean())
        cross = [("peak heights", float(out["est_sumh_clu"].mean())), ("heights and flow speed", float(out["est_h_over_delay"].mean()))]
        text = result_statement(f"{a.material} amount", unit, est, typical, worst,
                                (cal["amount_min"], cal["amount_max"]) if "amount_min" in cal else None,
                                [(r.recording, int(r.clusters)) for r in out.itertuples()], cross,
                                f"Valid only for the same kind of {a.material} recorded with the same settings.")
        print("\n" + text)
        stamp = out["recording"].iloc[0]
        with open(os.path.join(os.path.dirname(cal_path) or ".", f"estimate_{stamp}.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print("(This calibration file has no error figures. Run  python -m suctionpeaks.volume --samples TABLE  again to "
              "get the plain-language result.)")
    print(f"\nDetails (line made on {cal['calibration']['n_clu']['samples']} samples):")
    print(out.round(2).to_string(index=False))
    return 0
