"""Run everything from the manifest: analyse, check and calibrate, with one command.

    python -m suctionpeaks run [--manifest manifest.csv] [--threshold 85] [--out results] [--only ID ...] [--force]
                               [--pictures]

Every fact (material, concentration, amount, number of passes, which recordings belong to one sample, where the facts
come from) is taken from manifest.csv. No file name is read for facts.

  1. The manifest is read and checked first. Any problem stops the run (exit code 2) and nothing is written.
  2. Every recording is analysed with the analyze command's own code path into <out>/<id>/t<threshold>/. A recording
     is "up to date", and is not analysed again, when its summary records the same file (size and fingerprint) and
     the same threshold; --force analyses everything again. Reference rows are not analysed unless they are named
     with --only. A failure is reported and the run goes on.
  3. The trust checks (suctionpeaks.checks) run on the results; the lines also go to <out>/check_report.txt.
  4. Every group (material, concentration) with at least 2 samples and 2 different amounts is calibrated with
     samples.evaluate_material. A group is calibrated only when every one of its rows has a peaks table; otherwise
     it is listed with the reason. Results go to <out>/calibration/<material>_<concentration>/. The group report
     marks with * a sample whose cross-check estimates disagree with the clusters estimate (information only).
  5. Every sample whose rows have no amount is estimated with the calibration of its group (suctionpeaks.estimate);
     the RESULT blocks and a report go to <out>/estimates/. A sample without a calibrated group gets a plain reason.
  6. With --pictures: equal-scale pictures (suctionpeaks.strips) of every analysed or up-to-date recording that is
     not a reference, in <out>/<id>/strips/. This runs the detection again, so it takes extra time.
  7. <out>/index.html links every report, the check report and each recording's pictures (index_page.py). It is
     written on every run, also with --only, from what exists; the links are relative, so the folder can be moved.
     Each group folder also gets count_vs_amount.png: peak clusters per pass against the true amount, with the line.
  8. A plain summary ends the run.

Exit code: 0 when everything worked, 1 when a recording failed or a check says FAIL, 2 for a manifest problem.
Estimates and pictures never change the exit code.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd

from .checks import format_line, not_confirmed, run_checks, summary_line
from .checks import write_report as write_check_report
from .manifest import REFERENCE, ManifestError, group_name, read_manifest
from .samples import evaluate_material, make_samples_figure
from .setup_guard import direction, outside, recording_setup, reference_range
from .summary import fmt, write_report
from .volume import DEFAULT_GAP_MS, pass_features, read_valid, split_passes

PHANTOM = "phantom"             # the material whose line is shown next to the other materials of the same concentration
UNCONFIRMED_WARNING = ("The amounts and the concentration of this group are not confirmed. "
                       "They come from file names only.")
CALIBRATION_FILES = ("report.html", "estimate.png", "count_vs_amount.png", "estimates.csv", "by_sample.csv", "summary.csv",
                     "calibration.json")
COUNT_FIGURE = "count_vs_amount.png"
AGREE_FACTOR = 3.0              # methods-agree note: a cross-check differs from the clusters estimate by more than
AGREE_MIN_FRACTION = 0.15       # 3 x the typical error and by more than 15 percent of the amount


# ------------------------------------------------------------------ small helpers
def results_folder(out: str, rid: str, threshold: float) -> str:
    return os.path.join(out, rid, f"t{threshold:g}")


def group_folder_name(material: str, concentration: str) -> str:
    """Folder name of a group: <material>_<concentration>, with any unusual character replaced by _."""
    name = f"{material}_{concentration}" if concentration else material
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    return name if name.strip(".") else "_"


def _q(path: str) -> str:
    return f'"{path}"'


def up_to_date(full_path: str, folder: str, rid: str, threshold: float) -> bool:
    """True when the folder holds a summary and a peaks table made from this very file at this threshold."""
    summary = os.path.join(folder, f"{rid}_summary.json")
    if not (os.path.isfile(summary) and os.path.isfile(os.path.join(folder, f"{rid}_peaks.csv"))):
        return False
    from .io import source_identity

    try:
        with open(summary, encoding="utf-8") as f:
            s = json.load(f)
        _, size, fingerprint = source_identity(full_path)
        return (bool(s.get("source_fingerprint")) and s.get("source_fingerprint") == fingerprint
                and s.get("source_size") == size and s.get("threshold") is not None
                and float(s["threshold"]) == float(threshold))
    except (OSError, ValueError, TypeError):
        return False


# ------------------------------------------------------------------ 2. analysis
def analyse_rows(m: pd.DataFrame, out: str, threshold: float, cache_dir: str, only=None, force: bool = False) -> list:
    """Analyse the rows of the manifest. Returns one dict per row: id, status, text.

    status: analysed, up to date, reference (not analysed), not selected (--only), failed."""
    from .cli import AnalysisStopped, write_analysis
    from .detect import Params

    only = {x.lower() for x in only} if only else None
    done = []
    n = len(m)
    for i, r in enumerate(m.itertuples(), 1):
        rid, head = r.id, f"[{i:2d}/{n}] \"{r.id}\""
        folder = results_folder(out, rid, threshold)
        named = only is not None and rid.lower() in only
        if only is not None and not named:
            done.append(dict(id=rid, status="not selected"))
            continue
        if not force and up_to_date(r.full_path, folder, rid, threshold):
            print(f"{head}: up to date")
            done.append(dict(id=rid, status="up to date"))
            continue
        if r.role == REFERENCE and not named:
            print(f"{head}: reference, not analysed (name it with --only to analyse it)")
            done.append(dict(id=rid, status="reference"))
            continue
        io_lines = []

        def log(msg, _lines=io_lines):
            if not str(msg).startswith("[io] cache found"):
                _lines.append(str(msg))

        t0 = time.perf_counter()
        try:
            res, _ = write_analysis(r.full_path, folder, rid, Params(threshold=threshold), cache_dir, log=log)
        except AnalysisStopped as e:
            reason = str(e)
        except Exception as e:                  # one broken recording must not stop the others
            reason = f"{type(e).__name__}: {e}"
        else:
            s = res.summary()
            del res
            print(f"{head}: analysed in {time.perf_counter() - t0:.1f} s: {s['peaks_valid']} valid peaks, "
                  f"{s['clusters_valid']} clusters")
            for line in io_lines:
                print("        " + line)
            done.append(dict(id=rid, status="analysed"))
            continue
        print(f"{head}: FAILED")
        for line in io_lines + reason.splitlines():
            print("        " + line)
        done.append(dict(id=rid, status="failed", text=reason))
    return done


# ------------------------------------------------------------------ 4. calibration
def group_notes(g: pd.DataFrame, manifest_name: str = "manifest.csv") -> list:
    """The notes of a group's rows, each once, in manifest order. A note that is not on every row names its rows."""
    where = {}
    for r in g.itertuples():
        note = (r.notes or "").strip()
        if note:
            where.setdefault(note, []).append(r.id)
    out = []
    for note, ids in where.items():
        if len(ids) == len(g):
            out.append(f"Note from {manifest_name}: {note}")
        else:
            out.append(f"Note from {manifest_name} ({', '.join(ids)}): {note}")
    return out


def group_sources(g: pd.DataFrame) -> list:
    """The values of the source column of a group's rows, each once, in manifest order (blank is shown as 'blank')."""
    seen = []
    for s in g["source"]:
        s = (s or "").strip() or "blank"
        if s not in seen:
            seen.append(s)
    return seen


def facts_confirmed(sources) -> bool:
    return not any(not_confirmed("" if s == "blank" else s) for s in sources)


def why_not_calibrated(g: pd.DataFrame, peaks: dict) -> str:
    """'' when the group can be calibrated, otherwise the reasons in plain words."""
    reasons = []
    n_samples, amounts = g["sample"].nunique(), sorted(set(g["amount"]))
    unit = next((u for u in g["unit"] if u), "")
    if n_samples < 2:
        reasons.append(f"only {n_samples} sample with a known amount (at least 2 are needed)")
    if len(amounts) < 2:
        reasons.append(f"only one amount ({amounts[0]:g} {unit}".rstrip() + "); at least 2 different amounts are needed")
    missing = [rid for rid in g["id"] if rid not in peaks]
    if missing:
        reasons.append("no peaks table for: " + ", ".join(missing))
    empty = [rid for rid in g["id"] if rid in peaks and len(peaks[rid]) == 0]
    if empty:
        reasons.append("no valid peaks in: " + ", ".join(empty))
    return "; ".join(reasons)


def pass_table(g: pd.DataFrame, peaks: dict, gap_ms: float = DEFAULT_GAP_MS):
    """One row per pass of every recording of the group. Passes, amounts and samples come from the manifest.
    The column 'volume' holds the true amount (as in samples.build_sample_table). Returns (DataFrame, notes)."""
    rows, notes = [], []
    unit = next((u for u in g["unit"] if u), "")
    for r in g.itertuples():
        v = peaks[r.id]
        parts, note = split_passes(v["time_s"].to_numpy(), int(r.passes))
        if note:
            notes.append(f"{r.id}: {note}")
        for k, ix in enumerate(parts, 1):
            rows.append(dict(file=r.id, material=r.material, sample=r.sample, unit=unit, volume=float(r.amount),
                             pass_no=k, **pass_features(v.iloc[ix], gap_ms)))
    return pd.DataFrame(rows), notes


def add_phantom_columns(df: pd.DataFrame, phantom_calib: dict) -> pd.DataFrame:
    """Columns phantom_<feature>: the phantom line of this run (amount per feature unit) applied to these recordings.
    The same division as samples.add_phantom_line; only the slope comes from this run instead of a file."""
    out = df.copy()
    for feat, k in phantom_calib.items():
        out["phantom_" + feat] = out[feat].to_numpy(float) / k["k_per_unit"]
    return out


def several_passes(g: pd.DataFrame) -> bool:
    return int(g["passes"].max()) > 1


def error_sentence(name: str, g: pd.DataFrame, res: pd.DataFrame, accuracy: dict, unit: str) -> str:
    """One plain sentence about a calibrated group, for the final summary."""
    e = accuracy["n_clu"]
    span = f"{res['volume'].min():g} to {res['volume'].max():g} {unit}".rstrip()
    n_samples = res["sample"].nunique()
    if several_passes(g):
        one_recording = int(res.groupby("sample")["file"].nunique().max()) == 1
        count = f"{res['file'].nunique()} recordings" if one_recording else f"{n_samples} samples"
        whole = "a whole recording (all its passes)" if one_recording else "a whole sample (all its recordings and passes)"
        text = (f"{name}: {count}, {span}; one suction pass is typically off by "
                f"{fmt(e['loo_sample_rmse_per_recording'], unit)}, {whole} by {fmt(e['loo_sample_rmse_per_sample'], unit)} "
                f"(largest {fmt(e['loo_sample_worst_per_sample'], unit)})")
    else:
        text = (f"{name}: {n_samples} samples, {span}, typical error {fmt(e['loo_sample_rmse_per_sample'], unit)} "
                f"(largest {fmt(e['loo_sample_worst_per_sample'], unit)})")
    return text


def methods_disagree(by_sample: pd.DataFrame, typical_error: float) -> list:
    """Samples whose cross-check estimates (heights, heights/delay) differ from the clusters estimate by more than
    AGREE_FACTOR x the typical error and more than AGREE_MIN_FRACTION of the true amount. Information only."""
    out = []
    for _, r in by_sample.iterrows():
        diff = max(abs(r["loo_sumh_clu"] - r["loo_n_clu"]), abs(r["loo_h_over_delay"] - r["loo_n_clu"]))
        if diff > AGREE_FACTOR * typical_error and diff > AGREE_MIN_FRACTION * r["true"]:
            out.append(str(r["sample"]))
    return out


def disagree_sentence(samples: list, typical_error: float, unit: str) -> str:
    return (f"* The three methods disagree for: {', '.join(samples)}. For these samples a cross-check estimate differs "
            f"from the clusters estimate by more than {AGREE_FACTOR:g} times the typical error "
            f"({fmt(typical_error, unit)}) and by more than {AGREE_MIN_FRACTION * 100:.0f} percent of the amount.")


# ------------------------------------------------------------------ count against amount
def count_misses(by_sample: pd.DataFrame, k: float) -> dict:
    """{sample: percent by which its mean clusters per pass lies above (+) or below (-) the line clusters = k x amount}.
    Samples whose point on the line is not above 0 are left out."""
    out = {}
    for _, r in by_sample.iterrows():
        on_line = k * float(r["true"])
        if on_line > 0:
            out[str(r["sample"])] = (float(r["clusters"]) - on_line) / on_line * 100
    return out


def count_sentence(by_sample: pd.DataFrame, k: float, unit: str) -> str:
    """The sentence under the count-against-amount figure. Only states numbers."""
    text = (f"Peak clusters per pass against amount: the line is clusters = K x amount (K = {k:.0f} per "
            f"{unit or 'unit'}).")
    miss = count_misses(by_sample, k)
    if miss:
        largest = max(abs(x) for x in miss.values())
        names = [s for s, x in miss.items() if math.isclose(abs(x), largest, rel_tol=0.0, abs_tol=1e-9)]
        text += (f" The sample means lie within {largest:.0f} percent of the line (largest miss: "
                 f"{' and '.join(names)}). The line was fitted on these same samples.")
    return text


def make_count_figure(res: pd.DataFrame, by_sample: pd.DataFrame, k: float, name: str, unit: str, path: str) -> None:
    """x = true amount, y = peak clusters per pass: small points for each pass (or recording), large points for the
    mean of each sample, and the line through zero clusters = k x amount (k from the calibration)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    one_pass = len(res) == res["file"].nunique()
    top_x = float(res["volume"].max()) * 1.15
    top_y = max(k * top_x, float(res["n_clu"].max()) * 1.08)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.plot([0, top_x], [0, k * top_x], "k:", lw=1.6, zorder=1, label=f"line through zero, {k:.0f} clusters per "
            f"{unit or 'unit'}")
    ax.scatter(res["volume"], res["n_clu"], s=22, color="#2F6F5E", alpha=0.35, zorder=2,
               label="each recording" if one_pass else "each pass")
    ax.scatter(by_sample["true"], by_sample["clusters"], s=85, color="#2F6F5E", edgecolor="white", linewidth=0.7,
               zorder=3, label="mean of the sample")
    ax.set_xlim(0, top_x)
    ax.set_ylim(0, top_y)
    ax.set_xticks(sorted(res["volume"].unique()))
    ax.grid(alpha=0.3)
    ax.set_xlabel(f"true amount, {unit or 'units'}")
    ax.set_ylabel("peak clusters per pass")
    ax.set_title(f"{name}: peak clusters per pass against amount", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def write_group_report(path: str, name: str, material: str, unit: str, g: pd.DataFrame, res: pd.DataFrame,
                       by_sample: pd.DataFrame, calib: dict, accuracy: dict, gap_ms: float, threshold: float,
                       figure: str, sources: list, notes: list, phantom_name: str | None, manifest_path: str,
                       count_figure: str = "", setup_sentence: str = "") -> None:
    """One-page HTML report for a group. Generic: every group-specific fact comes from the manifest.
    count_figure: the count-against-amount picture, shown second with its sentence.
    setup_sentence: added after the sentence about the phantom line (see setup_sentence_for); none by default."""
    n_s, n_a = res["sample"].nunique(), res["volume"].nunique()
    amounts = ", ".join(f"{x:g}" for x in sorted(res["volume"].unique()))
    e = accuracy["n_clu"]
    multi = several_passes(g)
    if multi:
        one_recording = int(res.groupby("sample")["file"].nunique().max()) == 1
        what = "recording" if one_recording else "sample"
        whole = "a whole recording (all its passes)" if one_recording else "a whole sample (all its recordings and passes)"
        count = f"{res['file'].nunique()} {name} recordings" if one_recording else f"{n_s} {name} samples"
        one = (f"We calibrated the method on {count} ({amounts} {unit}; {len(res)} suction passes in all). With each "
               f"{what} left out and then estimated from the others, one suction pass was typically off by "
               f"{fmt(e['loo_sample_rmse_per_recording'], unit)}, and {whole} by "
               f"{fmt(e['loo_sample_rmse_per_sample'], unit)} (largest miss {fmt(e['loo_sample_worst_per_sample'], unit)}).")
    else:
        one = (f"We calibrated the method on {n_s} {name} samples ({amounts} {unit}). When each sample was left out and "
               f"then estimated from the others, the estimate was typically off by "
               f"{fmt(e['loo_sample_rmse_per_sample'], unit)}; the largest miss was "
               f"{fmt(e['loo_sample_worst_per_sample'], unit)}.")
    k = calib["n_clu"]["k_per_unit"]
    steps = []
    if multi:
        steps.append("Split the recording into its suction passes at its longest pauses. The number of passes of each "
                     "recording comes from the manifest (column passes).")
    steps += [f"Count the peak clusters{' in each pass' if multi else ''}. Detections closer than {gap_ms:g} ms count "
              "as one cluster, because overlapping pieces make one blob.",
              f"Divide by {k:.0f} clusters per {unit or 'unit'}: the slope of the straight line through zero fitted on "
              f"the {n_s} calibration samples.",
              f"The result is the estimated amount in {unit or 'the unit of the calibration'}. Two cross-check methods "
              "use the heights of the clusters, and the heights divided by the flow speed (channel delay), in the same way.",
              "If a sample has several recordings or passes, their estimates are averaged."]
    headers = ["Sample", f"True amount ({unit})", "Estimated, clusters", "Difference", "Cross-check: heights",
               "Cross-check: heights and delay"]
    disagree = methods_disagree(by_sample, e["loo_sample_rmse_per_sample"])
    rows = [[str(r["sample"]) + (" *" if str(r["sample"]) in disagree else ""), f"{r['true']:g}", f"{r['loo_n_clu']:.2f}",
             f"{r['loo_n_clu'] - r['true']:+.2f}", f"{r['loo_sumh_clu']:.2f}", f"{r['loo_h_over_delay']:.2f}"]
            for _, r in by_sample.iterrows()]
    table_note = disagree_sentence(disagree, e["loo_sample_rmse_per_sample"], unit) if disagree else ""
    warnings = []
    source_line = f"Source of the facts: {'; '.join(sources)}."
    confirmed = facts_confirmed(sources)
    if not confirmed:
        warnings.append(f"{UNCONFIRMED_WARNING} {source_line}")    # shown here, so not again under Limits
    if phantom_name and "phantom_n_clu" in by_sample.columns:
        pct = (1 - float((by_sample["phantom_n_clu"] / by_sample["true"]).mean())) * 100
        warnings.append(f"The calibration made on the {phantom_name} recordings read these {name} samples about "
                        f"{abs(pct):.0f}% {'low' if pct > 0 else 'high'}. A calibration is only valid for the material "
                        "it was made on." + (f" {setup_sentence}" if setup_sentence else ""))
    limits = ([source_line] if confirmed else []) + [
              f"Valid only for the same kind of {material} recorded with the same settings.",
              f"Calibrated range: {res['volume'].min():g} to {res['volume'].max():g} {unit}. Estimates outside it are "
              "extrapolation.",
              f"Only {n_s} samples at {n_a} different amounts were used, so the error figures are rough.",
              "Each estimate in the table was made with a line that did not include that sample."] + list(notes)
    write_report(path, f"{name}: amount from peak counts, calibration report",
                 "Suction-tube fluorescence signal. Estimate from the number of peaks. Amounts, passes and samples "
                 "come from the manifest.", one, steps, "Result for each calibration sample", headers, rows, figure,
                 limits, " ".join(warnings),
                 f"Settings: threshold {threshold:g}, merge gap {gap_ms:g} ms. Manifest: {manifest_path}. "
                 f"Recordings: {', '.join(res['file'].unique())}.",
                 "Large markers: the mean for one sample; small markers: each recording or pass. Every point was "
                 "estimated without its own sample in the calibration.", table_note=table_note,
                 extra_figures=[("Peak clusters against amount", count_figure,
                                 count_sentence(by_sample, k, unit))])


def setup_sentence_for(group_setups, phantom_setups) -> str:
    """The extra sentence of a group report when the group's median channel height ratio lies outside the reference
    range of the phantom recordings of the same concentration ('' otherwise). Both arguments: [(ratio, signed delay)]
    of the calibration recordings."""
    g = [x for x in group_setups if math.isfinite(x[0])]
    p = [x for x in phantom_setups if math.isfinite(x[0])]
    if not g or not p:
        return ""
    ratio, phantom_ratio = float(np.median([x[0] for x in g])), float(np.median([x[0] for x in p]))
    if not outside(ratio, reference_range([x[0] for x in p])):
        return ""
    delay_differs = direction(float(np.median([x[1] for x in g]))) != direction(float(np.median([x[1] for x in p])))
    return (f"These recordings also differ from the phantom recordings in the channel height ratio ({ratio:.2f} against "
            f"{phantom_ratio:.2f})" + (" and the delay direction" if delay_differs else "")
            + ", so part of the difference may come from the setup, which is not confirmed.")


def calibration_groups(m: pd.DataFrame) -> list:
    """[((material, concentration), rows)] of the rows with a known amount, in manifest order, phantom groups first."""
    cal = m[m["role"] == "calibrate"]
    groups = [(key, g) for key, g in cal.groupby(["material", "concentration"], sort=False)]
    return sorted(groups, key=lambda kg: 0 if kg[0][0].lower() == PHANTOM else 1)


def calibrate_groups(m: pd.DataFrame, out: str, threshold: float, manifest_path: str,
                     gap_ms: float = DEFAULT_GAP_MS, only=None) -> tuple[list, list]:
    """Calibrate every group that qualifies (with only: just the groups whose (material, concentration) is in it).
    Returns (done, skipped): done = [dict(name, folder, sentence, confirmed, ...)], skipped = [(name, reason)]."""
    peaks = {}
    for r in m.itertuples():
        p = os.path.join(results_folder(out, r.id, threshold), f"{r.id}_peaks.csv")
        if os.path.exists(p):
            try:
                peaks[r.id] = read_valid(p)
            except Exception as e:              # a broken table is reported as missing
                print(f"Note: the peaks table \"{p}\" cannot be read ({type(e).__name__}: {e})")
    manifest_name = os.path.basename(manifest_path)
    done, skipped, lines, phantom_setups = [], [], {}, {}
    for (material, conc), g in calibration_groups(m):
        if only is not None and (material, conc) not in only:
            continue
        name = group_name(material, conc)
        reason = why_not_calibrated(g, peaks)
        if reason:
            skipped.append((name, reason))
            print(f"\n{name}: not calibrated: {reason}")
            continue
        unit = next((u for u in g["unit"] if u), "")
        df, notes = pass_table(g, peaks, gap_ms)
        print(f"\n{name}: {len(df)} passes from {g['id'].nunique()} recordings, {g['sample'].nunique()} samples")
        for n in notes:
            print("Note:", n)
        phantom_name = None
        if material.lower() != PHANTOM:
            ph = lines.get((PHANTOM, conc))
            if ph is not None:
                df = add_phantom_columns(df, ph[1])
                phantom_name = ph[0]
            else:
                print(f"Note: no {group_name(PHANTOM, conc)} line in this run, so the comparison with the phantom line "
                      "is left out.")
        res, calib, summary, by_sample = evaluate_material(df)
        setups = [recording_setup(peaks[r]) for r in g["id"]]
        setup_sentence = setup_sentence_for(setups, phantom_setups[conc]) if phantom_name and conc in phantom_setups else ""
        if material.lower() == PHANTOM:
            lines[(PHANTOM, conc)] = (name, calib)
            phantom_setups[conc] = setups
        folder = os.path.join(out, "calibration", group_folder_name(material, conc))
        os.makedirs(folder, exist_ok=True)
        res.round(3).to_csv(os.path.join(folder, "estimates.csv"), index=False)
        by_sample.round(3).to_csv(os.path.join(folder, "by_sample.csv"), index=False)
        summary.round(4).to_csv(os.path.join(folder, "summary.csv"), index=False)
        accuracy = {r.feature: dict(loo_sample_rmse_per_recording=float(r.loo_sample_rmse_per_recording),
                                    loo_sample_worst_per_recording=float(r.loo_sample_worst_per_recording),
                                    loo_sample_rmse_per_sample=float(r.loo_sample_rmse_per_sample),
                                    loo_sample_worst_per_sample=float(r.loo_sample_worst_per_sample))
                    for r in summary.itertuples()}
        sources = group_sources(g)
        confirmed = facts_confirmed(sources)
        with open(os.path.join(folder, "calibration.json"), "w", encoding="utf-8") as f:
            json.dump(dict(material=material, concentration=conc, group=name, unit=unit, merge_gap_ms=gap_ms,
                           thresholds=[float(threshold)], results_dirs=[out], manifest=manifest_path,
                           amount_min=float(res["volume"].min()), amount_max=float(res["volume"].max()),
                           recordings=list(g["id"]), samples=list(dict.fromkeys(g["sample"])),
                           passes={r.id: int(r.passes) for r in g.itertuples()}, sources=sources,
                           facts_confirmed=confirmed, phantom_comparison=phantom_name,
                           accuracy=accuracy, calibration=calib), f, indent=2)
        figure = os.path.join(folder, "estimate.png")
        make_samples_figure(res, name, unit, gap_ms, [float(threshold)], figure)
        count_figure = os.path.join(folder, COUNT_FIGURE)
        try:
            make_count_figure(res, by_sample, calib["n_clu"]["k_per_unit"], name, unit, count_figure)
        except Exception as e:                  # a picture must never stop the calibration
            print(f"Note: could not draw {COUNT_FIGURE}:", e)
            count_figure = ""
        report = os.path.join(folder, "report.html")
        try:
            write_group_report(report, name, material, unit, g, res, by_sample, calib, accuracy, gap_ms, threshold,
                               figure, sources, group_notes(g, manifest_name), phantom_name, manifest_path,
                               count_figure, setup_sentence)
        except Exception as e:                  # the report must never stop the calibration
            print("Note: could not write report.html:", e)
            report = None
        sentence = error_sentence(name, g, res, accuracy, unit) + ("" if confirmed else " (facts unconfirmed)")
        print(sentence)
        disagree = methods_disagree(by_sample, accuracy["n_clu"]["loo_sample_rmse_per_sample"])
        if disagree:
            print("Note: " + disagree_sentence(disagree, accuracy["n_clu"]["loo_sample_rmse_per_sample"], unit)[2:])
        done.append(dict(name=name, folder=folder, report=report, sentence=sentence, confirmed=confirmed))
    return done, skipped


# ------------------------------------------------------------------ 6. pictures
def make_pictures(m: pd.DataFrame, rows: list, out: str, threshold: float, cache_dir: str) -> tuple[int, int, float]:
    """Equal-scale pictures of every analysed or up-to-date recording that is not a reference.
    Returns (pictures, recordings, seconds). A failure is printed and the others go on."""
    from .strips import make_strips

    status = {r["id"]: r["status"] for r in rows}
    t0, n_pic, n_rec = time.perf_counter(), 0, 0
    for r in m.itertuples():
        if r.role == REFERENCE or status.get(r.id) not in ("analysed", "up to date"):
            continue
        folder = os.path.join(out, r.id, "strips")
        notes = []
        try:
            paths = make_strips(r.full_path, folder, passes=int(r.passes), threshold=threshold, cache_dir=cache_dir,
                                name=r.id, log=lambda msg, _n=notes: _n.append(str(msg)))
        except Exception as e:                  # pictures are a convenience; never stop the run because of them
            print(f"  \"{r.id}\": no pictures ({type(e).__name__}: {e})")
            continue
        n_pic += len(paths)
        n_rec += 1 if paths else 0
        print(f"  \"{r.id}\": {len(paths)} picture(s) in \"{folder}\"")
        for n in notes:
            if n.startswith("Note") or n.startswith("No valid"):
                print("        " + n)
    return n_pic, n_rec, time.perf_counter() - t0


# ------------------------------------------------------------------ command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m suctionpeaks run",
                                 description="Analyse, check and calibrate everything listed in the manifest.")
    ap.add_argument("--manifest", default="manifest.csv", help="the table of facts (default manifest.csv)")
    ap.add_argument("--threshold", type=float, default=85.0, help="minimum peak height (default 85)")
    ap.add_argument("--out", default="results", help="root results folder (default results)")
    ap.add_argument("--only", nargs="+", action="extend", metavar="ID",
                    help="analyse only these ids (the first column of the manifest); checks and calibration still "
                         "use every row that has results")
    ap.add_argument("--force", action="store_true", help="analyse again even when the results are up to date")
    ap.add_argument("--pictures", action="store_true",
                    help="also make equal-scale pictures of the analysed recordings in <out>/<id>/strips/ (off by "
                         "default; runs the detection again, about 1 to 2 minutes for all our recordings)")
    ap.add_argument("--cache-dir", default="cache", help="folder of the converted recordings (default cache)")
    a = ap.parse_args(argv)
    t_start = time.perf_counter()
    started = time.strftime("%Y-%m-%d %H:%M")

    # 1. the manifest
    try:
        m = read_manifest(a.manifest, a.cache_dir)
    except FileNotFoundError:
        print(f"No manifest at \"{a.manifest}\". Make one with: python -m suctionpeaks manifest draft --data FOLDER",
              file=sys.stderr)
        return 2
    except ManifestError as e:
        print(e, file=sys.stderr)
        print("Nothing was analysed. Correct the manifest and run again "
              "(python -m suctionpeaks manifest validate shows the same list).", file=sys.stderr)
        return 2
    if a.only:
        known = {x.lower() for x in m["id"]}
        unknown = [x for x in a.only if x.lower() not in known]
        if unknown:
            print(f"Unknown id(s) for --only: {', '.join(_q(x) for x in unknown)}. The ids are in the first column of "
                  f"\"{a.manifest}\".", file=sys.stderr)
            return 2
    folders = {}
    for (material, conc), _ in calibration_groups(m):
        folders.setdefault(group_folder_name(material, conc), []).append(group_name(material, conc))
    clash = [names for names in folders.values() if len(names) > 1]
    if clash:
        print("These groups would share one calibration folder: " + "; ".join(" and ".join(n) for n in clash)
              + ". Use other material or concentration names in the manifest.", file=sys.stderr)
        return 2
    print(f"\"{a.manifest}\": {len(m)} recordings. Results go to \"{a.out}\" (threshold {a.threshold:g}).\n")
    os.makedirs(a.out, exist_ok=True)

    # 2. analysis
    rows = analyse_rows(m, a.out, a.threshold, a.cache_dir, a.only, a.force)
    count = {s: sum(1 for r in rows if r["status"] == s)
             for s in ("analysed", "up to date", "reference", "not selected", "failed")}
    pictures = None
    if a.pictures:
        print("\nPictures (equal-scale strips)")
        pictures = make_pictures(m, rows, a.out, a.threshold, a.cache_dir)

    # 3. checks
    header = f"Checks of \"{a.manifest}\" against \"{a.out}\" at threshold {a.threshold:g}"
    print("\n" + header)
    lines = run_checks(m, a.out, a.threshold)
    for x in lines:
        print(format_line(x))
    print(summary_line(lines))
    check_report = os.path.join(a.out, "check_report.txt")
    write_check_report(check_report, lines, [header])

    # 4. calibration
    done, skipped = calibrate_groups(m, a.out, a.threshold, a.manifest)

    # 5. estimates
    est_done, est_missing, est_report = [], [], None
    to_estimate = list(dict.fromkeys(m.loc[m["role"] == "estimate", "sample"]))
    if to_estimate:
        from . import estimate as E
        from .checks import load_peaks

        print(f"\nEstimates of {len(to_estimate)} sample(s) without a known amount")
        calibrations = {d["name"]: E.read_calibration(d["folder"]) for d in done}
        peaks, _ = load_peaks(m, a.out, a.threshold)
        est_done, est_missing = E.estimate_samples(m, to_estimate, peaks, calibrations, [d["name"] for d in done],
                                                   dict(skipped))
        E.print_results(est_done, est_missing)
        est_report = E.write_outputs(a.out, est_done, est_missing)

    # 7. index page and summary
    n = {s: sum(1 for x in lines if x.status == s) for s in ("OK", "WARN", "FAIL")}
    index = None
    try:
        from .index_page import write_index
        index = write_index(a.out, a.manifest, a.threshold, m, rows, n, done, skipped, est_done, est_missing, started)
    except Exception as e:                      # the index must never stop the run or change its exit code
        print("Note: could not write index.html:", e)
    parts = [f"{count['analysed']} analysed", f"{count['up to date']} up to date",
             f"{count['reference']} reference not analysed"]
    if count["not selected"]:
        parts.append(f"{count['not selected']} not selected (--only)")
    parts.append(f"{count['failed']} failed")
    bar = "=" * 70
    print("\n" + bar)
    print("SUMMARY")
    print("  Recordings: " + ", ".join(parts))
    for r in rows:
        if r["status"] == "failed":
            print(f"    failed: \"{r['id']}\"")
    print(f"  Checks: {n['OK']} OK, {n['WARN']} WARN, {n['FAIL']} FAIL (all lines in \"{check_report}\")")
    if done:
        print("  Calibrated:")
        for d in done:
            print("    " + d["sentence"])
    if skipped:
        print("  Not calibrated:")
        for name, reason in skipped:
            print(f"    {name}: {reason}")
    if est_done:
        print("  Estimated:")
        for r in est_done:
            print("    " + r["line"])
    if est_missing:
        print("  Not estimated:")
        for sample, reason in est_missing:
            print(f"    {sample}: {reason}")
    if pictures is not None:
        print(f"  Pictures: {pictures[0]} pictures of {pictures[1]} recordings in {pictures[2]:.1f} s")
    if index:
        print(f"  Index of all results: \"{index}\"")
    reports = [d["report"] for d in done if d["report"]] + ([est_report] if est_report else [])
    if reports:
        print("  Open the reports:")
        for report in reports:
            print(f"    \"{report}\"")
    print(f"  Done in {time.perf_counter() - t_start:.1f} s.")
    print(bar)
    return 1 if count["failed"] or n["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
