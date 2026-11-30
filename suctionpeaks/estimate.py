"""Estimates: the amount of a sample from its recordings, with the calibration of its group.

    python -m suctionpeaks estimate ID [ID ...] [--manifest manifest.csv] [--out results] [--threshold 85]

The run command uses the same code for every sample whose rows have no amount (role "estimate"). For each sample:
  1. Its group is (material, concentration) from the manifest. Without a calibrated group there is no estimate, only
     the plain reason.
  2. Each pass of each recording (the number of passes comes from the manifest) is counted in peak clusters, and
     clusters / slope gives the amount. A recording's value is the mean of its passes; the sample's value is the mean
     over its recordings. The clusters estimate is the headline; peak heights, and heights divided by the channel
     delay, are cross-checks.
  3. Level guard: the sample's median peak height against the median of the calibration recordings (the method of
     check d in checks.py). Outside +/-40 percent the RESULT block says that the estimate is not reliable.
     Setup guard (setup_guard.py): the sample's adc1/adc2 height ratio against the range of the calibration
     recordings' ratios (widened by 25 percent). Outside it, the RESULT block also says that the estimate is not
     reliable. A delay direction opposite to every calibration recording only adds an INFO line.
  4. Output: one RESULT block per sample, and in <out>/estimates/: <sample>.txt, estimates.csv, estimate.png and
     report.html.

The estimate command analyses the named rows (and the other rows of their samples) when needed, with the analyze
command's code path. It uses the saved calibration in <out>/calibration/<group>/calibration.json, and calculates it
again when it is missing or does not match the manifest. Nothing here changes a calibration number.

Exit code of the estimate command: 0 when every sample got an estimate, 1 when one did not, 2 for a manifest problem.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

from .checks import LEVEL_TOLERANCE, load_peaks
from .manifest import REFERENCE, ManifestError, group_name, read_manifest
from .setup_guard import opposite_to_all, outside, recording_setup, reference_range, sample_ratio
from .summary import fmt, result_statement, write_report
from .volume import DEFAULT_GAP_MS, RUNGS, pass_features, split_passes

FEATURES = tuple(f for f, _ in RUNGS)                     # n_clu (headline), sumh_clu, h_over_delay
CROSS = (("sumh_clu", "peak heights"), ("h_over_delay", "heights and flow speed"))
NOT_RELIABLE = "NOT RELIABLE: the calibration may not apply"
DELAY_INFO = ("INFO: The delay direction is opposite to the calibration recordings. This alone does not show a "
              "different setup: the direction has also flipped between earlier sessions.")
ESTIMATES_FOLDER = "estimates"
LABEL_MAX = 28                  # longest sample name written beside an estimate in a figure


def safe_name(text: str) -> str:
    """A file name made from a sample name: any unusual character becomes _."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", str(text))
    return name if name.strip(".") else "_"


def read_calibration(folder: str) -> dict:
    """calibration.json of a group, plus its folder and its by_sample.csv table (None when missing)."""
    with open(os.path.join(folder, "calibration.json"), encoding="utf-8") as f:
        cal = json.load(f)
    cal["folder"] = folder
    p = os.path.join(folder, "by_sample.csv")
    cal["by_sample"] = pd.read_csv(p, dtype={"sample": str}) if os.path.exists(p) else None
    return cal


def setup_warning(ratio: float, low: float, high: float) -> str:
    return (f"WARNING: this sample's two sensor channels have a different height ratio ({ratio:.3f} for this sample; "
            f"{low:.3f} to {high:.3f} for the calibration recordings), so it may have been recorded with a different "
            "setup. The setup is not confirmed.")


def setup_of(ids, peaks: dict) -> dict:
    """{id: (ratio, signed delay)} of the recordings that have a peaks table."""
    return {i: recording_setup(peaks[i]) for i in ids if i in peaks}


def median_level(ids, peaks: dict) -> float:
    """Median over the recordings of each recording's median peak height (as check d does it); nan if none."""
    meds = [float(peaks[i]["height2"].median()) for i in ids if i in peaks and len(peaks[i])]
    return float(np.median(meds)) if meds else float("nan")


# ------------------------------------------------------------------ one sample
def estimate_one(sample: str, rows: pd.DataFrame, peaks: dict, cal: dict, gap_ms: float = DEFAULT_GAP_MS):
    """The estimate of one sample with the calibration `cal`. Returns a dict, or a plain reason (str)."""
    missing = [r.id for r in rows.itertuples() if r.id not in peaks]
    if missing:
        return "no peaks table for: " + ", ".join(missing)
    empty = [r.id for r in rows.itertuples() if len(peaks[r.id]) == 0]
    if empty:
        return "no valid peaks in: " + ", ".join(empty)
    material, conc = rows["material"].iloc[0], rows["concentration"].iloc[0]
    group = group_name(material, conc)
    unit = cal.get("unit", "")
    per_recording, recordings, split_notes, n_rows = [], [], [], 0
    for r in rows.itertuples():
        v = peaks[r.id]
        parts, note = split_passes(v["time_s"].to_numpy(), int(r.passes))
        if note:
            split_notes.append(f"{r.id}: {note}")
        feats = [pass_features(v.iloc[ix], gap_ms) for ix in parts]
        n_rows += len(feats)
        per_recording.append({f: float(np.mean([x[f] for x in feats])) for f in FEATURES})
        recordings.append((r.id, int(sum(x["n_clu"] for x in feats))))
    per_pass = {f: float(np.mean([p[f] for p in per_recording])) for f in FEATURES}
    est = {f: per_pass[f] / cal["calibration"][f]["k_per_unit"] for f in FEATURES}
    level = "per_sample" if n_rows >= 2 else "per_recording"
    acc = cal["accuracy"]["n_clu"]
    typical, worst = float(acc[f"loo_sample_rmse_{level}"]), float(acc[f"loo_sample_worst_{level}"])
    a, b = float(cal["amount_min"]), float(cal["amount_max"])
    in_range = a - typical <= est["n_clu"] <= b + typical

    group_level = median_level(cal.get("recordings", []), peaks)
    sample_level = median_level(list(rows["id"]), peaks)
    ratio = sample_level / group_level if group_level > 0 else float("nan")
    level_differs = bool(math.isfinite(ratio) and abs(ratio - 1) > LEVEL_TOLERANCE)
    warnings = []
    if level_differs:
        warnings.append(f"WARNING: this sample's peaks are {abs(1 - ratio) * 100:.0f} percent "
                        f"{'weaker' if ratio < 1 else 'stronger'} than the calibration samples, so the calibration "
                        "may not apply.")
    cal_setup = setup_of(cal.get("recordings", []), peaks)
    own_setup = setup_of(list(rows["id"]), peaks)
    setup_ratio = sample_ratio([r for r, _ in own_setup.values()])
    setup_low, setup_high = reference_range([r for r, _ in cal_setup.values()])
    setup_differs = outside(setup_ratio, (setup_low, setup_high))
    if setup_differs:
        warnings.append(setup_warning(setup_ratio, setup_low, setup_high))
    own_delay = float(np.mean([d for _, d in own_setup.values()])) if own_setup else float("nan")
    infos = [DELAY_INFO] if opposite_to_all(own_delay, [d for _, d in cal_setup.values()]) else []
    notes = []
    confirmed = bool(cal.get("facts_confirmed", True))
    if not confirmed:
        notes.append(f"The facts of the {group} calibration are not confirmed (source: "
                     f"{'; '.join(cal.get('sources', [])) or 'blank'}).")
    known = float(rows["amount"].iloc[0])
    known = None if math.isnan(known) else known
    loo = None
    if known is not None:
        notes.append(f"known amount {known:g} {unit}; estimate {fmt(est['n_clu'], unit)}; difference "
                     f"{est['n_clu'] - known:+.2f} {unit}".rstrip())
        bs = cal.get("by_sample")
        if sample in cal.get("samples", []) and bs is not None and (bs["sample"] == sample).any():
            loo = float(bs.loc[bs["sample"] == sample, "loo_n_clu"].iloc[0])
            notes.append(f"This sample is part of the calibration, so the difference above is smaller than for a new "
                         f"sample. Its leave-one-sample-out estimate is {fmt(loo, unit)} (difference "
                         f"{loo - known:+.2f} {unit}).".replace(" )", ")"))
    block = result_statement(f"{material} amount", unit, est["n_clu"], typical, worst, (a, b), recordings,
                             [(label, est[f]) for f, label in CROSS],
                             f"Valid only for the same kind of {material} recorded with the same settings.",
                             headline_note=NOT_RELIABLE if (level_differs or setup_differs) else "",
                             warnings=warnings + infos, notes=notes)
    lo, hi = max(0.0, est["n_clu"] - typical), est["n_clu"] + typical
    line = (f"{sample} ({group}): {fmt(est['n_clu'], unit)}, likely {fmt(lo)} to {fmt(hi, unit)}; inside the "
            f"calibrated range: {'yes' if in_range else 'NO'}")
    if known is not None:
        line += f"; known amount {known:g} {unit}".rstrip()
    if level_differs:
        line += " (level differs)"
    if setup_differs:
        line += " (setup differs)"
    if not confirmed:
        line += " (facts unconfirmed)"
    return dict(sample=sample, group=group, material=material, unit=unit, ids=list(rows["id"]), estimate=est,
                clusters_per_pass=per_pass["n_clu"], typical=typical, worst=worst, in_range=in_range,
                level_ratio=ratio, level_differs=level_differs, setup_ratio=setup_ratio, setup_range=(setup_low, setup_high),
                setup_differs=setup_differs, confirmed=confirmed, known=known, loo=loo,
                block=block, line=line, split_notes=split_notes, warnings=warnings + notes[:1 if not confirmed else 0],
                cal=cal)


def estimate_samples(m: pd.DataFrame, samples, peaks: dict, calibrations: dict, calibrated_names, not_calibrated=None,
                     gap_ms: float = DEFAULT_GAP_MS):
    """Estimates of the samples, in the order given. calibrations: {group name: calibration dict};
    not_calibrated: {group name: why}. Returns (results, [(sample, reason)])."""
    not_calibrated = not_calibrated or {}
    done, missing = [], []
    for s in samples:
        rows = m[m["sample"] == s]
        if (rows["role"] == REFERENCE).any():
            missing.append((s, "reference recordings are not estimated"))
            continue
        keys = list(dict.fromkeys(zip(rows["material"], rows["concentration"])))
        if len(keys) > 1:
            missing.append((s, "its recordings belong to different groups: "
                            + ", ".join(group_name(*k) for k in keys)))
            continue
        name = group_name(*keys[0])
        if name not in calibrations:
            why = f" ({not_calibrated[name]})" if name in not_calibrated else ""
            missing.append((s, f"no calibration for {name}{why}; calibrated groups: "
                            f"{', '.join(calibrated_names) or 'none'}"))
            continue
        out = estimate_one(s, rows, peaks, calibrations[name], gap_ms)
        if isinstance(out, str):
            missing.append((s, out))
        else:
            done.append(out)
    return done, missing


def print_results(results, missing) -> None:
    for r in results:
        for n in r["split_notes"]:
            print("Note:", n)
        print("\n" + r["block"])
    for s, reason in missing:
        print(f"\n{s}: no estimate: {reason}")


# ------------------------------------------------------------------ files
def short_label(name: str, limit: int = None) -> str:
    """A sample name for a label in a figure: at most LABEL_MAX characters, a longer one ends with "..."."""
    limit = LABEL_MAX if limit is None else limit
    name = str(name)
    return name if len(name) <= limit else name[: limit - 3] + "..."


def make_estimate_figure(results, path: str) -> list:
    """One panel per group: the calibration line, the calibration samples and each estimate on the line.
    Each estimate is labelled above its star and error bar, inside the axes, with its sample name shortened to LABEL_MAX characters
    (the full name is in the table and the text). The legend is below the plot. Returns the labels drawn."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys(r["group"] for r in results))
    fig, axs = plt.subplots(1, len(groups), figsize=(6.2 * len(groups), 6.0), squeeze=False)
    labels = []
    for ax, gname in zip(axs[0], groups):
        rs = [r for r in results if r["group"] == gname]
        cal, unit = rs[0]["cal"], rs[0]["unit"]
        k = cal["calibration"]["n_clu"]["k_per_unit"]
        xs = [r["clusters_per_pass"] for r in rs]
        bs = cal.get("by_sample")
        if bs is not None:
            xs += list(bs["clusters"])
        top = max(xs) * 1.15 if xs else 1.0
        ys = [top / k] + [r["estimate"]["n_clu"] + r["typical"] for r in rs]
        if bs is not None:
            ys += list(bs["true"])
        y_top = max(ys) * 1.18                         # room for the label above the highest star
        ax.plot([0, top], [0, top / k], "k:", lw=1.6, zorder=1, label=f"calibration line ({k:.0f} clusters per {unit})")
        if bs is not None:
            ax.scatter(bs["clusters"], bs["true"], s=55, color="#2F6F5E", zorder=2, edgecolor="white", linewidth=0.7,
                       label="calibration samples (true amount)")
        for r in rs:
            x, y = r["clusters_per_pass"], r["estimate"]["n_clu"]
            ax.errorbar(x, y, yerr=r["typical"], fmt="none", ecolor="#C97C3D", capsize=4, zorder=3)
            ax.scatter([x], [y], s=180, marker="*", color="#C97C3D", edgecolor="#1B2A4A", linewidth=0.6, zorder=4)
            label = short_label(r["sample"])
            ha = "left" if x < 0.25 * top else ("right" if x > 0.75 * top else "center")
            ax.annotate(label, (x, y + r["typical"]), xytext=(0, 6), textcoords="offset points", ha=ha, va="bottom", fontsize=9,
                        annotation_clip=True, zorder=5,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))
            labels.append(label)
        ax.scatter([], [], s=180, marker="*", color="#C97C3D", edgecolor="#1B2A4A", label="estimate (bar: typical error)")
        ax.set_xlim(0, top)
        ax.set_ylim(0, y_top)
        ax.grid(alpha=0.3)
        ax.set_title(gname, fontsize=11)
        ax.set_xlabel("peak clusters per suction pass")
        ax.set_ylabel(f"amount, {unit or 'units'}")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    return labels


def _yes(x: bool) -> str:
    return "yes" if x else "NO"


def write_outputs(out: str, results, missing) -> str | None:
    """<out>/estimates/: <sample>.txt, estimates.csv, estimate.png, report.html. Returns the report path (or None)."""
    if not results:
        return None
    folder = os.path.join(out, ESTIMATES_FOLDER)
    os.makedirs(folder, exist_ok=True)
    for r in results:
        with open(os.path.join(folder, safe_name(r["sample"]) + ".txt"), "w", encoding="utf-8") as f:
            f.write(r["block"] + "\n")
    rows = [dict(sample=r["sample"], group=r["group"], recordings=";".join(r["ids"]), unit=r["unit"],
                 estimate_clusters=r["estimate"]["n_clu"], estimate_heights=r["estimate"]["sumh_clu"],
                 estimate_heights_delay=r["estimate"]["h_over_delay"], typical_error=r["typical"],
                 largest_error=r["worst"], inside_range=r["in_range"], level_ratio=r["level_ratio"],
                 level_differs=r["level_differs"], facts_unconfirmed=not r["confirmed"],
                 known_amount=r["known"] if r["known"] is not None else np.nan,
                 setup_ratio=r["setup_ratio"], setup_range_low=r["setup_range"][0], setup_range_high=r["setup_range"][1],
                 setup_differs=r["setup_differs"]) for r in results]
    pd.DataFrame(rows).round(4).to_csv(os.path.join(folder, "estimates.csv"), index=False)
    figure = os.path.join(folder, "estimate.png")
    try:
        make_estimate_figure(results, figure)
    except Exception as e:                          # the figure must never stop the estimates
        print("Note: could not draw estimate.png:", e)
        figure = ""
    report = os.path.join(folder, "report.html")
    try:
        _write_estimate_report(report, results, missing, figure)
    except Exception as e:                          # the report must never stop the estimates
        print("Note: could not write report.html:", e)
        report = None
    return report


def _write_estimate_report(path: str, results, missing, figure: str) -> None:
    one = " ".join(f"{r['sample']} ({r['group']}): estimated {fmt(r['estimate']['n_clu'], r['unit'])}, likely between "
                   f"{fmt(max(0.0, r['estimate']['n_clu'] - r['typical']))} and "
                   f"{fmt(r['estimate']['n_clu'] + r['typical'], r['unit'])}"
                   + (" (NOT RELIABLE: its peaks differ from the calibration samples)." if r["level_differs"] else ".")
                   for r in results)
    steps = ["Split each recording into its suction passes. The number of passes comes from the manifest.",
             "Count the peak clusters in each pass (detections closer than the merge gap count as one cluster).",
             "Divide by the slope of the sample's group (clusters per unit of amount), from the calibration of the "
             "same material and concentration.",
             "Average over the passes of a recording, then over the recordings of the sample.",
             "Check the sample's median peak height against the calibration recordings. More than "
             f"{LEVEL_TOLERANCE * 100:.0f} percent apart means the calibration may not apply."]
    headers = ["Sample", "Group", "Estimated, clusters", "Likely between", "Cross-check: heights",
               "Cross-check: heights and delay", "Inside calibrated range", "Peak level against calibration"]
    table = []
    for r in results:
        e, u = r["estimate"], r["unit"]
        lo, hi = max(0.0, e["n_clu"] - r["typical"]), e["n_clu"] + r["typical"]
        level = "not checked" if not math.isfinite(r["level_ratio"]) else f"{(r['level_ratio'] - 1) * 100:+.0f}%"
        table.append([r["sample"], r["group"], fmt(e["n_clu"], u), f"{fmt(lo)} to {fmt(hi, u)}", fmt(e["sumh_clu"], u),
                      fmt(e["h_over_delay"], u), _yes(r["in_range"]), level])
    warnings = []
    for r in results:
        warnings += [f"{r['sample']}: {w}" for w in r["warnings"]]
    limits = []
    for gname in dict.fromkeys(r["group"] for r in results):
        r = next(x for x in results if x["group"] == gname)
        cal = r["cal"]
        limits.append(f"{gname}: valid only for the same kind of {r['material']} recorded with the same settings; "
                      f"calibrated range {cal['amount_min']:g} to {cal['amount_max']:g} {r['unit']}; calibration "
                      f"\"{os.path.join(cal['folder'], 'calibration.json')}\".")
    limits.append("The typical error is the leave-one-sample-out error of the calibration: each calibration sample "
                  "was estimated with a line made without it.")
    limits += [f"Not estimated: {s}: {reason}." for s, reason in missing]
    write_report(path, "Estimates of samples with an unknown amount",
                 "Suction-tube fluorescence signal. Amount from the number of peak clusters, with the calibration of "
                 "each sample's group. Every fact comes from the manifest.", one, steps, "Estimate for each sample",
                 headers, table, figure, limits, " ".join(warnings),
                 "Recordings: " + "; ".join(f"{r['sample']}: {', '.join(r['ids'])}" for r in results) + ".",
                 figure_title="Estimates on the calibration line",
                 figure_note="The dotted line is the calibration line (amount = clusters per pass / slope). Dots: "
                             "the calibration samples at their true amount. Stars: the estimates, with a bar of "
                             "plus or minus the typical error.")


# ------------------------------------------------------------------ calibration for the estimate command
def calibration_matches(cal: dict, g: pd.DataFrame, threshold: float, gap_ms: float) -> bool:
    """True when a saved calibration was made from exactly these manifest rows, amounts and settings."""
    from .run import group_sources

    try:
        if [float(x) for x in cal.get("thresholds", [])] != [float(threshold)]:
            return False
        if float(cal.get("merge_gap_ms", -1)) != float(gap_ms):
            return False
        if sorted(cal.get("recordings", [])) != sorted(g["id"]):
            return False
        if cal.get("passes") != {r.id: int(r.passes) for r in g.itertuples()}:
            return False
        if cal.get("sources") != group_sources(g):
            return False
        bs = cal.get("by_sample")
        if bs is None:
            return False
        have = dict(zip(bs["sample"].astype(str), bs["true"].astype(float)))
        want = {str(s): float(a) for s, a in g.groupby("sample", sort=False)["amount"].first().items()}
        return have.keys() == want.keys() and all(abs(have[s] - want[s]) < 1e-9 for s in want)
    except (KeyError, TypeError, ValueError):
        return False


def main(argv=None) -> int:
    from . import run as R

    ap = argparse.ArgumentParser(prog="python -m suctionpeaks estimate",
                                 description="Estimate the amount of samples listed in the manifest, by their id.")
    ap.add_argument("ids", nargs="+", metavar="ID", help="ids from the first column of the manifest")
    ap.add_argument("--manifest", default="manifest.csv", help="the table of facts (default manifest.csv)")
    ap.add_argument("--out", default="results", help="root results folder (default results)")
    ap.add_argument("--threshold", type=float, default=85.0, help="minimum peak height (default 85)")
    ap.add_argument("--cache-dir", default="cache", help="folder of the converted recordings (default cache)")
    a = ap.parse_args(argv)
    gap_ms = DEFAULT_GAP_MS
    try:
        m = read_manifest(a.manifest, a.cache_dir)
    except FileNotFoundError:
        print(f"No manifest at \"{a.manifest}\".", file=sys.stderr)
        return 2
    except ManifestError as e:
        print(e, file=sys.stderr)
        return 2
    known = {x.lower(): x for x in m["id"]}
    unknown = [x for x in a.ids if x.lower() not in known]
    if unknown:
        print(f"Unknown id(s): {', '.join(chr(34) + x + chr(34) for x in unknown)}. The ids are in the first column "
              f"of \"{a.manifest}\".", file=sys.stderr)
        return 2
    named = [known[x.lower()] for x in a.ids]
    samples = list(dict.fromkeys(m.loc[m["id"].isin(named), "sample"]))
    rows = m[m["sample"].isin(samples)]
    extra = [i for i in rows["id"] if i not in named]
    if extra:
        print(f"Note: an estimate is made for a whole sample, so it also uses {', '.join(extra)} (same sample).")
    os.makedirs(a.out, exist_ok=True)
    wanted = list(rows.loc[rows["role"] != REFERENCE, "id"])
    if wanted:
        R.analyse_rows(m, a.out, a.threshold, a.cache_dir, only=wanted)

    groups = {key: g for key, g in R.calibration_groups(m)}
    needed = list(dict.fromkeys(zip(rows.loc[rows["role"] != REFERENCE, "material"],
                                    rows.loc[rows["role"] != REFERENCE, "concentration"])))
    calibrations, not_calibrated = {}, {}
    for key in needed:
        if key not in groups:
            continue
        name = group_name(*key)
        folder = os.path.join(a.out, "calibration", R.group_folder_name(*key))
        cal = None
        if os.path.exists(os.path.join(folder, "calibration.json")):
            try:
                cal = read_calibration(folder)
            except (OSError, ValueError) as e:
                print(f"Note: the saved calibration of {name} cannot be read ({type(e).__name__}: {e})")
        if cal is not None and calibration_matches(cal, groups[key], a.threshold, gap_ms):
            print(f"\n{name}: using the saved calibration \"{os.path.join(folder, 'calibration.json')}\"")
            calibrations[name] = cal
            continue
        print(f"\n{name}: no saved calibration that matches the manifest, so it is calculated again")
        need = [key] + [k for k in groups if k[0].lower() == R.PHANTOM and k[1] == key[1] and k != key]
        R.analyse_rows(m, a.out, a.threshold, a.cache_dir, only=[i for k in need for i in groups[k]["id"]])
        done, skipped = R.calibrate_groups(m, a.out, a.threshold, a.manifest, gap_ms, only=set(need))
        if any(d["name"] == name for d in done):
            calibrations[name] = read_calibration(folder)
        else:
            not_calibrated[name] = next((why for n, why in skipped if n == name), "not calibrated")
    peaks, _ = load_peaks(m, a.out, a.threshold)
    calibrated = [group_name(*k) for k, g in groups.items() if not R.why_not_calibrated(g, peaks)]
    results, missing = estimate_samples(m, samples, peaks, calibrations, calibrated, not_calibrated, gap_ms)
    print_results(results, missing)
    report = write_outputs(a.out, results, missing)
    if report:
        print(f"\nEstimates written to \"{os.path.join(a.out, ESTIMATES_FOLDER)}\" (estimates.csv, one .txt per "
              f"sample). Open the report: \"{report}\"")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
