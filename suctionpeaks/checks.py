"""Trust checks: does the manifest agree with the data?

    python -m suctionpeaks.checks [--manifest manifest.csv] [--results-dir results] [--threshold 85]

Reads the manifest and the peaks tables from analyze (results/<id>/t85/<id>_peaks.csv) and prints one plain line per
finding: OK, WARN or FAIL (INFO lines are notes and do not count). The same lines go to results/check_report.txt.
The exit code is 0 when there is no FAIL.

  a tables      every row has a peaks table at the chosen threshold (FAIL for rows used to calibrate or estimate,
                WARN for reference rows)
  b passes      bursts found (detect.auto_gap) against the declared passes; the gaps used and the next gap down are
                shown for every recording
  c replicates  recordings with the same material, concentration and amount: clusters per declared pass per unit of
                amount within 30 percent of the group's median
  d level       median peak height of each recording against its group's median (within 40 percent), and a
                comparison between groups with the same concentration; rows to estimate are not part of the median,
                they are compared against the median of the rows with a known amount
  e fit         a sample whose leave-one-sample-out error is more than 2.5 x the error of the other samples and more
                than 10 percent of its amount
  f sources     rows used to calibrate or estimate whose facts are not confirmed
  g duplicates  two files with the same size and the same first 1 MB
  h setup       adc1/adc2 height ratio of the cluster heads (setup_guard.py): each calibration recording against the
                range of the OTHER calibration recordings of its group (leave one out, widened by 25 percent); rows to
                estimate against the range of all calibration recordings of their group. Groups with fewer than 3
                calibration recordings are skipped. One INFO line per pair of groups with the same concentration.
  i suction     only when the manifest has the optional suction_order column: one INFO line per group with the
                mean clusters per pass per unit of amount for the first-suction and for the re-suction recordings with
                a known amount, when both kinds exist (information only)

Nothing here changes a number: it only reads tables and reuses volume.py, samples.py, setup_guard.py and
detect.auto_gap.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from collections import defaultdict
from typing import NamedTuple

import numpy as np
import pandas as pd

from .detect import auto_gap
from .manifest import REFERENCE, ROLE_TEXT, ManifestError, group_name, read_manifest
from .samples import evaluate_material
from .setup_guard import SETUP_MARGIN, direction, outside, recording_setup, reference_range
from .volume import DEFAULT_GAP_MS, pass_features, read_valid, split_passes

REPLICATE_TOLERANCE = 0.30      # c: each replicate within +/-30 percent of its group's median
LEVEL_TOLERANCE = 0.40          # d: each recording's median height within +/-40 percent of its group's median
FIT_FACTOR = 2.5                # e: error more than 2.5 x the RMSE of the other samples ...
FIT_MIN_FRACTION = 0.10         # e: ... and more than 10 percent of the sample's amount
FIT_MIN_SAMPLES = 4             # e: groups with fewer samples are skipped
DUPLICATE_BYTES = 1 << 20       # g: compare the first 1 MB
SETUP_MIN_RECORDINGS = 3        # h: groups with fewer calibration recordings are skipped


class Line(NamedTuple):
    status: str                 # OK, WARN, FAIL or INFO
    check: str
    text: str
    ids: tuple = ()             # listed in the report file


def peaks_path(results_dir: str, rid: str, threshold: float) -> str:
    return os.path.join(results_dir, rid, f"t{threshold:g}", f"{rid}_peaks.csv")


def load_peaks(manifest: pd.DataFrame, results_dir: str, threshold: float):
    """Valid peaks of every row that has a table: ({id: DataFrame}, {id: reason it could not be read})."""
    peaks, unreadable = {}, {}
    for r in manifest.itertuples():
        p = peaks_path(results_dir, r.id, threshold)
        if os.path.exists(p):
            try:
                peaks[r.id] = read_valid(p)
            except Exception as e:                               # a broken table is reported, not hidden
                unreadable[r.id] = f"{type(e).__name__}: {e}"
    return peaks, unreadable


def _s(x: float) -> str:
    """Seconds, short."""
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}"


def _amount(row) -> float:
    return float(row["amount"])


# ------------------------------------------------------------------ a. tables
def check_tables(m: pd.DataFrame, peaks: dict, results_dir: str, threshold: float, unreadable=None) -> list:
    unreadable = unreadable or {}
    out = []
    for _, r in m.iterrows():
        if r["id"] in peaks:
            continue
        status = "WARN" if r["role"] == REFERENCE else "FAIL"
        where = peaks_path(results_dir, r["id"], threshold)
        if r["id"] in unreadable:
            why = f"the peaks table \"{where}\" cannot be read ({unreadable[r['id']]})"
        else:
            why = f"no peaks table at \"{where}\""
        out.append(Line(status, "a tables", f"{r['id']} ({ROLE_TEXT[r['role']]}): {why}. "
                        f"Make it with: python -m suctionpeaks analyze \"{r['path']}\" --threshold {threshold:g}",
                        (r["id"],)))
    if not out:
        out.append(Line("OK", "a tables", f"all {len(m)} recordings have a peaks table at threshold {threshold:g}"))
    return out


# ------------------------------------------------------------------ b. passes
def bursts_found(times) -> tuple:
    """(number of bursts, cut in s or None): gaps longer than detect.auto_gap's cut separate bursts."""
    t = np.sort(np.asarray(times, float))
    cut = auto_gap(t)
    if cut is None:
        return 1, None
    return 1 + int((np.diff(t) > cut).sum()), cut


def check_passes(m: pd.DataFrame, peaks: dict) -> list:
    out = []
    for _, r in m.iterrows():
        if r["id"] not in peaks:
            continue
        t = peaks[r["id"]]["time_s"].to_numpy(float)
        declared = int(r["passes"])
        if len(t) < 2:
            out.append(Line("WARN", "b passes", f"{r['id']}: only {len(t)} valid peak(s); the passes cannot be checked",
                            (r["id"],)))
            continue
        found, cut = bursts_found(t)
        _, note = split_passes(t, declared)
        gaps = np.sort(np.diff(t))[::-1]
        used = gaps[: declared - 1]
        nxt = gaps[declared - 1] if len(gaps) >= declared else None
        parts = [f"{declared} declared, {found} found"]
        parts.append(f"gaps used {', '.join(_s(g) for g in used)} s" if len(used) else "no gap used")
        if nxt is not None:
            parts.append(f"{'next gap' if len(used) else 'longest gap'} {_s(nxt)} s")
        parts.append(f"auto_gap cut {_s(cut)} s" if cut is not None else "auto_gap: no clear break")
        text = f"{r['id']}: " + "; ".join(parts)
        problems = []
        if note:
            problems.append(note)
        if found != declared:
            problems.append(f"{found} bursts found but {declared} passes declared")
        if problems:
            out.append(Line("WARN", "b passes", text + ". " + "; ".join(problems), (r["id"],)))
        else:
            out.append(Line("OK", "b passes", text))
    return out


# ------------------------------------------------------------------ c. replicates
def check_replicates(m: pd.DataFrame, peaks: dict, gap_ms: float = DEFAULT_GAP_MS) -> list:
    out, single = [], []
    cal = m[(m["role"] == "calibrate") & m["id"].isin(list(peaks))]
    for (material, conc, amount), g in cal.groupby(["material", "concentration", "amount"], sort=False):
        unit = next((u for u in g["unit"] if u), "unit")
        name = f"{group_name(material, conc)} {amount:g} {unit}"
        if amount <= 0:
            out.append(Line("WARN", "c replicates", f"{name}: the amount is not above 0, so clusters per {unit} "
                            "cannot be compared", tuple(g["id"])))
            continue
        vals = {}
        for _, r in g.iterrows():
            v = peaks[r["id"]]
            n_clu = pass_features(v, gap_ms)["n_clu"] if len(v) else 0
            vals[r["id"]] = n_clu / int(r["passes"]) / amount
        if len(vals) < 2:
            single.append(name)
            continue
        med = float(np.median(list(vals.values())))
        listing = ", ".join(f"{i} {x:.1f}" for i, x in vals.items())
        bad = [i for i, x in vals.items() if med > 0 and abs(x / med - 1) > REPLICATE_TOLERANCE]
        for i in bad:
            out.append(Line("WARN", "c replicates", f"{name}: {i} has {vals[i]:.1f} clusters per pass per {unit}, "
                            f"{(vals[i] / med - 1) * 100:+.0f} percent from the median {med:.1f} "
                            f"(limit {REPLICATE_TOLERANCE * 100:.0f} percent; all: {listing})", (i,)))
        if not bad:
            out.append(Line("OK", "c replicates", f"{name}: {len(vals)} recordings within "
                            f"{REPLICATE_TOLERANCE * 100:.0f} percent of the median {med:.1f} clusters per pass per "
                            f"{unit} ({listing})"))
    if single:
        out.append(Line("INFO", "c replicates", "one recording only, not compared: " + "; ".join(single)))
    if not out:
        out.append(Line("INFO", "c replicates", "no recordings with a known amount and a peaks table"))
    return out


# ------------------------------------------------------------------ d. level
def _level_warning(rid: str, level: float, name: str, gm: float, others: str) -> Line:
    return Line("WARN", "d level", f"{rid}: median peak height {level:.0f} against the {name} group median "
                f"{gm:.0f} ({(level / gm - 1) * 100:+.0f} percent; limit {LEVEL_TOLERANCE * 100:.0f} "
                f"percent). Others in the group: {others}", (rid,))


def check_level(m: pd.DataFrame, peaks: dict) -> list:
    out = []
    have = m[m["id"].isin([i for i, v in peaks.items() if len(v)])]
    group_median = {}
    for (material, conc), g in have.groupby(["material", "concentration"], sort=False):
        name = group_name(material, conc)
        # rows to estimate are not part of the group median; they are compared against it (below)
        meds = {r: float(peaks[r]["height2"].median()) for r in g.loc[g["role"] != "estimate", "id"]}
        to_estimate = {r: float(peaks[r]["height2"].median()) for r in g.loc[g["role"] == "estimate", "id"]}
        if not meds:
            out.append(Line("INFO", "d level", f"{name}: no recording with a known amount, so the recordings to "
                            f"estimate are not compared ({', '.join(to_estimate)})"))
            continue
        gm = float(np.median(list(meds.values())))
        group_median[(material, conc)] = (gm, len(meds))
        if len(meds) < 2:
            out.append(Line("INFO", "d level", f"{name}: one recording only ({next(iter(meds))}, median peak height "
                            f"{gm:.0f}); not compared"))
        else:
            bad = [i for i, x in meds.items() if gm > 0 and abs(x / gm - 1) > LEVEL_TOLERANCE]
            for i in bad:
                others = ", ".join(f"{j} {x:.0f}" for j, x in meds.items() if j != i)
                out.append(_level_warning(i, meds[i], name, gm, others))
            if not bad:
                lo, hi = min(meds.values()), max(meds.values())
                out.append(Line("OK", "d level", f"{name}: {len(meds)} recordings within {LEVEL_TOLERANCE * 100:.0f} "
                                f"percent of the group median peak height {gm:.0f} ({lo:.0f} to {hi:.0f})"))
        if to_estimate:
            others = ", ".join(f"{j} {x:.0f}" for j, x in meds.items())
            bad = [i for i, x in to_estimate.items() if gm > 0 and abs(x / gm - 1) > LEVEL_TOLERANCE]
            for i in bad:
                out.append(_level_warning(i, to_estimate[i], name, gm, others))
            good = [i for i in to_estimate if i not in bad]
            if good:
                out.append(Line("OK", "d level", f"{name}: {len(good)} recording(s) to estimate within "
                                f"{LEVEL_TOLERANCE * 100:.0f} percent of the group median peak height {gm:.0f} of the "
                                f"recordings with a known amount ({', '.join(f'{i} {to_estimate[i]:.0f}' for i in good)})"))
    by_conc = defaultdict(list)
    for (material, conc), (gm, n) in group_median.items():
        if conc and material.lower() != REFERENCE:
            by_conc[conc].append((material, gm))
    for conc, groups in by_conc.items():
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                (ma, a), (mb, b) = sorted([groups[i], groups[j]], key=lambda x: x[1])
                if b <= 0:
                    continue
                out.append(Line("INFO", "d level", f"{ma}/{conc} peaks are {(1 - a / b) * 100:.0f} percent weaker than "
                                f"{mb}/{conc} (median peak height {a:.0f} against {b:.0f})"))
    return out


# ------------------------------------------------------------------ e. fit
def check_fit(m: pd.DataFrame, peaks: dict, gap_ms: float = DEFAULT_GAP_MS) -> list:
    out = []
    cal = m[(m["role"] == "calibrate") & m["id"].isin([i for i, v in peaks.items() if len(v)])]
    for (material, conc), g in cal.groupby(["material", "concentration"], sort=False):
        name = group_name(material, conc)
        unit = next((u for u in g["unit"] if u), "")
        n_samples = g["sample"].nunique()
        if n_samples < FIT_MIN_SAMPLES:
            out.append(Line("INFO", "e fit", f"{name}: skipped, only {n_samples} sample(s) with a peaks table "
                            f"(at least {FIT_MIN_SAMPLES} are needed)"))
            continue
        rows = []
        for _, r in g.iterrows():
            v = peaks[r["id"]]
            parts, _ = split_passes(v["time_s"].to_numpy(), int(r["passes"]))
            for k, ix in enumerate(parts, 1):
                rows.append(dict(file=r["id"], material=material, sample=r["sample"], unit=unit, volume=_amount(r),
                                 pass_no=k, **pass_features(v.iloc[ix], gap_ms)))
        _, _, _, by_sample = evaluate_material(pd.DataFrame(rows))
        err = (by_sample["loo_n_clu"] - by_sample["true"]).abs().to_numpy(float)
        worst, warned = None, False
        for k, s in enumerate(by_sample["sample"]):
            others = np.delete(err, k)
            rmse = float(np.sqrt(np.mean(others ** 2)))
            ratio = err[k] / rmse if rmse > 0 else math.inf
            true = float(by_sample["true"].iloc[k])
            if worst is None or err[k] > worst[1]:
                worst = (s, err[k], ratio)
            if ratio > FIT_FACTOR and err[k] > FIT_MIN_FRACTION * true:
                warned = True
                ids = tuple(g.loc[g["sample"] == s, "id"])
                out.append(Line("WARN", "e fit", f"{name} sample {s}: estimated {by_sample['loo_n_clu'].iloc[k]:.2f} "
                                f"{unit} when left out, true {true:g} {unit} (off by {err[k]:.2f} {unit}, "
                                f"{ratio:.1f} x the other samples' error {rmse:.2f} {unit})", ids))
        if not warned:
            tied = [str(s) for k, s in enumerate(by_sample["sample"])
                    if math.isclose(err[k], worst[1], rel_tol=0.0, abs_tol=1e-9)]     # two samples can share the miss
            out.append(Line("OK", "e fit", f"{name}: {n_samples} samples; largest leave-one-sample-out miss "
                            f"{worst[1]:.2f} {unit} ({' and '.join(tied)}), {worst[2]:.1f} x the other samples' error "
                            f"(limit {FIT_FACTOR:g} x and {FIT_MIN_FRACTION * 100:.0f} percent of the amount)"))
    if not out:
        out.append(Line("INFO", "e fit", "no calibration group with peaks tables"))
    return out


# ------------------------------------------------------------------ f. sources
def not_confirmed(source: str) -> bool:
    s = (source or "").strip().lower()
    return s in ("", "none") or "unconfirmed" in s


def check_sources(m: pd.DataFrame) -> list:
    out = []
    used = m[m["role"] != REFERENCE]
    for (material, source), g in used.groupby(["material", "source"], sort=False):
        n = len(g)
        if not_confirmed(source):
            out.append(Line("WARN", "f sources", f"{n} {material} row{'s' if n != 1 else ''}: facts not confirmed "
                            f"(source: {source or 'blank'})", tuple(g["id"])))
        else:
            out.append(Line("OK", "f sources", f"{n} {material} row{'s' if n != 1 else ''}: source \"{source}\""))
    if not out:
        out.append(Line("INFO", "f sources", "no rows used to calibrate or estimate"))
    return out


# ------------------------------------------------------------------ g. duplicates
def _head_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(DUPLICATE_BYTES)).hexdigest()


def check_duplicates(m: pd.DataFrame) -> list:
    out = []
    files = [(r["id"], r["path"], os.path.realpath(r["full_path"])) for _, r in m.iterrows()
             if os.path.isfile(r["full_path"])]
    sizes = {real: os.path.getsize(real) for _, _, real in files}
    hashes = {}
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            (ia, pa, ra), (ib, pb, rb) = files[i], files[j]
            if ra == rb or sizes[ra] != sizes[rb]:
                continue                                # a link and its target are the same file
            for r in (ra, rb):
                if r not in hashes:
                    hashes[r] = _head_hash(r)
            if hashes[ra] == hashes[rb]:
                out.append(Line("WARN", "g duplicates", f"{ia} and {ib} look like the same recording: same size "
                                f"({sizes[ra]} bytes) and the same first 1 MB (\"{pa}\", \"{pb}\")", (ia, ib)))
    if not out:
        out.append(Line("OK", "g duplicates", f"no two different files have the same size and first 1 MB "
                        f"({len(files)} files compared)"))
    return out


# ------------------------------------------------------------------ h. setup
def _ratios_text(items) -> str:
    return ", ".join(f"{i} {r:.3f}" for i, r in items)


def check_setup(m: pd.DataFrame, peaks: dict) -> list:
    out = []
    have = m[(m["role"] != REFERENCE) & m["id"].isin([i for i, v in peaks.items() if len(v)])]
    group_setup = {}
    for (material, conc), g in have.groupby(["material", "concentration"], sort=False):
        name = group_name(material, conc)
        setups = {r: recording_setup(peaks[r]) for r in g["id"]}
        cal = {r: setups[r] for r in g.loc[g["role"] == "calibrate", "id"] if math.isfinite(setups[r][0])}
        est = {r: setups[r] for r in g.loc[g["role"] == "estimate", "id"] if math.isfinite(setups[r][0])}
        if cal:
            group_setup[(material, conc)] = (float(np.median([x[0] for x in cal.values()])),
                                             float(np.median([x[1] for x in cal.values()])))
        if len(cal) < SETUP_MIN_RECORDINGS:
            out.append(Line("INFO", "h setup", f"{name}: skipped, only {len(cal)} calibration recording(s) with a "
                            f"channel height ratio (at least {SETUP_MIN_RECORDINGS} are needed)"))
            continue
        bad = []
        for i, (ratio, _) in cal.items():
            others = [(j, x[0]) for j, x in cal.items() if j != i]
            lo, hi = reference_range([x for _, x in others])
            if outside(ratio, (lo, hi)):
                bad.append(i)
                out.append(Line("WARN", "h setup", f"{i}: channel height ratio {ratio:.3f} outside the range {lo:.3f} "
                                f"to {hi:.3f} of the other {name} calibration recordings (margin "
                                f"{SETUP_MARGIN * 100:.0f} percent; others: {_ratios_text(others)})", (i,)))
        if not bad:
            vals = [x[0] for x in cal.values()]
            out.append(Line("OK", "h setup", f"{name}: {len(cal)} calibration recordings, each inside the range of the "
                            f"others (channel height ratios {min(vals):.3f} to {max(vals):.3f})"))
        if est:
            lo, hi = reference_range([x[0] for x in cal.values()])
            good = []
            for i, (ratio, _) in est.items():
                if outside(ratio, (lo, hi)):
                    out.append(Line("WARN", "h setup", f"{i} (to estimate): channel height ratio {ratio:.3f} outside the "
                                    f"range {lo:.3f} to {hi:.3f} of the {name} calibration recordings "
                                    f"({_ratios_text((j, x[0]) for j, x in cal.items())})", (i,)))
                else:
                    good.append(i)
            if good:
                out.append(Line("OK", "h setup", f"{name}: {len(good)} recording(s) to estimate inside the range "
                                f"{lo:.3f} to {hi:.3f} of the calibration recordings "
                                f"({_ratios_text((i, est[i][0]) for i in good)})"))
    by_conc = defaultdict(list)
    for (material, conc), (ratio, delay) in group_setup.items():
        if conc:
            by_conc[conc].append((material, ratio, delay))
    for conc, groups in by_conc.items():
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                (ma, a, da), (mb, b, db) = sorted([groups[i], groups[j]], key=lambda x: -x[1])
                same = direction(da) == direction(db)
                out.append(Line("INFO", "h setup", f"{ma}/{conc} channel ratio {a:.2f} against {b:.2f} for {mb}/{conc}; "
                                f"delay direction {'the same' if same else 'opposite'}"))
    if not out:
        out.append(Line("INFO", "h setup", "no recording with a channel height ratio"))
    return out


# ------------------------------------------------------------------ i. suction order
def check_suction_order(m: pd.DataFrame, peaks: dict, gap_ms: float = DEFAULT_GAP_MS) -> list:
    """INFO only: first suction against re-suction, in clusters per pass per unit, per calibration group."""
    if "suction_order" not in m.columns:
        return []
    out = []
    cal = m[(m["role"] == "calibrate") & m["id"].isin(list(peaks)) & (m["suction_order"] != "")]
    for (material, conc), g in cal.groupby(["material", "concentration"], sort=False):
        vals = {"first": [], "re-suction": []}
        for _, r in g.iterrows():
            amount = float(r["amount"])
            if amount <= 0 or r["suction_order"] not in vals:
                continue
            v = peaks[r["id"]]
            n_clu = pass_features(v, gap_ms)["n_clu"] if len(v) else 0
            vals[r["suction_order"]].append(n_clu / int(r["passes"]) / amount)
        if vals["first"] and vals["re-suction"]:
            unit = next((u for u in g["unit"] if u), "unit")
            a, b = (float(np.mean(vals[k])) for k in ("first", "re-suction"))
            out.append(Line("INFO", "i suction", f"{group_name(material, conc)}: mean clusters per pass per {unit}: "
                            f"first suction {a:.1f} ({len(vals['first'])} recordings), re-suction {b:.1f} "
                            f"({len(vals['re-suction'])} recordings); information only"))
    return out


# ------------------------------------------------------------------ run
def run_checks(m: pd.DataFrame, results_dir: str, threshold: float, gap_ms: float = DEFAULT_GAP_MS) -> list:
    peaks, unreadable = load_peaks(m, results_dir, threshold)
    return (check_tables(m, peaks, results_dir, threshold, unreadable) + check_passes(m, peaks)
            + check_replicates(m, peaks, gap_ms) + check_level(m, peaks) + check_fit(m, peaks, gap_ms)
            + check_sources(m) + check_duplicates(m) + check_setup(m, peaks) + check_suction_order(m, peaks, gap_ms))


def format_line(x: Line) -> str:
    return f"{x.status:<4}  {x.check:<12}  {x.text}"


def summary_line(lines) -> str:
    n = {s: sum(1 for x in lines if x.status == s) for s in ("OK", "WARN", "FAIL", "INFO")}
    return f"{n['OK']} OK, {n['WARN']} WARN, {n['FAIL']} FAIL ({n['INFO']} INFO notes)"


def write_report(path: str, lines, header) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for h in header:
            f.write(h + "\n")
        f.write("\n")
        for x in lines:
            f.write(format_line(x) + "\n")
            if x.ids and x.status in ("WARN", "FAIL"):
                f.write(" " * 20 + "ids: " + ", ".join(x.ids) + "\n")
        f.write("\n" + summary_line(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m suctionpeaks.checks",
                                 description="Check the manifest against the peaks tables from analyze.")
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--threshold", type=float, default=85.0)
    ap.add_argument("--merge-gap-ms", type=float, default=DEFAULT_GAP_MS,
                    help="detections closer than this are one cluster (default 50)")
    a = ap.parse_args(argv)
    report = os.path.join(a.results_dir, "check_report.txt")
    header = [f"Checks of \"{a.manifest}\" against \"{a.results_dir}\" at threshold {a.threshold:g}"]
    try:
        m = read_manifest(a.manifest)
    except FileNotFoundError:
        lines = [Line("FAIL", "manifest", f"no manifest at \"{a.manifest}\"")]
    except ManifestError as e:
        lines = [Line("FAIL", "manifest", p) for p in e.problems]
    else:
        lines = run_checks(m, a.results_dir, a.threshold, a.merge_gap_ms)
    print(header[0])
    for x in lines:
        print(format_line(x))
    print(summary_line(lines))
    write_report(report, lines, header)
    print(f"Report written to {report}")
    return 1 if any(x.status == "FAIL" for x in lines) else 0


if __name__ == "__main__":
    sys.exit(main())
