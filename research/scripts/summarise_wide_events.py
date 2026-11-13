"""Summary of the step-1 event tables: the numbers that R_report.md and notes/step1.md quote from them.

    python research/scripts/summarise_wide_events.py

It reads tables/wide_events.csv (one row per event, made by scripts/step1_pictures.py) and
tables/step1_reference_events.csv (the reference sets of step 1), works out every number the text quotes from them,
checks that each one rounds to the value written in the text, and writes tables/wide_events_summary.csv. It stops
with an error if any value does not match. This script was added after the study; it does not change any choice.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(os.path.dirname(HERE), "tables")
GROUPS = ("phantom_high", "phantom_middle", "tumour_high")
LONG_MS = 150.0     # "very long heads": duration of the event of at least 150 ms


def rnd(x: float, digits: int):
    return int(round(float(x))) if digits == 0 else round(float(x), digits)


def main() -> int:
    ev = pd.read_csv(os.path.join(TABLES, "wide_events.csv"))
    ref = pd.read_csv(os.path.join(TABLES, "step1_reference_events.csv"))
    rows, bad = [], []

    def add(group, quantity, value, n, digits, quoted, unit, definition):
        shown = rnd(value, digits)
        ok = (quoted[0] <= shown <= quoted[1]) if isinstance(quoted, tuple) else shown == quoted
        rows.append(dict(group=group, quantity=quantity, value=shown, unit=unit, n=int(n), definition=definition))
        line = f"{'OK  ' if ok else 'DIFF'} {group:15s} {quantity:40s} {shown!s:>8} (text: {quoted})"
        print(line)
        if not ok:
            bad.append(line)

    expected = {
        "phantom_high": dict(n_wide=728, own=50, ratio=1.05, corr=0.06, long_n=62, long_pct=1.4, long_stuck=13,
                             n_extra=1083, low=75, art=19, piece=72, stuck=4),
        "phantom_middle": dict(n_wide=140, own=42, ratio=1.14, corr=0.14, long_n=16, long_pct=4.8, long_stuck=4,
                               n_extra=356, low=60, art=21, piece=67, stuck=7),
        "tumour_high": dict(n_wide=422, own=61, ratio=0.89, corr=-0.17, long_n=63, long_pct=5.7, long_stuck=35,
                            n_extra=866, low=75, art=11, piece=80, stuck=8),
    }
    for g in GROUPS:
        e = expected[g]
        heads = ev[(ev["group"] == g) & (ev["kind"] == "head85")]
        wide = heads[heads["wide"] == True]  # noqa: E712 (the column holds True and False)
        add(g, "wide heads", len(wide), len(heads), 0, e["n_wide"], "heads",
            "threshold-85 cluster heads whose event lasts more than 3 x |pass lag|")
        add(g, "wide heads: median |own delay|", wide["own_lag_ms"].abs().median(), len(wide), 0, e["own"], "ms",
            "median of |own_lag_ms|, the delay of each event's own adc1 copy")
        add(g, "wide heads: median duration / own delay", wide["dur_over_own_lag"].median(), len(wide), 2,
            e["ratio"], "ratio", "median of dur_ms / |own_lag_ms|")
        add(g, "wide heads: median correlation at pass lag", wide["corr_lag"].median(), len(wide), 2, e["corr"],
            "correlation", "median correlation of adc2 with adc1 shifted by the pass lag")
        add(g, "wide heads: median height", wide["height"].median(), len(wide), 0, (100.0, 1000.0), "counts",
            "median head height above the baseline (the text says: hundreds of counts)")
        long = heads["dur_ms"] >= LONG_MS
        add(g, "heads of 150 ms or longer", long.sum(), len(heads), 0, e["long_n"], "heads",
            "heads whose event lasts at least 150 ms")
        add(g, "heads of 150 ms or longer: share", 100 * long.mean(), len(heads), 1, e["long_pct"], "percent",
            "share of all heads")
        add(g, "heads of 150 ms or longer: stuck", (long & (heads["class"] == "stuck")).sum(), int(long.sum()), 0,
            e["long_stuck"], "heads", "of these, the ones with no lagged adc1 copy (class stuck)")
        extra = ev[(ev["group"] == g) & (ev["kind"] == "extra20")]
        add(g, "extra20 heads", len(extra), len(extra), 0, e["n_extra"], "heads",
            "threshold-20 cluster heads more than 50 ms from every valid threshold-85 detection")
        add(g, "extra20: at most 51 counts high", 100 * (extra["height"] <= 51).mean(), len(extra), 0, e["low"],
            "percent", "share of extra heads with a height of at most 51 counts")
        add(g, "extra20: flow artefact", 100 * (extra["class"] == "artefact").mean(), len(extra), 0, e["art"],
            "percent", "share classed as flow artefact")
        add(g, "extra20: piece shape", 100 * extra["class"].isin(["single", "merged"]).mean(), len(extra), 0,
            e["piece"], "percent", "share classed as single or merged")
        add(g, "extra20: stuck", 100 * (extra["class"] == "stuck").mean(), len(extra), 0, e["stuck"], "percent",
            "share classed as stuck")
    iso = ref[ref["kind"] == "ref_single"]
    add("reference", "isolated pulses: median duration / own delay", iso["dur_over_own_lag"].median(), len(iso), 2,
        (0.9, 1.0), "ratio", "isolated phantom-high pulses (normal-speed single pieces); the text says about 0.9 to 1.0")

    pd.DataFrame(rows).to_csv(os.path.join(TABLES, "wide_events_summary.csv"), index=False)
    print(f"{len(rows)} values, {len(bad)} differences; written tables/wide_events_summary.csv")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
