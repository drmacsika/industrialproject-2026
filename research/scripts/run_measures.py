"""Run one candidate family (or the shared context) on one data set.

    python results_r/scripts/run_measures.py --family F --set phantom|bigpieces|synthetic|tumour [--variants ...]
                                             [--ids ID ...] [--out FILE]

A family is a module results_r/scripts/measure_<F>.py with
    MEASURES  dict: measure name -> list of parameter dicts (the pre-registered grid)
    VARIANTS  optional list of the sensitivity variants it supports (default: all in common.VARIANTS)
    compute(sig, ctx, row) -> list of dict(measure=..., param=..., value=...)
--family context writes the shared per-window quantities instead (results_r/tables/pass_context_<set>.csv).

Output: results_r/tables/<family>_<set>.csv in long format: set, id, group, pass_no, alpha, variant, measure, param,
value. The tumour set is refused until the phantom-only choice is frozen with the same scripts (common.assert_frozen),
and its rows carry no amount and no sample.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SET_VARIANTS = {"phantom": list(C.VARIANTS), "tumour": list(C.VARIANTS), "bigpieces": ["default"],
                "synthetic": ["default"]}


def load_family(name):
    path = os.path.join(C.SCRIPTS, f"measure_{name}.py")
    spec = importlib.util.spec_from_file_location(f"measure_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_POOLED = {}


def with_iso_fallback(ctx, rec, row, wins, variant):
    """When a pass has fewer than MIN_ISO isolated pulses, use the isolated pulses of all passes of the recording."""
    ctx = dict(ctx)
    ctx["iso_pooled"] = False
    if ctx.get("n_iso", 0) >= C.MIN_ISO or len(wins) < 2 or row["group"] == "bigpieces":
        return ctx
    key = (id(rec), variant)
    if key not in _POOLED:
        _POOLED[key] = C.pooled_iso(rec, row, wins, variant)
    iso = _POOLED[key]
    if len(iso) >= C.MIN_ISO:
        ctx.update(iso_pooled=True, n_iso=int(len(iso)), iso_area_med=float(iso["area"].median()),
                   iso_area_mean=float(iso["area"].mean()), iso_area2_mean=float(iso["area2"].mean()),
                   iso_height_med=float(iso["height"].median()), iso_width50_med=float(iso["width50"].median()))
        for f in (0.1, 0.25, 0.5):
            x = iso[f"t_above_{f:g}"]
            x = x[x > 0]
            ctx[f"tau_{f:g}"] = float(x.median()) if len(x) else float("nan")
    return ctx


def param_text(p: dict) -> str:
    return ";".join(f"{k}={v}" for k, v in p.items())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--set", required=True, choices=C.SETS)
    ap.add_argument("--variants", nargs="+")
    ap.add_argument("--ids", nargs="+", help="only these ids (for testing)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.set == "tumour":
        C.assert_frozen()
    mod = None if a.family == "context" else load_family(a.family)
    variants = a.variants or SET_VARIANTS[a.set]
    if mod is not None and getattr(mod, "VARIANTS", None) is not None:
        variants = [v for v in variants if v in mod.VARIANTS]
    rows = C.load_rows(a.set)
    if a.ids:
        rows = rows[rows["id"].isin(a.ids)]
    out, t_start = [], time.perf_counter()
    for row in rows.to_dict("records"):
        rec0 = C.safe_open(row)
        wins = C.pass_windows(row, C.PAD_S, rec0.n / C.FS)
        recs = [(al, C.SyntheticRecording(rec0, al)) for al in C.ALPHAS] if a.set == "synthetic" else [(np.nan, rec0)]
        for alpha, rec in recs:
            for w in wins:
                for variant in variants:
                    ww = C.window_for_variant(row, w, variant)
                    sig = C.load_signal(rec, ww, variant)
                    ctx = C.context(sig, row)
                    ctx = with_iso_fallback(ctx, rec, row, wins, variant)
                    key = dict(set=a.set, id=row["id"], group=row["group"], pass_no=w["pass_no"], alpha=alpha,
                               variant=variant, t0=ww["t0"], t1=ww["t1"])
                    if mod is None:
                        out.append({**key, **ctx})
                        continue
                    for r in mod.compute(sig, ctx, row):
                        out.append({**key, "measure": r["measure"], "param": r.get("param", ""),
                                    "value": float(r["value"])})
            print(f'  "{row["id"]}" alpha={alpha}: {len(wins)} window(s) x {len(variants)} variant(s) done '
                  f"({time.perf_counter() - t_start:.0f} s)", flush=True)
    name = "pass_context" if mod is None else a.family
    path = a.out or os.path.join(C.TABLES, f"{name}_{a.set}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(out).to_csv(path, index=False)
    print(f'wrote "{os.path.relpath(path, C.ROOT)}": {len(out)} rows in {time.perf_counter() - t_start:.0f} s')
    return 0


if __name__ == "__main__":
    sys.exit(main())
