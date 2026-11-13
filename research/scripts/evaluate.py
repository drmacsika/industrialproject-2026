"""Evaluation of the candidates (pre-registration sections 4 and 5).

    python results_r/scripts/evaluate.py select              phantom-only choice; writes results_r/frozen_rules.json
    python results_r/scripts/evaluate.py holdout             after the tumour run: all results tables
    python results_r/scripts/evaluate.py refreeze --reason "..."   only after a confirmed fix: new hashes, logged

select reads ONLY the phantom, synthetic and Big pieces tables (never a tumour row or table). For every candidate it
chooses a setting by the joint-phantom leave-one-sample-out criterion with the one-standard-error rule (the default
is kept when it is tied; f6 has no default, its beta is the minimum), computes the honest nested error, applies the
primary-candidate rule and freezes the choices with the sha256 of every script and of the pre-registration.

holdout checks the freeze, then evaluates the frozen settings once on the tumours and writes:
  results_r/tables/candidates.csv         one row per candidate and reference row (the main table)
  results_r/tables/holdout.csv            tumour estimates per sample with the joint phantom line
  results_r/tables/per_sample.csv         every sample's value / amount and its ratio to the phantom-high slope
  results_r/tables/sensitivity.csv        the frozen settings under every variant, first pass only, +-1 count shift
  results_r/tables/bigpieces_values.csv   every candidate in the five Big pieces groups
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import evallib as E  # noqa: E402

# measure -> (family table, default setting or None, eligible as primary, kind, label)
CANDIDATES = {
    "relprom": ("counts", "r=0.5;floor=40", True, "candidate", "(a) maxima with prominence / height >= r"),
    "maxima": ("counts", "k=10;floor=40", True, "candidate", "(b) local maxima after smoothing over k ms"),
    "coinc": ("counts", "r=0.5", True, "candidate", "(f5) maxima with a copy on adc1 at the lag"),
    "tabove": ("levels", "f=0.25;div=none", True, "candidate", "(c) time above f x H (/ transit time)"),
    "intH": ("levels", "div=none", True, "candidate", "(f1) signal integral / H (/ transit time)"),
    "occup": ("levels", "f=0.25", True, "candidate", "(f3) Poisson occupancy count"),
    "burst_cum": ("levels", "", False, "candidate", "(d) burst length, 5 to 95 % of the signal"),
    "unitarea": ("pulse", "stat=median", True, "candidate", "(f2) signal integral / area of one isolated pulse"),
    "campbell": ("pulse", "", True, "candidate", "(f4) Campbell (shot-noise) rate x time"),
    "f6": ("prog", None, True, "candidate", "(f6) clusters x (median head height / 250)^beta"),
    "prog_nclu": ("prog", "T=85", False, "reference", "program clusters, threshold T"),
    "prog_nclu_withplateau": ("prog", "T=85", False, "reference", "program clusters T85, in-plateau detections counted"),
    "prog_sumh": ("prog", "T=85", False, "reference", "program summed head height, T85"),
    "prog_hdelay": ("prog", "T=85", False, "reference", "program summed height / |delay|, T85"),
}
FAMILY_OF = {"prog_medH": "prog"}          # measures used only as inputs of a candidate
BETAS = [round(b, 2) for b in np.arange(-2.0, 2.0001, 0.05)]
H_REF = 250.0


# ------------------------------------------------------------------ loading
def norm_param(s) -> str:
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    parts = []
    for item in [x for x in s.split(";") if x]:
        k, v = item.split("=", 1)
        try:
            v = f"{float(v):g}"
        except ValueError:
            pass
        parts.append(f"{k}={v}")
    return ";".join(parts)


_TAB = {}


def table(family: str, set_name: str) -> pd.DataFrame:
    if set_name == "tumour" and not _TUMOUR_ALLOWED:
        raise RuntimeError("tumour tables may only be read in the holdout stage")
    key = (family, set_name)
    if key not in _TAB:
        p = os.path.join(C.TABLES, f"{family}_{set_name}.csv")
        d = pd.read_csv(p, dtype={"pass_no": str, "param": str, "measure": str}, keep_default_na=False,
                        na_values={"value": ["", "nan", "NaN"], "alpha": ["", "nan", "NaN"]})
        d["param"] = d["param"].map(norm_param)
        d["alpha"] = pd.to_numeric(d["alpha"], errors="coerce")
        _TAB[key] = d
    return _TAB[key]


_TUMOUR_ALLOWED = False


def facts() -> pd.DataFrame:
    m = C.all_rows()
    if not _TUMOUR_ALLOWED:
        m = m[m["group"] != "tumour_high"]
    return m


def values(measure: str, param: str, set_name: str, variant: str = "default", alpha=None) -> pd.DataFrame:
    """Per-pass values of a measure and setting: id, group, pass_no, value (+ sample, amount for phantom and tumour)."""
    if measure == "f6":
        beta = float(param.split("=")[1])
        n = values("prog_nclu", "T=85", set_name, "default", alpha)
        h = values("prog_medH", "T=85", set_name, "default", alpha)
        d = n.merge(h[["id", "pass_no", "value"]].rename(columns={"value": "medH"}), on=["id", "pass_no"])
        d["value"] = d["value"] * (d["medH"] / H_REF) ** beta
        return d.drop(columns=["medH"])
    fam = CANDIDATES[measure][0] if measure in CANDIDATES else FAMILY_OF[measure]
    d = table(fam, set_name)
    use_variant = variant if fam != "prog" else "default"
    d = d[(d["measure"] == measure) & (d["param"] == norm_param(param)) & (d["variant"] == use_variant)]
    if alpha is not None:
        d = d[np.isclose(d["alpha"], alpha)]
    d = d[["id", "group", "pass_no", "value", "t0", "t1"]].copy()
    if set_name in ("phantom", "tumour"):
        f = facts()[["id", "sample", "amount", "first_pass_by_id"]]
        d = d.merge(f, on="id", how="left")
        d["pass_no"] = d["pass_no"].astype(int)
    return d.reset_index(drop=True)


def params_of(measure: str) -> list:
    if measure == "f6":
        return [f"beta={b:g}" for b in BETAS]
    fam = CANDIDATES[measure][0]
    d = table(fam, "phantom")
    return sorted(d.loc[d["measure"] == measure, "param"].unique())


# ------------------------------------------------------------------ selection (phantom only)
def criterion(ps: pd.DataFrame):
    """RMS of the joint leave-one-sample-out log errors over the samples in ps, and the log errors."""
    est = E.loo_gm(ps)
    le = np.log(est / ps["amount"].to_numpy(float))
    return float(np.sqrt(np.mean(le ** 2))), le


def choose(per_param: dict, default, samples) -> str:
    crit = {}
    for p, ps in per_param.items():
        sub = ps[ps["sample"].isin(samples)].reset_index(drop=True)
        c, le = criterion(sub)
        if np.isfinite(c):
            crit[p] = (c, le)
    if not crit:
        return None
    pmin = min(crit, key=lambda p: crit[p][0])
    cmin, le = crit[pmin]
    se = float(np.std(le ** 2, ddof=1) / (2 * cmin * np.sqrt(len(le)))) if cmin > 0 else 0.0
    if default is not None and default in crit and crit[default][0] <= cmin + se:
        return default
    return pmin


def per_param_tables(measure: str) -> dict:
    out = {}
    for p in params_of(measure):
        v = values(measure, p, "phantom")
        if len(v) == 0 or v["value"].isna().any() or (v["value"] <= 0).any():
            continue
        out[p] = E.per_sample(v)
    return out


def dimming(measure: str, param: str) -> dict:
    v1 = values(measure, param, "synthetic", alpha=1.0)
    res = {}
    for al in (0.5, 0.3):
        va = values(measure, param, "synthetic", alpha=al)
        m = v1.merge(va, on=["id", "pass_no"], suffixes=("_1", "_a"))
        r = (m["value_a"] / m["value_1"]).replace([np.inf, -np.inf], np.nan)
        res[f"dim{al:g}_median"] = float(r.median()) if r.notna().any() else float("nan")
        res[f"dim{al:g}_min"] = float(r.min()) if r.notna().any() else float("nan")
        res[f"dim{al:g}_max"] = float(r.max()) if r.notna().any() else float("nan")
    return res


def select() -> dict:
    global _TUMOUR_ALLOWED
    _TUMOUR_ALLOWED = False
    grid_rows, chosen = [], {}
    for measure, (fam, default, eligible, kind, label) in CANDIDATES.items():
        if kind == "reference":
            continue
        per = per_param_tables(measure)
        if not per:
            chosen[measure] = dict(param=None, reason="no setting has a value in every phantom sample")
            continue
        samples = list(next(iter(per.values()))["sample"])
        for p, ps in per.items():
            c, le = criterion(ps)
            grid_rows.append(dict(measure=measure, param=p, C_all9=c, default=(p == default)))
        p_all = choose(per, default, samples)
        nested_le, nested_choice = [], []
        for s0 in samples:
            rest = [s for s in samples if s != s0]
            p_s = choose(per, default, rest)
            ps = per[p_s]
            k = E.gm_slope(ps[ps["sample"].isin(rest)])
            r0 = ps[ps["sample"] == s0].iloc[0]
            nested_le.append(float(np.log(r0["value"] / k / r0["amount"])))
            nested_choice.append(p_s)
        c_all, _ = criterion(per[p_all])
        chosen[measure] = dict(param=p_all, default=default, C_all9=c_all,
                               C_nested=float(np.sqrt(np.mean(np.square(nested_le)))),
                               nested_choices=nested_choice, eligible=eligible, label=label, **dimming(measure, p_all))
    elig = {m: c for m, c in chosen.items() if c.get("param") is not None and c.get("eligible")}
    qual = {m: c for m, c in elig.items() if 0.85 <= c.get("dim0.3_median", np.nan) <= 1.15}
    pool, flagged = (qual, False) if qual else (elig, True)
    primary = min(pool, key=lambda m: pool[m]["C_nested"])
    fr = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), chosen=chosen, primary=primary,
              primary_flag=("no candidate passed the synthetic-dimming test; the primary is the lowest nested error "
                            "overall") if flagged else "",
              qualifying=sorted(qual), hashes=C.code_hashes(),
              input_tables={f: C.sha256(os.path.join(C.TABLES, f)) for f in sorted(os.listdir(C.TABLES))
                            if f.endswith(("_phantom.csv", "_synthetic.csv", "_bigpieces.csv"))},
              log=[])
    pd.DataFrame(grid_rows).to_csv(os.path.join(C.TABLES, "selection_grid.csv"), index=False)
    with open(C.FROZEN, "w") as f:
        json.dump(fr, f, indent=2)
    print(f"froze {len(chosen)} candidates; primary: {primary} {chosen[primary]['param']} "
          f"(nested phantom RMS log error {chosen[primary]['C_nested']:.3f}); qualifying: {', '.join(sorted(qual))}")
    for m, c in chosen.items():
        if c.get("param") is None:
            print(f"  {m:10s} no setting: {c['reason']}")
            continue
        print(f"  {m:10s} {c['param']:18s} C(9) {c['C_all9']:.3f}  nested {c['C_nested']:.3f}  "
              f"dimming x0.5 {c['dim0.5_median']:.2f}  x0.3 {c['dim0.3_median']:.2f}")
    return fr


# ------------------------------------------------------------------ hold-out
def _ps(measure, param, set_name, variant="default", first_pass=False):
    v = values(measure, param, set_name, variant)
    if first_pass:
        v = v[v["pass_no"] == 1] if set_name == "phantom" else v[v["first_pass_by_id"].astype(str) == "True"]
    return v, E.per_sample(v) if len(v) else pd.DataFrame()


def evaluate_one(measure, param, variant="default", first_pass=False) -> dict:
    vp, psp = _ps(measure, param, "phantom", variant, first_pass)
    vt, pst = _ps(measure, param, "tumour", variant, first_pass)
    H, M = psp[psp["group"] == "phantom_high"], psp[psp["group"] == "phantom_middle"]
    vH, vM = vp[vp["group"] == "phantom_high"], vp[vp["group"] == "phantom_middle"]
    out = dict(measure=measure, param=param, variant=variant, first_pass=first_pass,
               n_samples_high=len(H), n_passes_high=len(vH), n_samples_middle=len(M), n_passes_middle=len(vM),
               n_samples_tumour=len(pst), n_recordings_tumour=len(vt))
    out.update(k_high=E.gm_slope(H), k_middle=E.gm_slope(M), k_tumour=E.gm_slope(pst),
               K_high=E.ls_slope(vH), K_middle=E.ls_slope(vM), K_tumour=E.ls_slope(vt))
    for name, a, b, va, vb in (("tumour_high", pst, H, vt, vH), ("middle_high", M, H, vM, vH)):
        w = E.welch_ratio(a, b)
        out.update({f"ratio_{name}": w["ratio"], f"ratio_{name}_lo": w["lo"], f"ratio_{name}_hi": w["hi"],
                    f"verdict_{name}": E.verdict(w["lo"], w["hi"])})
        j = E.jackknife_ls_ratio(va, vb)
        out.update({f"lsratio_{name}": j["ratio"], f"lsratio_{name}_lo": j["lo"], f"lsratio_{name}_hi": j["hi"]})
        rs = []
        for drop_from, base_a, base_b in (("a", a, b), ("b", a, b)):
            tab = base_a if drop_from == "a" else base_b
            for i in range(len(tab)):
                aa = base_a.drop(index=base_a.index[i]) if drop_from == "a" else base_a
                bb = base_b.drop(index=base_b.index[i]) if drop_from == "b" else base_b
                rs.append(E.gm_slope(aa) / E.gm_slope(bb))
        out.update({f"ratio_{name}_loo_min": float(np.nanmin(rs)), f"ratio_{name}_loo_max": float(np.nanmax(rs))})
    for g, ps, v in (("high", H, vH), ("middle", M, vM), ("tumour", pst, vt)):
        st = E.err_stats(E.loo_gm(ps), ps["amount"])
        out.update({f"loo_{g}_rmse": st["rmse"], f"loo_{g}_worst": st["worst"], f"loo_{g}_rmslog": st["rms_log"]})
        lo = E.loo_ls_per_sample(v)
        out[f"loo_{g}_rmse_passfit"] = float(np.sqrt(((lo["est"] - lo["true"]) ** 2).mean())) if len(lo) else np.nan
    c, le = criterion(psp.reset_index(drop=True))
    out.update(joint_C=c, joint_bias_high_pct=float((np.exp(le[(psp["group"] == "phantom_high").to_numpy()].mean())
                                                      - 1) * 100),
               joint_bias_middle_pct=float((np.exp(le[(psp["group"] == "phantom_middle").to_numpy()].mean()) - 1)
                                           * 100))
    est = E.holdout_gm(psp, pst)
    st = E.err_stats(est, pst["amount"])
    out.update(hold_bias_pct=st["bias_pct"], hold_rmse=st["rmse"], hold_worst=st["worst"], hold_rmslog=st["rms_log"])
    hl = E.holdout_ls(vp, vt)
    st = E.err_stats(hl["est"], hl["true"])
    out.update(hold_bias_pct_passfit=st["bias_pct"], hold_rmse_passfit=st["rmse"], hold_worst_passfit=st["worst"])
    # pass invariance: re-suction passes / first pass, per sample with several passes
    inv = {}
    for g in ("phantom_high", "phantom_middle"):
        r = []
        for s, d in vp[vp["group"] == g].groupby("sample"):
            if len(d) > 1:
                first = d.loc[d["pass_no"] == 1, "value"].iloc[0]
                r.append(d.loc[d["pass_no"] > 1, "value"].mean() / first)
        inv[g] = r
    r = []
    for s, d in vt.groupby("sample"):
        f = d[d["first_pass_by_id"].astype(str) == "True"]
        o = d[d["first_pass_by_id"].astype(str) == "False"]
        if len(f) and len(o):
            r.append(o["value"].mean() / f["value"].iloc[0])
    inv["tumour_high"] = r
    for g, r in inv.items():
        out[f"resuc_over_first_{g}"] = float(np.median(r)) if r else np.nan
        out[f"resuc_over_first_{g}_n"] = len(r)
    return out


def bigpieces_row(measure, param, k_joint) -> dict:
    v = values(measure, param, "bigpieces")
    if len(v) == 0:
        return {}
    by = v.set_index("pass_no")
    r = dict(measure=measure, param=param)
    for g in ("high", "middle", "low", "zero", "water"):
        r[f"bp_{g}"] = float(by.loc[g, "value"]) if g in by.index else np.nan
    r["bp_low_over_high"] = r["bp_low"] / r["bp_high"] if r["bp_high"] else np.nan
    r["bp_middle_over_high"] = r["bp_middle"] / r["bp_high"] if r["bp_high"] else np.nan
    minutes = sum(float(by.loc[g, "t1"] - by.loc[g, "t0"]) for g in ("zero", "water") if g in by.index) / 60
    r["bp_false_ml_per_min"] = (r["bp_zero"] + r["bp_water"]) / k_joint / minutes if k_joint > 0 else np.nan
    return r


def rows_to_run(fr) -> list:
    out = []
    for m, c in fr["chosen"].items():
        if c.get("param") is not None:
            out.append((m, c["param"], "candidate"))
    for t in (85, 50, 40, 30, 20):
        out.append(("prog_nclu", f"T={t}", "reference"))
    for m in ("prog_nclu_withplateau", "prog_sumh", "prog_hdelay"):
        out.append((m, "T=85", "reference"))
    # the task asks for (c) and (f1) with and without division by the transit time: the other divisors are shown too
    for m in ("tabove", "intH"):
        c = fr["chosen"].get(m, {})
        if c.get("param") is not None:
            base = dict(x.split("=") for x in c["param"].split(";"))
            for div in ("none", "lag", "delay"):
                if base.get("div") != div:
                    p = norm_param(";".join(f"{k}={div if k == 'div' else v}" for k, v in base.items()))
                    out.append((m, p, "variant of a chosen candidate"))
    return out


def final_size_measures() -> dict:
    """For setup_table.py --final: per-sample tables of every row of the main table (needs the tumour run)."""
    global _TUMOUR_ALLOWED
    C.assert_frozen()
    _TUMOUR_ALLOWED = True
    with open(C.FROZEN) as f:
        fr = json.load(f)
    out = {}
    for m, p, kind in rows_to_run(fr):
        if kind == "reference":
            continue
        vp = values(m, p, "phantom")
        vt = values(m, p, "tumour")
        out[f"{m} {p}"] = E.per_sample(pd.concat([vp, vt], ignore_index=True))
    return out


def holdout():
    global _TUMOUR_ALLOWED
    fr = C.assert_frozen()
    _TUMOUR_ALLOWED = True
    rows, sens, bp, per_sample, hold = [], [], [], [], []
    for m, p, kind in rows_to_run(fr):
        r = evaluate_one(m, p)
        r.update(kind=kind, label=CANDIDATES[m][4], primary=(m == fr["primary"] and kind == "candidate"))
        if kind == "candidate":
            c = fr["chosen"][m]
            r.update(C_nested=c["C_nested"], C_all9=c["C_all9"], **{k: c[k] for k in c if k.startswith("dim")})
        else:
            try:
                r.update(dimming(m, p))
            except Exception:
                pass
        k_joint = E.gm_slope(_ps(m, p, "phantom")[1])
        bpr = bigpieces_row(m, p, k_joint)
        if bpr:
            bp.append({**bpr, "kind": kind})
            r.update({k: v for k, v in bpr.items() if k.startswith("bp_")})
        rows.append(r)
        # per-sample values and tumour estimates
        vp, psp = _ps(m, p, "phantom")
        vt, pst = _ps(m, p, "tumour")
        kH = E.gm_slope(psp[psp["group"] == "phantom_high"])
        for ps in (psp, pst):
            for s in ps.itertuples():
                per_sample.append(dict(measure=m, param=p, kind=kind, sample=s.sample, group=s.group, amount=s.amount,
                                       value=s.value, passes=s.passes, value_per_unit=s.y, ratio_to_high=s.y / kH))
        est = E.holdout_gm(psp, pst)
        hl = E.holdout_ls(vp, vt).set_index("sample")
        for s, e in zip(pst.itertuples(), est):
            hold.append(dict(measure=m, param=p, kind=kind, sample=s.sample, true_g=s.amount, est_g=e,
                             diff_g=e - s.amount, est_g_passfit=float(hl.loc[s.sample, "est"]),
                             recordings=s.passes))
        if kind != "candidate":
            continue
        fam = CANDIDATES[m][0]
        for variant in (C.VARIANTS if fam != "prog" else ["default"]):
            if variant == "default":
                continue
            try:
                rv = evaluate_one(m, p, variant)
            except Exception as e:
                rv = dict(measure=m, param=p, variant=variant, error=str(e))
            if variant.startswith("shift"):
                vd = pd.concat([values(m, p, "phantom"), values(m, p, "tumour")])
                vs = pd.concat([values(m, p, "phantom", variant), values(m, p, "tumour", variant)])
                mm = vd.merge(vs, on=["id", "pass_no"], suffixes=("", "_s"))
                rv["shift_ml_equiv_median"] = float(((mm["value_s"] - mm["value"]).abs() / k_joint).median())
                rv["shift_ml_equiv_max"] = float(((mm["value_s"] - mm["value"]).abs() / k_joint).max())
            sens.append(rv)
        sens.append(evaluate_one(m, p, "default", first_pass=True))
    # the reference rows of the program get the first-pass check too
    for t in (85, 20):
        sens.append(evaluate_one("prog_nclu", f"T={t}", "default", first_pass=True))
    pd.DataFrame(rows).to_csv(os.path.join(C.TABLES, "candidates.csv"), index=False)
    pd.DataFrame(sens).to_csv(os.path.join(C.TABLES, "sensitivity.csv"), index=False)
    pd.DataFrame(bp).to_csv(os.path.join(C.TABLES, "bigpieces_values.csv"), index=False)
    pd.DataFrame(per_sample).to_csv(os.path.join(C.TABLES, "per_sample.csv"), index=False)
    pd.DataFrame(hold).to_csv(os.path.join(C.TABLES, "holdout.csv"), index=False)
    fr["log"].append(dict(when=datetime.datetime.now().isoformat(timespec="seconds"), event="holdout run"))
    with open(C.FROZEN, "w") as f:
        json.dump(fr, f, indent=2)
    print_table(pd.DataFrame(rows))
    return 0


def fmt_ratio(r, lo, hi):
    return f"{r:.2f} [{lo:.2f}, {hi:.2f}]" if np.isfinite(r) else "-"


def print_table(t: pd.DataFrame):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    show = pd.DataFrame({
        "measure": t["measure"] + " " + t["param"] + np.where(t["primary"], " (PRIMARY)", ""),
        "k_H/ml": t["k_high"].round(3), "k_M/ml": t["k_middle"].round(3), "k_T/g": t["k_tumour"].round(3),
        "T/H [90%]": [fmt_ratio(*x) for x in zip(t["ratio_tumour_high"], t["ratio_tumour_high_lo"], t["ratio_tumour_high_hi"])],
        "M/H [90%]": [fmt_ratio(*x) for x in zip(t["ratio_middle_high"], t["ratio_middle_high_lo"], t["ratio_middle_high_hi"])],
        "T/H passfit": t["lsratio_tumour_high"].round(2), "M/H passfit": t["lsratio_middle_high"].round(2),
        "hold bias%": t["hold_bias_pct"].round(0), "hold RMSE g": t["hold_rmse"].round(2),
        "LOSO H/M/T": [f"{a:.2f}/{b:.2f}/{c:.2f}" for a, b, c in zip(t["loo_high_rmse"], t["loo_middle_rmse"],
                                                                      t["loo_tumour_rmse"])],
    })
    print(show.to_string(index=False))


def refreeze(reason: str):
    """After a confirmed fix: rerun the phantom-only selection, compare with the earlier choice, log both."""
    with open(C.FROZEN) as f:
        old = json.load(f)
    new = select()
    changes = {m: (old["chosen"].get(m, {}).get("param"), c.get("param")) for m, c in new["chosen"].items()
               if old["chosen"].get(m, {}).get("param") != c.get("param")}
    new["log"] = old.get("log", []) + [dict(when=datetime.datetime.now().isoformat(timespec="seconds"),
                                            event="refreeze", reason=reason, previous_primary=old["primary"],
                                            changed_choices=changes)]
    with open(C.FROZEN, "w") as f:
        json.dump(new, f, indent=2)
    print("refrozen; changed choices:", changes or "none")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("select", "holdout", "refreeze"))
    ap.add_argument("--reason", default="")
    a = ap.parse_args(argv)
    if a.stage == "select":
        if os.path.exists(C.FROZEN):
            raise SystemExit("refused: frozen_rules.json exists; use refreeze --reason after a confirmed fix")
        select()
    elif a.stage == "holdout":
        holdout()
    else:
        if not a.reason:
            raise SystemExit("refreeze needs --reason")
        refreeze(a.reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
