"""Setup-separation table (pre-registration section 5, user note 5).

    python results_r/scripts/setup_table.py            first table: setup quantities + the program's own counts
    python results_r/scripts/setup_table.py --final    final table: also every candidate at its frozen setting

Setup quantities (label-free): the median adc1/adc2 height ratio of the threshold-85 cluster heads (program tables)
and the transit lag |lag| from the adc1/adc2 cross-correlation of each pass (common.transit_lag, default variant).
Size measures: log(value / amount) per sample. Separation of the 5 tumour samples from the 9 phantom samples:
d = |difference of means| / pooled within-group SD, and AUC (as max(AUC, 1 - AUC)).

Writes results_r/tables/setup_quantities.csv (one row per pass) and results_r/tables/setup_separation.csv
(or setup_separation_final.csv with --final).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import evallib as E  # noqa: E402
from selfcheck import program_pass_table  # noqa: E402


def setup_quantities() -> pd.DataFrame:
    path = os.path.join(C.TABLES, "setup_quantities.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    rows = []
    for row in C.all_rows().to_dict("records"):
        if row["group"] not in C.GROUPS:
            continue
        rec = C.safe_open(row)
        for w in C.pass_windows(row, C.PAD_S, rec.n / C.FS):
            sig = C.load_signal(rec, w, "default")
            lag, peak, gain = C.transit_lag(sig)
            ti = C.table_items(row, w)
            rows.append(dict(id=row["id"], group=row["group"], sample=row["sample"], pass_no=w["pass_no"],
                             lag_ms=lag, lag_abs_ms=abs(lag), xcorr_peak=peak, gain_xc=gain,
                             h1h2_med85=ti["h1h2_med85"], delay_abs_med85=ti["delay_abs_med85"],
                             frac_delay_censored=ti["frac_delay_censored"], medH85=ti["medH85"]))
            print(f'  "{row["id"]}" pass {w["pass_no"]}: lag {lag:6.1f} ms, h1/h2 {ti["h1h2_med85"]:.3f}', flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(path, index=False)
    return d


def per_sample_log(df, col):
    g = df.groupby("sample", sort=False).agg(group=("group", "first"), v=(col, "mean"))
    return g


def separation_rows(sq: pd.DataFrame, size: dict) -> pd.DataFrame:
    out = []
    for col, label in (("h1h2_med85", "adc1/adc2 height ratio (cluster heads, T85)"),
                       ("lag_abs_ms", "|lag| from cross-correlation (ms)"),
                       ("delay_abs_med85", "median |delay_ms| of cluster heads, T85 (censored at 25 ms)")):
        g = sq.groupby("sample", sort=False).agg(group=("group", "first"), v=(col, "mean"))
        lt = np.log(g.loc[g["group"] == "tumour_high", "v"].to_numpy(float))
        lp = np.log(g.loc[g["group"] != "tumour_high", "v"].to_numpy(float))
        s = E.separation(lt, lp)
        lh = np.log(g.loc[g["group"] == "phantom_high", "v"].to_numpy(float))
        sh = E.separation(lt, lh)
        s.update(d_vs_high=sh["d"], auc_vs_high=sh["auc"])
        out.append(dict(kind="setup", quantity=label, tumour_median=float(np.exp(np.median(lt))),
                        phantom_median=float(np.exp(np.median(lp))), phantom_high_median=float(np.exp(np.median(
                            np.log(g.loc[g["group"] == "phantom_high", "v"].to_numpy(float))))), **s,
                        n_tumour=len(lt), n_phantom=len(lp)))
    for label, ps in size.items():
        lt = np.log(ps.loc[ps["group"] == "tumour_high", "y"].to_numpy(float))
        lp = np.log(ps.loc[ps["group"] != "tumour_high", "y"].to_numpy(float))
        s = E.separation(lt, lp)
        lh = np.log(ps.loc[ps["group"] == "phantom_high", "y"].to_numpy(float))
        sh = E.separation(lt, lh)
        s.update(d_vs_high=sh["d"], auc_vs_high=sh["auc"])
        out.append(dict(kind="size", quantity=label, tumour_median=float(np.exp(np.median(lt))),
                        phantom_median=float(np.exp(np.median(lp))),
                        phantom_high_median=float(np.exp(np.median(np.log(
                            ps.loc[ps["group"] == "phantom_high", "y"].to_numpy(float))))), **s,
                        n_tumour=len(lt), n_phantom=len(lp)))
    return pd.DataFrame(out)


def reading(t: pd.DataFrame) -> str:
    st, sz = t[t["kind"] == "setup"], t[t["kind"] == "size"]
    best_setup = st.loc[st["d"].idxmax()]
    best_size_sep = sz["d"].max()
    first = bool(best_setup["d"] > best_size_sep)
    lines = [f"Largest separation by a setup quantity: {best_setup['quantity']} (d = {best_setup['d']:.2f}, "
             f"AUC = {best_setup['auc']:.2f}).",
             f"Largest separation by a size measure: {sz.loc[sz['d'].idxmax(), 'quantity']} (d = {best_size_sep:.2f}); "
             f"smallest: {sz.loc[sz['d'].idxmin(), 'quantity']} (d = {sz['d'].min():.2f})."]
    if first:
        lines.append("The setup quantity separates the tumour recordings from the phantoms more than every size measure "
                     "does, so part of the gap may come from the setup and not from the material.")
    else:
        lines.append("No setup quantity separates the tumours from the phantoms more than every size measure does.")
    return "\n".join(lines), first


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args(argv)
    sq = setup_quantities()
    size = {}
    for T in (85, 50, 40, 30, 20):
        df = program_pass_table(T)
        size[f"program clusters, T{T}"] = E.per_sample(df.assign(value=df["n_clu"]))
        if T == 85:
            size["program summed head height, T85"] = E.per_sample(df.assign(value=df["sumh_clu"]))
            size["program height / delay, T85"] = E.per_sample(df.assign(value=df["h_over_delay"]))
    if a.final:
        from evaluate import final_size_measures
        size.update(final_size_measures())
    t = separation_rows(sq, size)
    name = "setup_separation_final.csv" if a.final else "setup_separation.csv"
    t.to_csv(os.path.join(C.TABLES, name), index=False)
    pd.set_option("display.width", 200)
    print(t[["kind", "quantity", "tumour_median", "phantom_median", "phantom_high_median", "d", "auc", "d_vs_high",
             "auc_vs_high"]]
          .round(3).to_string(index=False))
    text, first = reading(t)
    print("\n" + text)
    with open(os.path.join(C.TABLES, name.replace(".csv", "_reading.txt")), "w") as f:
        f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
