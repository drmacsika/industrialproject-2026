"""Self-check of the evaluation code: it must reproduce the program's own calibration numbers.

    python results_r/scripts/selfcheck.py

Expected (results/calibration/*/summary.csv, threshold 85; frozen copies in results_r/inputs/calibration_t85/):
    slopes 113.5938 (phantom high, per ml), 37.2632 (phantom middle, per ml), 67.5625 (tumour, per g)
    leave-one-sample-out RMSE per sample 0.0729, 0.1221, 0.1699
and at threshold 20 the ratios tumour / phantom high 0.82 and middle / high 0.51 (from the task). Exit 1 on a mismatch.
Writes results_r/tables/selfcheck.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import evallib as E  # noqa: E402
from suctionpeaks.volume import pass_features, split_passes  # noqa: E402


def program_pass_table(threshold: int) -> pd.DataFrame:
    """The program's pass table (run.pass_table) from the frozen tables: amounts, passes, samples from the manifest."""
    rows = []
    for r in C.all_rows().itertuples():
        if r.group not in C.GROUPS:
            continue
        v = C.peaks_table(r.id, threshold)
        parts, _ = split_passes(v["time_s"].to_numpy(), int(r.passes))
        for k, ix in enumerate(parts, 1):
            f = pass_features(v.iloc[ix].reset_index(drop=True), C.MERGE_GAP_MS)
            rows.append(dict(id=r.id, group=r.group, sample=r.sample, amount=float(r.amount), pass_no=k, **f))
    return pd.DataFrame(rows)


def main():
    ok, out = True, []
    for T in (85, 20):
        df = program_pass_table(T)
        ref = {g: pd.read_csv(os.path.join(C.INPUTS, f"calibration_t{T}", g, "summary.csv")).set_index("feature")
               for g in C.GROUPS}
        k = {}
        for g in C.GROUPS:
            d = df[df["group"] == g]
            k[g] = E.ls_slope(d, "n_clu")
            loo = E.loo_ls_per_sample(d, "n_clu")
            rmse = float(np.sqrt(((loo["est"] - loo["true"]) ** 2).mean()))
            exp_k = float(ref[g].loc["n_clu", "k_per_unit"])
            exp_e = float(ref[g].loc["n_clu", "loo_sample_rmse_per_sample"])
            good = abs(k[g] / exp_k - 1) < 1e-3 and abs(rmse - exp_e) < 1e-3
            ok &= good
            out.append(dict(threshold=T, group=g, slope=k[g], slope_expected=exp_k, loo_rmse=rmse, loo_rmse_expected=exp_e,
                            ok=good))
            print(f"T{T} {g:15s} slope {k[g]:9.4f} (expected {exp_k:9.4f})  LOSO RMSE per sample {rmse:.4f} "
                  f"(expected {exp_e:.4f})  {'OK' if good else 'MISMATCH'}")
        rt, rm = k["tumour_high"] / k["phantom_high"], k["phantom_middle"] / k["phantom_high"]
        print(f"T{T} ratios: tumour/high {rt:.3f}, middle/high {rm:.3f}")
        if T == 20:
            good = round(rt, 2) == 0.82 and round(rm, 2) == 0.51
            ok &= good
            print(f"T20 ratios match the task (0.82, 0.51): {'OK' if good else 'MISMATCH'}")
        out.append(dict(threshold=T, group="ratio tumour/high", slope=rt, ok=True))
        out.append(dict(threshold=T, group="ratio middle/high", slope=rm, ok=True))
    pd.DataFrame(out).to_csv(os.path.join(C.TABLES, "selfcheck.csv"), index=False)
    print("self-check:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
