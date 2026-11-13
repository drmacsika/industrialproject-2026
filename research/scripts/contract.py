"""Contract test of a candidate family: scaling invariance of the implementation.

    python results_r/scripts/contract.py --family F

On two phantom passes (recording 4 pass 2, recording 9 pass 1; default variant) the family is computed on the window,
then on the same window with adc1 and adc2 multiplied by 2 and every absolute level multiplied by 2 as well
(common.FLOOR_SCALE = 2; the quiet noise is doubled too). A family that uses only relative rules and common.lvl() for
its absolute levels gives the same values: the test passes when every value agrees within 2 percent (or both are 0).
Measures that divide by the transit time are compared too (the lag does not change with scaling).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from run_measures import load_family  # noqa: E402

CASES = [("4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", 2), ("9. suction_MIDDLE_CONC_1ml_(and_no_resuction (2))", 1)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    a = ap.parse_args(argv)
    mod = load_family(a.family)
    rows = C.load_rows("phantom").set_index("id")
    bad, n = 0, 0
    for rid, pno in CASES:
        row = {**rows.loc[rid].to_dict(), "id": rid}
        rec = C.safe_open(row)
        w = [w for w in C.pass_windows(row) if w["pass_no"] == pno][0]
        sig = C.load_signal(rec, w, "default")
        C.FLOOR_SCALE = 1.0
        ctx = C.context(sig, row)
        base = {(r["measure"], r["param"]): r["value"] for r in mod.compute(sig, ctx, row)}
        C.FLOOR_SCALE = 2.0
        sig2 = C.scaled_signal(sig, 2.0)
        ctx2 = C.context(sig2, row)
        ctx2["noise_quiet"] = ctx["noise_quiet"] * 2.0
        for k in ("medH85",):
            if k in ctx2:
                ctx2[k] = ctx[k] * 2.0
        new = {(r["measure"], r["param"]): r["value"] for r in mod.compute(sig2, ctx2, row)}
        C.FLOOR_SCALE = 1.0
        for k, v in base.items():
            v2 = new.get(k, np.nan)
            n += 1
            same = (v == 0 and v2 == 0) or (np.isfinite(v) and np.isfinite(v2) and abs(v2 / v - 1) <= 0.02) or \
                   (np.isnan(v) and np.isnan(v2))
            if not same:
                bad += 1
                print(f"  NOT INVARIANT: {rid[:30]} pass {pno} {k[0]} {k[1]}: {v:.4g} -> {v2:.4g}")
    print(f"contract test for {a.family}: {n} values, {bad} not invariant:", "PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
