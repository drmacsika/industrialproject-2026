"""Reference family: the program's own peak clusters, run on the window with the program's code.

prog_nclu               clusters (detections closer than 50 ms merged) of the valid detections, threshold T
prog_nclu_withplateau   the same at threshold 85 with the in-plateau detections counted too (the user's cross-check)
prog_medH               median height of the cluster heads at threshold 85 (the brightness covariate of candidate f6)
prog_sumh, prog_hdelay  the program's two cross-check rungs at threshold 85: summed height of the cluster heads, and
                        summed height / |delay_ms| (delay floored at 1 ms, as suctionpeaks.volume)

The program detects with its own baseline and plateau rules, so only the default variant applies.
"""
import common as C

THRESHOLDS = (85, 50, 40, 30, 20)
MEASURES = {"prog_nclu": [{"T": t} for t in THRESHOLDS], "prog_nclu_withplateau": [{"T": 85}],
            "prog_medH": [{"T": 85}], "prog_sumh": [{"T": 85}], "prog_hdelay": [{"T": 85}]}
VARIANTS = ["default"]


def compute(sig, ctx, row):
    out = []
    for t in THRESHOLDS:
        r = C.program_clusters(sig.rec, sig.win, t)
        out.append(dict(measure="prog_nclu", param=f"T={t}", value=r["n_clu"]))
        if t == 85:
            out.append(dict(measure="prog_medH", param="T=85", value=r["medH"]))
            out.append(dict(measure="prog_sumh", param="T=85", value=r["sumh_clu"]))
            out.append(dict(measure="prog_hdelay", param="T=85", value=r["h_over_delay"]))
    r = C.program_clusters(sig.rec, sig.win, 85, include_plateau=True)
    out.append(dict(measure="prog_nclu_withplateau", param="T=85", value=r["n_clu"]))
    return out
