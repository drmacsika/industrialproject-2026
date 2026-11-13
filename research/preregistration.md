# Task R pre-registration

Written on 12 November 2026, after the self-check and the contract test and before any candidate measure was computed.
The sha256 of this file is stored in `results_r/frozen_rules.json` at the freeze. The tumour run is refused when this
file or any script in `results_r/scripts/` has changed since the freeze (`common.assert_frozen`).

## 1. Data and groups
- Facts come from `manifest.csv`, as read by `suctionpeaks.manifest.read_manifest`, frozen in
  `results_r/inputs/rows.csv`:
  - phantom high: 5 samples, 14 passes, 1 to 4 ml;
  - phantom middle: 4 samples, 5 passes, 1 to 3 ml;
  - tumour: 5 samples, 10 recordings with 1 pass each, 1 to 3 g.
- 1 g of tumour is compared with 1 ml of phantom.
- One fact comes from the id: whether a tumour recording is a first suction or a re-suction (id ending `_resuc`).
  It is used only for the first-pass checks. The manifest has no field for it.
- **Pass windows** (`common.pass_windows`):
  - passes are split as the program does (`split_passes` on the valid threshold-85 detections; passes from the
    manifest);
  - the boundary between two passes is the middle of the gap used;
  - a window runs from the first to the last valid detection at threshold 85 or 20 inside the boundaries, padded by
    5 s and clipped to the boundaries.
- **Big pieces:** the five known group windows of `suctionpeaks.demo.BIG_PIECES_GROUPS` are the windows.

## 2. Fixed choices
- **Floor:** 40 counts above baseline. At threshold 40 the Big pieces sweep (`archive/demo_results/threshold_sweep.csv`)
  gives 7 false detections in zero and 0 in water; at 30 it gives 13 and 13.
- **Default variant:**
  - the program baseline (`signal.block_baseline`, a 10.5 s rolling median);
  - the plateau mask on: channel-2 plateaus from `signal.find_plateaus` ±0.5 s, as the program;
  - padding 5 s; no shift.
- **Sensitivity variants** (`common.VARIANTS`), reported for every chosen candidate:

  | Variant | What changes |
  |---|---|
  | quiet | quiet-line baseline: a straight line between the median block levels in the 5 s before and after the window |
  | nomask | plateau mask off |
  | quiet_nomask | both of the above |
  | pad2, pad10 | padding 2 s or 10 s |
  | shift_p1, shift_m1 | adc2 shifted by +1 or −1 count |

- The baseline variant and the plateau mask cannot be chosen on phantoms: the baseline rise is a few counts there, and
  the plateau fraction is 0 to 2% of pass time. So they are not chosen. The default stays, and both are always shown.
- **Smoothing:** `s` = adc2 minus baseline, 2 ms moving average (`signal.smooth`). `s1` is the same for adc1.
- **Transit lag:**
  - per window, from the cross-correlation of adc1 and adc2 within ±300 ms, after removing a 50 ms moving average;
    plateau samples are set to 0;
  - sign as the program's `delay_ms` (positive = adc1 later); only |lag| is used as a transit time;
  - the program's median |`delay_ms`| of the cluster heads is used as a variant divisor ("delay"). It is cut off at
    ±25 ms.
- **H** (the typical piece height of a window): the 90th percentile of the heights of local maxima of `s` above the
  floor. Local maxima are taken with `find_peaks`, distance 5 ms, prominence computed with wlen 0.4 s, outside the mask.
- **Isolated pulse:**
  - a local maximum above the floor where `s` falls below 0.1 × height on both sides within 100 ms;
  - no higher sample and no other maximum with prominence ≥ 0.2 × height in between;
  - outside the mask.
  - Per pulse: area A = ∫s dt, A2 = ∫s² dt, time above f × H.
  - When a pass has fewer than 10 isolated pulses, the pulses of all passes of the same recording are pooled.

## 3. Candidate families (grid; default in bold)
All are computed per pass window, on the kept samples, outside the plateau mask. Parameters are written as
`name=value;name=value`.

**(a) relprom.** Number of local maxima of `s` (height ≥ floor, distance 5 ms, prominence with wlen 0.4 s) whose
prominence / height ≥ r.
- Grid: r ∈ {0.2, **0.5**, 0.8}; floor ∈ {**40**, 85}.
- Why it could be independent of brightness: a ratio does not change when the signal is scaled.

**(b) maxima.** Number of local maxima of the k ms moving average of adc2 minus baseline, with height ≥ floor,
prominence ≥ 0.25 × floor, distance k ms and prominence wlen max(0.4 s, 10 k).
- Grid: k ∈ {2, 5, **10**, 20, 50} ms; floor ∈ {**40**, 85}.
- Why: the number of maxima of a smoothed signal does not depend on its scale above the floor.

**(f5) coinc.** The maxima of (a) at floor 40 with prominence / height ≥ r that also have an adc1 copy. An adc1 copy
means: the maximum of `s1` in [t + lag − 5 ms, t + lag + 5 ms], minus the median of `s1` in
[t + lag − 100 ms, t + lag − 50 ms], is ≥ 0.12 × height.
- Grid: r ∈ {0.2, **0.5**, 0.8}.
- Why: relative criteria only, and one-channel artefacts are rejected.

**(c) tabove.** Seconds with `s` > f × H. div = none (seconds), lag (seconds / |lag|), or delay (seconds / median
|`delay_ms`|).
- Grid: f ∈ {0.1, **0.25**, 0.5}; div ∈ {**none**, lag, delay}.
- Why: the level scales with the window's own H. Dividing by the transit time removes the flow speed.

**(f1) intH.** ∫(adc2 − baseline) dt, signed and unsmoothed, divided by H. div as in (c).
- Grid: div ∈ {**none**, lag, delay}.
- Why: the integral scales with brightness, and H cancels it. This is a volume-type measure.

**(f3) occup.** Poisson occupancy count. In consecutive 1 s windows, p = the share of kept samples with `s` > f × H,
capped at 0.99. The count is the sum of −(kept seconds / τ_f) × ln(1 − p), where τ_f is the median time above f × H of
the isolated pulses that exceed it. Windows with less than 0.1 s kept are skipped.
- Grid: f ∈ {0.1, **0.25**, 0.5}.
- Why: the level is relative, and it corrects for overlapping pulses.

**(f2) unitarea.** ∫(adc2 − baseline) dt, signed, divided by the median (or mean) area A of the isolated pulses in the
same pass.
- Grid: stat ∈ {**median**, mean}.
- Why: a count of standard pulses; overlap does not matter, and brightness cancels.

**(f4) campbell.** In consecutive 1 s windows of kept samples of `s`:
- ν = μ² / (σ² − noise²) × mean(A2) / mean(A)².
- noise = the quiet-stretch spread, taken as 0 when it is not available.
- ν = 0 when the maximum is below the floor, μ ≤ 0, the corrected variance ≤ 0, or less than 0.1 s is kept.
- Count = Σ ν × kept seconds. One setting.
- Why: shot-noise theory. The rate does not change when the signal is scaled, and it tolerates overlap.

**(d) burst.**
- `burst_cum`: seconds between 5% and 95% of the cumulative ∫ s · [s > floor] dt. This is evaluated like a candidate,
  but it is not eligible as primary, because it depends on how long the operator sucked.
- `burst_det`: first to last valid detection at threshold 85.
- `spacing_med`: median interval between threshold-85 cluster heads.
- `burst_over_spacing`.
- burst_det, spacing_med and burst_over_spacing are diagnostics only; spacing is not an amount.

**(e) channel ratio.** The median adc1/adc2 height ratio of the threshold-85 cluster heads, and the gain from the
cross-correlation. Diagnostic and setup quantity only; it is not an amount.

**(f6) covariate.** prog_nclu(T=85) × (prog_medH / 250)^β. β is fitted on phantoms inside every fold, on a grid from
−2 to 2 in steps of 0.05, by the selection criterion below. prog_medH is the median cluster-head height.

**Reference rows** (`measure_prog.py`, the program's own code on the window):
- prog_nclu, T ∈ {**85**, 50, 40, 30, 20};
- prog_nclu_withplateau (T = 85);
- prog_sumh and prog_hdelay (the program's two cross-check rungs).

These are not eligible as primary.

## 4. Estimator, selection and verdicts
- **Estimator** (the user's choice):
  - one value per sample = the mean over its passes or recordings;
  - group slope = the geometric mean of value / amount over its samples;
  - errors = log(estimate / true).
  - The program's pass fit (line through zero on passes, `volume.fit_slope`; leave-one-sample-out as
    `samples.evaluate_material`) is reported in the same table.
- **Selection criterion:** the joint phantom line, fitted on high and middle samples together. C = the RMS of the
  leave-one-sample-out log errors over the phantom samples used.
- **Choice of a parameter within a family:**
  - the setting with the lowest C over the 9 phantom samples, with a one-standard-error rule;
  - every setting with C ≤ C_min + SE counts as tied, where SE = sd(e²) / (2 C_min √n), and if the default is tied
    it is kept;
  - settings with a missing, zero or negative value in any phantom sample are excluded.
- **Honest phantom error:** nested leave-one-sample-out (the parameter is chosen again inside every outer fold).
- **Primary candidate:**
  - eligible: relprom, maxima, coinc, tabove, intH, occup, unitarea, campbell, f6;
  - a candidate qualifies when the synthetic-dimming ratio at α = 0.3 (median over the 14 phantom-high passes of
    value(α = 0.3) / value(α = 1)) lies in 0.85–1.15;
  - the primary is the qualifying candidate with the lowest nested C. If none qualifies, it is the lowest nested C
    overall, flagged.
- **Synthetic dimming:** the phantom-high passes are rebuilt as baseline + α (signal − baseline) + flow noise, with
  α ∈ {1, 0.5, 0.3}. The flow noise is adc1 and adc2 minus baseline from the Big pieces water group, repeated
  (`common.SyntheticRecording`).
- **Verdict** for each ratio to phantom high (tumour/high, middle/high), from the 90% interval (Welch-type t on the
  per-sample log ratios):
  - "fits" when the interval lies inside 0.85–1.15;
  - "fails" when it lies entirely outside;
  - "inconclusive" otherwise.
  - The interval itself is printed for every ratio. "One line fits all three" needs both verdicts to be "fits".
- **Tumour hold-out:** the joint phantom line (all 9 samples) applied once to the 5 tumour samples: bias %, RMSE,
  worst error (g), RMS log error.
- **Secondary results:** every non-primary candidate on tumours is secondary. Choosing among them after the tumour run
  is "tuned on tumours", not validated.

## 5. Setup-separation rule (user note 5)
- **Setup quantities:** log of the median adc1/adc2 height ratio of the cluster heads, and log |lag|.
- **Size measures:** log(value / amount) of each candidate at its chosen setting, plus the reference rows.
- **Separation of tumour samples (5) from all phantom samples (9):**
  - d = |difference of the means| / pooled within-group SD;
  - AUC (shown as max(AUC, 1 − AUC)).
- If a setup quantity has a larger d than every size measure, the report says first, before the candidate table,
  that part of the gap may come from the setup and not from the material.
- This rule decides only the order of the report.

## 6. Order and firewall
1. Stage A: inputs frozen, self-check, contract test, this file.
2. Setup table.
3. Pictures.
4. Candidates on the phantom, Big pieces and synthetic sets only.
5. `evaluate.py select`: the freeze.
6. The tumour set, run once.
7. `evaluate.py holdout`.
8. The report.

A fix after the hold-out means the hold-out is run again, and both numbers are reported.

## Amendment (12 November 2026, before any candidate number was computed)
- Quiet-line baseline: if less than 1 s is available before (or after) a window, the first (or last) 5 s inside the
  window is used. This happens for the one-pass recordings whose window reaches the start or the end of the file.
- The flow noise of the synthetic set is the Big pieces water group from 281 s to the end of the recording (336.5 s),
  because the file ends before 341 s.

## Amendment 2 (12 November 2026, after the candidate tables were computed on phantoms, Big pieces and synthetic data,
## before any selection, freeze or tumour run; reported by the family checks)
- The quiet stretch (for the quiet-line baseline and the quiet noise) was simply the 5 s next to the window and could
  contain material: recording 1 pass 3 gave a quiet noise of 214 counts (about 1 elsewhere). Now, on each side, it is
  the 5 s stretch within 30 s outside the window, not touching a channel-2 plateau, with the lowest mean block maximum
  of adc2 (common.quiet_stretch). The fallbacks are unchanged.
- The isolated-pulse fallback (pooling the passes of a recording) is not used for the Big pieces groups: they are
  different materials, not passes of one sample.
- All family tables and the context tables were computed again after this change.
