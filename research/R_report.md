# A measure of size that does not depend on brightness: report of the checking

This report is about one question: can one line turn the peaks of a recording into an amount for phantoms and for
tumours alike? I describe what I did, what I found, how I checked my own work, and what I recommend. All paths are
relative to this folder (research/). No program file was changed during this work, and the recordings were only read.

## 1. The question and why it matters

The sensor sees light from a dye in the sucked-up material. Every piece that passes the sensor makes a peak, and the
program counts the peaks as peak groups ("clusters"). More dye gives taller peaks. So the height of a peak depends on
how much the material glows, and not only on how much material there is. A dim material gives shorter peaks, some of
them fall under the threshold of 85 counts, and the count drops.

This matters because the program's line for phantoms does not fit the tumours: the tumours give fewer clusters per
gram than the phantoms give per ml. The program's own slopes, at threshold 85, are 113.6 clusters per ml for phantom
high, 37.3 for phantom middle and 67.6 per g for tumour (`tables/selfcheck.csv`). If a measure did not depend on
brightness, one line might fit all three groups. I tested whether such a measure exists among a list of candidates.

Some words used below:
- **phantom high, phantom middle:** made-up samples with a high or middle concentration of dye; **tumour:** tumour
  samples, all high concentration.
- **pass:** one suction pass; a recording can hold several.
- **cluster head:** the tallest detection of a peak group; the program counts one per group.
- **adc1, adc2:** the two sensor channels. The program finds peaks on adc2; adc1 sees the same piece a little later.
- **lag, delay:** the time between a piece on adc2 and its copy on adc1. It tells how fast the material moves.
- **hold-out:** data kept aside and used once, at the end, to test choices made without it.

## 2. What I did

1. **I fixed the rules before looking at tumours.** I wrote a plan (`preregistration.md`) on 12 November 2026,
   after a self-check of the program's numbers and before any candidate number was computed. It fixes the data, the
   candidate measures, their settings and how they are judged.
2. **I looked at the signals.** I drew windows of phantom and tumour signals to see what the wide peaks are (step 1,
   section 4.4). This step opened unlabelled tumour signals, in runs that were not logged. Its rules were saved before
   the tumours were classified, and no other script reads its outputs.
3. **I listed the candidate measures** (section 3). The list was written when the program's tumour and phantom slopes
   were already known.
4. **I chose the settings on the phantoms only.** For each candidate I tried a small grid of settings on phantom high
   and phantom middle, and kept the best one by a rule fixed in advance.
5. **I froze the choices.** A file (`frozen_rules.json`) holds the choices and a sha256 hash of the plan and of every
   script. The scripts refuse a tumour run before the freeze or after any change.
6. **I ran the tumours once, as a hold-out.** After the first run I found a bug: two candidates (burst length and the
   Campbell rate) had an empty setting name and had been left out of the results table and of the pool for the
   primary candidate. I fixed it and froze again with no choice changed. The new freeze overwrote the first freeze
   file, so its hashes are lost; `frozen_rules.json` keeps a log of the reason and of the earlier primary. Then I ran
   the hold-out again. Run 1 (`tables/candidates_run1.csv`) and run 2 agree exactly on all 20 rows they share; run 2
   only adds the two missing rows. The whole grid, not only the frozen settings, was also run on the tumours; those
   extra rows are reported as secondary only.
7. **I compared** the three groups with each candidate (section 4.3) and wrote this report.

**Data.**
- phantom high: 5 samples, 14 passes, 1 to 4 ml;
- phantom middle: 4 samples, 5 passes, 1 to 3 ml;
- tumour: 5 samples, 10 recordings, 1 to 3 g. 1 g of tumour is compared with 1 ml of phantom.

The facts come from `manifest.csv`, frozen at the start (the frozen copy is not in the repository).

**How a candidate is judged.**
- One value per sample: the mean of its passes or recordings. The slope of a group is the geometric mean of value ÷
  amount. The program's own fit (a line through zero on the passes, "pass fit") is shown next to it.
- **Choice of settings, on the phantoms only:** one line through zero for phantom high and middle together, leave one
  sample out, and the root mean square of the log errors. A one-standard-error rule keeps the default setting when it
  is as good. The honest phantom error is nested: the setting is chosen again inside every fold.
- **Primary candidate:** among the candidates whose value stays within 0.85 to 1.15 under synthetic dimming, the one
  with the lowest nested phantom error.
  - Synthetic dimming: the phantom-high passes are rebuilt at 0.3 × their brightness, with real flow noise from the
    water group of the Big pieces recording added.
  - Only time above level (c) and occupancy (f3) passed this test. Burst length (d) also kept its value under
    dimming, but it was not eligible as primary, because it depends on how long the operator sucked.
- **Errors:** "bias %" is exp(mean of the log errors) − 1. LOSO means leave one sample out.
- **Verdicts:** "fits" when the 90% interval of the ratio to phantom high lies inside 0.85 to 1.15, "fails" when it
  lies outside, "inconclusive" otherwise. The intervals are printed, so another margin can be applied without
  running anything again.
- **Not tuned on tumours:** every candidate other than the primary is secondary. Choosing one of them now because of
  its tumour result would be tuning on tumours, not testing.

## 3. The candidate measures

All candidates are defined in `preregistration.md`, section 3. The grid and the default setting were fixed before any
candidate number was computed.

| | Candidate | Why it could be independent of brightness |
|---|---|---|
| (a) | relprom: maxima whose prominence is at least r × their height (above a floor of 40 or 85 counts) | a ratio does not change when the signal is scaled |
| (b) | maxima: local maxima after smoothing over 2, 5, 10, 20 or 50 ms | the number of maxima does not depend on the scale above the floor |
| (c) | tabove: time above f × H, where H is the 90th percentile of the peak heights in the window; with or without division by the transit time (\|lag\|, or the program's median \|delay\|) | the level moves with the window's own brightness |
| (d) | burst length: 5% to 95% of the signal; spacing as a diagnostic | a share of the total is scale-free (but it depends on how long the operator sucked) |
| (e) | adc1/adc2 ratio per peak | the brightness cancels; but it is not an amount, so it is used as a setup quantity only (section 4.1) |
| (f1) | intH: signal integral ÷ H | brightness cancels in the ratio; a volume-type measure |
| (f2) | unitarea: signal integral ÷ the area of one isolated pulse in the same pass | a count of "standard pieces" that ignores overlap |
| (f3) | occup: Poisson occupancy count from the time above f × H | relative level, corrects for overlap |
| (f4) | campbell: shot-noise rate, mean² / variance × pulse factors | scale-free in theory, tolerates overlap |
| (f5) | coinc: maxima with a copy on adc1 at the lag | relative rules only; rejects artefacts seen on one channel |
| (f6) | clusters × (median head height / 250)^β, with β fitted on the phantoms | an explicit brightness correction |

The program's own counts at thresholds 85, 50, 40, 30 and 20, and its two cross-checks (summed height, height ÷
delay), are reference rows. The results table (section 4.3) has 22 rows, the same rows as `tables/candidates.csv`:
10 candidates at their frozen settings, 4 other settings of (c) and (f1), and 8 reference rows of the program. Candidate
(e) is used as a setup quantity, not as a row.

## 4. What I found

### 4.1 Short answer

- **The tumour recordings differ from the phantoms in a setup quantity more than in any size measure** (section
  4.2). The rule fixed in advance (`preregistration.md`, section 5) puts this finding first.
- **No candidate passed.** The test: one straight line through zero for phantom high, phantom middle and tumour, with
  a 90% interval inside ±15%.
- **The primary candidate fails on the tumours.** It was chosen in advance from the phantoms only: the time above
  0.1 × the window's typical peak height, divided by the median channel delay. It is insensitive to brightness
  (synthetic dimming to 0.3 keeps 0.99 of the value). It puts phantom middle near phantom high (0.94), but with a wide
  interval (0.63 to 1.40). On the tumours it reads 2.2 times too high.
- **The count-based candidates fail between phantom middle and phantom high.** They keep the program's problem in a
  smaller form: dimmer material gives fewer counts.
- **Recommendation:** keep the cluster count with one line per material, and say in every report that a line made on
  one material (and possibly one setup) does not carry over to another.

### 4.2 The setup finding

- **The adc1/adc2 height ratio separates every tumour sample from every phantom sample.**
  - The ratio is that of the cluster heads at threshold 85.
  - Tumours: median 0.35 (sample means 0.31 to 0.40; single recordings 0.21 to 0.46).
  - Phantoms: 0.19 (single passes 0.16 to 0.23), with high and middle the same.
  - The sample means do not overlap at all (AUC 1.00; d = 7.2). One tumour recording (0.21) lies inside the range of
    the phantom passes.
  - d is the difference of the mean logs divided by the spread inside the groups. AUC is the chance that a random
    tumour sample lies above a random phantom sample (shown as the larger of AUC and 1 − AUC).
  - No size measure separates the tumours from the phantoms this well. The largest is d = 3.5, for the time above a
    level; the cluster count at threshold 85 has d = 0.09.
- **The transit time does not separate them.**
  - |lag| from the adc1/adc2 cross-correlation: tumours 11.4 ms, phantoms 13.1 ms (AUC 0.60).
  - The sign of the delay is opposite: adc1 first for the phantoms, adc2 first for the tumours. The direction has also
    flipped between earlier sessions, so the sign alone does not show a changed setup. I used only the absolute
    delay. The earlier sessions (adc2 first in Big pieces and the 2high files, adc1 first in session_1 and
    good_data_hig) are known from the project team; only Big pieces is part of this study's data.
- **The setup is not confirmed.** The ratio difference may come from the setup (sensor gain, position, optics) or from
  the material (how tumour pieces light the two spots). These data do not tell which.
- **What this means:** part of the gap between tumour and phantom may come from the setup and not from the material.
  Only the height ratio separates the groups; the delay does not.
- Tables: `tables/setup_separation_final.csv`, `tables/setup_quantities.csv`. The same table made before the hold-out
  is `tables/setup_separation.csv`.

### 4.3 Table of all candidates

Settings as frozen. Ratios to phantom high, per-sample estimator, with the 90% interval (verdict); "pass fit" = the
program's estimator.

- **Hold-out:** the line made on phantom high and middle together, used on the 5 tumour samples (bias, RMSE and worst
  error in g).
- **LOSO:** leave-one-sample-out RMSE inside each material (high ml / middle ml / tumour g).
- **Dimming:** value at 0.3 brightness ÷ value at full brightness (median of 14 passes).
- **Samples behind every row:** high 5 samples / 14 passes, middle 4 / 5, tumour 5 / 10 recordings.

| candidate, setting | slope H /ml, M /ml, T /g | tumour / high [90%] | middle / high [90%] | pass fit T/H, M/H | hold-out bias, RMSE, worst (g) | LOSO H / M / T | nested phantom error | dimming ×0.3 |
|---|---|---|---|---|---|---|---|---|
| **(c) tabove f=0.1 ÷ delay (primary)** | 267, 251, 577 | 2.16 [1.69, 2.78] fails | 0.94 [0.63, 1.40] inconcl. | 1.80, 0.86 | +122%, 1.85, 2.78 | 0.12 / 0.53 / 0.58 | 0.31 | 0.99 |
| (c) tabove f=0.1, no division | 5.4, 4.1, 9.8 s | 1.81 [1.33, 2.46] fails | 0.75 [0.51, 1.10] inconcl. | 1.47, 0.86 | +106%, 1.57, 2.21 | 0.13 / 0.65 / 0.67 | – | 0.99 |
| (c) tabove f=0.1 ÷ \|lag\| | 403, 489, 960 | 2.38 [1.57, 3.61] fails | 1.21 [0.72, 2.05] inconcl. | 1.92, 1.29 | +119%, 1.97, 3.19 | 0.63 / 1.11 / 0.85 | – | 0.87 |
| (f3) occup f=0.25 | 174, 153, 287 | 1.65 [1.27, 2.14] fails | 0.88 [0.65, 1.17] inconcl. | 1.41, 0.80 | +75%, 1.29, 1.96 | 0.44 / 0.43 / 0.41 | 0.31 | 0.96 |
| (f1) intH ÷ delay | 130, 102, 242 | 1.86 [1.41, 2.45] fails | 0.79 [0.52, 1.18] inconcl. | 1.52, 0.73 | +107%, 1.72, 2.95 | 0.18 / 0.55 / 0.67 | 0.37 | 0.79 |
| (f1) intH ÷ \|lag\| | 197, 201, 399 | 2.03 [1.30, 3.15] fails | 1.02 [0.59, 1.77] inconcl. | 1.62, 1.11 | +101%, 1.87, 3.31 | 0.69 / 1.28 / 0.93 | – | 0.71 |
| (f1) intH, no division | 2.7, 1.7, 4.1 | 1.55 [1.13, 2.13] inconcl. | 0.62 [0.41, 0.96] inconcl. | 1.24, 0.73 | +91%, 1.44, 2.32 | 0.16 / 0.84 / 0.73 | – | 0.79 |
| (f2) unitarea | 252, 193, 257 | 1.02 [0.81, 1.27] inconcl. | 0.76 [0.47, 1.23] inconcl. | 0.85, 0.60 | +15%, 0.33, 0.66 | 0.43 / 0.70 / 0.42 | 0.32 | 0.73 |
| (f6) clusters × height^−1.5 | 70, 66, 69 | 0.98 [0.72, 1.33] inconcl. | 0.94 [0.75, 1.18] inconcl. | 0.83, 1.00 | +1%, 0.48, 0.70 | 0.18 / 0.56 / 0.59 | 0.19 | 2.47 |
| (a) relprom r=0.5, floor 40 | 152, 69, 107 | 0.70 [0.62, 0.79] fails | 0.45 [0.36, 0.57] fails | 0.65, 0.46 | 0%, 0.20, 0.38 | 0.18 / 0.28 / 0.24 | 0.47 | 0.81 |
| (b) maxima k=10 ms, floor 40 | 154, 68, 112 | 0.73 [0.64, 0.83] fails | 0.44 [0.38, 0.52] fails | 0.67, 0.45 | +5%, 0.19, 0.30 | 0.19 / 0.22 / 0.27 | 0.47 | 0.78 |
| (f5) coinc r=0.5 | 96, 38, 75 | 0.78 [0.59, 1.03] inconcl. | 0.39 [0.28, 0.54] fails | 0.72, 0.39 | +18%, 0.30, 0.45 | 0.55 / 0.47 / 0.18 | 0.59 | 0.83 |
| (d) burst length (5–95%) | 49, 32, 73 s | 1.47 [1.08, 2.02] inconcl. | 0.64 [0.44, 0.93] inconcl. | 1.18, 0.52 | +79%, 1.15, 1.57 | 1.19 / 0.65 / 0.52 | 0.38 | 0.99 |
| (f4) campbell | 257, 317, 603 | 2.34 [1.73, 3.18] fails | 1.23 [0.39, 3.91] inconcl. | 1.97, 2.76 | +114%, 1.81, 2.50 | 0.38 / 9.21 / 0.54 | 0.65 | 0.76 |
| program clusters T85 | 113, 36, 71 | 0.63 [0.57, 0.70] fails | 0.32 [0.29, 0.35] fails | 0.59, 0.33 | +5%, 0.13, 0.23 | 0.08 / 0.12 / 0.19 | – | 0.64 |
| program clusters T50 | 120, 50, 86 | 0.72 [0.65, 0.80] fails | 0.42 [0.35, 0.50] fails | 0.67, 0.43 | +6%, 0.14, 0.19 | 0.10 / 0.35 / 0.21 | – | 0.81 |
| program clusters T40 | 124, 55, 93 | 0.75 [0.67, 0.84] fails | 0.44 [0.36, 0.54] fails | 0.70, 0.46 | +8%, 0.15, 0.21 | 0.09 / 0.37 / 0.23 | – | 0.84 |
| program clusters T30 | 128, 61, 103 | 0.81 [0.70, 0.93] inconcl. | 0.48 [0.39, 0.58] fails | 0.76, 0.47 | +12%, 0.20, 0.33 | 0.12 / 0.43 / 0.22 | – | 0.87 |
| program clusters T20 | 135, 72, 119 | 0.89 [0.75, 1.04] inconcl. | 0.53 [0.40, 0.71] fails | 0.82, 0.51 | +17%, 0.26, 0.45 | 0.18 / 0.59 / 0.27 | – | 0.90 |
| program clusters T85, in-plateau detections counted | 115, 37, 77 | 0.67 [0.60, 0.75] fails | 0.32 [0.30, 0.35] fails | 0.63, 0.33 | +10%, 0.16, 0.33 | 0.10 / 0.12 / 0.20 | – | 0.64 |
| program summed head height T85 | – | 0.48 [0.43, 0.53] fails | 0.15 [0.14, 0.17] fails | 0.48, 0.16 | +10%, 0.25, 0.46 | 0.10 / 0.32 / 0.18 | – | 0.26 |
| program height ÷ delay T85 | – | 0.69 [0.57, 0.83] fails | 0.20 [0.15, 0.26] fails | 0.73, 0.19 | +41%, 0.96, 1.51 | 0.07 / 0.54 / 0.29 | – | 0.29 |

The pass-fit slopes of the program clusters at threshold 85 are exactly 113.6, 37.3 and 67.6 (pass-fit ratios 0.59 and
0.33), the program's own slopes (`tables/selfcheck.csv`). The per-sample estimator gives 113, 36 and 71.

**Why a small hold-out error is not a pass.**
- For the program clusters, the joint phantom line lies between phantom high and phantom middle (middle is 3 times
  lower). The tumours happen to lie between them too.
- The tumour error is therefore small (bias +5%) while one line clearly does not fit the two phantoms: middle / high
  is 0.32, which fails.
- The hold-out number means something only when middle / high fits.

**The plateau cross-check is reproduced.** Counting the in-plateau detections as well moves the tumour / phantom-high
ratio (pass fit) only from 0.59 to 0.63. Plateau removal is not the main cause of the gap.

All columns, every per-sample ratio and the leave-one-out ranges of the ratios are in `tables/candidates.csv`,
`tables/per_sample.csv` and `tables/holdout.csv`. The phantom-only selection numbers for every setting are in
`tables/selection_grid.csv`. The other baseline and mask settings are in `tables/sensitivity.csv`.

**Checks of brightness and overlap that need no tumour data.**

| check | count candidates (a, b, f5, program) | level and time candidates (c, f3) | others |
|---|---|---|---|
| synthetic dimming to 0.3 (14 phantom-high passes) | 0.64 to 0.90: fewer counts when dimmer | chosen settings 0.96 to 0.99: independent of brightness (other settings of (c) down to 0.87) | f1 0.79, f2 0.73, f4 0.76, f6 2.47 (overcorrects) |
| Big pieces, 15 pieces each at high / middle / low brightness | low / high = 1.00 for (a), (b), (f5), T85 to T30 | not defined for "÷ delay" (no table); tabove without division: low / high 1.38 | – |
| re-suction ÷ first pass, same phantom sample (median; high 4 samples, middle 1) | high 1.14 to 1.81, middle 1.17 to 2.76: more counts when the flow is spread out | chosen settings 0.85 to 0.93; time without division 0.66 to 0.75 | – |

- The count candidates depend on brightness and on how much the pieces overlap: a re-suction pass of the same
  material gives more counts.
- The time candidates at their chosen settings are independent of brightness and change less between passes (0.85 to
  0.93), but they measure how long material stays in front of the sensor.
- The re-suction numbers rest on 4 phantom-high samples and 1 phantom-middle sample; in tumours the program count
  gives 0.93. So the overlap effect is suggested, not shown.
- The tumour material stays about twice as long per gram, consistent with the slow pieces of section 4.4. So time is
  not a measure of amount that carries over from phantom to tumour either.

### 4.4 The wide peaks (step 1)

Many detections are wide, sometimes hundreds of ms. I looked at them to see what they are. Details are in
`notes/step1.md`; the numbers quoted here from the event table are in `tables/wide_events_summary.csv`.

- **They are not noise.** Wide detections sit hundreds of counts above the baseline. The flow artefacts in the empty
  Big pieces groups never reach more than about 51 counts.
- **They are not separate pieces.** They are long stretches of real material, often several hundred ms, that pass both
  sensor spots slowly: slow pieces, single or merged.
  - The copy on adc1 comes at the event's own delay, about 42 to 61 ms, much longer than the pass lag of 8 to 14 ms.
    The duration divided by that own delay is about 1, as for a normal piece.
  - The program's `delay_ms` searches only ±25 ms, so it does not see this.
- **A small share looks stuck:** seen on adc2 only. It is 7% of the wide events in phantom high, 8% in phantom middle
  and 16% in tumours.
- **Why the median width is large.** One slow stretch carries dozens of small ripples above 85. Each ripple is a
  detection with a width capped at about 200 ms. They are closer than 50 ms and become one cluster.
  - Detections per cluster: phantom high 1.8, phantom middle 5.2, tumour 6.6.
  - The counted unit, the cluster head, has the same median width in all groups: 24, 27 and 23 ms.
  - So **one long stretch counts as one, however much material it holds.** This explains a large part of why the
    count per unit is low for the weak groups.
- **Wide events:** 22% of phantom high heads (mean over 5 samples), 50% for phantom middle (4 samples), 40% for
  tumour (10 recordings).
- **Threshold 20** adds almost nothing in these stretches (3 extra heads in 18 wide windows). Over all pass windows,
  the extra heads look mostly like small pieces (67 to 80%), and 11 to 21% look like flow artefacts.
- **Scope of this description:**
  - Telling a single piece from merged pieces is right on about 63 to 78% of the reference cases.
  - A slow smooth bump of material is not told apart from 1 to 5 overlapping slow pieces.

![Twelve random 1 s windows of phantom high, each centred on a cluster head](pictures/step1_phantom_high_random.png)

*Phantom high, 12 random windows. Look at the blue adc2 line and the dashed adc1 copy: most heads are short single
peaks or short merges of a few peaks, and each one has a copy on adc1 a few ms away. This is what a normal piece
looks like.*

![The six widest stretches of the tumour recordings](pictures/step1_tumour_high_wide.png)

*Tumour, the 6 widest stretches. Look at the rows of black dots: one long raised stretch of adc2 carries dozens of
detections, but only one or two green triangles (cluster heads). The orange adc1 line shows the same raised level,
so this is real material passing slowly, and the count gives it one cluster. In the two lower right panels adc1 has
no matching copy: these are "stuck" events.*

The 6-second strips around these windows are in `pictures/step1_tumour_high_wide_context.png`; the same pictures for
the phantoms are `pictures/step1_phantom_high_wide.png`, `pictures/step1_phantom_middle_wide.png` and their
`_context` versions, and `pictures/step1_phantom_middle_random.png` and `pictures/step1_tumour_high_random.png`.

![Fifty random cluster heads per group, height-normalised and laid on top of each other](pictures/step1_overlay.png)

*The counted unit has the same shape in all three groups. The black median of 50 random heads follows the dashed
single-piece template of phantom high in each panel; the tumour median has slightly broader shoulders. So the wide
peaks are not wide counted pieces: they are many detections on one stretch.*

![The rules of step 1 and the descriptors of the heads](pictures/step1_descriptors.png)

*Upper left: the real adc1 copy (blue and orange) scores high, a copy taken 1 to 3 s away (dashed) scores low; the
line at 0.61 is the copy rule. Lower left: the heads to the right of the dashed line are wide by the pass lag, but
their duration divided by their own delay stays near 1, like a normal piece: they are slow pieces.*

### 4.5 Low thresholds and false detections (step 4)

A lower threshold brings the tumour and phantom counts closer (section 4.3). I checked what the extra detections are,
on the Big pieces recording, whose groups are known: 15 pieces each at high, middle and low brightness, a zero group
of pieces with no dye, and a water group with no pieces. Details are in `notes/step4.md`.

The program's own analysis of "Big pieces [15-high] [15-middle] [15-low] [15-zero] [water]" was run once per threshold
(`tables/bigpieces_thresholds.csv`):

| threshold | zero (no dye): detections / clusters | water: detections / clusters | high | middle | low (15 expected each) |
|---|---|---|---|---|---|
| 20 | 23 / 18 | 48 / 46 | 22 | 32 | 16 |
| 30 | 13 / 12 | 13 / 13 | 15 | 22 | 15 |
| 40 | 7 / 7 | 0 | 15 | 18 | 15 |
| 50 | 3 / 3 | 0 | 15 | 18 | 15 |
| 85 | 0 | 0 | 15 | 15 | 15 |

- Every count in the empty groups is false, by definition. At thresholds 20 and 30 there are many. Water gives about
  50 false clusters per minute at threshold 20, against 14 to 17 real pieces per minute in a full group.
- **Zero:** the false detections are small, clean pulses with a copy on adc1 about 7 ms later. They look like dim
  pieces, up to 52 counts.
- **Water:** they are the tips of long shaking stretches where both channels rise together. The adc1 check does not
  remove them (43 of 48 confirmed at threshold 20).
- Water is clean from threshold 40, zero only from about 53. The middle group is right only at 85.
- An older threshold sweep of the program's demo command gives the same counts in all 25 cells.
- **Meaning:** a lower threshold brings tumour and phantom closer partly by adding counts that include false ones. The
  growing errors inside each material at low thresholds are consistent with this.

![The zero and water windows of the Big pieces recording, with the detections at thresholds 20, 30 and 40](pictures/step4_empty_windows.png)

*No dyed piece is in these windows, so every circle is a false detection. Look at how many grey circles (threshold
20) there are, how many orange ones remain at 30, and that only the zero window keeps red ones at 40.*

![False detections at threshold 20, 1 s around each](pictures/step4_false_t20.png)

*Left, zero: a single clean pulse of about 50 counts with a small adc1 copy, like a dim piece. Right, water: short
tips inside long shaking stretches where both channels move together.*

![Real pieces of the low group at threshold 20, drawn the same way](pictures/step4_real_low.png)

*For comparison, real dim pieces: one sharp adc2 peak of 100 to 250 counts and a clear adc1 copy a few ms later, on a
quiet line.*

## 5. Checks I made of my own work

I made three checks after the first draft of this report, and corrected the report after them.

- **Leakage audit.** Did tumour data reach the choices? Overall: pass, with concerns.
  - The selection was run again read-only: it read only phantom and synthetic tables, and no tumour row.
  - All 16 script hashes match. The tumour tables were made after the freeze (by file times, which can be set by
    hand).
  - The second freeze after hold-out run 1 changed no choice.
  - Concerns: the second freeze overwrote the first freeze file, so its hashes are lost, and the log keeps only the
    reason and the earlier primary (the old file should have been kept under another name first); the candidate list
    was written when the program's slopes were known; step 1 opened unlabelled tumour signals in runs that were not
    logged; the whole grid was run on the tumours. Section 2 states each of these.
- **Numeric re-check with separate code,** from the definitions only:
  - the primary measure on 3 passes (one per group) agrees within 0.0003%;
  - the relprom counts agree exactly;
  - the slopes, ratios, 90% intervals and hold-out numbers of the primary agree exactly;
  - the self-check slopes 113.59 / 37.26 / 67.56 agree;
  - the Big pieces water count at threshold 20 (48 detections, 46 clusters) agrees.
- **Claims check:** every number and sentence of the draft against the tables.
  - 469 of 470 table cells were right; 12 sentences were wrong, 2 unsupported and 10 overstated.
  - All were corrected: the ranges, the T30 verdict, the missing intH ÷ |lag| row, and weaker wording for the overlap
    claim and the setup claim.

## 6. What the results cover

**What the data show (on these samples):**
- The program's cluster count depends on brightness: 0.64 of the value at 0.3 brightness, in 14 synthetic passes.
- The wide peaks are slow stretches of real material that the count treats as one (section 4.4).
- No candidate fits one line for all three groups within ±15% (high 5 samples, middle 4, tumour 5):
  - every candidate that is independent of brightness in the synthetic test (time above level, occupancy, burst
    length) fails or is inconclusive on the tumours, reading 1.5 to 2.4 times high;
  - every count candidate fails on middle / high.
- The tumour samples differ from the phantom samples in the adc1/adc2 height ratio, with no overlap of the sample
  means (5 tumour samples, 9 phantom samples; section 4.2).

**What the data leave open:**
- Whether the count depends on overlap. Re-suction passes give 1.15 (high, 4 samples) and 1.17 (middle, 1 sample)
  times more clusters than the first pass, but the tumours give 0.93. This is suggested only.
- Whether some other measure would work. Only these candidates were tested.
- Whether the tumour difference comes from the material or from the setup. The setup is not confirmed.
- Any "fits": with 4 to 5 samples per group, the 90% intervals are about ±9% to ±56% wide (Campbell even wider).
  Several candidates are "inconclusive", not "fits":
  - unitarea: tumour 1.02 [0.81, 1.27], middle 0.76 [0.47, 1.23];
  - f6: tumour 0.98 [0.72, 1.33], middle 0.94 [0.75, 1.18].
  Both fail the synthetic brightness test (0.73 and 2.47), so their closeness to 1 is not brightness independence.
  They were not the primary, and choosing one of them now would be tuning on tumours.

**What the numbers rest on:**
- The tumour amounts come from file names: the manifest source says "file name (unconfirmed)". 1 g of tumour was
  compared with 1 ml of phantom.
- The 4 ml phantom disc measured about 4.3 ml (8%), according to the notes column of `manifest.csv`.
- The manifest has no field for first suction versus re-suction. For tumours I took this from the id ending `_resuc`,
  for these checks only.
- The synthetic dimming uses flow noise from another recording (Big pieces water).
- The Big pieces groups have no program tables, so the "÷ delay" settings are not defined there.
- The quiet-line baseline variant moves the tumour results a lot (for the primary, tumour / high 6.8). The baseline
  choice is therefore a large uncertainty for every integral and time-above-level measure on tumours (burst length is
  not affected). The program baseline was fixed in advance as the default.

## 7. What I recommend

Keep the clusters, and keep one line per material (as the program already does). Say in every report:
- a line made on one material (and possibly one setup) does not carry over;
- with 5 tumour samples, the tumour line has a typical error of about 0.17 g.

None of the candidates is ready to replace the count.

What each candidate that could still be useful would need in the program:
- **Time above a relative level (c), or occupancy (f3), as an extra cross-check of brightness.**
  - New code in `../suctionpeaks/volume.py`, or a new module working from the raw signal of each pass; the peaks
    table does not hold enough.
  - A per-pass H (90th percentile of the local-maximum heights) and the channel delay.
  - These measures are independent of brightness, so they could flag when a new recording is brighter or dimmer than
    the calibration. They are not independent of the material.
- **A per-event delay (from step 1).**
  - `../suctionpeaks/detect.py` would need a delay search much longer than ±25 ms (slow pieces have 40 to 60 ms
    delays), and a width search much wider than ±100 ms.
  - Then a measure could count slow stretches by their length ÷ their own delay. This is a new idea from step 1 that
    was not tested here.
- **A setup check.**
  - Report the adc1/adc2 height ratio and the delay of every recording (they are in the peaks tables already).
  - Warn when a recording to be estimated differs from its calibration recordings, as the program already does for the
    peak level.
  - This needs a small addition to `../suctionpeaks/checks.py` or `../suctionpeaks/estimate.py`.

## 8. How to reproduce

The scripts read frozen copies of the program's tables, made from our recordings. These copies are not in the
repository, and the scripts expect the folder name the work was done in; `README.md` in this folder explains both.
With that set up, from the project folder, with `.venv/bin/python`, `PYTHONDONTWRITEBYTECODE=1` and `MPLCONFIGDIR`
set to a scratch folder, the order is:

    python research/scripts/freeze_inputs.py
    python research/scripts/selfcheck.py
    python research/scripts/setup_table.py
    python research/scripts/step1_pictures.py
    python research/scripts/step4_bigpieces.py
    for f in prog counts levels pulse context; do for s in phantom bigpieces synthetic; do
        python research/scripts/run_measures.py --family $f --set $s; done; done
    python research/scripts/evaluate.py select
    for f in prog counts levels pulse context; do python research/scripts/run_measures.py --family $f --set tumour; done
    python research/scripts/evaluate.py holdout
    python research/scripts/setup_table.py --final
    python research/scripts/summarise_wide_events.py

The last script makes `tables/wide_events_summary.csv` from the full event table that `scripts/step1_pictures.py` writes.
