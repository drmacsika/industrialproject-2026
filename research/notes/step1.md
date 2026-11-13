# Step 1: what are the wide peaks?

Made by `scripts/step1_pictures.py` (seed 20261112, about 50 s, every head is used; no sampling was needed).
All paths below are relative to `research/`. The medians, counts and shares quoted below from the event table are
kept in `tables/wide_events_summary.csv`; the full event table is not in the repository (see `README.md`).

## Short answer

- **Not noise.** Wide detections sit hundreds of counts above the baseline, and the flow artefacts of the Big pieces
  water and zero windows never go above about 51 counts.
- **Not separate pieces either.** A wide detection is almost never a piece of its own.
- **They are long stretches of real material that pass both sensor spots slowly**: slow pieces, and slow pieces
  merged together. On adc1 they show the same raised level at their own (long) delay.
- **A small part looks stuck:** seen on adc2 only.
- The widths are wide because **many detections ride on one long stretch** above 85 counts. They are not wide
  because the typical counted piece is wide.

## 1. The "median width" is a detection count effect

`tables/step1_width_check.csv`: the program's `width_ms`, as the median over valid detections and over cluster heads.

| group | valid detections | cluster heads | detections per cluster | median width, all detections | median width, heads |
|---|---|---|---|---|---|
| phantom high (5 samples) | 10604 | 5785 | 1.8 | 42 ms | 24 ms |
| phantom middle (4 samples) | 1748 | 334 | 5.2 | 132 ms | 27 ms |
| tumour (10 recordings) | 7305 | 1112 | 6.6 | 146 ms | 23 ms |

(The 5785 phantom-high heads count every head in the recordings; the event analysis below uses the 4333 heads inside
the pass windows.)

- The counted unit (the cluster head) has the same median width in all three groups: about 23 to 27 ms. The
  single-piece template has a full width at half height of 18 ms.
- Only 3 to 4% of heads have `width_ms` ≥ 150 ms in every group.
- The 131 to 176 ms medians come from detections that are not heads.

`tables/step1_wide_detections.csv`: the detections with `width_ms` ≥ 150 ms (17% / 42% / 48% of valid detections in
phantom high / middle / tumour) sit on runs where adc2 stays above 85 counts.

| group | runs that hold wide detections | median run length (per detection) | median detections on the same run | runs that give only one cluster | share of all heads on these runs | runs with no adc1 level (< 0.25 of expected) |
|---|---|---|---|---|---|---|
| phantom high | 105 | 328 ms | 46 | 65% | 6% | 0% |
| phantom middle | 30 | 652 ms | 103 | 97% | 7% | 3% |
| tumour | 155 | 361 ms | 56 | 96% | 11% | 8% |

- A run of a few hundred ms has dozens of small ripples above 85. Each ripple is a detection with a capped width of
  about 200 ms. They are closer than 50 ms, so they become **one cluster**.
- Most of these runs have a matching raised level on adc1: material passing both spots. The adc1 level is measured
  relative to the pass gain, over the run shifted by delays from 0.5 × |pass lag| up to 1 s.
- Per sample, phantom middle sample 6 alone holds 530 of the 738 wide middle detections, and 32% of its wide
  detections have no adc1 level. One run of about 1.07 s, classed stuck, holds a large part of them (see the wide
  windows).
- Phantom middle samples 7 to 9 hold 62, 97 and 49.
- In the tumours, the wide detections are mostly in high_2gr (1055), high_3gr (704), high_1gr_2 (422) and
  high_1gr_1 (405). high_1gr_1_resuc has none.
- **What this means for the count:** a long stretch of material counts as one cluster, however much material it
  holds.

## 2. Classes of the cluster heads (events)

Event = the run around a threshold-85 cluster head where the 2 ms smoothed adc2 stays ≥ 0.5 × head height (searched
±2 s, no cap). Wide = duration > 3 × |pass lag|. "pooled" = all heads together; "mean" = the mean over samples
(phantoms) or recordings (tumour). Full numbers per pass, sample and recording: `tables/step1_fractions.csv`.

| group (units, heads) | wide share pooled / mean | single | merged | stuck | dense train | slow bump | unclear |
|---|---|---|---|---|---|---|---|
| phantom high (5 samples, 4333) | 17% / 23% | 65% | 29% | 1.1% | 0% | 0% | 4.5% |
| phantom middle (4 samples, 334) | 42% / 50% | 51% | 44% | 3.3% | 0% | 0.3% | 1.8% |
| tumour (10 recordings, 1112) | 38% / 40% | 46% | 44% | 6.1% | 0.1% | 0% | 3.6% |

Wide heads only:

| group (wide heads) | single (= a slow single piece) | merged | stuck | dense train / slow bump |
|---|---|---|---|---|
| phantom high (728) | 51% | 43% | 7% | 0.1% |
| phantom middle (140) | 45% | 46% | 8% | 0.7% |
| tumour (422) | 37% | 47% | 16% | 0.2% |

Per sample (phantoms), the wide share of the heads is:

| sample | phantom high | sample | phantom middle |
|---|---|---|---|
| 1 (huge, 1827 heads) | 24% | 6 (109 heads) | 63% |
| 2 (1350) | 6% | 7 (156) | 20% |
| 3 (676) | 17% | 8 (34) | 56% |
| 4 (377) | 9% | 9 (35) | 60% |
| 5 (103) | 56% | | |

So the pooled phantom-high number is mostly sample 1.

Per tumour recording, the wide share runs from 15% (high_1gr_1_resuc) to 53% (high_1gr_1). Among wide heads the stuck
share runs from 8% to 26% (high_1gr_2).

**Wide heads are slow pieces.** Their adc1 copy is not at the pass lag; the correlation there has a median of 0.06 /
0.14 / −0.17. The copy is at their own delay: a median own delay of 50 / 42 / 61 ms against a pass lag of 8 to 14 ms.

- The duration divided by the own delay has a median of 1.05 / 1.14 / 0.89. That is the same as for normal-speed
  single pieces (about 0.9 to 1.0).
- So a wide head is long because it moves slowly, by about the same factor in duration and in delay. The program
  does not see this: `delay_ms` is cut at 25 ms, and the pass lag from the cross-correlation is set by the many fast
  narrow pieces.
- Picture: `pictures/step1_descriptors.png`, lower left.
- **This corrects an earlier fact.** "The transit lag is 10 to 22 ms in all groups, so the wide peaks are not slow
  pieces" holds for the pass as a whole, not for the wide events.

**Very long heads (≥ 150 ms):**

| group | heads ≥ 150 ms | stuck (no lagged adc1 copy) |
|---|---|---|
| phantom high | 62 (1.4%) | 13 |
| phantom middle | 16 (4.8%) | 4 |
| tumour | 63 (5.7%) | 35 |

These hold a large part of the wide detections.

**Tumours versus phantoms:**
- Tumours have more stuck events (16% of wide heads against 7 to 8%).
- At wide detections the program baseline sits higher in tumours: median +25 counts above the quiet line, against
  about 0 in phantoms. The long stretches pull the 10.5 s rolling median up.
- The shapes of the heads match the phantom-high template in all three groups: `pictures/step1_overlay.png`. The
  median tumour head has slightly broader shoulders.

**Narrow phantom-high peaks, for comparison:** 83% of phantom-high heads are not wide.

- Of all phantom-high heads, 65% look like an isolated phantom-high pulse ("single") and 29% are short merges of 2 to
  5 pieces.
- 0% are artefacts.
- So the narrow phantom-high peaks are separate pieces or small merges, at normal speed.

## 3. What threshold 20 adds

"Extra20" = threshold-20 cluster heads more than 50 ms from every valid threshold-85 detection.

- **Inside the 18 wide windows** threshold 20 adds almost nothing: 3 extra heads in total (phantom high 1 stuck;
  phantom middle 1 merged, 1 artefact; tumour 0). The wide stretches are already far above 85. The 36 random windows
  have 34 extras.
- **Over all pass windows:**

  | group | extra heads | share of the threshold-85 heads | at most 51 counts high |
  |---|---|---|---|
  | phantom high | 1083 | 25% | 75% |
  | phantom middle | 356 | 107% | 60% |
  | tumour | 866 | 78% | 75% |

  - Classed as flow artefact (short spike ≤ 8 ms and ≤ 51 counts): 19% / 21% / 11%.
  - Classed as a piece shape (single or merged): 72% / 66% / 80%.
  - Classed as stuck: 4% / 7% / 8%.
- So most extra heads look like small real pieces. Up to about one in five looks like a flow artefact; in the mean
  over phantom-middle samples it is one in four.

## 4. How the rules were fixed (no tumour data)

The rules are in `tables/step1_rules.json`. The script writes them, and reads them back, **before** the tumour
recordings are opened. They are fixed from the phantom passes, the synthetic merges and the Big pieces recording only.
The design changes listed below were also made while looking only at phantom, synthetic and Big pieces numbers.

- **Template:** the median of 4654 height-normalised isolated phantom-high pulses (`common.isolated_pulses`),
  matched to their positions by their exact height. FWHM 18.3 ms.
- **Artefact:** height ≤ 51 counts (97.5th percentile of the 64 threshold-20 heads in the water and zero windows) and
  duration ≤ 8.1 ms. The duration limit is the Youden cut between artefacts and isolated pulses, J = 0.81.
- **Copy (wide events only):** the best correlation of adc2 with adc1 shifted by the event's own delay is ≥ 0.61.
  - The own delay is searched with the sign of the pass lag, from 0.5 × |pass lag| to max(2 × |pass lag|,
    2 × duration), at most 250 ms.
  - The 0.61 is the Youden cut between the real correlation and a null correlation (adc1 taken 1 to 3 s away) of the
    1235 phantom wide events.
  - Without a copy, a wide event is "stuck".
- **Single:** one maximum (sub-maxima need prominence ≥ 0.2 × height), and a one-template residual ≤ 0.12 (Youden cut,
  isolated pulses against synthetic merges), and duration / own delay ≤ 2.03 (97.5th percentile of isolated pulses).
  - Single and wide = a slow single piece.
- **Merged:** residual with up to 5 templates ≤ 0.45 (97.5th percentile of 1200 synthetic merges).
  - The merges are 2 to 5 **real isolated pulses**, spaced 9 to 50 ms, with heights 0.3 to 1, plus water flow noise
    and a lagged adc1 copy.
  - Merges of the median template alone were too regular: real single pulses vary a lot in width.
- **Template fits:** each fit uses the template at normal speed or stretched by |own delay| / |pass lag|, whichever
  fits better.
- **Dense train / slow bump:** wide, with a copy, and not fitted by 5 templates; ≥ 3 maxima = dense train, otherwise
  slow bump.
- **Reference check:**

  | reference set | classed as expected |
  |---|---|
  | isolated pulses | 63% single (30% merged) |
  | synthetic merges | 78% merged (19% single) |
  | flow artefacts | 91% artefact |

  The short single/merged split is therefore only about 70 to 80% right. The wide classes do not depend on it much.

## 5. Scope of the description

- The single/merged split of short events is fuzzy (see the reference check). A merge of pieces with no dip between
  them looks like one wider piece.
- With a stretchable template and up to 5 copies, almost every wide event with a copy fits as "single" or "merged".
  So **dense train and slow bump almost never occur (≤ 1%)**.
  - The method does not tell a smooth slow bump of material apart from 1 to 5 overlapping slow pieces.
  - Both have a lagged adc1 copy at a delay about equal to their length. "Slow material" is the safe reading.
- The copy test has little power for narrow events in dense flow: a random adc1 stretch often correlates too. It is
  used for wide events only.
- Delays longer than 250 ms are not searched. Some "stuck" tumour events may be very slow pieces whose adc1 copy comes
  later. One context strip, high_1gr_3_resuc at 58.8 s, shows a big adc1 bump about 0.6 s later.
- The Big pieces pieces (45 heads, check only) are mostly "unclear" (60%). They are short and their shape is not the
  phantom-high template. So the classes are tied to phantom-like pieces.
- Several heads can share one event (1 to 2% of heads).
- Events are classed per cluster head. The analysis of the wide detections (section 1) is descriptive, with no class
  rule.
- The adc1 level of a run uses the pass gain and the best of 24 delays, which pushes it up a little.
- Tumour amounts were not used anywhere. Tumour numbers are per recording (no sample field).

## Pictures

- 12 random 1 s windows per group:
  - `pictures/step1_phantom_high_random.png`
  - `pictures/step1_phantom_middle_random.png`
  - `pictures/step1_tumour_high_random.png`
- The 6 widest stretches per group (largest rolling median `width_ms` of 15 detections; ties broken by the uncapped
  half-height duration; at least 6 s apart; spread over recordings):
  - `pictures/step1_phantom_high_wide.png`
  - `pictures/step1_phantom_middle_wide.png`
  - `pictures/step1_tumour_high_wide.png`
- 6 s context strips of the wide windows:
  - `pictures/step1_phantom_high_wide_context.png`
  - `pictures/step1_phantom_middle_wide_context.png`
  - `pictures/step1_tumour_high_wide_context.png`
- Overlay of 50 random heads per group: `pictures/step1_overlay.png`
- Rules and descriptors: `pictures/step1_descriptors.png`
- Classes per sample and recording: `pictures/step1_classes.png`

In the windows, adc1 is drawn shifted by the **pass** lag and divided by the pass gain. Slow events therefore show
their copy before (phantoms) or after (tumours) the adc2 bump, not on top of it.

## Tables

- `tables/wide_events_summary.csv`: the numbers quoted here from the event table (one row per event, threshold-85
  heads and threshold-20 extras; not in the repository).
- `tables/step1_fractions.csv`
- `tables/step1_rules.json`
- the reference check: `tables/step1_rules.json`, under `reference_check` (the table of reference events is not in
  the repository)
- `tables/step1_width_check.csv`
- `tables/step1_wide_detections.csv`
- `tables/step1_picture_windows.csv`
- `tables/step1_passes.csv`
