# Step 4: low thresholds on the empty groups of the Big pieces recording

Made by `scripts/step4_bigpieces.py` (about 5 s; seed 20261112 for the random picture windows). All paths below are
relative to `research/`.

The recording is "Big pieces [15-high] [15-middle] [15-low] [15-zero] [water]". Its group windows come from
`suctionpeaks.demo.BIG_PIECES_GROUPS`. "zero" holds pieces with no dye and "water" holds water only, so every
detection there is false. The recording ends at 336.5 s, so the water window is used from 281 s to 336.5 s, not to
341 s. The recording was opened with `common.safe_open`, and its cache files had the same size and time stamp at the
end of the run. Nothing was written to `cache/`.

For each threshold the program's own analysis (`suctionpeaks.pipeline.analyze`) ran once, as a full run. A detection
belongs to a group when its time is inside [start, end], both ends included, as in the program's demo. No detection
in this recording was inside a plateau at any threshold.

## Short answer

- **At threshold 20 the empty groups have more false detections than a full group has pieces.** Water has 48 false
  detections (46 clusters), and zero has 23 (18 clusters). A full group has 15 pieces.
- **Threshold 40 removes all false detections in water, but not in zero.** The tallest false detection in water is 39
  counts. In zero it is 52.5 counts, so zero is clean only from about 53 counts. At 85 both are clean.
- **The adc1 check does not remove them.** At threshold 20, 43 of the 48 false detections in water are confirmed on
  adc1, and 11 of the 23 in zero.
- **High and low are counted correctly from threshold 30. Middle is not:** it has 32 detections at 20, 22 at 30,
  18 at 40 and 50, and 15 only at 85.

## 1. Table

Full table: `tables/bigpieces_thresholds.csv`. "Valid" = valid detections and "clusters" = rows with `cluster_head`
True (detections closer than 50 ms are one cluster). "Per min" = valid detections per minute of the window.
"Confirmed" = valid detections confirmed on adc1.

Empty groups (every detection is false):

| threshold | zero valid | zero clusters | zero per min | zero confirmed | zero median height | water valid | water clusters | water per min | water confirmed | water median height |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 | 23 | 18 | 29.4 | 11 | 33.5 | 48 | 46 | 51.9 | 43 | 26.1 |
| 30 | 13 | 12 | 16.6 | 6 | 40.6 | 13 | 13 | 14.1 | 11 | 32.7 |
| 40 | 7 | 7 | 8.9 | 4 | 48.0 | 0 | 0 | 0 | 0 | - |
| 50 | 3 | 3 | 3.8 | 3 | 51.2 | 0 | 0 | 0 | 0 | - |
| 85 | 0 | 0 | 0 | 0 | - | 0 | 0 | 0 | 0 | - |

The 15-piece groups (valid detections / clusters; 15 expected each):

| threshold | high | middle | low |
|---|---|---|---|
| 20 | 22 / 22 | 32 / 29 | 16 / 16 |
| 30 | 15 / 15 | 22 / 21 | 15 / 15 |
| 40 | 15 / 15 | 18 / 18 | 15 / 15 |
| 50 | 15 / 15 | 18 / 18 | 15 / 15 |
| 85 | 15 / 15 | 15 / 15 | 15 / 15 |

- At threshold 20, a full group has about 14 to 17 real pieces per minute. False clusters come at 23 per minute in
  zero and 50 per minute in water. In water, more than three quarters of the threshold-20 count is false.
- The median heights of the cluster heads in the full groups do not change much with the threshold: high 939 to 1035,
  middle 347 to 477, low 196. The heads are the real pieces. In middle at threshold 20, the median height of all valid
  detections falls to 78 counts because of the extra small detections.

**Older demo sweep.** An older threshold sweep of the program's demo command (not in the repository) kept the threshold-20 detections that were at or above
each height. Its counts are **the same** as the valid detections of the separate runs here, in all 25 cells
(thresholds 20, 30, 40, 50 and 85, five groups). Column `valid_minus_old` is 0 everywhere. The expected small
difference does not happen on this recording.

## 2. What the false detections look like

Pictures:
- `pictures/step4_empty_windows.png`: the whole zero and water windows, both channels, with the detections at
  20, 30 and 40.
- `pictures/step4_false_t20.png`: 8 one-second windows around false threshold-20 cluster heads (the 2 tallest and 2
  random in each window).
- `pictures/step4_real_low.png`: 4 real low-group pieces, drawn the same way, to compare.

The windows are listed in `tables/step4_picture_windows.csv`. Numbers for each false cluster head (and, to compare, for
the threshold-85 heads of high, middle and low) are in `tables/bigpieces_false_t20.csv`.

They are **not single-sample spikes and not slow wobble**. Their width at half height is 2 to 14 ms (median 5 to 6
ms), the same as real pieces (median 3.6 to 6.5 ms). The 100 ms average at the head is near zero (`slow_frac` median
0.0 to 0.05), so they are short bumps and do not ride on a slow rise. The two windows look different:

- **zero (pieces with no dye): small, clean pulses that look like dim pieces.** They stand alone on a quiet line.
  adc1 shows a smaller copy a few ms later: median delay 7 ms, median adc1/adc2 height ratio 0.42. Real pieces have a
  ratio of 0.31 to 0.38 and a delay of 4 to 7 ms. In shape they are small versions of real pieces, probably the undyed
  pieces giving a weak signal. Many are too small for the adc1 check (11 of 23 confirmed), but the tallest ones (51
  and 52 counts) are confirmed. No rule on shape, delay or ratio can tell these apart from a real dim piece.
- **water: peaks inside disturbed stretches of flow.** 38 of the 46 heads fall between 291 and 324 s, where both
  channels shake for many seconds. The other 8 fall in shorter shaking stretches at about 283 to 287 s and 324 to
  327 s. adc2 goes up and down, with dips down to -40 to -60 counts, and adc1 rises at the
  same time. A detection is a positive tip of this shaking. adc1 is almost as high as adc2: median ratio 0.80, and 38
  of 46 heads are above 0.6, against 1 of 45 real heads. The delay is spread out (-9 to +16 ms, median 4.4 ms).
  Because adc1 also rises, 42 of 46 heads pass the adc1 check. They look like a flow effect (for example bubbles or
  flow changes), not like pieces. Part of the high ratio may come from noise: at heights near 25 counts, the adc1
  maximum in the 25 ms search window is pushed up by the noise. But zero has the same heights and a ratio of only 0.42.

A small mains-like ripple (about 3 counts, about 50 per second) is visible on the quiet line in every window. It
stays far below 20 counts and causes no detection by itself.

## 3. What this means for counting with a low threshold

- With a threshold of 20 or 30, a count in the zero or water part of this recording is mostly false. In water at
  threshold 20 there are more false clusters per minute than real pieces per minute in a full group. The adc1 check
  does not help, because most false detections pass it.
- A threshold of 40 is enough to clean the water flow of this recording (tallest false peak 39 counts), but the margin
  is only 1 count. It does not clean zero: dim undyed pieces reach 52.5 counts and look like real pieces. Below about
  53 counts, this recording gives no clean level.
- The 15-piece groups show the other side. high and low are right from threshold 30. middle gains 7 extra detections
  at 30 and 3 at 40 and 50, and is right only at 85.
- So a low threshold can be used only together with something that removes these events, and with an estimate of the
  false rate. The water events might be removed by their high adc1/adc2 ratio or by the shaking around them. The zero
  events have no feature in this data that tells them apart from small real pieces.
- This is one recording with one water stretch and one zero stretch. The 40 and 53 count levels belong to this
  recording and should not be taken as general levels.
