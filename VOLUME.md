# Volume estimate (`suctionpeaks.volume`)

Turns the `*_peaks.csv` tables that `analyze` writes for the known-volume recordings into a volume estimate in ml.
It reads tables only; it does not open the recordings, so it needs no cache and runs in a few seconds.

## Run

Analyse the recordings first (threshold 85 is the default; results go to `results/<recording>/t85/`):

    for f in data/[1-9].*.csv; do python -m suctionpeaks analyze "$f"; done

Then:

    python -m suctionpeaks.volume

It looks in `results/` (all sub-folders), uses the tables made with threshold 85, and writes `results/volume/`.
Options: `--results-dir FOLDER` (repeat for several folders; older flat folders also work), `--threshold 85`,
`--merge-gap-ms 50` (detections closer than this count as one cluster), `--out results/volume`.

Estimate a new recording from its own peaks table, using the calibration written by the run above:

    python -m suctionpeaks.volume --predict "results/NEW/t85/NEW_peaks.csv" --passes 1 --conc high

## What it does

1. Takes concentration, volume and the number of re-suctions from the recording's file name
   (`HIGH_CONC` or `MIDDLE_CONC`, `4ml`, `and_3_times_resuction`). Passes = re-suctions + 1. Other files are skipped.
2. Splits each recording into its passes at its longest quiet gaps and prints a note when the split is not clear.
3. Counts peak clusters per pass: detections closer than the merge gap are one cluster.
4. Three features in a ladder: (a) number of clusters; (b) sum of the cluster heights; (c) sum of the cluster heights
   each divided by the absolute channel delay.
5. Fits a line through zero per concentration and reports the error in ml when a whole file or a whole volume is left out.
6. Writes `volume_estimates.csv`, `volume_summary.csv`, `volume_calibration.json` and `volume_estimate.png`.

## What is and is not shown

- The leave-out errors are measured on the known-volume recordings only (high: 5 files, volumes 1, 2 and 4 ml).
- Middle concentration has only 4 files and changes a lot with the threshold and the feature; treat it as indicative.
- Volumes above 4 ml, and real tissue, have not been tested. An estimate outside the calibrated range is extrapolation.

## Other materials (tumours): `--samples`

A line made on one material does not carry over to another (the phantom line applied to the tumour recordings reads 35 to
40 percent low). Calibrate each material on its own recordings with known amounts, using a small table:

    file,material,amount,unit,sample
    high_1gr_1,tumour,1,g,1gr_1
    high_1gr_1_resuc,tumour,1,g,1gr_1

    python -m suctionpeaks.volume --samples tumour_samples.csv

`sample` ties together the recordings of one physical sample (for example suction and re-suction); they are always
left out together. The command writes `results/volume_<material>/` with `samples_estimates.csv` (one row per recording),
`samples_by_sample.csv`, `samples_summary.csv`, `samples_calibration.json` and `samples_estimate.png`, and shows the phantom
line applied to the same recordings when `results/volume/volume_calibration.json` exists.

Estimate a new sample from its recordings:

    python -m suctionpeaks.volume --predict results/NEW/t85/NEW_peaks.csv --predict results/NEW_resuc/t85/NEW_resuc_peaks.csv --material tumour

With 5 tumour samples (1, 1, 1, 2 and 3 g) the error with one whole sample left out is 0.17 to 0.21 g (worst 0.26 to 0.35 g).
That is five samples at three weights, so the 3 g value is an extrapolation whenever it is left out; it holds for the same
kind of tissue recorded with the same settings, inside 1 to 3 g.

## Plain-language results

Each calibration run prints "In plain words: ..." and writes `report.html` (one page, opens in any browser, the figure is
inside the file). Each `--predict` run prints a RESULT block with the estimate, the likely range, the number of recordings it
is based on, whether it lies inside the calibrated range, and a cross-check. The typical error is the leave-one-out error of
the clusters method; for a single recording it is the per-recording error, for several recordings of one sample it is the
per-sample error. For the phantoms: the per-pass error for one pass, the per-recording error for the mean of several passes.
