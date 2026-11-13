# Hand check of the peak groups

Peaks marked by hand in short windows of real recordings, compared with the peak groups the program finds there (threshold 85). The program counts peak groups: peaks that overlap are counted together as one group, so a person may count more peaks by eye.

## Tolerance 50 ms

| recording | window | marks | detections | groups | groups with mark | marks in a group |
|---|---|---|---|---|---|---|
| 4. suction_HIGH_CONC_1ml_(and_2_times_resuction) | 200 to 210 s | 19 | 19 | 12 | 12 | 18 |
| 4. suction_HIGH_CONC_1ml_(and_2_times_resuction) | 60 to 70 s | 21 | 33 | 18 | 18 | 21 |
| high_2gr | 113 to 123 s | 26 | 240 | 14 | 14 | 18 |
| 8. suction_MIDDLE_CONC_1ml_(and_no_resuction) | 45 to 55 s | 21 | 123 | 11 | 10 | 18 |

## Tolerance 100 ms

| recording | window | marks | detections | groups | groups with mark | marks in a group |
|---|---|---|---|---|---|---|
| 4. suction_HIGH_CONC_1ml_(and_2_times_resuction) | 200 to 210 s | 19 | 19 | 12 | 12 | 18 |
| 4. suction_HIGH_CONC_1ml_(and_2_times_resuction) | 60 to 70 s | 21 | 33 | 18 | 18 | 21 |
| high_2gr | 113 to 123 s | 26 | 240 | 14 | 14 | 20 |
| 8. suction_MIDDLE_CONC_1ml_(and_no_resuction) | 45 to 55 s | 21 | 123 | 11 | 11 | 20 |

Columns: marks = hand marks in the window; detections = the program's valid detections; groups = the peak groups they form; groups with mark = peak groups that hold at least one mark; marks in a group = marks that lie inside a peak group. "Inside" means between the group's first detection minus the tolerance and its last detection plus the tolerance.

## What it shows

In the 4 windows a person marked 87 peaks. The program found 415 detections there, which it counts as 55 peak groups (detections closer than 50 ms are one group). With a tolerance of 50 ms, 75 of the 87 marks lie inside a peak group and 54 of the 55 peak groups hold at least one mark. In 4 of the windows the person counted more peaks than the program has peak groups: where pieces overlap, a person marks each peak, but the program counts the overlapping peaks together as one peak group. One peak group can also hold many detections, so the number of detections says little about the number of pieces.

## Caveats

- Only 4 windows of 10 seconds were checked, so this is a small sample.
- The tolerances are stated above (50 ms and 100 ms); other tolerances give other numbers.
- All marks were made by one person, by eye, with tools/label_viewer.py (10-second windows).
- The peaks tables come from the program at threshold 85 (python -m suctionpeaks run); they are not in the repository, because they are made from our recordings.
- This is not a measure of how accurate the program is in general. It only shows how hand marks and peak groups relate in these windows.

## How this page was made

    python tools/score_labels.py --window "research/labels/4. suction_HIGH_CONC_1ml_(and_2_times_resuction)_labels.csv" "results/4. suction_HIGH_CONC_1ml_(and_2_times_resuction)/t85/4. suction_HIGH_CONC_1ml_(and_2_times_resuction)_peaks.csv" 200 --window "research/labels/4. suction_HIGH_CONC_1ml_(and_2_times_resuction)_labels.csv" "results/4. suction_HIGH_CONC_1ml_(and_2_times_resuction)/t85/4. suction_HIGH_CONC_1ml_(and_2_times_resuction)_peaks.csv" 60 --window research/labels/high_2gr_labels.csv results/high_2gr/t85/high_2gr_peaks.csv 113 --window "research/labels/8. suction_MIDDLE_CONC_1ml_(and_no_resuction)_labels.csv" "results/8. suction_MIDDLE_CONC_1ml_(and_no_resuction)/t85/8. suction_MIDDLE_CONC_1ml_(and_no_resuction)_peaks.csv" 45 --note "All marks were made by one person, by eye, with tools/label_viewer.py (10-second windows)." --note "The peaks tables come from the program at threshold 85 (python -m suctionpeaks run); they are not in the repository, because they are made from our recordings." --markdown research/hand_check.md
