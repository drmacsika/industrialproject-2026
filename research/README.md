# Research

This folder holds the research done next to the program. Nothing here is used by the program.

## What it is

- **Task R** (`R_report.md`): is there a measure of size that does not depend on how bright the pieces are, so that
  one line could fit phantoms and tumours? Answer: no candidate passed. The recommendation is to keep the peak-group
  count with one line per material, and to state that a line made on one material does not carry over to another.
  The plan was written in advance (`preregistration.md`) and the choices were frozen (`frozen_rules.json`) before the
  tumour recordings were used.
- **Hand check** (`hand_check.md`): peaks marked by hand in four 10-second windows, compared with the program's peak
  groups. Made with `python tools/score_labels.py` from the marks in `labels/`.

## Folders

- `scripts/`: the research scripts, and text files saved before and after the work (test results, file lists).
- `tables/`: the result tables that `R_report.md` and `notes/` quote.
- `pictures/`: the pictures that `R_report.md` and `notes/` show.
- `notes/`: the details of step 1 (what the wide peaks are) and step 4 (low thresholds).
- `labels/`: the peaks marked by hand (written by `tools/label_viewer.py`); used by `hand_check.md`.

## How it was made

- The work was done in a folder called `results_r/` in the project folder, so the scripts read and write there, and
  every path inside the scripts and the plan starts with `results_r/`. Read `results_r/` as `research/`.
- The scripts read frozen copies of the program's tables (`results_r/inputs/`, about 24 MB, made from our
  recordings). These copies and the run logs are not in the repository. To run the scripts again, make the copies
  with `scripts/freeze_inputs.py` from our recordings, in a folder named `results_r/`. The tables and the report are
  the record of what was found.
- `preregistration.md`, the 16 scripts named in `frozen_rules.json` and the two snapshot files
  (`scripts/snapshot_before.txt`, `scripts/snapshot_after.txt`) are kept exactly as they were frozen, so the hashes
  in `frozen_rules.json` still match, and the paths inside them refer to the folder the work was done in.
- The first freeze file was overwritten. After the first hold-out run a bug was found (two candidates had been left
  out of the results table). The choices were frozen again with no choice changed, and the hold-out was run again.
  The hashes of the first freeze are lost; `frozen_rules.json` keeps the log of both runs. The table of the first run
  is `tables/candidates_run1.csv`; it agrees with the second run on every row the two share.

## Tables that are summarised

- The full event table of step 1 (one row per event, 4.0 MB) is not included. The report and the notes quote only a
  few medians, counts and shares from it, so those numbers are kept in `tables/wide_events_summary.csv` (40 values,
  with how each one is computed). `scripts/step1_pictures.py` can make the full table again from the frozen inputs, and
  `scripts/summarise_wide_events.py` makes the summary from it and checks every value against the text.
- The table of reference events of step 1 (2.6 MB) is not included either. The numbers quoted from it (how often the
  reference cases are classed as expected) are in `tables/step1_rules.json`, under `reference_check`. The one other
  number, the median duration ÷ own delay of the isolated pulses, is in `tables/wide_events_summary.csv`.

## Scope

- The tumour weights come from the file names (source in the manifest: "file name (unconfirmed)").
- The tumour recordings differ from the phantom recordings in the ratio of the two sensor channels. These data do not
  tell whether this comes from the setup or from the material.
- Each group has 4 or 5 samples, so the ranges are wide. "Inconclusive" in the report does not mean "fits".
- The hand check covers four 10-second windows, marked by one person. It describes these windows, not the accuracy of
  the program in general.
