 python -m suctionpeaks convert "data/yourfile.csv"
    python -m suctionpeaks analyze "data/yourfile.csv"
    python -m suctionpeaks demo "data/Big pieces [15-high] [15-middle] [15-low] [15-zero] [water].csv" --out demo_results
    python -m suctionpeaks serve


### Demo for the data-processing step

    python -m suctionpeaks demo "Big pieces [15-high] [15-middle] [15-low] [15-zero] [water].csv" ^
        --plateau-file "GOOD_DATA_2high_middle_low_zero (big pieces).csv" --out demo_results

## Run everything

One command analyses every recording, checks the results and makes a calibration for each material and concentration.
All facts (amounts, concentrations, passes, samples) come from `manifest.csv`, never from file names.

1. **Edit `manifest.csv`.** One row per recording (see [Manifest and checks](#manifest-and-checks)). Write the real
   `source` of the facts. Anything in `notes` is shown in that group's report (for example how an amount was measured).

2. **Run:**

       python -m suctionpeaks run

   Options: `--manifest manifest.csv`, `--threshold 85`, `--out results`, `--only ID ...` (analyse only these rows),
   `--force` (analyse again even when up to date). A recording that has not changed since its last analysis is
   skipped as "up to date", so a second run takes a few seconds. Reference rows are analysed only when you name them
   with `--only`. A problem in the manifest stops the run at once, with the row number and the reason.

3. **Open the reports.** The run ends with a short summary and the paths of the reports:

       results/index.html                                             start here: links to everything below
       results/calibration/<material>_<concentration>/report.html    one page per group, opens in any browser
       results/check_report.txt                                       the trust checks (OK, WARN, FAIL)

   `index.html` is written on every run (also with `--only`). It shows the summary in plain words, one sentence and a
   link per group report, the estimates, and a table of the recordings with their valid peaks and clusters and links to
   their pictures. The links are relative, so you can move or zip the whole `results` folder and they still work.
   Each group folder also has `estimate.png`, `count_vs_amount.png` (peak clusters per pass against the true amount,
   with the calibration line; also shown in the report), `estimates.csv`, `by_sample.csv`, `summary.csv` and
   `calibration.json`.
   A group is calibrated when it has at least 2 samples and 2 different amounts. If its facts are not confirmed
   (the `source` is blank, `none` or "unconfirmed"), its report says so in a warning box. A sample marked with `*` in
   the report's table is one where the three ways of measuring disagree (information only).

4. **A new recording (for example a new tumour).** Add it to the manifest without editing the file by hand, then run:

       python -m suctionpeaks manifest add "new_data/tumour_A" "new_data/tumour_A_resuc" --material tumour --concentration high --sample tumour_A
       python -m suctionpeaks run

   One row is added per file; the rows that are there are not changed. Leave out `--amount` for a recording whose
   amount you want to estimate (with a known amount, also give `--unit`). Other options: `--passes`, `--source`,
   `--notes`, `--id`. Files that are not recordings and ids that are used already are refused.
   `run` then estimates every sample without an amount with the calibration of the same material and concentration,
   and prints a RESULT block for it. If the sample's peaks are more than 40 percent weaker or stronger than those of
   the calibration samples, the block says "NOT RELIABLE" with a warning. The blocks and a report go to
   `results/estimates/` (`report.html`, `estimates.csv`, one `.txt` per sample).

5. **One estimate by id:** `python -m suctionpeaks estimate tumour_A` (the other recordings of the same sample are
   used too). For a row with a known amount it also prints the known amount and the difference.

6. **Pictures by id:** `python -m suctionpeaks strips tumour_A` makes equal-scale pictures in
   `results/tumour_A/strips/`; the file and the number of passes come from the manifest. `run --pictures` makes them
   for every analysed recording (about 40 seconds for all our recordings).

## The web viewer

    python -m suctionpeaks serve [--manifest manifest.csv] [--out results] [--port 8000]

Then open http://127.0.0.1:8000 in a browser. The viewer works on this computer only (it listens on 127.0.0.1) and
needs no internet: the plotting library is kept in `suctionpeaks/static/vendor/` (its version, source and checksum are
in `suctionpeaks/static/vendor/README.md`). Stop it with Ctrl+C.

It is one page. At first it shows only a box to pick a recording and three cards. Type part of a name, choose the
recording from the list and press **Open** (or Enter). Any recording works. The first time one is opened it is
converted to a fast copy, with a progress bar under the box; after that it opens at once. The page says how long the
first opening takes, from the speed measured on this computer (for example, one computer converted about 150 MB per
second, so a 2 GB file took less than a minute). Recordings in the data folders that are not in the manifest are listed
under "New files found".

Once a recording is open, the box and the cards stay at the top of the page, and the card you choose is shown below
them. Each card shows one main answer. The button **See more information about this** shows the details.

- **2 See the peaks:** "N peak groups in this recording" (peaks that overlap are counted as one group, so a person
  may count more peaks by eye), the whole recording with its suction passes, and a window that starts at the first
  peak. Move it with the buttons, the top plot or the arrow keys. The details have the channel, the threshold (finding
  the peaks again in the window only; nothing is saved), the table of peak clusters and the counts.
- **3 Estimate the volume:** the volume of this recording on its own, for each suction pass, and the known amount
  with the difference when the manifest has one. The details show how good the method is for this kind of recording,
  its report, the checks that name this recording, and the button **Update all results** (it runs
  `python -m suctionpeaks run`), with the time it usually takes on this computer.
- **4 Predict a tumour size:** the predicted size of the whole sample the recording belongs to, with a likely range.
  "(not reliable)" is added only when the sample's peaks or sensor setup differ from the samples the method was made
  from, and an orange box says why. Tumour weights that are not confirmed add one grey line. The details show the
  RESULT block of the `estimate` command and its figure. It writes `results/viewer/predict_<sample>.png` and `.txt` and
  leaves `results/estimates/` alone.

When card 3 or 4 needs results that are missing or out of date (for example after the manifest changed), the viewer
prepares them by itself, with the same code as `run`, limited to what that card needs. A progress line says what it
is doing. For a new file, cards 3 and 4 ask "Tell the program about this recording" (what it is, the concentration,
the amount if known, the unit, the number of suction passes, and whether it belongs to the same sample as another
recording). Saving adds one row at the end of the manifest (through `manifest add`; the existing rows are not
changed). The address of the page (`#<id>/<card>`) keeps the recording and the card, so a reload comes back to the
same place.

What it writes: Open saves the peaks of a manifest recording in `results/<id>/t85/`, like `analyze`, at threshold 85
only. A new file that is not in the manifest yet is only read; nothing is saved for it. One job runs at a time.

The older use, `python -m suctionpeaks serve --data-dir FOLDER`, still lists the recordings of a folder without a
manifest (cards 3 and 4 then need a manifest). A test in a real browser, on a small project of made-up recordings
that it builds and removes itself: `python tools/viewer_smoke.py` (screenshots in `results/viewer/smoke/`). A list of
checks by hand: `tools/viewer_checklist.md`.

## Commands cheat sheet

All commands below were run and work. Run them from the project folder with the virtual environment on. Put the
recordings in `data/`. Put quotes around file names (they contain spaces and brackets).

**Where the results go.** Everything is written under one folder, `results/`, in a folder named after the recording:

    results/<recording name>/t85/       tables and overview picture from analyze (t85 = threshold 85)
    results/<recording name>/strips/    equal-scale pictures
    results/<recording name>/demo/      demo figures
    results/volume/                     volume estimate (all known-volume recordings together)

`--out` changes the root folder (default `results`). The converted copies of the recordings are in `cache/`.
Old output folders and one-off scripts from earlier versions are in `archive/`. `archive/ARCHIVE_INDEX.md` says what
each one is and how to make it again; `sh "archive/RESTORE.sh"` puts them all back where they were.
The cache is a fast binary copy of a recording, made the first time you open it.
It is rebuilt when the recording's size, time or content changes; a different recording with the same name gets its own copy.

| I want to | Command | What I get |
|---|---|---|
| Convert a big CSV once (optional, `analyze` does it by itself) | `python -m suctionpeaks convert "data/FILE.csv"` | a fast binary copy in `cache/`, so later commands start at once |
| Find the peaks in a recording | `python -m suctionpeaks analyze "data/FILE.csv"` | tables and an overview picture in `results/FILE/t85/`; the terminal shows timing, peak and cluster counts, groups and plateaus |
| Same with another threshold | `python -m suctionpeaks analyze "data/FILE.csv" --threshold 50` | the same in `results/FILE/t50/` |
| Pictures I can read (same time span and y range in every panel) | `python -m suctionpeaks.strips "data/FILE.csv" --passes 3` | `results/FILE/strips/`, one picture per suction pass (passes = re-suctions + 1) |
| The same pictures, by manifest id (file and passes from the manifest) | `python -m suctionpeaks strips ID` | `results/ID/strips/`, one picture per pass, the id in every title |
| Add new recordings to the manifest | `python -m suctionpeaks manifest add "FOLDER/FILE" --material tumour --concentration high` | new rows at the end of `manifest.csv` (blank amount = to estimate); the old rows are not changed |
| Estimate a sample by id | `python -m suctionpeaks estimate ID` | a RESULT block in the terminal, and `results/estimates/` (report, table, one `.txt` per sample) |
| Volume estimate from all known-volume recordings | `python -m suctionpeaks.volume` | `results/volume/`: figure, tables and calibration; reads `results/*/t85/` |
| Volume of one new recording | `python -m suctionpeaks.volume --predict "results/NEW/t85/NEW_peaks.csv" --passes 1` | the estimated volume in ml for each pass |
| The six demo figures | `python -m suctionpeaks demo "data/Big pieces [15-high] [15-middle] [15-low] [15-zero] [water].csv"` | six figures in `results/<name>/demo/` |
| Do the four steps in the browser (open, see the peaks, estimate, predict) | `python -m suctionpeaks serve` | open http://127.0.0.1:8000 (see [The web viewer](#the-web-viewer)) |
| Mark peaks by hand | `python tools/label_viewer.py "data/FILE.csv" --start 30 --window 10` | `FILE_labels.csv` |
| Run the tests | `python -m unittest discover -s tests` | a summary of passed and failed tests |

### Typical sequence for the known-volume recordings

    for f in data/[1-9].*.csv; do python -m suctionpeaks analyze "$f"; done
    python -m suctionpeaks.volume

The first line analyses the nine recordings (file 1 is 7.6 GB; its first conversion takes about a minute, then the cache
is used). The second line makes the volume estimate in `results/volume/`.

### Which command reads what

| Command | Reads | Uses the cache? |
|---|---|---|
| `convert` | the CSV | writes it |
| `analyze`, `strips`, `demo`, `serve` | the CSV | yes: converts on first use, then reuses it (as long as the CSV is unchanged) |
| `volume` | only the `*_peaks.csv` tables from `analyze` | no, it never opens a recording |
| `tools/label_viewer.py` | the CSV | its own separate converted file, next to where you run it |

## Tumours and other materials

A calibration made on one material does not carry over to another. On our data the phantom line applied to the tumour
recordings reads 35 to 40 percent low, because their peaks are weaker and wider. So each material gets its own line,
made from recordings of that material with known amounts.

1. Put the recordings in a folder. A `.csv` ending is not needed: the program recognises a recording by its content,
   so a file with no ending works as it is (nothing to rename, nothing to link).

2. Analyse them (links, if there are any, are skipped so that each recording is analysed once):

       for f in tumour_data/*; do [ -L "$f" ] || python -m suctionpeaks analyze "$f"; done

3. Write a small table of the known samples, one row per recording (`tumour_samples.csv` in the project folder):

       file,material,amount,unit,sample
       high_1gr_1,tumour,1,g,1gr_1
       high_1gr_1_resuc,tumour,1,g,1gr_1

   `sample` ties together the recordings of one physical sample (suction and re-suction). They are always left out
   together when the error is measured.

4. Calibrate:

       python -m suctionpeaks.volume --samples tumour_samples.csv

   This writes `results/volume_tumour/` (figure, tables, calibration). If `results/volume/volume_calibration.json`
   exists, it also shows the phantom line applied to the same recordings.

5. Estimate a new tumour from its recordings (for example suction and re-suction):

       python -m suctionpeaks.volume --predict results/NEW/t85/NEW_peaks.csv --predict results/NEW_resuc/t85/NEW_resuc_peaks.csv --material tumour

What it shows (tumours, high concentration, threshold 85, 5 samples): with one whole sample left out each time, the
error is about 0.17 to 0.21 g (worst 0.26 to 0.35 g). This holds only for the same kind of tissue recorded with the
same settings, and only inside the calibrated range (1 to 3 g).

## Reading the results (plain language)

Every calibration run ends with one plain sentence ("In plain words: ...") and writes `report.html` next to the figure:
a one-page report that opens in any browser, can be sent as one file and printed. Every estimate of a new recording ends
with a RESULT block that says the number, how far off it can be, whether it lies inside the calibrated range, and a
cross-check:

    ======================================================================
    RESULT
      Estimated tumour amount: 2.0 g
      Likely between 1.8 and 2.2 g (typical error of this method: 0.17 g; largest error in our tests: 0.26 g).
      Based on 2 recordings: high_2gr (141 peak clusters), high_2gr_resuc (131 peak clusters).
      Inside the range we calibrated (1 to 3 g): yes.
      Cross-check with the other ways of measuring: 2.2 g (peak heights) and 2.2 g (heights and flow speed).
      Valid only for the same kind of tumour recorded with the same settings.
    ======================================================================

For tumours the block is also saved as `estimate_<recording>.txt` in `results/volume_tumour/`. A calibration file made
before this feature existed has no error figures; run the calibration once again
(`python -m suctionpeaks.volume` and `python -m suctionpeaks.volume --samples tumour_samples.csv`).

Setup guard: if a sample's two sensor channels have a height ratio (adc1/adc2) outside the range of its calibration recordings (plus or minus 25 percent), the RESULT block also says "NOT RELIABLE", because it may have been recorded with a different setup (the setup is not confirmed).
Check h ("setup") in `results/check_report.txt` compares each recording's channel height ratio with the other calibration recordings of its group, and gives one INFO line per pair of groups with the same concentration.

## Manifest and checks

The facts about each recording (material, concentration, amount, number of passes, which recordings belong to one
sample) are written in one table, `manifest.csv`, in the project folder. File names and endings are not used as facts.
The program recognises a recording by its content (the first line `adc1,adc2` and pairs of numbers), so a file with no
ending works too.

    python -m suctionpeaks.manifest draft --data data --data tumour_data
    python -m suctionpeaks.manifest validate
    python -m suctionpeaks.checks

- `draft` scans the folders and writes `manifest.csv` (or `manifest.draft.csv` if `manifest.csv` exists already; it
  never overwrites it). It fills in facts from the file names only as a starting point, with the source
  "file name (unconfirmed)". Check every row and write the real source in the `source` column.
- `validate` checks the table and says in plain words what is wrong, with the row number.
- `checks` compares the table with the `analyze` results in `results/<id>/t85/`: missing tables, passes, replicates,
  peak heights, leave-one-sample-out errors, unconfirmed facts and duplicate files. Each line says OK, WARN or FAIL;
  the lines are also saved in `results/check_report.txt`. Options: `--manifest`, `--results-dir`, `--threshold`.

To analyse, check and calibrate everything with one command, see [Run everything](#run-everything).
