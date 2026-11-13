# Industrial Project 2026

This program reads recordings from a suction sensor, finds the peaks in them, and estimates how much material was
sucked up. It is set up with samples whose amount is known, with one line for each material and concentration. It then
predicts the amount in a recording whose amount is not known.

## The four main features

Each one can be done in the web page (start it with `python -m suctionpeaks serve`, then open
http://127.0.0.1:8000) or with one command. The commands below use the made-up example. Make it first with
`python tools/make_example.py` (see [Quick start with the example](#quick-start-with-the-example)).

### 1 Read the data fast, whatever the size

The first time a recording is opened, the program makes a fast copy of it. A very large file can take from about a
minute to many minutes the first time, depending on the computer and the file size. After that it opens in seconds.
Example numbers from one laptop (yours may be slower): a 7.6 GB recording took 49 seconds the first time and 1 second
after that; a 360 MB recording took 4 seconds, then 1 second.

- Web page: type part of the name in the box, pick the recording and press **Open**.
- Command:

<!-- check -->
```
python -m suctionpeaks convert "example/data/phantom_4ml.csv" --cache-dir "example/cache"
```

### 2 Find the peaks

The program counts **peak groups**. Peaks that overlap are counted together as one group, so a person may count
more peaks by eye. A check by hand is in "research/hand_check.md".

- Web page: card 2, **See the peaks**.
- Command (tables and a picture go to "example/results/phantom_4ml/t85/"):

<!-- check -->
```
python -m suctionpeaks analyze "example/data/phantom_4ml.csv" --out "example/results" --cache-dir "example/cache"
```

### 3 Estimate the volume

Recordings with a known amount give a line: peak groups per suction pass against the amount. The amount of another
recording is read from that line.

- Web page: card 3, **Estimate the volume**.
- Command (every recording in the manifest; the reports go to "example/results/"):

<!-- check -->
```
python -m suctionpeaks run --manifest "example/manifest.csv" --out "example/results" --cache-dir "example/cache"
```

### 4 Predict the size of a tumour

For example: for a tumour sample whose weight the program was not told, it said "Estimated tumour amount: 2.0 g,
likely between 1.8 and 2.3 g". The weight given for that sample was 2 g (weight from the file name). The program learns this from
other tumour samples whose weight is known.

- Web page: card 4, **Predict a tumour size**.
- Command (the example has no tumour; this works the same for any material):

<!-- check -->
```
python -m suctionpeaks estimate sample_to_predict --manifest "example/manifest.csv" --out "example/results" --cache-dir "example/cache"
```

## How the estimate works

The sensor sees light from a dye in the sucked-up material. Every piece that passes the sensor makes a peak. The
program counts the peaks, as peak groups, in each suction pass.

**Brightness.** How strongly the pieces glow changes how tall the peaks are. A material with less dye gives shorter
peaks, and peaks lower than the threshold (85) are not counted. So two materials with the same amount can give
different counts. Our research tested more than a dozen measures that do not depend on brightness (see
"research/R_report.md"). A separate line for each material and concentration keeps every estimate matched to samples
that glow in the same way.

**Known and unknown amounts.** A recording with a known amount, for example 2 ml, teaches the program how many peak
groups there are for each ml. A recording with an unknown amount is the one you want to know about: the program
counts its peak groups and reads the amount from that line. In the manifest, a filled "amount" cell means known. A
blank cell means "predict this one". To show how far off the program can be, it also guesses each known sample from
the others, leaving that sample out. That is the "typical error".

## Install

The program was written and tested with Python 3.13 on macOS (Apple M1 Pro). Other versions and systems were not
tested.

Open a terminal in the project folder and make a fresh environment:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the tests (a few minutes):

```
python -W ignore -m unittest discover -s tests
```

It ends with a line that starts with "OK". Some tests are skipped on a computer without our own recordings; that is
expected. All commands in this README are run from the project folder with the environment on.

## Quick start with the example

The example is made up: five recordings of a few seconds each, described in "example/manifest.csv". Its peaks are
clean, so its errors are much smaller than on real recordings. It shows how the program works, not how good it is.

1. Make the recordings (about 12 MB, in "example/data/"):

<!-- check -->
```
python tools/make_example.py
```

2. Analyse, check, calibrate and predict everything in the example manifest:

<!-- check -->
```
python -m suctionpeaks run --manifest "example/manifest.csv" --out "example/results" --cache-dir "example/cache"
```

   It ends with a summary. You should see "phantom/high: 4 recordings, 1 to 4 ml" under "Calibrated", and a RESULT
   block that starts with "Estimated phantom amount: 2.5 ml". The amount of "sample_to_predict" is left blank in the
   manifest; the made-up truth is 2.5 ml.

3. Open "example/results/index.html" in a browser. Or look at it in the web page:
   `python -m suctionpeaks serve --manifest "example/manifest.csv" --out "example/results" --cache-dir "example/cache"`.

## Use your own recordings

1. Put your recordings in the "data" folder next to manifest.csv. A recording is a text file. Its first line is
   adc1,adc2. Every line after it is one pair of numbers. The program expects 50,000 lines for each second. The file
   name and ending do not matter: the program looks inside the file to see if it is a recording. If your recordings
   are in another folder, name that folder in the next step (--data "path/to/folder"), or write the full path in the
   "path" column of the manifest. The program only looks in the folder you name. It does not search your whole
   computer, and it does not look inside subfolders. A file with only pairs of numbers, without the first line
   adc1,adc2, works too. The numbers are whole sensor counts from 0 to 32767. The program reads every recording as
   50,000 lines per second, which sets the time axis.
2. Make a first version of the manifest (it never overwrites one that exists; then it writes "manifest.draft.csv"):

   ```
   python -m suctionpeaks manifest draft --data "data"
   ```

3. Open "manifest.csv" and check every row: the material, the concentration, the amount, the number of suction
   passes, which recordings belong to one sample, and above all the `source`. Facts the draft read from a file name
   say "file name (unconfirmed)".
4. Check the table, then run everything:

   ```
   python -m suctionpeaks manifest validate
   python -m suctionpeaks run
   ```

   A problem in the manifest stops `run` at once, with the row and the reason. A recording that has not changed since
   its last analysis is skipped as "up to date", so a second run takes seconds. Options: `--threshold 85`,
   `--out results`, `--only ID ...` (only these rows; reference rows are analysed only when named here), `--force`
   (analyse again), `--pictures` (also the equal-scale pictures).

## The manifest

"manifest.csv" holds the facts about every recording, one row per recording. File names are never used as facts.

| column | what it holds |
|---|---|
| `id` | a short unique name; blank = the file name without its ending. It names the results folder. |
| `path` | where the file is, relative to the manifest's folder |
| `material` | for example phantom, tumour or reference (reference rows are never calibrated or estimated) |
| `concentration` | for example high or middle |
| `amount` | the known amount; blank = the program estimates it |
| `unit` | ml or g (one unit per material) |
| `passes` | how many suction passes are in this file (blank = 1) |
| `suction_order` | optional column: blank, first or re-suction (is this file the first suction of its sample or a later one). Information only. |
| `sample` | ties together the recordings of one physical sample (blank = the id) |
| `source` | where the facts come from, for example "instructor table" or "file name (unconfirmed)" |
| `notes` | free text; shown in the group's report |

A calibration group is one material and one concentration. A group is calibrated when it has at least 2 samples with
2 different amounts. A manifest without the `suction_order` column is valid.

- Add new recordings without editing the file by hand. One row is added per file; the rows that are there are not
  changed. Leave out `--amount` for a recording to estimate:

  ```
  python -m suctionpeaks manifest add "new_data/tumour_A" "new_data/tumour_A_resuc" --material tumour --concentration high --sample tumour_A
  ```

  Other options: `--amount` with `--unit`, `--passes`, `--suction-order first` or `re-suction` (only when the manifest
  has that column), `--source`, `--notes`, `--id`. Files that are not recordings and ids that are taken are refused.
- `python -m suctionpeaks manifest validate` checks the table and says in plain words what is wrong, with the row.
- `python -m suctionpeaks checks` compares the table with the results (run does this too). Each line says OK, WARN or
  FAIL; INFO lines are notes. The checks are: a tables, b passes, c replicates, d level (peak heights), e fit,
  f sources, g duplicate files, h setup (the height ratio of the two sensor channels), and i suction (first suction
  against re-suction, information only, when the manifest has the `suction_order` column).

## Where the results go

Everything goes under one folder, "results/" (change it with `--out`):

| folder or file | what is in it |
|---|---|
| "results/index.html" | start here: the summary in plain words and links to everything below |
| "results/&lt;id&gt;/t85/" | the peaks table, the peak groups, the passes and an overview picture of one recording (t85 = threshold 85) |
| "results/calibration/&lt;material&gt;_&lt;concentration&gt;/" | `report.html` (one page per group), the figures `estimate.png` and `count_vs_amount.png`, and the tables |
| "results/estimates/" | `report.html`, `estimates.csv`, and one `.txt` file with the RESULT block per sample |
| "results/check_report.txt" | every check line (OK, WARN, FAIL, INFO) |
| "results/&lt;id&gt;/strips/" | equal-scale pictures (the `strips` command) |
| "results/viewer/" | the predictions made in the web page |

How to read them:

- "index.html" and the `report.html` pages open in any browser and use relative links, so the whole folder can be moved
  or zipped.
- A group report says how far off one suction pass and one whole recording typically are. A warning box says when the
  facts come from file names or have no source. A sample marked `*` is one where the three ways of measuring disagree.
- Every estimate ends with a RESULT block. This one is from the made-up example:

  ```
  RESULT
    Estimated phantom amount: 2.5 ml
    Likely between 2.4 and 2.6 ml (typical error of this method: 0.10 ml; largest error in our tests: 0.15 ml).
    Based on 1 recording: sample_to_predict (25 peak clusters).
    Inside the range we calibrated (1 to 4 ml): yes.
    Cross-check with the other ways of measuring: 2.5 ml (peak heights) and 2.5 ml (heights and flow speed).
    Valid only for the same kind of phantom recorded with the same settings.
  ```

  The block says "NOT RELIABLE" when the sample's peaks are more than 40 percent weaker or stronger than those the
  method was made from, or when the height ratio of its two sensor channels lies outside their range (plus or minus 25
  percent), which may mean another sensor setup.

## The web page

```
python -m suctionpeaks serve [--manifest manifest.csv] [--out results] [--port 8000]
```

Then open http://127.0.0.1:8000. The page works on this computer only (it listens on 127.0.0.1) and needs no
internet: the plotting library is kept in "suctionpeaks/static/vendor/". Stop it with Ctrl+C. The older use,
`python -m suctionpeaks serve --data-dir "FOLDER"`, lists the recordings of a folder without a manifest (cards 3 and 4
then need a manifest).

The page has three states:

- **Before you pick:** a box to pick a recording and three cards. Type part of a name, choose it from the list and
  press **Open** (or Enter). Any recording works. Recordings in the data folders that are not in the manifest are
  listed under "New files found".
- **Working:** a thin progress bar or line says what is happening, for example while a recording is opened the first
  time or while results are prepared.
- **A recording is open:** the box and the cards form one bar at the top, and the card you chose is shown below.
  The button **See more information about this** shows the details. The address (`#<id>/<card>`) keeps the
  recording and the card, so a reload comes back to the same place.

The three cards:

- **2 See the peaks:** "N peak groups in this recording", the whole recording with its suction passes, and a window
  you can move with the buttons, the top plot or the arrow keys. The details have the channel, the threshold (finding
  the peaks again in the window only; nothing is saved), the table of peak groups and the counts. A delay of -25.00 or
  25.00 ms in that table means the delay is beyond what the program can measure; it stops at 25 ms.
- **3 Estimate the volume:** the volume of this recording on its own, for each suction pass, and the known amount with
  the difference when there is one. For a recording that the method was made from, a grey line says that the
  difference is smaller than for a new recording, and the details show its estimate with its sample left out.
- **4 Predict a tumour size:** the predicted size of the whole sample, with a likely range. "(not reliable)" is added
  when the peaks or the sensor setup differ from the samples the method was made from, and an orange box says why.

When card 3 or 4 needs results that are missing or out of date, the page prepares them by itself, with the same code
as `run`, limited to what that card needs. For a new file, cards 3 and 4 ask "Tell the program about this recording"
(what it is, the concentration, the amount if known, the unit, the number of suction passes, and whether it belongs to
the same sample as another recording). Saving adds one row at the end of the manifest, like `manifest add`.
In the details of card 3, **Update all results** runs `python -m suctionpeaks run`.

What the page writes: opening a recording of the manifest saves its peaks in "results/&lt;id&gt;/t85/", like `analyze`.
A new file that is not in the manifest yet is only read. One job runs at a time.

A test in a real browser, on made-up recordings it builds and removes itself: `python tools/viewer_smoke.py`. A list
of checks by hand: "tools/viewer_checklist.md".

## Other commands

| command | what it does |
|---|---|
| `python -m suctionpeaks analyze "FILE"` | finds the peaks in one recording and writes its tables and an overview picture to "results/&lt;name&gt;/t85/" (`--threshold` changes the threshold) |
| `python -m suctionpeaks strips ID` | equal-scale pictures of a recording in the manifest, one per suction pass, in "results/&lt;id&gt;/strips/" |
| `python -m suctionpeaks demo "FILE"` | six demo figures of a reference recording with five groups of pieces, in "results/&lt;name&gt;/demo/" |
| `python -m suctionpeaks convert "FILE"` | makes the fast copy of a recording now (the other commands do it by themselves) |
| `python -m suctionpeaks estimate ID` | the RESULT block for the sample of a recording in the manifest; for a known amount also the difference |
| `python tools/label_viewer.py "FILE" --start 30 --window 10` | mark peaks by hand; saves "&lt;name&gt;_labels.csv" in the folder you run it from |
| `python tools/score_labels.py LABELS PEAKS --start 30` | compares hand marks with the program's peak groups in a window (`--markdown` writes a page) |

## Big files and the cache

The fast copy of a recording is kept in "cache/" (change it with `--cache-dir`). It holds the numbers in binary form,
so a recording opens in seconds instead of being read as text again. It is made the first time a recording is opened
and made again when the recording's size, time or content changes. A different recording with the same name gets its
own copy. The cache can be deleted at any time; it is then made again. The label viewer keeps its own converted file.

## What we measured

On our own recordings, at threshold 85 (November 2026). These numbers are checked by `python tools/golden_check.py`,
except the whole-recording figure and the speed examples.

| what | number | where it comes from |
|---|---|---|
| Big pieces reference recording: pieces found | 45 of 45 | `analyze` of the Big pieces recording (15 high, 15 middle and 15 low pieces) |
| Phantom, high concentration: typical error of one suction pass | 0.44 ml | "results/calibration/phantom_high/report.html" (each recording left out once) |
| Phantom, high concentration: typical error of one whole recording | 0.07 ml | "results/calibration/phantom_high/report.html" (each recording left out once) |
| Tumour, high concentration: typical error of one sample | 0.17 g | "results/calibration/tumour_high/report.html" (each sample left out once) |
| Tumour: the same with the two cross-checks (peak heights; heights and flow speed) | 0.20 g; 0.21 g | the same report |
| Tumour sample of 2 g, left out of the method and predicted | 2.02 g | `run` on a copy of the manifest without that amount (golden check, step 6) |
| Tumour sample of 3 g, estimated while it is part of the method | 2.88 g | `python -m suctionpeaks estimate` on that sample |
| Hand check: "4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", 200 to 210 s | 19 marks; 19 detections in 12 peak groups; 12 groups hold a mark; 18 marks inside a group | "research/hand_check.md" (tolerance 50 ms) |
| Hand check: "4. suction_HIGH_CONC_1ml_(and_2_times_resuction)", 60 to 70 s | 21 marks; 33 detections in 18 peak groups; 18 groups hold a mark; 21 marks inside a group | "research/hand_check.md" (tolerance 50 ms) |
| Hand check: "high_2gr", 113 to 123 s | 26 marks; 240 detections in 14 peak groups; 14 groups hold a mark; 18 marks inside a group | "research/hand_check.md" (tolerance 50 ms) |
| Hand check: "8. suction_MIDDLE_CONC_1ml_(and_no_resuction)", 45 to 55 s | 21 marks; 123 detections in 11 peak groups; 10 groups hold a mark; 18 marks inside a group | "research/hand_check.md" (tolerance 50 ms) |
| Speed example: 7.6 GB recording, first time / after that | 49 s / 1 s | `convert` on an Apple M1 Pro laptop, November 2026 |
| Speed example: 360 MB recording, first time / after that | 4 s / 1 s | the same |

In the hand check the person counted more peaks than the program has peak groups, because overlapping peaks form one
peak group. It covers four 10-second windows marked by one person; it is not a measure of accuracy in general.

## What it has been set up and tested for

- Predicting a hidden sample: with the 2 g tumour sample left out, the program predicted 2.0 g (likely between 1.8
  and 2.3 g). With each tumour sample left out in turn, the typical error is 0.17 g (5 samples; weights from file
  names).
- Phantoms: high concentration, 1 to 4 ml, 5 samples; one suction pass is typically off by 0.44 ml and a whole
  recording by 0.07 ml. Middle concentration, 1 to 3 ml, 4 samples; a whole recording is typically off by 0.12 ml.
- Each material and concentration has its own line, and each line works on its own: phantoms with phantoms, tumours
  with tumours.
- Peak finding: checked on the reference recording of 45 separate pieces. All 45 were found and none was false.
- Peak groups: in a hand check of 4 windows marked by one person, 55 peak groups held 87 marked peaks.
- One threshold (85) for every recording. It finds all 45 pieces of the reference recording with none false.
- Names (high, middle, low) for recordings that show three clear groups of peak heights, such as the reference
  recording (45 of 45).
- The program checks that a new recording looks like the samples its line was made from (the strength of the peaks
  and the ratio of the two channels) and tells you when it does not.

## Future work and improvements

Each item builds on what already works. Most of them need new recordings or more samples, which were outside the time
of this project. The report gives the reasoning for each item.

### About the method

### 1 Tissue whose concentration is not known beforehand
**Improvement:** Predict the size of real tissue without knowing its concentration beforehand.
**Method:** Collect tissue samples whose concentration is measured by another method. Test whether the second
channel and the shape of the peaks carry information about concentration, then fit size and concentration together.
**Impact:** A new tumour could be predicted without its concentration being known first.
**What it builds on:** Each material and concentration has its own line today, and each line works on its own.

### 2 One shared line for phantoms and tumours
**Improvement:** Use easy-to-make phantoms to set up the method for tumours.
**Method:** Record phantoms and tumours in the same session with the same settings, and test a measure that uses the
transit time of each event.
**Impact:** A new tumour could be estimated from a phantom line, and new phantoms would help tumours too.
**What it builds on:** Phantoms and tumours each work well with their own line. A first test of a phantom line on the
tumour recordings read about 37 percent lower, and the channel ratio differs (0.35 for tumours, 0.19 for phantoms), so
a shared line would start from recordings made together.

### 3 Confirmed tumour facts and more tumour samples
**Improvement:** Confirmed weights and concentration for every tumour sample, and more samples.
**Method:** Check the weights and the concentration against the experiment records, add a "confirmed" status to the
manifest, and add samples over a wider range.
**Impact:** Tumour results with a confirmed unit and a tighter typical error.
**What it builds on:** The 5 tumour samples (weights from file names) already give a typical error of 0.17 g.

### 4 Wider amount ranges
**Improvement:** Estimates beyond 1 to 4 ml and 1 to 3 g.
**Method:** Record smaller and larger samples and check how the number of peak groups grows with the amount.
**Impact:** More kinds of samples could be used.
**What it builds on:** The ranges tested so far (1 to 4 ml and 1 to 3 g). The program tells you when an estimate lies
outside them.

### 5 Middle concentration
**Improvement:** Middle-concentration estimates as tight as high-concentration ones.
**Method:** Record more middle samples and test a threshold that depends on the concentration.
**Impact:** A smaller typical error and closer agreement between the three ways of measuring.
**What it builds on:** The 4 middle samples already give a typical error of 0.12 ml for a whole recording.

### 6 A firmer hand check of the peaks
**Improvement:** A firmer figure for how many peaks a person sees in each peak group.
**Method:** Mark more 10-second windows, by several people, on more recordings and materials.
**Impact:** A clearer description of the peak counts and how they change with the material.
**What it builds on:** The hand check so far has 4 windows and one person: 55 peak groups held 87 marked peaks.

### 7 A threshold for each recording
**Improvement:** A threshold chosen for each recording.
**Method:** Set it from the recording's own noise level, or add it as a column in the manifest.
**Impact:** Recordings made with another gain could be used without retuning.
**What it builds on:** One threshold (85) works for every recording tested so far.

### 8 Names for suction recordings
**Improvement:** Names (high, middle, low) for the pieces in suction recordings.
**Method:** Use more measurements of each peak, such as width and channel ratio, on suction recordings whose pieces are labelled.
**Impact:** Classification would work in the same way as it does on the reference recording.
**What it builds on:** Names already work for recordings that show three clear groups of peak heights (45 of 45).

### Improvements to the tool

### 9 Open a recording straight from the page
**Improvement:** Drag a recording into the page, or choose it in a file window, and run it with no need to place the
file in a folder first.
**Method:** A browser does not give a program the path of a chosen file, and files can be many gigabytes. So the page
would offer a folder chooser handled by the program on the computer, or stream the dropped file into the fast copy.
**Impact:** A new user needs no folder step and no manifest edit before the first look.
**What it builds on:** The page lists recordings found in the folders of the manifest's recordings under "New files
found", and its form saves a new recording to the manifest.

### 10 Compare recordings side by side
**Improvement:** Show two recordings, or two passes, next to each other with the same time scale and height range.
**Method:** A second plot area in the page with shared scales, and a picker for each plot.
**Impact:** A new recording is easier to check against a known one.
**What it builds on:** The page shows one recording at a time, with a plot and a table, and the figures already use
equal scales.

### 11 Save a result from the page
**Improvement:** A "Save this result" button on each card.
**Method:** Produce the result page as a PDF or a table, from what the program already writes.
**Impact:** A result can be passed on without opening the results folder.
**What it builds on:** Results are already saved as pages and tables in the results folder, and "All results" links to
them.

### 12 Mark peaks by hand in the page
**Improvement:** Click peaks in the page and compare the marks with the program's peak groups straight away.
**Method:** Bring the hand-marking tool into the page, store the marks next to the recording, and show the comparison
table.
**Impact:** The hand check could grow quickly, with more windows and more people.
**What it builds on:** The hand-marking tool and the scoring script are already in the repository, and they scored the
4 windows.

### 13 Stop a running job and show a time estimate
**Improvement:** A Stop button for a running job, and a time estimate for each step.
**Method:** Run jobs so that they can be stopped safely, and measure the speed of each step on the computer.
**Impact:** Long first-time conversions of very large files would feel under the user's control.
**What it builds on:** Jobs already show a progress bar and a plain stage line, and conversion times are measured on
the computer.

### 14 Other sampling rates and file types
**Improvement:** Recordings at another sampling rate or in another file type.
**Method:** Add the rate as a column in the manifest, and read more file types behind the same content check.
**Impact:** Recordings from other devices or sessions could be used as they are.
**What it builds on:** Recordings are already recognised by their content, not by their name or ending.

## Tests, checks and folders

- `python -W ignore -m unittest discover -s tests`: the unit tests, on made-up data (a few minutes).
- `python tools/golden_check.py`: runs everything on our own recordings and compares the results with the numbers we
  trust (PASS or FAIL per check). It needs our recordings in "data/" and "tumour_data/", so it only runs on our
  computer.
- `python tools/readme_check.py`: copies the project as git would commit it to a temporary folder, makes a fresh
  environment, installs the packages (this needs internet), runs the tests, makes the example and runs every command
  of this README marked as checkable. It prints PASS or FAIL per step.

| folder or file | what it is |
|---|---|
| "suctionpeaks/" | the program |
| "tests/" | the unit tests |
| "tools/" | the golden check, the README check, the example maker, the label tools and the web page test |
| "example/" | the made-up example (its recordings and results are made on your computer) |
| "research/" | the research report, its tables and pictures, and the hand check |
| "manifest.csv" | the facts about our own recordings |
| "tumour_samples.csv" | an older table of the tumour samples, used only by the golden check |
| "data/", "tumour_data/" | our own recordings (not in the repository) |
| "cache/", "results/" | made by the program (not in the repository) |

## If something goes wrong

| message | what to do |
|---|---|
| No manifest at "manifest.csv". | Make one with `python -m suctionpeaks manifest draft --data "FOLDER"`, or give `--manifest`. |
| row N (id X): the file "..." does not exist | Correct the `path` in that row. Paths are relative to the manifest's folder. |
| ... does not look like a recording: ... | The file is not a recording; the message says what its first line is. Remove the row or fix the path. |
| no calibration for tumour/middle; calibrated groups: ... | There are not yet 2 samples with 2 different amounts of that material and concentration. |
| NOT RELIABLE in a RESULT block | The sample differs from the samples the method was made from; the block says how. |
| Stopped: the folder ... already holds results of a different recording with the same name. | Give the recording another id, or use another `--out`. |
| pip could not download the packages (no internet?) | `pip install` and `tools/readme_check.py` need internet. Try again when you are online. |
