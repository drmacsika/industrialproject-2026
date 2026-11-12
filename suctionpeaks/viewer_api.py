"""The web viewer: a local page that does the four main things in plain words.

    python -m suctionpeaks serve [--manifest manifest.csv] [--out results] [--port 8000]

  1 Open a recording       the manifest's recordings with their status; Open converts (once) and finds the peaks
  2 See the peaks          the whole recording with its passes, and a window with its detections and peak clusters
  3 Estimate the volume    the calibration report of each group, and a button that runs everything
  4 Predict a tumour size  the RESULT block of a sample, with the calibration of its group

It listens on 127.0.0.1 only and needs no internet (the plotting library is in static/vendor/). Ids come from the
manifest and never from a path typed in the browser. It writes only under the results folder, and to the manifest
only through manifest.add_rows (append only):
  - Open writes <out>/<id>/t85/ through cli.write_analysis (the code path of analyze and run), only when that
    recording's results are not up to date. A threshold typed in step 2 never writes anything.
  - Run everything runs python -m suctionpeaks run (the same command) in a background process.
  - Predict writes <out>/viewer/predict_<sample>.png and .txt. The numbers come from estimate.estimate_samples.

With --data-dir (and no --manifest) it lists the recordings of that folder without a manifest, as before; steps 3 and
4 then need a manifest. The old routes /api/files, /api/open and /api/window keep working in that mode.
"""
from __future__ import annotations

import contextlib
import math
import os
import subprocess
import sys
import threading
import time
import traceback
from html import escape
from urllib.parse import quote

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import viewer_data as V
from .manifest import REFERENCE, ManifestError, group_name
from .summary import fmt
from .viewer_jobs import Busy, JobError, JobRunner

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_THRESHOLD = 85.0       # the threshold of run and analyze; Open writes results only at this one
VIEWER_SOURCE = "entered in the viewer (unconfirmed)"
VIEWER_FOLDER = "viewer"
CALIBRATION_FIGURES = ("estimate.png", "count_vs_amount.png")


class ViewerError(Exception):
    """A request cannot be done. The message is written for the person using the viewer."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class AddForm(BaseModel):
    """The form 'Add to the manifest'. The file is named by its token, never by a path."""
    model_config = ConfigDict(extra="forbid")
    token: str
    material: str = ""
    concentration: str = ""
    amount: str = ""
    unit: str = ""
    passes: str = ""
    sample: str = ""
    source: str = ""
    notes: str = ""
    id: str = ""


class PredictForm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sample: str


class _JobLog:
    """A file-like object that sends what is printed to a job's log (for run.analyse_rows, which prints)."""

    def __init__(self, job):
        self.job, self.buf = job, ""

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.job.log(line)
        return len(s)

    def flush(self):
        if self.buf:
            self.job.log(self.buf)
            self.buf = ""


# ------------------------------------------------------------------ the viewer's state
class Viewer:
    def __init__(self, manifest: str | None = None, out: str = "results", cache_dir: str = "cache",
                 data_dir: str | None = None, threshold: float = ANALYSIS_THRESHOLD):
        self.mode = "folder" if data_dir is not None and manifest is None else "manifest"
        self.manifest = manifest or "manifest.csv"
        self.out, self.cache_dir, self.data_dir = out, cache_dir, data_dir
        self.threshold = float(threshold)
        self.jobs = JobRunner()
        self.loaded: dict = {}          # id (lower case) -> what Open found
        self.lock = threading.Lock()
        self.figure_lock = threading.Lock()
        self.proc = None

    # ---------------------------------------------------------------- recordings
    def rows(self) -> pd.DataFrame:
        if self.mode == "folder":
            return self._folder_rows()
        from .manifest import read_manifest

        try:
            return read_manifest(self.manifest, self.cache_dir)
        except FileNotFoundError:
            raise ViewerError(f"There is no manifest at \"{self.manifest}\". Make one with: python -m suctionpeaks "
                              "manifest draft --data FOLDER", 400)
        except ManifestError as e:
            raise ViewerError("The manifest has problems, so nothing can be shown. " + " ".join(e.problems)
                              + " Correct the manifest and reload the page.", 400)

    def _folder_rows(self) -> pd.DataFrame:
        folder = self.data_dir or "."
        rows = []
        for name in sorted(os.listdir(folder)):
            p = os.path.join(folder, name)
            if name.startswith(".") or not os.path.isfile(p):
                continue
            kind, _ = V.sniff_recording(p, self.cache_dir)
            if kind not in V.RECORDING_KINDS:
                continue
            rows.append(dict(id=name, path=name, material="", concentration="", amount=float("nan"), unit="",
                             passes=1, sample=name, source="", notes="", row=0, full_path=os.path.abspath(p),
                             kind=kind, role=REFERENCE))
        cols = ["id", "path", "material", "concentration", "amount", "unit", "passes", "sample", "source", "notes",
                "row", "full_path", "kind", "role"]
        return pd.DataFrame(rows, columns=cols)

    def row(self, rid: str, m: pd.DataFrame | None = None):
        m = self.rows() if m is None else m
        hit = m[m["id"].str.lower() == str(rid).lower()]
        if hit.empty:
            raise ViewerError(f"There is no recording with the id \"{rid}\" in the manifest.", 404)
        return next(hit.itertuples())

    def results_folder(self, rid: str) -> str:
        from .run import results_folder

        return results_folder(self.out, rid, self.threshold)

    def up_to_date(self, r) -> bool:
        if self.mode == "folder":
            return False
        from .run import up_to_date

        return up_to_date(r.full_path, self.results_folder(r.id), r.id, self.threshold)

    def recording_info(self, r) -> dict:
        st = V.cache_status(r.full_path, self.cache_dir)
        try:
            size = os.path.getsize(os.path.realpath(r.full_path))
        except OSError:
            size = 0
        if r.role == REFERENCE:
            amount = "reference" if self.mode == "manifest" else ""
        elif r.role == "estimate":
            amount = "to estimate"
        else:
            amount = f"{r.amount:g} {r.unit}".strip()
        counts = V.summary_counts(self.out, r.id, self.threshold) if self.mode == "manifest" else None
        loaded = self.loaded.get(r.id.lower())
        return dict(id=r.id, material=r.material, concentration=r.concentration,
                    group=group_name(r.material, r.concentration) if r.material else "", amount=amount,
                    unit=r.unit, passes=int(r.passes), sample=r.sample, role=r.role, size_bytes=size,
                    size=V.size_text(size), status=st["status"], status_detail=st["detail"],
                    results_up_to_date=self.up_to_date(r), counts=counts, opened=loaded is not None,
                    open_sentence=loaded["result"]["sentence"] if loaded else "",
                    conversion_note=V.conversion_note(size, self.cache_dir) if st["status"] != V.READY else "")

    def unlisted(self, m: pd.DataFrame) -> list:
        if self.mode == "folder":
            return []
        return V.find_unlisted(m, self.cache_dir)

    # ---------------------------------------------------------------- Open
    def start_open(self, rid: str) -> dict:
        r = self.row(rid)
        loaded = self.loaded.get(r.id.lower())
        if loaded is not None and V.cache_status(r.full_path, self.cache_dir)["status"] == V.READY:
            return {"ready": True, "id": r.id, "result": loaded["result"]}
        try:
            job = self.jobs.start("open", f"Open \"{r.id}\"", lambda job: self._open(job, r), key=r.id)
        except Busy as e:
            raise ViewerError(str(e), 409)
        return {"ready": False, "id": r.id, "job": job.to_dict()}

    def _open(self, job, r) -> dict:
        from .cli import AnalysisStopped, write_analysis
        from .detect import Params
        from .io import RecordingError, open_recording
        from .pipeline import analyze
        from .signal import block_baseline, find_plateaus

        t0 = time.perf_counter()
        path, rid = r.full_path, r.id
        size = os.path.getsize(os.path.realpath(path))
        st = V.cache_status(path, self.cache_dir)
        converting = st["status"] != V.READY
        up = self.up_to_date(r)
        share = (0.6 if not up else 0.95) if converting else 0.0     # part of the bar for the conversion
        phase = {"now": "convert" if converting else "detect"}
        done = threading.Event()
        if converting:
            job.update(stage="Converting to a fast binary copy", progress=0.0,
                       note=V.conversion_note(size, self.cache_dir))
        else:
            job.update(stage="Opening", progress=0.02)

        def watch():                                    # conversion progress: how much of the copy is written
            expected = max(1.0, size / V.bytes_per_row(path) * 4)
            while not done.wait(0.5):
                if phase["now"] != "convert" or not st["bin_path"]:
                    continue
                try:
                    have = os.path.getsize(st["bin_path"])
                except OSError:
                    continue
                job.update(progress=share * min(0.99, have / expected))

        def log(msg):
            msg = str(msg)
            job.log(msg)
            if msg.startswith("[io] converted") or msg.startswith("[io] cache found"):
                phase["now"] = "detect"
                job.update(stage="Finding the peaks", progress=share, note="")

        def progress(frac):
            phase["now"] = "detect"
            job.update(stage="Finding the peaks", progress=share + (1 - share) * float(frac))

        if converting:
            threading.Thread(target=watch, daemon=True).start()
        saved = False
        try:
            if up:
                job.log(f"The results in \"{self.results_folder(rid)}\" are up to date; reading them.")
                rec = open_recording(path, self.cache_dir, log)
                peaks = pd.read_csv(os.path.join(self.results_folder(rid), f"{rid}_peaks.csv"))
                if "cluster_head" not in peaks.columns:     # a table from before clusters were saved
                    from .clusters import add_clusters

                    peaks = add_clusters(peaks)
            elif self.mode == "manifest":
                res, _ = write_analysis(path, self.results_folder(rid), rid, Params(threshold=self.threshold),
                                        self.cache_dir, log=log, progress=progress)
                rec, peaks, saved = res.recording, res.peaks, True
                job.log(f"Results saved to \"{self.results_folder(rid)}\".")
            else:
                res = analyze(path, Params(threshold=self.threshold), self.cache_dir, log=log, progress=progress)
                rec, peaks = res.recording, res.peaks
        except (AnalysisStopped, RecordingError) as e:
            raise JobError(str(e))
        finally:
            done.set()
        base = block_baseline(rec.blocks)
        plateaus = find_plateaus(rec.blocks, min_level=Params().plateau_min_level)
        result = dict(id=rid, file_size_bytes=size, rows=rec.n, duration_s=rec.duration,
                      seconds=time.perf_counter() - t0, converted="convert_s" in rec.timings,
                      convert_s=rec.timings.get("convert_s"), up_to_date=bool(up), saved=saved)
        result["sentence"] = V.open_sentence(result)
        with self.lock:
            self.loaded[rid.lower()] = dict(rec=rec, base=base, plateaus=plateaus, peaks=peaks, result=result)
        return result

    def opened(self, rid: str):
        r = self.row(rid)
        s = self.loaded.get(r.id.lower())
        if s is None:
            raise ViewerError(f"\"{r.id}\" is not open yet. Press Open next to it in step 1.", 409)
        return r, s

    # ---------------------------------------------------------------- Run everything
    def start_run(self) -> dict:
        if self.mode == "folder":
            raise ViewerError("Run everything needs a manifest. Start the viewer with --manifest manifest.csv.", 400)
        if not os.path.exists(self.manifest):
            raise ViewerError(f"There is no manifest at \"{self.manifest}\".", 400)
        try:
            job = self.jobs.start("run", "Run everything", self._run)
        except Busy as e:
            raise ViewerError(str(e), 409)
        return {"job": job.to_dict()}

    def _run(self, job) -> dict:
        with self.lock:                                 # a cache that run may rebuild must not be open here
            for key in list(self.loaded):
                rec = self.loaded[key]["rec"]
                if not rec.source or V.cache_status(rec.source, self.cache_dir)["status"] != V.READY:
                    del self.loaded[key]
        cmd = [sys.executable, "-m", "suctionpeaks", "run", "--manifest", self.manifest, "--out", self.out,
               "--cache-dir", self.cache_dir, "--threshold", f"{self.threshold:g}"]
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        env["PYTHONPATH"] = PACKAGE_PARENT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        job.log("python -m suctionpeaks run " + " ".join(f"\"{x}\"" if " " in x else x for x in cmd[4:]))
        job.update(stage="Reading the manifest", progress=0.01)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", bufsize=1, env=env, cwd=os.getcwd())
        self.proc = proc
        for line in proc.stdout:
            line = line.rstrip("\n")
            job.log(line)
            stage = run_stage(line)
            if stage:
                job.update(stage=stage[0], progress=stage[1])
        code = proc.wait()
        self.proc = None
        if code == 2:
            raise JobError("Run everything stopped before it started: the manifest has a problem (see the log, it "
                           "names the row). Nothing was analysed.")
        if code == 0:
            sentence = "Run everything finished: every recording was analysed, checked and calibrated."
        elif code == 1:
            sentence = ("Run everything finished, but a recording failed or a check says FAIL. The log says which; "
                        "the other results were made.")
        else:
            raise JobError(f"Run everything stopped with exit code {code}. The log shows the last lines.")
        return {"exit_code": code, "sentence": sentence}

    def stop(self):
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()

    # ---------------------------------------------------------------- step 3
    def calibration(self) -> dict:
        from . import estimate as E
        from .checks import load_peaks
        from .run import calibration_groups, group_folder_name, why_not_calibrated
        from .volume import DEFAULT_GAP_MS

        if self.mode == "folder":
            return {"needs_manifest": True, "groups": [], "age": [], "index": False}
        m = self.rows()
        peaks, _ = load_peaks(m, self.out, self.threshold)
        groups = []
        for (material, conc), g in calibration_groups(m):
            name, fname = group_name(material, conc), group_folder_name(material, conc)
            folder = os.path.join(self.out, "calibration", fname)
            entry = dict(name=name, folder=fname, recordings=list(g["id"]), samples=int(g["sample"].nunique()),
                         calibrated=False)
            if os.path.exists(os.path.join(folder, "calibration.json")):
                try:
                    cal = E.read_calibration(folder)
                except (OSError, ValueError) as e:
                    entry["reason"] = f"its calibration.json cannot be read ({type(e).__name__}: {e})"
                    groups.append(entry)
                    continue
                matches = E.calibration_matches(cal, g, self.threshold, DEFAULT_GAP_MS)
                entry.update(calibrated=True, unit=cal.get("unit", ""), amount_min=cal.get("amount_min"),
                             amount_max=cal.get("amount_max"), facts_confirmed=bool(cal.get("facts_confirmed", True)),
                             sources=cal.get("sources", []), matches=matches,
                             made=V._when(os.path.getmtime(os.path.join(folder, "calibration.json"))),
                             report=self.results_url("calibration", fname, "report.html")
                             if os.path.exists(os.path.join(folder, "report.html")) else "",
                             missing_figures=[f for f in CALIBRATION_FIGURES
                                              if not os.path.exists(os.path.join(folder, f))])
                if not matches:
                    entry["mismatch"] = ("This calibration was made from other manifest rows, amounts or settings "
                                         "than the manifest has now. Press Run everything to make it again.")
            else:
                why = why_not_calibrated(g, peaks)
                entry["reason"] = why or "it has not been calibrated yet: press Run everything"
            groups.append(entry)
        return {"needs_manifest": False, "groups": groups, "age": V.results_age(m, self.out, self.manifest),
                "index": os.path.exists(os.path.join(self.out, "index.html"))}

    def results_url(self, *parts: str) -> str:
        return "/results/" + "/".join(quote(p) for p in parts)

    # ---------------------------------------------------------------- step 4
    def samples(self) -> list:
        if self.mode == "folder":
            return []
        m = self.rows()
        out = []
        for sample, g in m[m["role"] != REFERENCE].groupby("sample", sort=False):
            blank = bool((g["role"] == "estimate").all())
            unit = next((u for u in g["unit"] if u), "")
            known = None if blank else float(g["amount"].iloc[0])
            out.append(dict(sample=str(sample), ids=list(g["id"]),
                            group=group_name(g["material"].iloc[0], g["concentration"].iloc[0]), blank=blank,
                            known=f"{known:g} {unit}".strip() if known is not None else ""))
        return sorted(out, key=lambda s: 0 if s["blank"] else 1)

    def start_predict(self, sample: str) -> dict:
        if self.mode == "folder":
            raise ViewerError("Predict needs a manifest. Start the viewer with --manifest manifest.csv.", 400)
        m = self.rows()
        rows = m[m["sample"].astype(str) == str(sample)]
        if rows.empty:
            raise ViewerError(f"There is no sample \"{sample}\" in the manifest.", 404)
        if (rows["role"] == REFERENCE).any():
            raise ViewerError(f"\"{sample}\" is a reference recording; reference recordings are not estimated.", 400)
        need = [r.id for r in rows.itertuples() if not self.up_to_date(r)]
        if not need:
            return {"result": self.predict(str(sample))}

        def job_fn(job):
            from .run import analyse_rows

            job.update(stage=f"Analysing {', '.join(need)}", progress=0.05)
            with contextlib.redirect_stdout(_JobLog(job)):
                analyse_rows(m, self.out, self.threshold, self.cache_dir, only=need)
            job.update(stage="Estimating", progress=0.9)
            return self.predict(str(sample))

        try:
            job = self.jobs.start("predict", f"Predict \"{sample}\"", job_fn, key=str(sample))
        except Busy as e:
            raise ViewerError(str(e), 409)
        return {"job": job.to_dict()}

    def predict(self, sample: str) -> dict:
        """The estimate of one sample, exactly as the estimate command makes it (estimate.estimate_samples)."""
        from . import estimate as E
        from .checks import load_peaks
        from .run import calibration_groups, group_folder_name, why_not_calibrated
        from .volume import DEFAULT_GAP_MS

        m = self.rows()
        rows = m[m["sample"].astype(str) == sample]
        peaks, _ = load_peaks(m, self.out, self.threshold)
        groups = {key: g for key, g in calibration_groups(m)}
        calibrations, not_calibrated = {}, {}
        for key, g in groups.items():
            name, folder = group_name(*key), os.path.join(self.out, "calibration", group_folder_name(*key))
            if os.path.exists(os.path.join(folder, "calibration.json")):
                try:
                    cal = E.read_calibration(folder)
                except (OSError, ValueError) as e:
                    not_calibrated[name] = f"its calibration.json cannot be read ({type(e).__name__})"
                    continue
                if E.calibration_matches(cal, g, self.threshold, DEFAULT_GAP_MS):
                    calibrations[name] = cal
                else:
                    not_calibrated[name] = ("the saved calibration does not match the manifest any more; press Run "
                                            "everything in step 3")
            else:
                not_calibrated[name] = (why_not_calibrated(g, peaks)
                                        or "it has not been calibrated yet; press Run everything in step 3")
        for key in dict.fromkeys(zip(rows["material"], rows["concentration"])):
            if key not in groups:
                not_calibrated[group_name(*key)] = (f"the manifest has no recordings of {group_name(*key)} with a "
                                                    "known amount")
        done, missing = E.estimate_samples(m, [sample], peaks, calibrations, list(calibrations), not_calibrated)
        if not done:
            reason = missing[0][1] if missing else "no estimate could be made"
            return {"sample": sample, "reason": f"No prediction for \"{sample}\": {reason}."}
        r = done[0]
        folder = os.path.join(self.out, VIEWER_FOLDER)
        os.makedirs(folder, exist_ok=True)
        stem = "predict_" + E.safe_name(sample)
        with open(os.path.join(folder, stem + ".txt"), "w", encoding="utf-8") as f:
            f.write(r["block"] + "\n")
        figure = ""
        try:
            with self.figure_lock:
                E.make_estimate_figure([r], os.path.join(folder, stem + ".png"))
            figure = self.results_url(VIEWER_FOLDER, stem + ".png") + f"?t={int(time.time() * 1000)}"
        except Exception as e:                      # the figure must never hide the answer
            traceback.print_exc()
            figure_problem = f"The figure could not be drawn ({type(e).__name__}: {e})."
        else:
            figure_problem = ""
        x, unit = float(r["estimate"]["n_clu"]), r["unit"]
        low, high = max(0.0, x - r["typical"]), x + r["typical"]
        not_reliable = bool(r["warnings"])
        headline = (f"Predicted size: {fmt(x, unit)} (likely between {fmt(low)} and {fmt(high, unit)})"
                    + (" (not reliable)" if not_reliable else ""))
        known_line = ""
        if r["known"] is not None:
            known_line = f"Known amount: {r['known']:g} {unit}; difference: {x - r['known']:+.2f} {unit}".rstrip()
        return {"sample": sample, "group": r["group"], "unit": unit, "estimate": x, "low": low, "high": high,
                "typical": r["typical"], "worst": r["worst"], "in_range": bool(r["in_range"]), "ids": r["ids"],
                "known": r["known"], "headline": headline, "not_reliable": not_reliable, "known_line": known_line,
                "block": r["block"], "warnings": list(r["warnings"]), "confirmed": bool(r["confirmed"]),
                "figure": figure, "figure_problem": figure_problem,
                "text_file": self.results_url(VIEWER_FOLDER, stem + ".txt")}

    # ---------------------------------------------------------------- add to the manifest
    def add(self, form: AddForm) -> dict:
        from .manifest import add_rows

        if self.mode == "folder":
            raise ViewerError("Adding to the manifest needs a manifest. Start the viewer with --manifest.", 400)
        m = self.rows()
        entry = next((u for u in self.unlisted(m) if u["token"] == form.token), None)
        if entry is None:
            raise ViewerError("This recording is not in the list of recordings outside the manifest any more. "
                              "Reload the page.", 404)
        try:
            added = add_rows(self.manifest, [entry["path"]], form.material, form.concentration, form.amount,
                             form.unit, form.passes, form.sample, form.source.strip() or VIEWER_SOURCE, form.notes,
                             form.id, cache_dir=self.cache_dir)
        except ManifestError as e:
            raise ViewerError("Nothing was added: " + "; ".join(e.problems) + ".", 400)
        r = next(added.itertuples())
        amount = "blank (to estimate)" if math.isnan(r.amount) else f"{r.amount:g} {r.unit}".strip()
        return {"id": r.id, "row": int(r.row), "sentence": f"Added \"{r.id}\" to the manifest (row {r.row}): "
                f"{group_name(r.material, r.concentration)}, amount {amount}, {r.passes} pass(es), sample "
                f"\"{r.sample}\", source \"{r.source}\". Next: press Open, or Run everything in step 3."}


RUN_STAGES = (("Checks of ", "Checking the results", 0.82), ("Estimates of ", "Estimating the unknown samples", 0.94),
              ("SUMMARY", "Writing the summary", 0.98), ("Pictures", "Drawing the pictures", 0.8))


def run_stage(line: str):
    """(stage, progress) from a line that the run command prints, or None."""
    s = line.strip()
    if s.startswith("[") and "/" in s[:10] and "]" in s[:10]:
        try:
            i, n = s[1:s.index("]")].split("/")
            i, n = int(i), int(n)
            return f"Analysing recording {i} of {n}", 0.02 + 0.78 * i / max(n, 1)
        except ValueError:
            return None
    if ": not calibrated" in s or " passes from " in s:
        return "Calibrating the groups", 0.88
    for start, stage, progress in RUN_STAGES:
        if s.startswith(start):
            return stage, progress
    return None


# ------------------------------------------------------------------ the app
def _plain_page(message: str, status: int) -> HTMLResponse:
    return HTMLResponse(f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Suction signal viewer"
                        f"</title><link rel='stylesheet' href='/static/style.css'></head><body class='plain'>"
                        f"<p class='error'>{escape(message)}</p><p><a href='/'>Back to the viewer</a></p></body></html>",
                        status_code=status)


def _error(request: Request, message: str, status: int):
    if request.url.path.startswith("/api/"):
        return JSONResponse({"error": message}, status_code=status)
    return _plain_page(message, status)


def _validation_message(exc: RequestValidationError) -> str:
    parts = []
    for e in exc.errors():
        loc = list(e.get("loc", ()))
        if loc and loc[0] in ("body", "query", "path"):     # where the field was sent, not its name
            loc = loc[1:]
        field = ".".join(str(x) for x in loc) or "the request"
        if e.get("type") == "extra_forbidden":
            parts.append(f"the field \"{field}\" is not allowed")
        elif e.get("type") == "missing":
            parts.append(f"\"{field}\" is missing")
        else:
            parts.append(f"\"{field}\": {e.get('msg', 'not valid')}")
    return "The request is not valid: " + "; ".join(parts) + "."


def create_viewer(manifest: str | None = None, out: str = "results", cache_dir: str = "cache",
                  data_dir: str | None = None, threshold: float = ANALYSIS_THRESHOLD) -> FastAPI:
    v = Viewer(manifest, out, cache_dir, data_dir, threshold)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        v.stop()                                # stopping the viewer also stops a running Run everything

    app = FastAPI(title="suctionpeaks viewer", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.viewer = v

    @app.middleware("http")
    async def plain_errors(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as e:                  # never a stack trace in the page; the details go to the terminal
            traceback.print_exc()
            return _error(request, f"Something went wrong on the server ({type(e).__name__}: {e}). The details are "
                                   "in the terminal where the viewer runs.", 500)

    @app.exception_handler(ViewerError)
    async def viewer_error(request: Request, exc: ViewerError):
        return _error(request, str(exc), exc.status)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        message = exc.detail if isinstance(exc.detail, str) else "The request cannot be done."
        if exc.status_code == 404 and message == "Not Found":
            message = "There is no such page or file here."
        return _error(request, message, exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return _error(request, _validation_message(exc), 400)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC, "index.html"))

    @app.get("/results/{rel:path}")
    def results_file(rel: str):
        root = os.path.realpath(v.out)
        full = os.path.realpath(os.path.join(root, rel))
        if rel in ("", "index.html") and not os.path.exists(os.path.join(root, "index.html")):
            return _plain_page("There is no results index yet. Press Run everything in step 3 of the viewer; it "
                               "writes results/index.html.", 404)
        if not (full == root or full.startswith(root + os.sep)):
            raise ViewerError("Only files inside the results folder can be shown.", 404)
        if os.path.isdir(full):
            full = os.path.join(full, "index.html")
        if not os.path.isfile(full):
            raise ViewerError(f"There is no file \"{rel}\" in the results folder.", 404)
        return FileResponse(full)

    @app.get("/api/info")
    def info():
        job = v.jobs.current()
        return {"mode": v.mode, "manifest": v.manifest if v.mode == "manifest" else "", "out": v.out,
                "data_dir": v.data_dir or "", "threshold": v.threshold, "job": job.to_dict() if job else None,
                "index": os.path.exists(os.path.join(v.out, "index.html"))}

    @app.get("/api/recordings")
    def recordings():
        m = v.rows()
        return {"mode": v.mode, "recordings": [v.recording_info(r) for r in m.itertuples()],
                "unlisted": [dict(token=u["token"], name=u["name"], folder=os.path.relpath(u["folder"]),
                                  size=V.size_text(u["size_bytes"])) for u in v.unlisted(m)]}

    @app.post("/api/recordings/{rid}/open")
    def open_recording(rid: str):
        return v.start_open(rid)

    @app.get("/api/recordings/{rid}/overview")
    def overview(rid: str):
        r, s = v.opened(rid)
        data = V.overview(s["rec"], s["peaks"], int(r.passes), s["plateaus"])
        counts = V.summary_counts(v.out, r.id, v.threshold) if v.mode == "manifest" else None
        data.update(id=r.id, passes_in_manifest=int(r.passes), counts=counts, open_sentence=s["result"]["sentence"],
                    threshold=v.threshold,
                    counts_note="" if counts else "No results for this recording yet: press Open in step 1.")
        return data

    @app.get("/api/recordings/{rid}/window")
    def window(rid: str, start: float = 0.0, length: float = 5.0, threshold: float = ANALYSIS_THRESHOLD,
               channel: int = 2):
        r, s = v.opened(rid)
        if not (math.isfinite(start) and math.isfinite(length) and math.isfinite(threshold)) or threshold <= 0:
            raise ViewerError("Start, length and threshold must be numbers (the threshold above 0).", 400)
        return V.window(s["rec"], s["base"], s["plateaus"], s["peaks"], start, length, threshold, channel,
                        v.threshold)

    @app.get("/api/jobs/current")
    def current_job(since: int = 0):
        job = v.jobs.current()
        return {"job": job.to_dict(since) if job else None}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, since: int = 0):
        job = v.jobs.get(job_id)
        if job is None:
            raise ViewerError("There is no such job (the viewer may have been restarted).", 404)
        return {"job": job.to_dict(since)}

    @app.post("/api/manifest/add")
    def add(form: AddForm):
        return v.add(form)

    @app.post("/api/run")
    def run_everything():
        return v.start_run()

    @app.get("/api/calibration")
    def calibration():
        return v.calibration()

    @app.get("/api/predict/samples")
    def predict_samples():
        return {"samples": v.samples(), "mode": v.mode}

    @app.post("/api/predict")
    def predict(form: PredictForm):
        return v.start_predict(form.sample)

    if v.mode == "folder":
        from .server import add_legacy_routes

        add_legacy_routes(app, data_dir, cache_dir)
    return app
