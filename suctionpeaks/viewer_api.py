"""The web viewer: one local page with a recording picker and three cards, in plain words.

    python -m suctionpeaks serve [--manifest manifest.csv] [--out results] [--port 8000]

  picker                   every recording of the manifest, and the recordings found in its folders that are not in
                           it yet ("New files found"). Open converts a file (once) and finds its peaks.
  2 See the peaks          the whole recording with its passes, and a window with its detections and peak clusters
  3 Estimate the volume    the estimate of the open recording on its own, with its group's calibration
  4 Predict a tumour size  the RESULT block of the open recording's sample

When card 3 or 4 needs results or a calibration that are missing or out of date, the viewer prepares them in a
background job with the code of the run command (run.analyse_rows and run.calibrate_groups, limited with only=).

It listens on 127.0.0.1 only and needs no internet (the plotting library is in static/vendor/). Ids come from the
manifest, and files that are not in the manifest are named by a token; a path typed in the browser is never used. It
writes only under the results folder, and to the manifest only through manifest.add_rows (append only):
  - Open writes <out>/<id>/t85/ through cli.write_analysis (the code path of analyze and run), only when that
    recording's results are not up to date. A threshold typed in the page never writes anything. A file that is not
    in the manifest is analysed in memory only: nothing is written for it.
  - Preparing writes what run writes for the recordings and groups it needs (<out>/<id>/t85/, <out>/calibration/).
  - Update all results runs python -m suctionpeaks run (the same command) in a background process.
  - Predict writes <out>/viewer/predict_<sample>.png and .txt. The numbers come from estimate.estimate_samples.

With --data-dir (and no --manifest) it lists the recordings of that folder without a manifest, as before; cards 3 and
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
from types import SimpleNamespace
from html import escape
from urllib.parse import quote

import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import viewer_data as V
from .manifest import REFERENCE, ManifestError, group_name, sentences
from .summary import fmt
from .viewer_jobs import Busy, JobError, JobRunner

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PACKAGE_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_THRESHOLD = 85.0       # the threshold of run and analyze; Open writes results only at this one
VIEWER_SOURCE = "entered in the viewer (unconfirmed)"
VIEWER_FOLDER = "viewer"
NEW_PREFIX = "new:"             # the key of a file that is not in the manifest: new:<token>
VOLUME_UNITS = ("ml", "l", "ul", "µl", "dl", "cl", "cc", "cm3", "mm3")
MASS_UNITS = ("g", "mg", "kg", "ug", "µg")
WHAT = {"volume": "the volume estimate", "size": "the size prediction"}
CALIBRATION_NOTE = ("This recording was used to set up the method, so the difference is smaller than for a new "
                    "recording.")
STALE = {                       # why a preparation is needed, in plain words (the first that applies is shown)
    "missing": "there is no saved estimate method for this kind of recording yet",
    "threshold": "it was made with another peak threshold",
    "list": "the list of recordings has changed since it was made",
    "recording": "a recording has changed since it was made",
    "own": "this recording has not been read yet",
}
KNOWN_AMOUNT_HELP = ("Name recordings with a known amount like suction_HIGH_CONC_4ml.csv, "
                     "suction_MIDDLE_CONC_2ml.csv or high_2gr.csv, put them in your data folder, delete "
                     "manifest.draft.csv if it is there, and run:\n"
                     "python -m suctionpeaks manifest draft --data \"data\"")
FOLDER_REASON = ("This needs a manifest: a list of recordings with a known amount to compare with.\n"
                 + KNOWN_AMOUNT_HELP + "\nThen start the viewer with:\n"
                 "python -m suctionpeaks serve --manifest \"manifest.draft.csv\"\n"
                 "To see it work, follow the Quick start with the example in the README.")
FORM_WORDS = (("--material", "\"What is it\""), ("--amount", "\"Amount\""), ("--unit", "\"Unit\""),
              ("--passes", "\"How many suction passes\""), ("--id", "the id"))


class ViewerError(Exception):
    """A request cannot be done. The message is written for the person using the viewer."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


class AddForm(BaseModel):
    """The form 'Tell the program about this recording'. The file is named by its token, never by a path."""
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


class _JobLog:
    """A file-like object that sends what is printed to a job's log (for the run functions, which print)."""

    def __init__(self, job, on_line=None):
        self.job, self.buf, self.on_line = job, "", on_line

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self._line(line)
        return len(s)

    def _line(self, line):
        self.job.log(line)
        if self.on_line:
            self.on_line(line)

    def flush(self):
        if self.buf:
            self._line(self.buf)
            self.buf = ""


def _kind_text(key) -> str:
    material, conc = key
    return f"{material} ({conc} concentration)" if conc else str(material)


def _plain_job_error(text: str) -> str:
    return str(text).strip().splitlines()[0] if str(text).strip() else "an unknown problem"


# ------------------------------------------------------------------ the viewer's state
class Viewer:
    def __init__(self, manifest: str | None = None, out: str = "results", cache_dir: str = "cache",
                 data_dir: str | None = None, threshold: float = ANALYSIS_THRESHOLD):
        self.mode = "folder" if data_dir is not None and manifest is None else "manifest"
        self.manifest = manifest or "manifest.csv"
        self.out, self.cache_dir, self.data_dir = out, cache_dir, data_dir
        self.threshold = float(threshold)
        self.jobs = JobRunner()
        self.loaded: dict = {}          # key -> what Open found; key: id in lower case, or new:<token>
        self.lock = threading.Lock()
        self.figure_lock = threading.Lock()
        self.proc = None
        self.last_run_seconds = None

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
            raise ViewerError("The manifest has problems, so nothing can be shown. " + sentences(e.problems)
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
                    tag=V.recording_tag(r.material, r.amount, r.unit, r.role) if self.mode == "manifest"
                    else "not described",
                    results_up_to_date=self.up_to_date(r), counts=counts, opened=loaded is not None,
                    open_sentence=loaded["result"]["sentence"] if loaded else "",
                    short=loaded["result"]["short"] if loaded else "",
                    conversion_note=V.conversion_note(size, self.cache_dir) if st["status"] != V.READY else "")

    def unlisted(self, m: pd.DataFrame) -> list:
        if self.mode == "folder":
            return []
        return V.find_unlisted(m, self.cache_dir)

    def unlisted_info(self, u: dict) -> dict:
        """A file that is not in the manifest, as the browser sees it: a token and a display name, never a path."""
        st = V.cache_status(u["path"], self.cache_dir)
        loaded = self.loaded.get(NEW_PREFIX + u["token"])
        return dict(token=u["token"], name=u["name"], folder=os.path.relpath(u["folder"]),
                    size=V.size_text(u["size_bytes"]), size_bytes=u["size_bytes"], tag="not described",
                    status=st["status"], opened=loaded is not None,
                    short=loaded["result"]["short"] if loaded else "",
                    conversion_note=V.conversion_note(u["size_bytes"], self.cache_dir)
                    if st["status"] != V.READY else "")

    def new_file(self, token: str) -> dict:
        """The file that is not in the manifest with this token (found again in the manifest's folders)."""
        if self.mode == "folder":
            raise ViewerError("There is no new file with this token.", 404)
        entry = next((u for u in self.unlisted(self.rows()) if u["token"] == str(token)), None)
        if entry is None:
            raise ViewerError("This file is not in the list of new files any more (it may have been added to the "
                              "manifest). Reload the page.", 404)
        return entry

    def listing(self) -> dict:
        m = self.rows()
        described = m[(m["role"] != REFERENCE) & (m["material"] != "")] if len(m) else m
        samples = [dict(sample=str(s), ids=list(g["id"])) for s, g in described.groupby("sample", sort=False)] \
            if self.mode == "manifest" and len(described) else []

        def values(col):
            return sorted({str(x) for x in described[col] if str(x).strip()}) if len(described) else []

        return {"mode": self.mode, "recordings": [self.recording_info(r) for r in m.itertuples()],
                "unlisted": [self.unlisted_info(u) for u in self.unlisted(m)],
                "samples": samples, "materials": values("material"), "concentrations": values("concentration"),
                "units": values("unit"), "speed": V.conversion_speed(self.cache_dir)}

    # ---------------------------------------------------------------- Open
    def start_open(self, rid: str) -> dict:
        r = self.row(rid)
        return self._start_open(r, r.id.lower(), f"Open \"{r.id}\"", new=False, answer_id=r.id)

    def start_open_new(self, token: str) -> dict:
        u = self.new_file(token)
        r = SimpleNamespace(id=u["name"], full_path=u["path"], passes=1)
        return self._start_open(r, NEW_PREFIX + u["token"], f"Open \"{u['name']}\"", new=True, answer_id=u["token"])

    def _start_open(self, r, key: str, title: str, new: bool, answer_id: str) -> dict:
        loaded = self.loaded.get(key)
        if loaded is not None and V.cache_status(r.full_path, self.cache_dir)["status"] == V.READY:
            return {"ready": True, "id": answer_id, "result": loaded["result"]}
        try:
            job = self.jobs.start("open", title, lambda job: self._open(job, r, key, new), key=answer_id)
        except Busy as e:
            raise ViewerError(str(e), 409)
        return {"ready": False, "id": answer_id, "job": job.to_dict()}

    def _open(self, job, r, key: str, new: bool = False) -> dict:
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
        up = False if new else self.up_to_date(r)
        share = (0.6 if not up else 0.95) if converting else 0.0     # part of the bar for the conversion
        phase = {"now": "convert" if converting else "detect"}
        done = threading.Event()
        if converting:
            job.update(stage="Converting to a fast copy (first time only)", progress=0.0,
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
        saved, counts = False, None
        try:
            if up:
                job.log(f"The results in \"{self.results_folder(rid)}\" are up to date; reading them.")
                rec = open_recording(path, self.cache_dir, log)
                peaks = pd.read_csv(os.path.join(self.results_folder(rid), f"{rid}_peaks.csv"))
                if "cluster_head" not in peaks.columns:     # a table from before clusters were saved
                    from .clusters import add_clusters

                    peaks = add_clusters(peaks)
                counts = V.summary_counts(self.out, rid, self.threshold)
            elif self.mode == "manifest" and not new:
                res, _ = write_analysis(path, self.results_folder(rid), rid, Params(threshold=self.threshold),
                                        self.cache_dir, log=log, progress=progress)
                rec, peaks, saved = res.recording, res.peaks, True
                counts = V.summary_counts(self.out, rid, self.threshold)
                job.log(f"Results saved to \"{self.results_folder(rid)}\".")
            else:                                       # folder mode or a new file: in memory only, nothing written
                res = analyze(path, Params(threshold=self.threshold), self.cache_dir, log=log, progress=progress)
                rec, peaks = res.recording, res.peaks
            if counts is None and not up and not saved:
                s = res.summary()
                counts = {"peaks_valid": s["peaks_valid"], "clusters_valid": s["clusters_valid"],
                          "duration_s": s["duration_s"]}
        except (AnalysisStopped, RecordingError) as e:
            raise JobError(str(e))
        finally:
            done.set()
        base = block_baseline(rec.blocks)
        plateaus = find_plateaus(rec.blocks, min_level=Params().plateau_min_level)
        result = dict(id=rid, file_size_bytes=size, rows=rec.n, duration_s=rec.duration,
                      seconds=time.perf_counter() - t0, converted="convert_s" in rec.timings,
                      convert_s=rec.timings.get("convert_s"), up_to_date=bool(up), saved=saved, new=bool(new))
        result["sentence"] = V.open_sentence(result)
        result["short"] = V.open_short(result)
        with self.lock:
            self.loaded[key] = dict(rec=rec, base=base, plateaus=plateaus, peaks=peaks, result=result,
                                    counts=counts, passes=int(r.passes))
        return result

    def opened(self, rid: str):
        r = self.row(rid)
        s = self.loaded.get(r.id.lower())
        if s is None:
            raise ViewerError(f"\"{r.id}\" is not open yet. Pick it in the list and press Open.", 409)
        return r, s

    def opened_new(self, token: str):
        s = self.loaded.get(NEW_PREFIX + str(token))
        if s is None:
            self.new_file(token)                       # a plain 404 for a token that is not a new file
            raise ViewerError("This file is not open yet. Pick it in the list and press Open.", 409)
        return s

    def overview(self, s: dict, n_pass: int, rid: str = "", counts=None, from_file: bool = False) -> dict:
        data = V.overview(s["rec"], s["peaks"], int(n_pass), s["plateaus"])
        counts = counts if from_file else s.get("counts")
        n = counts.get("clusters_valid") if counts else None
        data.update(id=rid, passes_in_manifest=int(n_pass), counts=counts, open_sentence=s["result"]["sentence"],
                    short=s["result"]["short"], threshold=self.threshold, headline_count=n,
                    headline=V.peaks_headline(n),
                    counts_note="" if counts else "No results for this recording yet: pick it and press Open.")
        return data

    def _drop_unready_loaded(self) -> None:
        """Forget open recordings whose converted copy may be rebuilt by a job (run or prepare)."""
        with self.lock:
            for key in list(self.loaded):
                rec = self.loaded[key]["rec"]
                if not rec.source or V.cache_status(rec.source, self.cache_dir)["status"] != V.READY:
                    del self.loaded[key]

    # ---------------------------------------------------------------- Update all results (run)
    def start_run(self) -> dict:
        if self.mode == "folder":
            raise ViewerError("Update all results needs a manifest. Start the viewer with --manifest manifest.csv.",
                              400)
        if not os.path.exists(self.manifest):
            raise ViewerError(f"There is no manifest at \"{self.manifest}\".", 400)
        try:
            job = self.jobs.start("run", "Update all results", self._run)
        except Busy as e:
            raise ViewerError(str(e), 409)
        return {"job": job.to_dict()}

    def _run(self, job) -> dict:
        self._drop_unready_loaded()                     # a cache that run may rebuild must not be open here
        cmd = [sys.executable, "-m", "suctionpeaks", "run", "--manifest", self.manifest, "--out", self.out,
               "--cache-dir", self.cache_dir, "--threshold", f"{self.threshold:g}"]
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        env["PYTHONPATH"] = PACKAGE_PARENT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        job.log("python -m suctionpeaks run " + " ".join(f"\"{x}\"" if " " in x else x for x in cmd[4:]))
        job.update(stage="Reading the list of recordings", progress=0.01)
        t0 = time.time()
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
            raise JobError("The update stopped before it started: the manifest has a problem (the log names the "
                           "row). Nothing was analysed.")
        if code == 0:
            sentence = "All results are up to date: every recording was read, checked and used for the estimates."
        elif code == 1:
            sentence = ("The update finished, but a recording failed or a check says FAIL. The log says which; the "
                        "other results were made.")
        else:
            raise JobError(f"The update stopped with exit code {code}. The log shows the last lines.")
        self.last_run_seconds = time.time() - t0
        return {"exit_code": code, "sentence": sentence}

    def stop(self):
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()

    def update_text(self, m: pd.DataFrame) -> str:
        rows = [(r.id, r.full_path, self.up_to_date(r)) for r in m.itertuples() if r.role != REFERENCE]
        text = V.update_sentence(rows, self.out, self.threshold, self.cache_dir)
        if self.last_run_seconds is not None:
            text += f" The last update took {V.time_text(self.last_run_seconds)}."
        return text

    def results_url(self, *parts: str) -> str:
        return "/results/" + "/".join(quote(p) for p in parts)

    # ---------------------------------------------------------------- what cards 3 and 4 need
    def needs(self, r, purpose: str, m: pd.DataFrame, peaks: dict | None = None) -> dict:
        """What card 3 (purpose "volume": this recording) or card 4 ("size": its whole sample) needs.

        {state: "ready", key, folder, cal, g, own}        everything is there and up to date
        {state: "prepare", why, reason, ids, keys}         run.analyse_rows(only=ids) and calibrate_groups(only=keys)
        {state: "none", reason}                            it cannot be made; the reason in one plain sentence
        A calibration is out of date by content (see STALE): missing or unreadable, made with another threshold or
        merge gap, made from other manifest rows, or older than a recording's results (or a recording changed)."""
        from .checks import load_peaks
        from .estimate import calibration_matches, read_calibration
        from .run import PHANTOM, calibration_groups, group_folder_name, up_to_date, why_not_calibrated
        from .volume import DEFAULT_GAP_MS

        noun = "No volume is estimated" if purpose == "volume" else "No size is predicted"
        worked_out = "A volume" if purpose == "volume" else "A size"
        if self.mode == "folder":
            return dict(state="none", reason=FOLDER_REASON)
        own = m[m["id"] == r.id] if purpose == "volume" else m[m["sample"].astype(str) == str(r.sample)]
        if (own["role"] == REFERENCE).any():
            return dict(state="none", reason=f"{noun} for this recording because it is marked as a reference. It is "
                                             "a test recording, or the program could not tell what it is from its "
                                             f"name.\n{worked_out} is worked out by comparing a recording with "
                                             "recordings of the same kind that have a known amount.\n"
                                             + KNOWN_AMOUNT_HELP)
        keys = list(dict.fromkeys(zip(own["material"], own["concentration"])))
        if len(keys) > 1:
            return dict(state="none", reason=f"The recordings of the sample \"{r.sample}\" are of different kinds ("
                        + ", ".join(_kind_text(k) for k in keys) + "), so one size cannot be predicted for them.")
        key = keys[0]
        groups = {k: g for k, g in calibration_groups(m)}
        if key not in groups:
            return dict(state="none", reason=f"There are no recordings of {_kind_text(key)} with a known amount, so "
                                             "there is nothing to compare this recording with yet.\n"
                                             + KNOWN_AMOUNT_HELP)
        g = groups[key]
        need_keys = [key] + [k for k in groups if k[0].lower() == PHANTOM and k[1] == key[1] and k != key]
        ids = list(dict.fromkeys(list(own["id"]) + [i for k in need_keys for i in groups[k]["id"]]))
        rowmap = {x.id: x for x in m.itertuples()}
        not_up = [i for i in ids if not up_to_date(rowmap[i].full_path, self.results_folder(i), i, self.threshold)]
        folder = os.path.join(self.out, "calibration", group_folder_name(*key))
        cal_path = os.path.join(folder, "calibration.json")
        reason, cal = None, None
        try:
            cal = read_calibration(folder)
        except (OSError, ValueError):
            reason = "missing"
        if reason is None:
            try:
                same_settings = ([float(x) for x in cal.get("thresholds", [])] == [self.threshold]
                                 and float(cal.get("merge_gap_ms", -1)) == float(DEFAULT_GAP_MS))
            except (TypeError, ValueError):
                same_settings = False
            if not same_settings:
                reason = "threshold"
            elif not calibration_matches(cal, g, self.threshold, DEFAULT_GAP_MS):
                reason = "list"
            elif any(i in not_up for i in g["id"]) or self._newer_peaks(g, cal_path):
                reason = "recording"
        own_not_up = [i for i in own["id"] if i in not_up]
        if reason is None and not own_not_up:
            return dict(state="ready", key=key, folder=folder, cal=cal, g=g, own=own)
        if reason is None:
            return dict(state="prepare", reason="own", why=self._stage(purpose, "own"), ids=own_not_up, keys=[])
        if not [i for i in g["id"] if i in not_up]:     # analysing cannot help: can the group be calibrated at all?
            if peaks is None:
                peaks, _ = load_peaks(m, self.out, self.threshold)
            why = why_not_calibrated(g, peaks)
            if why:
                what = "The volume cannot be estimated yet" if purpose == "volume" else "No size can be predicted yet"
                return dict(state="none", reason=f"{what}: the recordings of {_kind_text(key)} with a known amount "
                                                 f"are not enough ({why}).")
        return dict(state="prepare", reason=reason, why=self._stage(purpose, reason), ids=not_up, keys=need_keys)

    @staticmethod
    def _stage(purpose: str, reason: str) -> str:
        if reason == "missing":
            return f"Preparing {WHAT[purpose]}; first time only"
        return f"Preparing {WHAT[purpose]}: {STALE[reason]}"

    def _newer_peaks(self, g: pd.DataFrame, cal_path: str) -> bool:
        try:
            t = os.path.getmtime(cal_path)
        except OSError:
            return True
        for rid in g["id"]:
            p = os.path.join(self.results_folder(rid), f"{rid}_peaks.csv")
            try:
                if os.path.getmtime(p) > t:
                    return True
            except OSError:
                continue
        return False

    @staticmethod
    def _public(st: dict) -> dict:
        if st["state"] == "prepare":
            return {"state": "prepare", "why": st["why"]}
        return {"state": st["state"], "reason": st.get("reason", "")}

    def start_prepare(self, rid: str, purpose: str) -> dict:
        from .run import analyse_rows, calibrate_groups
        from .volume import DEFAULT_GAP_MS

        if purpose not in WHAT:
            raise ViewerError("\"for\" must be volume or size.", 400)
        m = self.rows()
        r = self.row(rid, m)
        st = self.needs(r, purpose, m)
        if st["state"] != "prepare":
            return {"ready": True, **self._public(st)}
        stage = st["why"]
        rowmap = {x.id: x for x in m.itertuples()}
        unconverted = [rowmap[i] for i in st["ids"]
                       if V.cache_status(rowmap[i].full_path, self.cache_dir)["status"] != V.READY]
        note = ""
        if unconverted:
            total = sum(os.path.getsize(os.path.realpath(x.full_path)) for x in unconverted)
            note = (f"{len(unconverted)} file{'' if len(unconverted) == 1 else 's'} must be converted first. "
                    + V.conversion_note(total, self.cache_dir))

        def fn(job):
            self._drop_unready_loaded()
            n = len(st["ids"])
            top = 0.85 if st["keys"] else 0.98
            job.update(stage=stage, progress=0.02, note=note)
            if n:
                count = {"i": 0}

                def on_line(line):
                    if line.strip().startswith("[") and "/" in line[:10] and "]" in line[:10]:
                        count["i"] += 1
                        job.update(stage=f"{stage} ({count['i']} of {n} recordings read)",
                                   progress=0.02 + (top - 0.02) * count["i"] / n)

                log = _JobLog(job, on_line)
                with contextlib.redirect_stdout(log):
                    done = analyse_rows(m, self.out, self.threshold, self.cache_dir, only=st["ids"])
                log.flush()
                failed = [x for x in done if x["status"] == "failed"]
                if failed:
                    x = failed[0]
                    raise JobError(f"The recording \"{x['id']}\" could not be read, so {WHAT[purpose]} cannot be "
                                   f"made: {_plain_job_error(x.get('text', ''))}")
            if st["keys"]:
                job.update(stage=f"{stage} (comparing with the recordings of known amount)", progress=0.88, note="")
                log = _JobLog(job)
                with contextlib.redirect_stdout(log):
                    made, skipped = calibrate_groups(m, self.out, self.threshold, self.manifest, DEFAULT_GAP_MS,
                                                     only=set(st["keys"]))
                log.flush()
                main = group_name(*st["keys"][0])
                if not any(d["name"] == main for d in made):
                    why = next((w for name, w in skipped if name == main), "it could not be made")
                    raise JobError(f"{WHAT[purpose][0].upper() + WHAT[purpose][1:]} cannot be made: the recordings "
                                   f"of {_kind_text(st['keys'][0])} with a known amount are not enough ({why}).")
            return {"done": True, "purpose": purpose, "id": r.id}

        try:
            job = self.jobs.start("prepare", stage, fn, key=r.id)
        except Busy as e:
            raise ViewerError(str(e), 409)
        return {"ready": False, "job": job.to_dict()}

    # ---------------------------------------------------------------- card 3
    def volume(self, rid: str) -> dict:
        """The volume of one recording on its own (estimate.estimate_one with only its row), each pass, and more."""
        from . import estimate as E
        from .checks import load_peaks
        from .volume import DEFAULT_GAP_MS, pass_features, split_passes

        m = self.rows()
        r = self.row(rid, m)
        peaks, _ = load_peaks(m, self.out, self.threshold) if self.mode == "manifest" else ({}, {})
        st = self.needs(r, "volume", m, peaks)
        if st["state"] != "ready":
            return self._public(st)
        cal, own = st["cal"], st["own"]
        out = E.estimate_one(r.id, own, peaks, cal)
        if isinstance(out, str):
            if out.startswith("no valid peaks"):
                return {"state": "none", "reason": "This recording has no peaks, so its volume cannot be estimated."}
            return {"state": "none", "reason": f"The volume cannot be estimated: {out}."}
        unit = cal.get("unit", "") or ""
        k = cal["calibration"]["n_clu"]["k_per_unit"]
        v = peaks[r.id]
        parts, split_note = split_passes(v["time_s"].to_numpy(), int(r.passes))
        per = [pass_features(v.iloc[ix], DEFAULT_GAP_MS)["n_clu"] / k for ix in parts]
        x = float(out["estimate"]["n_clu"])
        word = "volume" if unit.lower() in VOLUME_UNITS else "amount"
        sentence = f"Estimated {word}: {fmt(x, unit)}"
        per_pass = (f"per suction pass: {', '.join(fmt(p) for p in per)} {unit}".rstrip() if len(per) > 1 else "")
        known_line, setup_line, loo_line = "", "", ""
        if out["known"] is not None:
            known, diff = f"{out['known']:g} {unit}".strip(), f"{x - out['known']:+.2f} {unit}".strip()
            known_line = f"Known amount: {known}; difference: {diff}"
            if r.role == "calibrate" and r.id in cal.get("recordings", []):
                setup_line = CALIBRATION_NOTE
                loo = self._recording_loo(st["folder"], r.id)
                if loo is not None:
                    loo_line = (f"Estimated without this recording's sample in the method (leave one sample out): "
                                f"{fmt(loo, unit)}; difference: {loo - out['known']:+.2f} {unit}".rstrip())
        name = group_name(*st["key"])
        from .run import group_folder_name

        fname = group_folder_name(*st["key"])
        report = (self.results_url("calibration", fname, "report.html")
                  if os.path.exists(os.path.join(st["folder"], "report.html")) else "")
        check_path = os.path.join(self.out, "check_report.txt")
        return {"state": "ready", "id": r.id, "sentence": sentence, "per_pass": per_pass, "known_line": known_line,
                "setup_line": setup_line, "loo_line": loo_line, "estimate": x, "per_pass_values": per, "unit": unit, "known": out["known"],
                "more": {"group": name, "group_sentence": self._group_sentence(st["g"], st["folder"], cal, name),
                         "facts_confirmed": bool(out["confirmed"]), "warnings": list(out["warnings"]),
                         "split_note": split_note or "", "report": report,
                         "checks": V.check_lines(check_path, r.id),
                         "checks_note": "" if os.path.exists(check_path) else
                         "The checks have not been run yet; press Update all results.",
                         "update": self.update_text(m),
                         "index": os.path.exists(os.path.join(self.out, "index.html"))}}

    @staticmethod
    def _recording_loo(folder: str, rid: str):
        """The leave-one-sample-out estimate of one calibration recording (the mean over its passes), as written by run
        in the group's estimates.csv; None when the table or the recording is missing."""
        try:
            res = pd.read_csv(os.path.join(folder, "estimates.csv"), dtype={"file": str})
            values = res.loc[res["file"] == rid, "loo_n_clu"].dropna()
        except Exception:                           # a missing or old table: no line rather than an error
            return None
        return float(values.mean()) if len(values) else None

    @staticmethod
    def _group_sentence(g: pd.DataFrame, folder: str, cal: dict, name: str) -> str:
        """How good the method is for this kind of recording: the sentence run prints for the group."""
        from .run import error_sentence

        try:
            res = pd.read_csv(os.path.join(folder, "estimates.csv"), dtype={"sample": str})
            text = error_sentence(name, g, res, cal["accuracy"], cal.get("unit", ""))
        except Exception:                           # a missing or old table: no sentence rather than an error
            return ""
        return text + ("" if cal.get("facts_confirmed", True) else " (facts unconfirmed)") + "."

    # ---------------------------------------------------------------- card 4
    def predict_for(self, rid: str) -> dict:
        """Card 4: the prediction of the whole sample of a recording, or what is needed first."""
        from .checks import load_peaks

        m = self.rows()
        r = self.row(rid, m)
        peaks, _ = load_peaks(m, self.out, self.threshold) if self.mode == "manifest" else ({}, {})
        st = self.needs(r, "size", m, peaks)
        if st["state"] != "ready":
            return self._public(st)
        res = self.predict(str(r.sample), m)
        if "reason" in res:
            return {"state": "none", "reason": res["reason"]}
        return {"state": "ready", "id": r.id, **res}

    def predict(self, sample: str, m: pd.DataFrame | None = None) -> dict:
        """The estimate of one sample, exactly as the estimate command makes it (estimate.estimate_samples)."""
        from . import estimate as E
        from .checks import load_peaks
        from .run import calibration_groups, group_folder_name, why_not_calibrated
        from .volume import DEFAULT_GAP_MS

        m = self.rows() if m is None else m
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
                    not_calibrated[name] = "the saved calibration does not match the manifest any more"
            else:
                not_calibrated[name] = why_not_calibrated(g, peaks) or "it has not been calibrated yet"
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
        not_reliable = bool(r["level_differs"] or r["setup_differs"])     # only the guards; not unconfirmed facts
        headline = (f"Predicted size: {fmt(x, unit)} (likely between {fmt(low)} and {fmt(high, unit)})"
                    + (" (not reliable)" if not_reliable else ""))
        known_line, loo_line, setup_line = "", "", ""
        if r["known"] is not None and r["sample"] in r["cal"].get("samples", []):
            setup_line = CALIBRATION_NOTE
        if r["known"] is not None:
            known_line = f"Known amount: {r['known']:g} {unit}; difference: {x - r['known']:+.2f} {unit}".rstrip()
            if r.get("loo") is not None:
                loo_line = (f"Estimated without this sample in the method (leave one sample out): "
                            f"{fmt(r['loo'], unit)}; difference: {r['loo'] - r['known']:+.2f} {unit}".rstrip())
        unconfirmed_line = ""
        if not r["confirmed"]:
            what = "weights" if unit.lower() in MASS_UNITS else ("volumes" if unit.lower() in VOLUME_UNITS
                                                                 else "amounts")
            unconfirmed_line = f"Based on {r['material']} {what} that are not confirmed."
        return {"sample": sample, "group": r["group"], "unit": unit, "estimate": x, "low": low, "high": high,
                "typical": r["typical"], "worst": r["worst"], "in_range": bool(r["in_range"]), "ids": r["ids"],
                "known": r["known"], "loo": r.get("loo"), "headline": headline, "not_reliable": not_reliable,
                "guard_sentence": guard_sentence(r), "unconfirmed_line": unconfirmed_line,
                "known_line": known_line, "loo_line": loo_line, "setup_line": setup_line,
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
            raise ViewerError("This recording is not in the list of new files any more. Reload the page.", 404)
        try:
            added = add_rows(self.manifest, [entry["path"]], form.material, form.concentration, form.amount,
                             form.unit, form.passes, form.sample, form.source.strip() or VIEWER_SOURCE, form.notes,
                             form.id, cache_dir=self.cache_dir)
        except ManifestError as e:
            text = "; ".join(e.problems)
            for flag, word in FORM_WORDS:
                text = text.replace(flag, word)
            raise ViewerError("Nothing was added: " + text + ".", 400)
        r = next(added.itertuples())
        amount = "blank (to predict)" if math.isnan(r.amount) else f"{r.amount:g} {r.unit}".strip()
        return {"id": r.id, "row": int(r.row), "sentence": f"Added \"{r.id}\" to the manifest (row {r.row}): "
                f"{group_name(r.material, r.concentration)}, amount {amount}, {r.passes} pass(es), sample "
                f"\"{r.sample}\", source \"{r.source}\"."}


def guard_sentence(r: dict) -> str:
    """Why a prediction is not reliable, in one plain sentence ('' when no guard fired)."""
    parts = []
    ratio = r.get("level_ratio")
    if r.get("level_differs") and ratio is not None and math.isfinite(ratio):
        parts.append(f"this sample's peaks are {abs(1 - ratio) * 100:.0f} percent "
                     f"{'weaker' if ratio < 1 else 'stronger'} than in the samples the method was made from")
    if r.get("setup_differs"):
        parts.append(("its" if parts else "this sample's") + " two sensor channels compare differently than in "
                     "those samples (it may have been recorded with another setup)")
    if not parts:
        return ""
    text = ", and ".join(parts) + ", so the answer may be wrong."
    return text[0].upper() + text[1:]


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


def _check_window(start: float, length: float, threshold: float) -> None:
    if not (math.isfinite(start) and math.isfinite(length) and math.isfinite(threshold)) or threshold <= 0:
        raise ViewerError("Start, length and threshold must be numbers (the threshold above 0).", 400)


def create_viewer(manifest: str | None = None, out: str = "results", cache_dir: str = "cache",
                  data_dir: str | None = None, threshold: float = ANALYSIS_THRESHOLD) -> FastAPI:
    v = Viewer(manifest, out, cache_dir, data_dir, threshold)

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        v.stop()                                # stopping the viewer also stops a running update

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
            return _plain_page("There is no results index yet. Press \"Update all results\" in the viewer (card 3, "
                               "under \"See more information about this\"); it writes results/index.html.", 404)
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
        return v.listing()

    @app.post("/api/recordings/{rid}/open")
    def open_recording(rid: str):
        return v.start_open(rid)

    @app.get("/api/recordings/{rid}/overview")
    def overview(rid: str):
        r, s = v.opened(rid)
        counts = V.summary_counts(v.out, r.id, v.threshold) if v.mode == "manifest" else s.get("counts")
        return v.overview(s, int(r.passes), r.id, counts, from_file=True)

    @app.get("/api/recordings/{rid}/window")
    def window(rid: str, start: float = 0.0, length: float = 5.0, threshold: float = ANALYSIS_THRESHOLD,
               channel: int = 2):
        _, s = v.opened(rid)
        _check_window(start, length, threshold)
        return V.window(s["rec"], s["base"], s["plateaus"], s["peaks"], start, length, threshold, channel,
                        v.threshold)

    @app.get("/api/recordings/{rid}/volume")
    def volume(rid: str):
        return v.volume(rid)

    @app.post("/api/recordings/{rid}/predict")
    def predict(rid: str):
        return v.predict_for(rid)

    @app.post("/api/recordings/{rid}/prepare")
    def prepare(rid: str, purpose: str = Query("volume", alias="for")):
        return v.start_prepare(rid, purpose)

    @app.post("/api/new/{token}/open")
    def open_new(token: str):
        return v.start_open_new(token)

    @app.get("/api/new/{token}/overview")
    def overview_new(token: str):
        s = v.opened_new(token)
        return v.overview(s, 1, s["result"]["id"])

    @app.get("/api/new/{token}/window")
    def window_new(token: str, start: float = 0.0, length: float = 5.0, threshold: float = ANALYSIS_THRESHOLD,
                   channel: int = 2):
        s = v.opened_new(token)
        _check_window(start, length, threshold)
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

    if v.mode == "folder":
        from .server import add_legacy_routes

        add_legacy_routes(app, data_dir, cache_dir)
    return app
