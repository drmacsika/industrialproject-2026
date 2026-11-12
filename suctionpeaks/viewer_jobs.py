"""Background jobs of the web viewer: one job at a time, in its own thread, with progress and a log.

A job is a function job_fn(job) that calls job.update(stage=..., progress=...) and job.log(...) while it works and
returns its result (a dict). A JobError (or any other exception) ends the job with a plain message. The web requests
only read the job's state, so they are never blocked by a running job.
"""
from __future__ import annotations

import itertools
import threading
import time
import traceback

MAX_LOG_LINES = 2000


class JobError(Exception):
    """A job stopped. The message is written for the person using the viewer."""


class Busy(Exception):
    """Another job is running."""


class Job:
    def __init__(self, job_id: str, kind: str, title: str, key: str = ""):
        self.id, self.kind, self.title, self.key = job_id, kind, title, key
        self.state = "running"                  # running, done, failed
        self.stage, self.progress, self.note = "starting", 0.0, ""
        self.result, self.message = None, ""
        self.started, self.ended = time.time(), None
        self._lines, self._dropped = [], 0
        self._lock = threading.Lock()

    def update(self, stage: str | None = None, progress: float | None = None, note: str | None = None) -> None:
        with self._lock:
            if stage is not None:
                self.stage = stage
            if progress is not None:
                self.progress = float(min(1.0, max(0.0, progress)))
            if note is not None:
                self.note = note

    def log(self, text) -> None:
        with self._lock:
            for line in str(text).splitlines() or [""]:
                self._lines.append(line)
            if len(self._lines) > MAX_LOG_LINES:
                cut = len(self._lines) - MAX_LOG_LINES
                self._lines, self._dropped = self._lines[cut:], self._dropped + cut

    def to_dict(self, since: int = 0) -> dict:
        with self._lock:
            start = max(0, int(since) - self._dropped)
            lines = self._lines[start:]
            return {"id": self.id, "kind": self.kind, "title": self.title, "key": self.key, "state": self.state,
                    "stage": self.stage, "progress": round(self.progress, 4), "note": self.note,
                    "message": self.message, "result": self.result, "log": lines,
                    "next": self._dropped + len(self._lines),
                    "seconds": round((self.ended or time.time()) - self.started, 1)}


class JobRunner:
    """At most one running job. start() raises Busy while one runs."""

    def __init__(self):
        self._lock = threading.Lock()
        self._jobs: dict = {}
        self._current: Job | None = None
        self._ids = itertools.count(1)

    def start(self, kind: str, title: str, fn, key: str = "") -> Job:
        with self._lock:
            if self._current is not None and self._current.state == "running":
                raise Busy(f"Another job is running: {self._current.title}. Wait until it is finished.")
            job = Job(f"{kind}-{next(self._ids)}", kind, title, key)
            self._jobs[job.id] = job
            self._current = job
        threading.Thread(target=self._run, args=(job, fn), name=f"viewer-{job.id}", daemon=True).start()
        return job

    @staticmethod
    def _run(job: Job, fn) -> None:
        try:
            result = fn(job)
        except JobError as e:
            job.message, job.state = str(e), "failed"
        except Exception as e:                  # never let a job die silently; the details go to the terminal
            traceback.print_exc()
            job.message = f"The job stopped because of an unexpected problem ({type(e).__name__}: {e})."
            job.state = "failed"
        else:
            job.result, job.progress, job.state = result, 1.0, "done"
        job.ended = time.time()

    def get(self, job_id: str):
        return self._jobs.get(job_id)

    def current(self):
        return self._current

    def busy(self) -> bool:
        return self._current is not None and self._current.state == "running"
