from __future__ import annotations

import argparse
import json
import os
import sys

from .detect import Params
from .sniff import strip_ending


def _params(a) -> Params:
    p = Params(threshold=a.threshold)
    if getattr(a, "bounds", None):
        lo, hi = a.bounds.split(",")
        p.class_bounds = (float(lo), float(hi))
    if getattr(a, "gap", None) is not None:
        p.segment_gap_s = a.gap
    return p


def _stop(message: str) -> int:
    print(message, file=sys.stderr)
    return 2


def _check_results_folder(out_dir: str, stem: str, file: str):
    """Stop (return a message) when out_dir already holds results of a different recording.

    "Different" means a different real path AND different content (size or fingerprint). The same recording found at
    a new location is fine: a note is printed and the new path is recorded. A summary made before these keys existed
    is overwritten as before. Returns a message to stop with, or None."""
    from .io import source_identity

    summary = os.path.join(out_dir, f"{stem}_summary.json")
    if not os.path.exists(summary):
        return None
    try:
        real, size, fingerprint = source_identity(file)
        with open(summary, encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        return None  # an unreadable summary or file: the analysis itself reports what is wrong
    old_path = old.get("source_path")
    if not old_path or old_path == real:
        return None
    if old.get("source_size") == size and old.get("source_fingerprint") == fingerprint:
        print(f'Note: same recording as before, found at a new location: "{old_path}" -> "{real}".')
        return None
    return (f'Stopped: the folder "{out_dir}" already holds results of a different recording with the same name.\n'
            f'  results made from: "{old_path}"\n'
            f'  this recording:    "{real}"\n'
            f'Nothing was written. To keep both, run again with --out set to another folder, '
            f'or move the old folder out of the way first.')


class AnalysisStopped(Exception):
    """The analysis of one recording stopped. The message is written for the person running the program."""


def write_analysis(file: str, out_dir: str, stem: str, params: Params, cache_dir: str = "cache", log=print,
                   progress=None):
    """Analyse one recording and write its tables, overview picture and summary to out_dir, with names <stem>_*.

    This is the analyze command's code path; the run command uses it too (with the manifest id as stem).
    Returns (Result, path of the picture or a note why it was skipped). Raises AnalysisStopped when out_dir holds
    results of a different recording or when the file cannot be read as a recording; nothing is written then.
    progress: optional, called with the part of the detection that is done (0 to 1), as in pipeline.analyze."""
    from .io import RecordingError
    from .pipeline import analyze

    message = _check_results_folder(out_dir, stem, file)
    if message:
        raise AnalysisStopped(message)
    try:
        res = analyze(file, params, cache_dir, log, progress=progress)
    except RecordingError as e:
        raise AnalysisStopped(str(e)) from e
    os.makedirs(out_dir, exist_ok=True)
    res.peaks.to_csv(os.path.join(out_dir, f"{stem}_peaks.csv"), index=False)
    res.plateaus.to_csv(os.path.join(out_dir, f"{stem}_plateaus.csv"), index=False)
    res.windows.to_csv(os.path.join(out_dir, f"{stem}_windows_of_15.csv"), index=False)
    res.segments.to_csv(os.path.join(out_dir, f"{stem}_segments.csv"), index=False)
    picture = os.path.join(out_dir, f"{stem}_overview.png")
    try:
        from .plots import plot_overview

        plot_overview(res, picture)
    except Exception as e:  # the picture is a convenience; never fail the analysis because of it
        picture = f"(picture skipped: {e})"
    with open(os.path.join(out_dir, f"{stem}_summary.json"), "w", encoding="utf-8") as f:
        json.dump({**res.summary(), "timings": res.timings}, f, indent=1)
    return res, picture


LOOPBACK = ("127.0.0.1", "localhost")


def _serve(a) -> int:
    """Start the viewer on 127.0.0.1. With --data-dir and no --manifest: a folder without a manifest, as before."""
    if a.host not in LOOPBACK:
        return _stop(f'The viewer listens on 127.0.0.1 only, so other computers cannot reach it (--host "{a.host}" '
                     f'is not allowed). Leave out --host.')
    if a.data_dir is not None and a.manifest is not None:
        return _stop("Use either --manifest or --data-dir, not both.")
    import uvicorn

    if a.data_dir is not None:
        if not os.path.isdir(a.data_dir):
            return _stop(f'Not a folder: "{a.data_dir}".')
        from .server import create_app

        app = create_app(a.data_dir, a.cache_dir)
        print(f'Viewer for the folder "{a.data_dir}" (no manifest).')
    else:
        manifest = a.manifest or "manifest.csv"
        if not os.path.exists(manifest):
            return _stop(f'No manifest at "{manifest}". Make one with: python -m suctionpeaks manifest draft '
                         f'--data FOLDER, or start the viewer with --data-dir FOLDER.')
        from .viewer_api import create_viewer

        app = create_viewer(manifest, a.out, a.cache_dir)
        print(f'Viewer for "{manifest}"; results in "{a.out}".')
    print(f"Open http://127.0.0.1:{a.port} in your browser (Ctrl+C to stop).")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
    return 0


# commands that live in their own module; "python -m suctionpeaks NAME ..." hands the rest of the line to them
# NAME: (module, help[, function; default main])
DELEGATED = {
    "run": ("run", "analyse, check, calibrate and estimate everything listed in manifest.csv"),
    "manifest": ("manifest", "write a draft manifest, check one or add rows (same as python -m suctionpeaks.manifest)"),
    "checks": ("checks", "check the manifest against the analyze results (same as python -m suctionpeaks.checks)"),
    "estimate": ("estimate", "estimate the amount of samples listed in manifest.csv, by their id"),
    "strips": ("strips", "equal-scale pictures of recordings named by their manifest id", "main_by_id"),
}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in DELEGATED:
        import importlib

        entry = DELEGATED[argv[0]]
        module = importlib.import_module(f".{entry[0]}", __package__)
        return getattr(module, entry[2] if len(entry) > 2 else "main")(argv[1:])

    ap = argparse.ArgumentParser(prog="suctionpeaks", description="Peak detection for two-channel suction recordings.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, entry in DELEGATED.items():
        sub.add_parser(name, help=entry[1] + f"; see python -m suctionpeaks {name} -h", add_help=False)

    c = sub.add_parser("convert", help="convert a CSV to the fast binary cache (one time)")
    c.add_argument("file")
    c.add_argument("--cache-dir", default="cache")

    for name, help_ in (("analyze", "detect peaks in a whole recording and write tables"), ("demo", "make the six demo figures from the reference recording")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("file")
        s.add_argument("--threshold", type=float, default=85.0, help="minimum peak height above baseline on adc2 (default 85)")
        s.add_argument("--bounds", help="optional: your own class limits 'low|middle,middle|high' on adc2 heights, e.g. 422,1057. Normally not needed: the limits are worked out automatically from the file's groups")
        s.add_argument("--gap", type=float, default=None, help="quiet gap in seconds that separates groups of peaks (default: chosen automatically)")
        s.add_argument("--cache-dir", default="cache")
        s.add_argument("--out", default="results", help="root results folder (default results): analyze writes <out>/<recording>/t<threshold>/, demo writes <out>/<recording>/demo/")
        if name == "demo":
            s.add_argument("--plateau-file", help="a second recording that contains plateaus, e.g. the 2high big pieces file")
            s.add_argument("--groups", help="custom groups 'name:start-end:expected,...' (default: the Big pieces reference file)")

    v = sub.add_parser("serve", help="start the local web viewer (open a recording, see the peaks, estimate the "
                                     "volume, predict a tumour size)")
    v.add_argument("--manifest", default=None, help="the table of facts (default manifest.csv)")
    v.add_argument("--out", default="results", help="root results folder (default results)")
    v.add_argument("--data-dir", default=None, help="older use: list the recordings of this folder without a manifest "
                                                    "(cards 3 and 4 then need a manifest)")
    v.add_argument("--cache-dir", default="cache")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--host", default="127.0.0.1", help="only 127.0.0.1 (or localhost): the viewer is for this "
                                                       "computer only")

    a = ap.parse_args(argv)

    from .io import RecordingError

    if a.cmd == "convert":
        from .io import convert_csv

        try:
            rec = convert_csv(a.file, a.cache_dir)
        except RecordingError as e:
            return _stop(str(e))
        print(f"rows: {rec.n:,}   length: {rec.duration:.1f} s   cache: {rec.path}")
        return 0

    if a.cmd == "analyze":
        from .pipeline import format_timings

        stem = strip_ending(a.file)
        a.out = os.path.join(a.out, stem, f"t{a.threshold:g}")  # results/<recording>/t<threshold>/
        try:
            res, picture = write_analysis(a.file, a.out, stem, _params(a), a.cache_dir)
        except AnalysisStopped as e:
            return _stop(str(e))
        print(format_timings(res))
        print(f"\ntables and the overview picture written to {a.out}/  ({os.path.basename(picture)})")
        return 0

    if a.cmd == "demo":
        from .demo import parse_groups, run_demo

        groups = parse_groups(a.groups) if a.groups else None
        out_dir = os.path.join(a.out, strip_ending(a.file), "demo")  # results/<recording>/demo/
        try:
            text = run_demo(a.file, out_dir, _params(a), a.plateau_file, a.cache_dir, groups)
        except RecordingError as e:
            return _stop(str(e))
        print(text)
        print(f"\nfigures and tables written to {out_dir}/")
        return 0

    if a.cmd == "serve":
        return _serve(a)
    return 1


if __name__ == "__main__":
    sys.exit(main())
