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
        with open(summary) as f:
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
            f'or move the old folder to archive/ first.')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="suctionpeaks", description="Peak detection for two-channel suction recordings.")
    sub = ap.add_subparsers(dest="cmd", required=True)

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

    v = sub.add_parser("serve", help="start the local web viewer")
    v.add_argument("--data-dir", default=".", help="folder with CSV files or binary caches")
    v.add_argument("--cache-dir", default="cache")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--host", default="127.0.0.1")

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
        from .pipeline import analyze, format_timings

        stem = strip_ending(a.file)
        a.out = os.path.join(a.out, stem, f"t{a.threshold:g}")  # results/<recording>/t<threshold>/
        message = _check_results_folder(a.out, stem, a.file)
        if message:
            return _stop(message)
        try:
            res = analyze(a.file, _params(a), a.cache_dir)
        except RecordingError as e:
            return _stop(str(e))
        os.makedirs(a.out, exist_ok=True)
        res.peaks.to_csv(os.path.join(a.out, f"{stem}_peaks.csv"), index=False)
        res.plateaus.to_csv(os.path.join(a.out, f"{stem}_plateaus.csv"), index=False)
        res.windows.to_csv(os.path.join(a.out, f"{stem}_windows_of_15.csv"), index=False)
        res.segments.to_csv(os.path.join(a.out, f"{stem}_segments.csv"), index=False)
        picture = os.path.join(a.out, f"{stem}_overview.png")
        try:
            from .plots import plot_overview

            plot_overview(res, picture)
        except Exception as e:  # the picture is a convenience; never fail the analysis because of it
            picture = f"(picture skipped: {e})"
        with open(os.path.join(a.out, f"{stem}_summary.json"), "w") as f:
            json.dump({**res.summary(), "timings": res.timings}, f, indent=1)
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
        import uvicorn

        from .server import create_app

        app = create_app(a.data_dir, a.cache_dir)
        print(f"open http://{a.host}:{a.port} in your browser (Ctrl+C to stop)")
        uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
