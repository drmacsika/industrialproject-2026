from __future__ import annotations

import argparse
import json
import os
import sys

from .detect import Params


def _params(a) -> Params:
    p = Params(threshold=a.threshold)
    if getattr(a, "bounds", None):
        lo, hi = a.bounds.split(",")
        p.class_bounds = (float(lo), float(hi))
    if getattr(a, "gap", None) is not None:
        p.segment_gap_s = a.gap
    return p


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

    if a.cmd == "convert":
        from .io import convert_csv

        rec = convert_csv(a.file, a.cache_dir)
        print(f"rows: {rec.n:,}   length: {rec.duration:.1f} s   cache: {rec.path}")
        return 0

    if a.cmd == "analyze":
        from .pipeline import analyze, format_timings

        stem = os.path.splitext(os.path.basename(a.file))[0]
        a.out = os.path.join(a.out, stem, f"t{a.threshold:g}")  # results/<recording>/t<threshold>/
        os.makedirs(a.out, exist_ok=True)
        res = analyze(a.file, _params(a), a.cache_dir)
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
        out_dir = os.path.join(a.out, os.path.splitext(os.path.basename(a.file))[0], "demo")  # results/<recording>/demo/
        text = run_demo(a.file, out_dir, _params(a), a.plateau_file, a.cache_dir, groups)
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
