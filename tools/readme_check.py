#!/usr/bin/env python3
"""Clean-machine check: does the README work for someone who has only the repository?

Run from the project folder (any Python 3 with the standard library; git must be installed):

    python tools/readme_check.py

What it does, in a temporary folder (the project folder, data/ and cache/ are never written):
  1. Clean copy: the files git would commit (tracked files and new files that git does not ignore), copied from the
     working folder. Files that git ignores are never copied (data/, cache/, results*/, example/data/,
     example/results/, .venv/ and so on). The untracked files it includes are listed. The result is the same before
     and after the new files are committed.
  2. A new virtual environment in the copy (python -m venv .venv).
  3. pip install -r requirements.txt in it. Without internet it says so and stops (exit 3); it never fakes a pass.
  4. The unit tests in the copy.
  5. python tools/make_example.py in the copy.
  6. Every code block of README.md marked with <!-- check --> on the line before it, in order, in the copy.
  7. README.md has no image or script loaded from the internet, and its first 40 lines name no recording of our own
     data (ids, samples and file names from manifest.csv).
  8. The numbers in the README section "What we measured" are the same as the constants in tools/golden_check.py.
It prints PASS or FAIL for each step and exits with 0 when all pass, 1 when a step fails, 2 when git is missing and
3 when pip cannot download the packages.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIRST_LINES = 40
MEASURED_HEADING = "## What we measured"
BIG_PIECES = 45                     # pieces in the Big pieces reference recording: 15 high, 15 middle, 15 low
# never copied, whatever the ignore file says
GUARDED = re.compile(r"^(data|tumour_data|cache|\.venv|example/data|example/results|example/cache|results[^/]*)/")
NO_INTERNET = ("Failed to establish a new connection", "Temporary failure in name resolution", "Network is unreachable",
               "No matching distribution found", "Could not find a version that satisfies", "nodename nor servname",
               "Name or service not known", "ConnectionError", "Max retries exceeded")
INSTALL_TEXT = ("-m venv .venv", "pip install -r requirements.txt")
GIT_MISSING = ("git is not available here, so a clean copy cannot be made. Install git, or run the check inside the "
               "project's git folder.")


class Stop(Exception):
    """The check cannot go on. code: the exit code."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ 1. the files of a clean copy
def _git(args, cwd: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, input=stdin, capture_output=True, text=True)


def clean_files(root: str) -> tuple[list, list]:
    """(files to copy, the untracked ones among them), as paths relative to root with / separators.

    Tracked files plus untracked files that git does not ignore, as they are in the working folder: a file that was
    moved or deleted is left out, and anything git ignores is left out even when it is tracked. Raises Stop when git
    is missing or root is not inside a git repository, or when a guarded folder would be copied."""
    if shutil.which("git") is None:
        raise Stop(GIT_MISSING, 2)
    if _git(["rev-parse", "--is-inside-work-tree"], root).returncode != 0:
        raise Stop(GIT_MISSING, 2)
    tracked = _git(["ls-files", "-z", "--cached"], root).stdout.split("\0")
    untracked = _git(["ls-files", "-z", "--others", "--exclude-standard"], root).stdout.split("\0")
    files = sorted({f for f in tracked + untracked if f and os.path.isfile(os.path.join(root, f))})
    ignored = set(_git(["check-ignore", "--no-index", "-z", "--stdin"], root, "\0".join(files)).stdout.split("\0"))
    files = [f for f in files if f not in ignored]
    guarded = [f for f in files if GUARDED.match(f)]
    if guarded:
        raise Stop("These files are in folders that must never be copied: " + ", ".join(f'"{f}"' for f in guarded[:5])
                   + ". Check .gitignore.", 1)
    untracked_set = set(untracked)
    return files, [f for f in files if f in untracked_set]


def copy_files(root: str, files, dest: str) -> None:
    for f in files:
        target = os.path.join(dest, *f.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(os.path.join(root, *f.split("/")), target)


# ------------------------------------------------------------------ README text
def check_blocks(text: str) -> list:
    """The code blocks marked with <!-- check --> on the line before them: [(line number, commands)]. Fenced blocks
    (```) and indented blocks (4 spaces) both work."""
    lines = text.splitlines()
    blocks = []
    for i, line in enumerate(lines):
        if line.strip() != "<!-- check -->":
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines):
            continue
        body = []
        if lines[j].lstrip().startswith("```"):
            k = j + 1
            while k < len(lines) and not lines[k].lstrip().startswith("```"):
                body.append(lines[k].strip())
                k += 1
        else:
            k = j
            while k < len(lines) and lines[k].startswith("    "):
                body.append(lines[k].strip())
                k += 1
        body = [b for b in body if b and not b.startswith("#")]
        if body:
            blocks.append((j + 1, body))
    return blocks


def internet_links(text: str) -> list:
    """Images and scripts loaded from the internet."""
    found = re.findall(r"!\[[^\]]*\]\(\s*<?https?://[^)\s]*", text)
    found += re.findall(r"<(?:img|script)\b[^>]*\bsrc\s*=\s*[\"']?https?://[^\"'\s>]*", text, flags=re.I)
    return found


def own_names(manifest_path: str) -> set:
    """Ids, samples and file names (without ending) of the recordings in a manifest; bare numbers and names shorter
    than 3 characters are left out (they cannot be searched for)."""
    import csv

    names = set()
    if not os.path.exists(manifest_path):
        return names
    with open(manifest_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            base = os.path.basename(row.get("path") or "")
            stem = base[:-4] if base.lower().endswith(".csv") else base
            names.update({row.get("id") or "", row.get("sample") or "", stem})
    return {n.strip() for n in names if len(n.strip()) >= 3 and not n.strip().isdigit()}


def names_in(text: str, names) -> list:
    return sorted(n for n in names if re.search(r"(?<![A-Za-z0-9_])" + re.escape(n) + r"(?![A-Za-z0-9_])", text))


def measured_rows(text: str) -> dict:
    """{first cell: second cell} of the table rows in the section "What we measured"."""
    start = text.find(MEASURED_HEADING)
    if start < 0:
        return {}
    end = text.find("\n## ", start + len(MEASURED_HEADING))
    lines = [x.strip() for x in text[start:end if end > 0 else None].splitlines() if x.strip().startswith("|")]
    cells = [[c.strip() for c in x.strip("|").split("|")] for x in lines]
    separator = [len(c) >= 2 and all(set(x) <= set("-: ") for x in c) for c in cells]
    rows = {}
    for i, c in enumerate(cells):
        header = i + 1 < len(cells) and separator[i + 1]
        if len(c) >= 2 and not separator[i] and not header:
            rows[c[0]] = c[1]
    return rows


def expected_numbers(g) -> dict:
    """{row label in "What we measured": the number as the README writes it}, from the golden check's constants."""
    ref = g.REFERENCE[0]
    out = {
        "Big pieces reference recording: pieces found": f"{ref[2]} of {BIG_PIECES}",
        "Phantom, high concentration: typical error of one suction pass": f"{g.PHANTOM_ERRORS['n_clu']:.2f} ml",
        "Tumour, high concentration: typical error of one sample": f"{g.TUMOUR_ERRORS['n_clu']:.2f} g",
        "Tumour: the same with the two cross-checks (peak heights; heights and flow speed)":
            f"{g.TUMOUR_ERRORS['sumh_clu']:.2f} g; {g.TUMOUR_ERRORS['h_over_delay']:.2f} g",
        "Tumour sample of 2 g, left out of the method and predicted": f"{g.HOLDOUT_EXPECTED['estimate_clusters']:.2f} g",
        "Tumour sample of 3 g, estimated while it is part of the method": f"{g.KNOWN_ESTIMATE:.2f} g",
    }
    for _, stem, start, (marks, dets, groups, held, inside) in g.HAND_CHECK:
        out[f"Hand check: \"{stem}\", {start:g} to {start + 10:g} s"] = (
            f"{marks} marks; {dets} detections in {groups} peak groups; {held} groups hold a mark; "
            f"{inside} marks inside a group")
    return out


def compare_numbers(text: str, g) -> list:
    """[(ok, label, expected, found)] for every number that the golden check knows."""
    rows = measured_rows(text)
    return [(rows.get(label) == want, label, want, rows.get(label, "row missing"))
            for label, want in expected_numbers(g).items()]


def load_golden(root: str):
    spec = importlib.util.spec_from_file_location("golden_check", os.path.join(root, "tools", "golden_check.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ running
class Report:
    def __init__(self):
        self.failed = 0

    def line(self, ok: bool, step: str, detail: str = "") -> None:
        if not ok:
            self.failed += 1
        print(f"{'PASS' if ok else 'FAIL'}  {step}" + (f": {detail}" if detail else ""), flush=True)


def tail(text: str, n: int = 3) -> str:
    return " | ".join(x.strip() for x in text.strip().splitlines()[-n:])


def main(argv=None) -> int:
    argparse.ArgumentParser(prog="python tools/readme_check.py",
                            description="Check the README on a clean copy of the project, in a temporary folder.",
                            ).parse_args(argv)
    t0 = time.perf_counter()
    rep = Report()
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        readme = f.read()
    try:
        files, untracked = clean_files(ROOT)
    except Stop as e:
        rep.line(False, "1 clean copy", str(e))
        return e.code
    with tempfile.TemporaryDirectory(prefix="readme_check_") as tmp:
        clean = os.path.join(tmp, "project")
        copy_files(ROOT, files, clean)
        rep.line(True, "1 clean copy", f"{len(files)} files")
        print(f"      Included {len(untracked)} untracked file(s)" + (":" if untracked else "."))
        for f in untracked:
            print(f"        \"{f}\"")

        env = dict(os.environ, MPLCONFIGDIR=os.path.join(tmp, "mpl"), PYTHONDONTWRITEBYTECODE="1")
        env.pop("VIRTUAL_ENV", None)
        venv = os.path.join(clean, ".venv")
        p = subprocess.run([sys.executable, "-m", "venv", ".venv"], cwd=clean, capture_output=True, text=True, env=env)
        bindir = os.path.join(venv, "Scripts" if os.name == "nt" else "bin")
        py = os.path.join(bindir, "python")
        rep.line(p.returncode == 0 and os.path.exists(py), "2 new virtual environment", tail(p.stdout + p.stderr)
                 if p.returncode else f"Python {sys.version.split()[0]}")
        if p.returncode != 0:
            return 1
        env.update(VIRTUAL_ENV=venv, PATH=bindir + os.pathsep + env.get("PATH", ""))

        missing = [x for x in INSTALL_TEXT if x not in readme]
        rep.line(not missing, "3 README install commands", "as run here" if not missing
                 else "README.md lacks: " + ", ".join(missing))
        p = subprocess.run([py, "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt"],
                           cwd=clean, capture_output=True, text=True, env=env)
        if p.returncode != 0:
            out = p.stdout + p.stderr
            if any(s in out for s in NO_INTERNET):
                print("STOP  3 pip install: pip could not download the packages (no internet?). The check did not run; "
                      "nothing was passed.")
                print("      " + tail(out, 2))
                return 3
            rep.line(False, "3 pip install -r requirements.txt", tail(out))
            return 1
        rep.line(True, "3 pip install -r requirements.txt")

        p = subprocess.run([py, "-W", "ignore", "-m", "unittest", "discover", "-s", "tests"], cwd=clean,
                           capture_output=True, text=True, env=env)
        summary = [x.strip() for x in (p.stdout + p.stderr).splitlines() if x.startswith(("Ran ", "OK", "FAILED"))]
        rep.line(p.returncode == 0, "4 unit tests", " ".join(summary[-2:]) or tail(p.stdout + p.stderr))

        p = subprocess.run([py, os.path.join("tools", "make_example.py")], cwd=clean, capture_output=True, text=True,
                           env=env)
        rep.line(p.returncode == 0, "5 make the example", tail(p.stdout + p.stderr, 1)[:120])

        blocks = check_blocks(readme)
        rep.line(bool(blocks), "6 README blocks marked <!-- check -->", f"{len(blocks)} found")
        for line_no, commands in blocks:
            script = "set -e\n" + "\n".join(commands)
            try:
                p = subprocess.run(["bash", "-c", script], cwd=clean, capture_output=True, text=True, env=env,
                                   timeout=900)
                ok, detail = p.returncode == 0, tail(p.stdout + p.stderr, 1)[:100]
            except subprocess.TimeoutExpired:
                ok, detail = False, "did not finish in 15 minutes"
            rep.line(ok, f"6 README line {line_no}: {commands[0][:70]}", "" if ok else detail)

        links = internet_links(readme)
        rep.line(not links, "7 no image or script from the internet", ", ".join(links)[:100])
        found = names_in("\n".join(readme.splitlines()[:FIRST_LINES]), own_names(os.path.join(clean, "manifest.csv")))
        rep.line(not found, f"7 first {FIRST_LINES} lines name none of our recordings", ", ".join(found)[:100])

        try:
            results = compare_numbers(readme, load_golden(clean))
        except Exception as e:
            results = [(False, "loading tools/golden_check.py", "", f"{type(e).__name__}: {e}")]
        for ok, label, want, got in results:
            rep.line(ok, f"8 number: {label}", "" if ok else f"README \"{got}\", golden check \"{want}\"")
    print(f"\n{'All steps passed' if not rep.failed else f'{rep.failed} step(s) failed'} "
          f"({time.perf_counter() - t0:.0f} s).")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
