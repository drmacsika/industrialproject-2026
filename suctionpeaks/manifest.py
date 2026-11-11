"""The manifest: one explicit table with the facts about every recording.

File names and endings are not a source of facts. The facts (material, concentration, amount, number of passes,
which recordings belong to one physical sample, and where the facts come from) are written in manifest.csv at the
project root, one row per recording:

    id,path,material,concentration,amount,unit,passes,sample,source,notes

  id             short unique name; blank = the file name without its ending (the name of the results folder)
  path           relative to the project root; any file name or ending
  material       for example phantom, tumour, reference
  concentration  for example high, middle
  amount         the known amount; blank = "to estimate"
  unit           ml or g (one unit per material)
  passes         suction passes inside this file (blank = 1)
  sample         ties together the recordings of one physical sample (blank = id)
  source         where the facts come from, for example "instructor table" or "file name (unconfirmed)"
  notes          free text

Calibration groups are (material, concentration). Rows with an amount calibrate; rows without one are estimated,
except material "reference". Row numbers in the messages are the line numbers of the file (the header is row 1).

Commands:
    python -m suctionpeaks.manifest draft --data data --data tumour_data
    python -m suctionpeaks.manifest validate [--manifest manifest.csv]
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from .sniff import sniff_recording, strip_ending
from .volume import parse_name

COLUMNS = ["id", "path", "material", "concentration", "amount", "unit", "passes", "sample", "source", "notes"]
REFERENCE = "reference"
UNCONFIRMED = "file name (unconfirmed)"
NO_SOURCE = "none"
RECORDING_KINDS = ("csv", "csv-no-header", "cache")
DRAFT_KINDS = ("csv", "csv-no-header")
TUMOUR_NAME = re.compile(r"^high_(\d+(?:\.\d+)?)gr(?:_(\d+))?(_resuc)?$", re.I)
ROLE_TEXT = {"calibrate": "to calibrate", "estimate": "to estimate", REFERENCE: "reference"}


class ManifestError(ValueError):
    """The manifest has problems. `problems` holds one plain sentence per problem."""

    def __init__(self, path: str, problems: list):
        self.path = path
        self.problems = list(problems)
        super().__init__(f"{path} has {len(self.problems)} problem(s):\n" + "\n".join("  " + p for p in self.problems))


def group_key(row) -> tuple:
    """Calibration group of a row: (material, concentration)."""
    return (row["material"], row["concentration"])


def group_name(material: str, concentration: str) -> str:
    return f"{material}/{concentration}" if concentration else material


def _amount_text(x) -> str:
    return "blank" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:g}"


# ------------------------------------------------------------------ reading and checking
def read_manifest(path: str = "manifest.csv", cache_dir: str | None = None) -> pd.DataFrame:
    """Read and check the manifest. Returns one row per recording with the columns of the file plus
    row (line number), full_path, kind (from sniff_recording) and role (calibrate, estimate or reference).
    Raises ManifestError with every problem found, or FileNotFoundError when there is no manifest."""
    root = os.path.dirname(os.path.abspath(path))
    cache_dir = cache_dir or os.path.join(root, "cache")
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = [(h or "").strip().lower() for h in (reader.fieldnames or [])]
        missing = [c for c in COLUMNS if c not in header]
        if missing:
            raise ManifestError(path, [f"row 1 (header): missing column(s): {', '.join(missing)}. "
                                       f"The header must be: {','.join(COLUMNS)}"])
        reader.fieldnames = header
        raw = []
        for rec in reader:
            if not any((v or "").strip() for k, v in rec.items() if k is not None):
                continue                                           # blank line
            raw.append((reader.line_num, {c: (rec.get(c) or "").strip() for c in COLUMNS}))

    problems, rows = [], []
    for line, r in raw:
        where = f"row {line}"
        if not r["path"]:
            problems.append(f"{where}: path is empty")
            continue
        r["id"] = r["id"] or strip_ending(r["path"])
        where = f"row {line} (id {r['id']})"
        full = os.path.normpath(os.path.join(root, r["path"]))
        kind = ""
        if not os.path.exists(full):
            problems.append(f"{where}: the file \"{r['path']}\" does not exist")
        else:
            kind, detail = sniff_recording(full, cache_dir)
            if kind not in RECORDING_KINDS:
                problems.append(f"{where}: the file \"{r['path']}\" does not look like a recording: {detail}")
        amount = float("nan")
        if r["amount"]:
            try:
                amount = float(r["amount"])
                if not math.isfinite(amount):
                    raise ValueError
            except ValueError:
                problems.append(f"{where}: amount \"{r['amount']}\" is not a number (leave it blank for 'to estimate')")
                amount = float("nan")
        passes = 1
        if r["passes"]:
            try:
                passes = int(r["passes"])
            except ValueError:
                problems.append(f"{where}: passes \"{r['passes']}\" is not a whole number")
            else:
                if passes < 1:
                    problems.append(f"{where}: passes is {passes}; it must be 1 or more")
        role = REFERENCE if r["material"].lower() == REFERENCE else ("estimate" if math.isnan(amount) else "calibrate")
        rows.append(dict(r, amount=amount, passes=passes, sample=r["sample"] or r["id"], row=line, full_path=full,
                         kind=kind, role=role))

    by_id = defaultdict(list)
    for r in rows:
        by_id[r["id"].lower()].append(r)
    for same in by_id.values():
        if len(same) > 1:
            problems.append(f"rows {', '.join(str(r['row']) for r in same)}: the id \"{same[0]['id']}\" is used more than "
                            "once (ids must be unique; upper and lower case count as the same)")
    by_material = defaultdict(list)
    for r in rows:
        by_material[r["material"]].append(r)
    for material, rs in by_material.items():
        units = sorted({r["unit"] for r in rs if r["unit"]})
        if len(units) > 1:
            detail = "; ".join(f"{u} in rows {', '.join(str(r['row']) for r in rs if r['unit'] == u)}" for u in units)
            problems.append(f"material \"{material}\" has more than one unit ({detail}); use one unit per material")
    by_sample = defaultdict(list)
    for r in rows:
        by_sample[r["sample"]].append(r)
    for sample, rs in by_sample.items():
        if len({r["concentration"] for r in rs}) > 1:
            detail = ", ".join(f"row {r['row']}: \"{r['concentration']}\"" for r in rs)
            problems.append(f"sample \"{sample}\" has different concentrations ({detail})")
        if len({_amount_text(r["amount"]) for r in rs}) > 1:
            detail = ", ".join(f"row {r['row']}: {_amount_text(r['amount'])}" for r in rs)
            problems.append(f"sample \"{sample}\" has different amounts ({detail})")
    if problems:
        raise ManifestError(path, problems)
    cols = COLUMNS + ["row", "full_path", "kind", "role"]
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------ draft
def name_facts(name: str):
    """Facts read from a file name, ONLY to pre-fill a draft. None when the name gives no facts."""
    rid = strip_ending(name)
    info = parse_name(rid)
    if info is not None:
        return dict(material="phantom", concentration=info["conc"], amount=f"{info['volume']:g}", unit="ml",
                    passes=str(info["passes"]), sample=rid, source=UNCONFIRMED)
    m = TUMOUR_NAME.match(rid)
    if m:
        n, k, _ = m.groups()
        return dict(material="tumour", concentration="high", amount=n, unit="g", passes="1",
                    sample=f"{n}gr" + (f"_{k}" if k else ""), source=UNCONFIRMED)
    return None


@dataclass
class Draft:
    written: str
    rows: list
    skipped: list = field(default_factory=list)    # (path, detail) of files that are not recordings
    links: list = field(default_factory=list)      # symbolic links that were not listed
    dot_files: int = 0                             # ignored files whose name starts with a dot
    notes: list = field(default_factory=list)


def draft_manifest(data_dirs, root: str = ".") -> Draft:
    """Scan the folders (not their sub-folders) and write a draft manifest.

    Every file that looks like a recording CSV (by content, whatever its name or ending) becomes a row. Symbolic
    links are skipped (they point at files that are listed already). Writes manifest.csv when it does not exist,
    otherwise manifest.draft.csv; it never overwrites either file."""
    target = os.path.join(root, "manifest.csv")
    if os.path.exists(target):
        target = os.path.join(root, "manifest.draft.csv")
        if os.path.exists(target):
            raise FileExistsError("manifest.csv and manifest.draft.csv both exist; nothing was written. "
                                  "Move manifest.draft.csv to archive/ first.")
    d = Draft(written=target, rows=[])
    used = set()
    for folder in data_dirs:
        for name in sorted(os.listdir(folder)):
            p = os.path.join(folder, name)
            rel = os.path.relpath(p, root).replace(os.sep, "/")
            if name.startswith("."):
                d.dot_files += 1
                continue
            if os.path.islink(p):
                d.links.append(rel)
                continue
            if os.path.isdir(p):
                d.skipped.append((rel, "a folder (folders inside the data folders are not scanned)"))
                continue
            kind, detail = sniff_recording(p, os.path.join(root, "cache"))
            if kind not in DRAFT_KINDS:
                d.skipped.append((rel, detail))
                continue
            rid = base = strip_ending(name)
            k = 2
            while rid.lower() in used:
                rid = f"{base}_{k}"
                k += 1
            if rid != base:
                d.notes.append(f"\"{rel}\": the id \"{base}\" is taken, so this row has the id \"{rid}\"")
            used.add(rid.lower())
            facts = name_facts(name) or dict(material=REFERENCE, concentration="", amount="", unit="", passes="1",
                                            sample=rid, source=NO_SOURCE)
            if facts["sample"] == base:
                facts["sample"] = rid
            d.rows.append(dict(id=rid, path=rel, notes="", **facts))
    with open(target, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(d.rows)
    return d


# ------------------------------------------------------------------ command line
def _print_draft(d: Draft, root: str) -> None:
    named = sum(1 for r in d.rows if r["source"] == UNCONFIRMED)
    print(f"Wrote {os.path.relpath(d.written, root)}: {len(d.rows)} recordings "
          f"({named} with facts read from the file name, to be confirmed; {len(d.rows) - named} reference).")
    for n in d.notes:
        print("Note:", n)
    if d.links:
        print(f"Skipped {len(d.links)} symbolic link(s) (they point at files that are listed already).")
    if d.dot_files:
        print(f"Ignored {d.dot_files} file(s) whose name starts with a dot (for example .DS_Store).")
    if d.skipped:
        print(f"Skipped {len(d.skipped)} file(s) that do not look like recordings:")
        for rel, detail in d.skipped:
            print(f"  \"{rel}\": {detail}")
    print("Check every row (above all the 'source' column) before you use the table.")


def _print_valid(m: pd.DataFrame, path: str) -> None:
    print(f"{path} is valid: {len(m)} recordings.")
    for (material, conc), g in m.groupby(["material", "concentration"], sort=False):
        roles = ", ".join(f"{(g['role'] == r).sum()} {ROLE_TEXT[r]}" for r in ("calibrate", "estimate", REFERENCE)
                          if (g["role"] == r).any())
        unit = next((u for u in g["unit"] if u), "")
        amounts = sorted(a for a in g["amount"] if not math.isnan(a))
        amt = f"; amounts {', '.join(f'{a:g}' for a in sorted(set(amounts)))} {unit}" if amounts else ""
        print(f"  {group_name(material, conc)}: {roles}; {g['sample'].nunique()} samples{amt}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m suctionpeaks.manifest",
                                 description="Write a draft manifest from the data folders, or check a manifest.")
    sub = ap.add_subparsers(dest="command", required=True)
    dr = sub.add_parser("draft", help="scan data folders and write manifest.csv (or manifest.draft.csv if it exists)")
    dr.add_argument("--data", action="append", required=True, help="data folder; repeat for several folders")
    dr.add_argument("--root", default=".", help="project root, where the manifest is written (default: here)")
    va = sub.add_parser("validate", help="check a manifest")
    va.add_argument("--manifest", default="manifest.csv")
    a = ap.parse_args(argv)
    if a.command == "draft":
        missing = [d for d in a.data if not os.path.isdir(d)]
        if missing:
            print("Not a folder: " + ", ".join(f"\"{d}\"" for d in missing))
            return 2
        try:
            d = draft_manifest(a.data, a.root)
        except FileExistsError as e:
            print(e)
            return 1
        _print_draft(d, a.root)
        return 0
    try:
        m = read_manifest(a.manifest)
    except FileNotFoundError:
        print(f"No manifest at \"{a.manifest}\". Make one with: python -m suctionpeaks.manifest draft --data FOLDER")
        return 2
    except ManifestError as e:
        print(e)
        return 1
    _print_valid(m, a.manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
