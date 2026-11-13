"""The manifest: one explicit table with the facts about every recording.

File names and endings are not a source of facts. The facts (material, concentration, amount, number of passes,
which recordings belong to one physical sample, and where the facts come from) are written in manifest.csv at the
project root, one row per recording:

    id,path,material,concentration,amount,unit,passes,sample,source,notes[,suction_order]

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
  suction_order  optional column: blank, first or re-suction (is this file the first suction of its sample or a
                 later one). Information only; a manifest without this column is valid.

Calibration groups are (material, concentration). Rows with an amount calibrate; rows without one are estimated,
except material "reference". Row numbers in the messages are the line numbers of the file (the header is row 1).

Commands:
    python -m suctionpeaks.manifest draft --data data --data tumour_data
    python -m suctionpeaks.manifest validate [--manifest manifest.csv]
    python -m suctionpeaks.manifest add PATH [PATH ...] --material M [--concentration C] [--amount A --unit U]
        [--passes N] [--sample S] [--source TEXT] [--notes TEXT] [--id ID] [--suction-order first|re-suction]
        [--manifest manifest.csv]

"add" appends one row per file and never changes the rows that are there (they stay byte for byte).
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from .sniff import sniff_recording, strip_ending
from .volume import parse_name

COLUMNS = ["id", "path", "material", "concentration", "amount", "unit", "passes", "sample", "source", "notes"]
OPTIONAL_COLUMNS = ["suction_order"]                  # may be missing; read as blank
SUCTION_ORDERS = ("first", "re-suction")
DRAFT_COLUMNS = COLUMNS[:7] + ["suction_order"] + COLUMNS[7:]   # a new draft has the optional column after passes
REFERENCE = "reference"
UNCONFIRMED = "file name (unconfirmed)"
NO_SOURCE = "none"
ADDED_SOURCE = "entered by user (unconfirmed)"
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


def sentences(problems) -> str:
    """The problems as plain sentences: each ends with a full stop, joined with spaces."""
    return " ".join(p.rstrip() + ("" if p.rstrip().endswith((".", "!", "?")) else ".") for p in problems)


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
            raw.append((reader.line_num, {c: (rec.get(c) or "").strip() for c in COLUMNS + OPTIONAL_COLUMNS}))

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
        order = r["suction_order"].lower()
        if order and order not in SUCTION_ORDERS:
            problems.append(f"{where}: suction_order \"{r['suction_order']}\" must be blank, first or re-suction")
        r["suction_order"] = order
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
    cols = COLUMNS + OPTIONAL_COLUMNS + ["row", "full_path", "kind", "role"]
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------ draft
def name_facts(name: str):
    """Facts read from a file name, ONLY to pre-fill a draft. None when the name gives no facts.

    suction_order is filled only for names that match the tumour pattern (an ending _resuc means re-suction,
    otherwise first); phantom names leave it blank. Every filled row has the source "file name (unconfirmed)"."""
    rid = strip_ending(name)
    info = parse_name(rid)
    if info is not None:
        return dict(material="phantom", concentration=info["conc"], amount=f"{info['volume']:g}", unit="ml",
                    passes=str(info["passes"]), suction_order="", sample=rid, source=UNCONFIRMED)
    m = TUMOUR_NAME.match(rid)
    if m:
        n, k, resuc = m.groups()
        return dict(material="tumour", concentration="high", amount=n, unit="g", passes="1",
                    suction_order="re-suction" if resuc else "first",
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
                                  "Move or rename manifest.draft.csv first.")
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
                                            suction_order="", sample=rid, source=NO_SOURCE)
            if facts["sample"] == base:
                facts["sample"] = rid
            d.rows.append(dict(id=rid, path=rel, notes="", **facts))
    with open(target, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DRAFT_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(d.rows)
    return d


# ------------------------------------------------------------------ add
def _write_atomic(path: str, data: bytes) -> None:
    """Write the whole file at once: a temporary file in the same folder, then a rename over the old one."""
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".manifest-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        try:
            os.chmod(tmp, os.stat(path).st_mode & 0o777)
        except OSError:
            pass
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)                                  # our own temporary file, never a project file
        raise


def file_style(data: bytes):
    """(line ending, csv quoting) of a manifest file: \\r\\n when the file uses it, and quotes around every field
    when the header is quoted."""
    text = data.decode("utf-8-sig")
    ending = "\r\n" if "\r\n" in text else "\n"
    quoting = csv.QUOTE_ALL if text.startswith('"') else csv.QUOTE_MINIMAL
    return ending, quoting


def add_rows(manifest_path: str, paths, material: str, concentration: str = "", amount: str = "", unit: str = "",
             passes: str = "", sample: str = "", source: str = "", notes: str = "", rid: str = "",
             cache_dir: str | None = None, suction_order: str = "") -> pd.DataFrame:
    """Append one row per file to the manifest; the existing rows are not changed (they stay byte for byte).

    Refuses (ManifestError, file untouched) a file that does not exist or is not a recording, an id that is used
    already (upper and lower case count as the same), --id with several files, an amount without a unit, and a
    suction order that is not first or re-suction or that the manifest has no column for. After
    writing, the whole manifest is checked; if that fails, the original file is put back and ManifestError is raised.
    Returns the added rows as read back by read_manifest."""
    root = os.path.dirname(os.path.abspath(manifest_path))
    cache_dir = cache_dir or os.path.join(root, "cache")
    with open(manifest_path, "rb") as f:
        original = f.read()
    existing = read_manifest(manifest_path, cache_dir)            # a manifest with problems is refused here
    problems = []
    material, concentration, unit = material.strip(), concentration.strip(), unit.strip()
    amount, passes, sample, rid = amount.strip(), passes.strip(), sample.strip(), rid.strip()
    suction_order = suction_order.strip().lower()
    header = next(csv.reader(io.StringIO(original.decode("utf-8-sig"))))
    if not material:
        problems.append("--material is empty")
    if rid and len(paths) > 1:
        problems.append("--id can only be used with one file (each row needs its own id)")
    if amount:
        try:
            if not math.isfinite(float(amount)):
                raise ValueError
        except ValueError:
            problems.append(f"--amount \"{amount}\" is not a number")
        if not unit:
            problems.append("--amount needs --unit (for example g or ml)")
    if passes:
        try:
            if int(passes) < 1:
                problems.append(f"--passes is {passes}; it must be 1 or more")
        except ValueError:
            problems.append(f"--passes \"{passes}\" is not a whole number")
    if suction_order:
        if suction_order not in SUCTION_ORDERS:
            problems.append(f"--suction-order \"{suction_order}\" must be first or re-suction")
        elif "suction_order" not in [(h or "").strip().lower() for h in header]:
            problems.append("--suction-order needs a suction_order column in the manifest, and this manifest has none "
                            "(adding it would change the existing rows). Add the column to the header line by hand, "
                            "or leave out --suction-order")
    used = {i.lower() for i in existing["id"]}
    rows = []
    for p in paths:
        rel = os.path.relpath(os.path.abspath(p), root).replace(os.sep, "/")
        new_id = rid or strip_ending(os.path.basename(p))
        if not os.path.isfile(p):
            problems.append(f"\"{p}\" is not a file" if os.path.exists(p) else f"\"{p}\" does not exist")
        else:
            kind, detail = sniff_recording(p, cache_dir)
            if kind not in RECORDING_KINDS:
                problems.append(f"\"{p}\" does not look like a recording: {detail}")
        if new_id.lower() in used:
            problems.append(f"the id \"{new_id}\" is used already (ids must be unique; upper and lower case count as "
                            "the same). Give another one with --id")
        used.add(new_id.lower())
        rows.append(dict(id=new_id, path=rel, material=material, concentration=concentration, amount=amount, unit=unit,
                         passes=passes or "1", suction_order=suction_order, sample=sample or new_id, source=source.strip() or ADDED_SOURCE,
                         notes=notes.strip()))
    if problems:
        raise ManifestError(manifest_path, problems)

    ending, quoting = file_style(original)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator=ending, quoting=quoting)
    for r in rows:
        w.writerow([r.get((h or "").strip().lower(), "") for h in header])
    head = original if original.endswith((b"\n", b"\r")) else original + ending.encode("ascii")
    _write_atomic(manifest_path, head + buf.getvalue().encode("utf-8"))
    try:
        m = read_manifest(manifest_path, cache_dir)
    except Exception as e:
        _write_atomic(manifest_path, original)
        why = e.problems if isinstance(e, ManifestError) else [f"{type(e).__name__}: {e}"]
        raise ManifestError(manifest_path, ["with the new rows the manifest is not valid, so the original file was "
                                            "put back:"] + why) from e
    ids = {r["id"].lower() for r in rows}
    return m[m["id"].str.lower().isin(ids)]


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


def _add(a) -> int:
    try:
        added = add_rows(a.manifest, a.paths, a.material, a.concentration, a.amount, a.unit, a.passes, a.sample,
                         a.source, a.notes, a.rid, suction_order=a.suction_order)
    except FileNotFoundError:
        print(f"No manifest at \"{a.manifest}\". Make one with: python -m suctionpeaks manifest draft --data FOLDER")
        return 2
    except ManifestError as e:
        print(e)
        print("Nothing was added.")
        return 1
    print(f"Added {len(added)} row(s) to \"{a.manifest}\":")
    for r in added.itertuples():
        amount = "blank (to estimate)" if math.isnan(r.amount) else f"{r.amount:g} {r.unit}".rstrip()
        print(f"  row {r.row}: id \"{r.id}\", path \"{r.path}\", {group_name(r.material, r.concentration)}, "
              f"amount {amount}, passes {r.passes}, sample \"{r.sample}\", source \"{r.source}\""
              + (f", suction order {r.suction_order}" if r.suction_order else ""))
    print("Check the facts (above all the source) in the manifest. Next: python -m suctionpeaks run")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m suctionpeaks.manifest",
                                 description="Write a draft manifest from the data folders, check a manifest, or add rows to it.")
    sub = ap.add_subparsers(dest="command", required=True)
    dr = sub.add_parser("draft", help="scan data folders and write manifest.csv (or manifest.draft.csv if it exists)")
    dr.add_argument("--data", action="append", required=True, help="data folder; repeat for several folders")
    dr.add_argument("--root", default=".", help="project root, where the manifest is written (default: here)")
    va = sub.add_parser("validate", help="check a manifest")
    va.add_argument("--manifest", default="manifest.csv")
    ad = sub.add_parser("add", help="append rows for new recordings to the manifest (existing rows are not changed)")
    ad.add_argument("paths", nargs="+", metavar="PATH", help="the recording files (any name or ending)")
    ad.add_argument("--material", required=True, help="for example tumour or phantom")
    ad.add_argument("--concentration", default="", help="for example high or middle")
    ad.add_argument("--amount", default="", help="the known amount; leave it out for a recording to estimate")
    ad.add_argument("--unit", default="", help="g or ml (needed with --amount)")
    ad.add_argument("--passes", default="", help="suction passes in each file (default 1)")
    ad.add_argument("--sample", default="", help="the physical sample of all these files (default: each file's id)")
    ad.add_argument("--source", default="", help=f"where the facts come from (default \"{ADDED_SOURCE}\")")
    ad.add_argument("--notes", default="", help="free text")
    ad.add_argument("--suction-order", default="", help="first or re-suction (only for a manifest with a "
                                                        "suction_order column; information only)")
    ad.add_argument("--id", default="", dest="rid", help="the id (one file only; default: the file name without ending)")
    ad.add_argument("--manifest", default="manifest.csv")
    a = ap.parse_args(argv)
    if a.command == "add":
        return _add(a)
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
