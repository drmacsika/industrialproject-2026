"""Freeze the inputs of Task R, so that work running elsewhere in the project cannot change them mid-study.

Run from the project folder:  python results_r/scripts/freeze_inputs.py

Writes (all under results_r/inputs/):
  rows.csv                       the manifest rows as read by suctionpeaks.manifest.read_manifest (facts come from
                                 the manifest only), with a group column; first_pass_by_id is the ONE fact taken
                                 from an id (ending "_resuc"), used only for the first-pass checks
  t<T>/<id>_peaks.csv, _summary.json   copies of the analyze tables at T = 85, 50, 40, 30, 20
  calibration_t85/, calibration_t20/   copies of the program's calibration summaries (for the self-check)
  SHA256SUMS.txt                 hash of every copied file
"""
import hashlib
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from suctionpeaks.manifest import read_manifest  # noqa: E402

OUT = os.path.join(ROOT, "results_r", "inputs")
THRESHOLDS = (85, 50, 40, 30, 20)
BIG_PIECES_ID = "Big pieces [15-high] [15-middle] [15-low] [15-zero] [water]"


def src_folder(rid, t):
    base = "results" if t == 85 else f"results_t{t}"
    return os.path.join(ROOT, base, rid, f"t{t}")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    m = read_manifest(os.path.join(ROOT, "manifest.csv"), os.path.join(ROOT, "cache"))
    keep = m[(m["role"] == "calibrate") | (m["id"] == BIG_PIECES_ID)].copy()
    keep["group"] = [("bigpieces" if r.id == BIG_PIECES_ID else f"{r.material}_{r.concentration}")
                     for r in keep.itertuples()]
    keep["full_path"] = [os.path.relpath(p, ROOT) for p in keep["full_path"]]
    keep["first_pass_by_id"] = [("" if r.group == "bigpieces" else
                                 ("" if r.material != "tumour" else str(not r.id.endswith("_resuc"))))
                                for r in keep.itertuples()]
    os.makedirs(OUT, exist_ok=True)
    cols = ["id", "group", "material", "concentration", "amount", "unit", "passes", "sample", "source", "full_path",
            "first_pass_by_id"]
    keep[cols].to_csv(os.path.join(OUT, "rows.csv"), index=False)
    copied = [os.path.join(OUT, "rows.csv")]
    for r in keep.itertuples():
        if r.group == "bigpieces":
            continue
        for t in THRESHOLDS:
            d = os.path.join(OUT, f"t{t}")
            os.makedirs(d, exist_ok=True)
            for suffix in ("_peaks.csv", "_summary.json"):
                src = os.path.join(src_folder(r.id, t), r.id + suffix)
                if not os.path.exists(src):
                    raise SystemExit(f'missing input: "{src}"')
                dst = os.path.join(d, r.id + suffix)
                shutil.copy2(src, dst)
                copied.append(dst)
    for t, base in ((85, "results"), (20, "results_t20")):
        for g in ("phantom_high", "phantom_middle", "tumour_high"):
            src = os.path.join(ROOT, base, "calibration", g, "summary.csv")
            d = os.path.join(OUT, f"calibration_t{t}", g)
            os.makedirs(d, exist_ok=True)
            shutil.copy2(src, os.path.join(d, "summary.csv"))
            copied.append(os.path.join(d, "summary.csv"))
    with open(os.path.join(OUT, "SHA256SUMS.txt"), "w") as f:
        for p in copied:
            f.write(f"{sha(p)}  {os.path.relpath(p, OUT)}\n")
    print(f"froze {len(copied)} files in {OUT}")
    print(keep[["id", "group", "amount", "unit", "passes", "sample", "first_pass_by_id"]].to_string(index=False))


if __name__ == "__main__":
    main()
