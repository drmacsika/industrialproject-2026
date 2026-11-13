"""Snapshot of the folders that must stay unchanged (data/, tumour_data/, cache/) and of git status.

Run from the project folder:  python results_r/scripts/snapshot.py results_r/scripts/snapshot_before.txt
Each line: path, size in bytes, modification time in nanoseconds. The git status lines follow at the end.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def listing(folder):
    out = []
    for base, dirs, files in os.walk(os.path.join(ROOT, folder)):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(base, f)
            st = os.lstat(p)
            out.append(f"{os.path.relpath(p, ROOT)}\t{st.st_size}\t{st.st_mtime_ns}")
    return out


def main(path):
    lines = []
    for folder in ("data", "tumour_data", "cache"):
        lines += listing(folder)
    git = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    lines.append("# git status --porcelain")
    lines += git.splitlines()
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {path}: {len(lines)} lines")


if __name__ == "__main__":
    main(sys.argv[1])
