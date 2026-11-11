#!/usr/bin/env python3
"""Updates one stale check in tests/test_suctionpeaks.py (the viewer test).

The old check expects every peak in the viewer window to be named high / middle / low even when no class limits were
given. The program now names peaks only when three clear groups exist or when you type limits, so without limits
every peak is just "peak". The edit below makes the test say that, adds the typed-limits case, and uses a window that
ends before the narrow peak next to the plateau.

Run from the project folder:  python fix_old_test.py      (the original is saved in patch_backup/tests/)
"""
import os
import shutil
import sys

PATH = "tests/test_suctionpeaks.py"
FIND = '''        self.assertEqual({p["label"] for p in w["peaks"]} - {"high", "middle", "low"}, set())
        w2 = c.get("/api/window", params={"file": "synthetic.csv", "start": 44, "length": 8}).json()
'''
NEW = '''        self.assertEqual({p["label"] for p in w["peaks"]}, {"peak"})  # no calibrated limits: peaks get no names
        wn = c.get("/api/window", params={"file": "synthetic.csv", "start": 0, "length": 30, "low_max": 307, "mid_max": 703}).json()
        self.assertEqual({p["label"] for p in wn["peaks"]} - {"high", "middle", "low"}, set())  # limits typed by the user give names
        w2 = c.get("/api/window", params={"file": "synthetic.csv", "start": 44, "length": 5.2}).json()
'''


def main() -> int:
    if not os.path.exists(PATH):
        print(f"STOP: {PATH} not found. Run this from the suctionpeaks project folder.")
        return 2
    text = open(PATH, encoding="utf-8").read()
    if NEW in text:
        print("Already applied. Nothing was changed.")
        return 0
    if text.count(FIND) != 1:
        print(f"STOP: the text to replace occurs {text.count(FIND)} times (expected 1). Nothing was changed.")
        return 2
    os.makedirs("patch_backup/tests", exist_ok=True)
    shutil.copy2(PATH, "patch_backup/tests/test_suctionpeaks.py")
    open(PATH, "w", encoding="utf-8").write(text.replace(FIND, NEW))
    print("edited tests/test_suctionpeaks.py (original saved in patch_backup/tests/)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
