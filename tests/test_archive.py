"""archive/RESTORE.sh moves every archived item back, but only where the original path does not exist.

The test runs a copy of the script on a temporary layout; the real project folder is never touched.
archive/ is not in git, so on a fresh copy of the project without archive/ this test is skipped.
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "archive", "RESTORE.sh")


def items_in(script: str) -> list:
    with open(script, encoding="utf-8") as f:
        return re.findall(r'^restore "(.+)"$', f.read(), flags=re.M)


@unittest.skipUnless(os.path.isfile(SCRIPT), "archive/RESTORE.sh not present (archive/ is not in git)")
class RestoreScript(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = os.path.join(self.tmp.name, "project (copy) [x]")      # spaces and brackets on purpose
        self.archive = os.path.join(self.root, "archive")
        os.makedirs(self.archive)
        shutil.copyfile(SCRIPT, os.path.join(self.archive, "RESTORE.sh"))
        self.items = items_in(SCRIPT)

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, base, item, text):
        """A folder item gets one file inside; a file item (it has an ending) is the file itself."""
        path = os.path.join(base, item)
        if os.path.splitext(item)[1]:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)
        else:
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, "inside.txt"), "w") as f:
                f.write(text)

    def read(self, base, item):
        path = os.path.join(base, item)
        with open(path if os.path.isfile(path) else os.path.join(path, "inside.txt")) as f:
            return f.read()

    def run_script(self):
        p = subprocess.run(["sh", os.path.join(self.archive, "RESTORE.sh")], cwd=self.tmp.name, capture_output=True,
                           text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        return p.stdout

    def test_the_script_lists_the_archived_items(self):
        for item in ("patch_backup", "apply_patch.py", "fix_old_test.py", "demo_results",
                     "Screenshot 2026-10-30 at 05.29.40.png"):
            self.assertIn(item, self.items)

    def test_every_item_moves_back_when_its_place_is_free(self):
        for item in self.items:
            self.put(self.archive, item, "archived " + item)
        out = self.run_script()
        for item in self.items:
            self.assertEqual(self.read(self.root, item), "archived " + item, item)
            self.assertFalse(os.path.exists(os.path.join(self.archive, item)), item)
        self.assertIn(f"{len(self.items)} moved back, 0 kept in archive.", out)

    def test_an_existing_original_is_never_overwritten(self):
        taken, free = self.items[0], self.items[1]
        self.put(self.archive, taken, "archived")
        self.put(self.archive, free, "archived")
        self.put(self.root, taken, "newer, in use")
        out = self.run_script()
        self.assertEqual(self.read(self.root, taken), "newer, in use")
        self.assertEqual(self.read(self.archive, taken), "archived")
        self.assertEqual(self.read(self.root, free), "archived")
        self.assertIn(f'kept in archive, "{taken}" exists already', out)
        self.assertIn("1 moved back, 1 kept in archive.", out)

    def test_missing_archive_items_are_reported_not_an_error(self):
        out = self.run_script()
        self.assertIn("0 moved back, 0 kept in archive.", out)
        self.assertIn("not in archive (nothing to do)", out)


if __name__ == "__main__":
    unittest.main()
