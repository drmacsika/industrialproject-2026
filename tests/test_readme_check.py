"""tools/readme_check.py: the parts that need no internet (README text, numbers, the files of a clean copy).

The clean-copy tests use a small git repository in a temporary folder; the project's own repository is only read by
the test that compares the README with the golden check's constants."""
import importlib.util
import os
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("readme_check", os.path.join(ROOT, "tools", "readme_check.py"))
RC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RC)

README = """# Title
Some text.

<!-- check -->
```
python tools/make_example.py
# a comment line is not run
python -m suctionpeaks run --manifest "example/manifest.csv"
```

<!-- check -->

    python -m suctionpeaks convert "example/data/a.csv"

```
python -m suctionpeaks serve
```

## What we measured

| what | number | where |
|---|---|---|
| Phantom, high concentration: typical error of one suction pass | 0.44 ml | report |
| Speed example | 49 s | laptop |

## Next
"""


class ReadmeText(unittest.TestCase):
    def test_marked_blocks_only(self):
        blocks = RC.check_blocks(README)
        self.assertEqual(blocks, [(5, ["python tools/make_example.py",
                                       'python -m suctionpeaks run --manifest "example/manifest.csv"']),
                                  (13, ['python -m suctionpeaks convert "example/data/a.csv"'])])

    def test_internet_images_and_scripts(self):
        text = ('![a](https://example.org/a.png) ![b](pictures/b.png) <img src="http://x.org/i.png"> '
                '<script src="https://cdn.x/s.js"></script> http://127.0.0.1:8000')
        self.assertEqual(len(RC.internet_links(text)), 3)
        self.assertEqual(RC.internet_links("open http://127.0.0.1:8000 and ![local](a.png)"), [])

    def test_names_from_a_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "manifest.csv")
            with open(p, "w") as f:
                f.write("id,path,sample\nhigh_2gr,tumour_data/high_2gr,2gr\n1,data/1.csv,1\n")
            names = RC.own_names(p)
        self.assertEqual(names, {"high_2gr", "2gr"})
        self.assertEqual(RC.names_in("see high_2gr here, not high_2gr_resuc_x", names), ["high_2gr"])
        self.assertEqual(RC.names_in("example_high_2gr2 only", names), [])

    def test_numbers_against_the_golden_constants(self):
        rows = RC.measured_rows(README)
        self.assertEqual(rows["Phantom, high concentration: typical error of one suction pass"], "0.44 ml")
        self.assertNotIn("what", rows)
        g = types.SimpleNamespace(REFERENCE=[("x", 45, 45)], PHANTOM_ERRORS={"n_clu": 0.44},
                                  TUMOUR_ERRORS={"n_clu": 0.17, "sumh_clu": 0.2, "h_over_delay": 0.21},
                                  HOLDOUT_EXPECTED={"estimate_clusters": 2.017}, KNOWN_ESTIMATE=2.879,
                                  HAND_CHECK=[("l.csv", "rec", 60, (1, 2, 3, 4, 5))])
        results = {label: (ok, got) for ok, label, _, got in RC.compare_numbers(README, g)}
        self.assertEqual(results["Phantom, high concentration: typical error of one suction pass"], (True, "0.44 ml"))
        self.assertEqual(results['Hand check: "rec", 60 to 70 s'], (False, "row missing"))
        g.PHANTOM_ERRORS = {"n_clu": 0.45}
        self.assertFalse(RC.compare_numbers(README, g)[1][0])

    def test_the_real_readme_agrees_with_the_golden_check(self):
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
            text = f.read()
        bad = [(label, want, got) for ok, label, want, got in RC.compare_numbers(text, RC.load_golden(ROOT)) if not ok]
        self.assertEqual(bad, [])
        self.assertEqual(RC.internet_links(text), [])
        first = "\n".join(text.splitlines()[:RC.FIRST_LINES])
        self.assertEqual(RC.names_in(first, RC.own_names(os.path.join(ROOT, "manifest.csv"))), [])
        self.assertGreaterEqual(len(RC.check_blocks(text)), 4)
        for x in RC.INSTALL_TEXT:
            self.assertIn(x, text)


@unittest.skipUnless(shutil.which("git"), "git is not installed")
class CleanCopy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = os.path.join(self.tmp.name, "project [x] (copy)")
        os.makedirs(self.repo)
        self.git("init", "-q")
        self.put(".gitignore", "data/\ncache/\nresults*/\nbackup/\n.venv/\n")
        for rel in ("README.md", "old.md", "pkg/a.py"):
            self.put(rel, "x\n")
        self.git("add", ".gitignore", "README.md", "old.md", "pkg/a.py")
        self.commit("first")

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, capture_output=True, text=True, check=True)

    def commit(self, message):
        self.git("-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-q", "-m", message)

    def put(self, rel, text):
        p = os.path.join(self.repo, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)

    def test_untracked_files_are_listed_and_ignored_files_never_copied(self):
        self.put("tools/new.py", "x\n")
        self.put("research/table.csv", "a\n")
        for rel in ("data/rec.csv", "cache/rec.i16", "results/x/y.png", "results_old/z.txt", "backup/old.txt",
                    ".venv/bin/python"):
            self.put(rel, "secret\n")
        self.put("data/tracked_by_mistake.csv", "secret\n")
        self.git("add", "-f", "data/tracked_by_mistake.csv")      # tracked, but in an ignored folder
        os.rename(os.path.join(self.repo, "old.md"), os.path.join(self.repo, "moved.md"))
        files, untracked = RC.clean_files(self.repo)
        self.assertEqual(files, [".gitignore", "README.md", "moved.md", "pkg/a.py", "research/table.csv", "tools/new.py"])
        self.assertEqual(untracked, ["moved.md", "research/table.csv", "tools/new.py"])

    def test_the_same_files_before_and_after_a_commit(self):
        self.put("tools/new.py", "x\n")
        self.put("data/rec.csv", "secret\n")
        os.remove(os.path.join(self.repo, "old.md"))
        before, _ = RC.clean_files(self.repo)
        self.git("add", "-A")
        self.commit("second")
        after, untracked = RC.clean_files(self.repo)
        self.assertEqual(before, after)
        self.assertEqual(untracked, [])

    def test_a_guarded_folder_that_git_does_not_ignore_stops_the_check(self):
        self.put(".gitignore", "")
        self.put("example/data/rec.csv", "x\n")
        with self.assertRaises(RC.Stop) as cm:
            RC.clean_files(self.repo)
        self.assertEqual(cm.exception.code, 1)
        self.assertIn('"example/data/rec.csv"', str(cm.exception))

    def test_copy_keeps_names_with_spaces_and_brackets(self):
        self.put("data folder [1]/a b.txt", "x\n")
        self.put("notes [1] (a).md", "y\n")
        files, _ = RC.clean_files(self.repo)
        dest = os.path.join(self.tmp.name, "clean")
        RC.copy_files(self.repo, files, dest)
        with open(os.path.join(dest, "notes [1] (a).md")) as f:
            self.assertEqual(f.read(), "y\n")


class NoGit(unittest.TestCase):
    def test_plain_message_when_git_is_missing(self):
        with mock.patch.object(RC.shutil, "which", return_value=None):
            with self.assertRaises(RC.Stop) as cm:
                RC.clean_files(ROOT)
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("git is not available here, so a clean copy cannot be made", str(cm.exception))

    def test_plain_message_outside_a_git_repository(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"GIT_CEILING_DIRECTORIES": tmp}):
            if shutil.which("git") is None:
                self.skipTest("git is not installed")
            with self.assertRaises(RC.Stop) as cm:
                RC.clean_files(tmp)
        self.assertEqual(cm.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
