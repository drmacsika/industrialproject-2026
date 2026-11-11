"""Tests for suctionpeaks.manifest: validation errors, defaults and the draft (no real data needed)."""
import contextlib
import io
import os
import tempfile
import unittest

from suctionpeaks.manifest import (COLUMNS, NO_SOURCE, REFERENCE, UNCONFIRMED, ManifestError, draft_manifest, main,
                                   read_manifest)

CSV = "adc1,adc2\n" + "500,600\n" * 30
HEADER = ",".join(COLUMNS)

PHANTOMS = [
    ("1. LONG_suction_HIGH_CONC_4ml_(and_3_times_resuction).csv", "high", "4", "4"),
    ("2. suction_HIGH_CONC_4ml_(and_2_times_resuction).csv", "high", "4", "3"),
    ("3. suction_HIGH_CONC_2ml_(and_2_times_resuction.csv", "high", "2", "3"),
    ("4. suction_HIGH_CONC_1ml_(and_2_times_resuction).csv", "high", "1", "3"),
    ("5. suction_HIGH_CONC_1ml_and_no_resuction.csv", "high", "1", "1"),
    ("6. suction_MIDDLE_CONC_3ml_(and_no_resuction).csv", "middle", "3", "1"),
    ("7. suction_MIDDLE_CONC_2ml_(and_1_times_resuction).csv", "middle", "2", "2"),
    ("8. suction_MIDDLE_CONC_1ml_(and_no_resuction).csv", "middle", "1", "1"),
    ("9. suction_MIDDLE_CONC_1ml_(and_no_resuction (2)).csv", "middle", "1", "1"),
]
TUMOURS = [("high_1gr_1", "1", "1gr_1"), ("high_1gr_1_resuc", "1", "1gr_1"), ("high_1gr_2", "1", "1gr_2"),
           ("high_1gr_2_resuc", "1", "1gr_2"), ("high_1gr_3", "1", "1gr_3"), ("high_1gr_3_resuc", "1", "1gr_3"),
           ("high_2gr", "2", "2gr"), ("high_2gr_resuc", "2", "2gr"), ("high_3gr", "3", "3gr"),
           ("high_3gr_resuc", "3", "3gr")]
REFERENCES = ["1.csv", "Big pieces [15-high] [15-middle] [15-low] [15-zero] [water].csv",
              "GOOD DATA 2high middle low zero (big pieces).csv"]


class Project(unittest.TestCase):
    """A temporary project root with a data folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        os.makedirs(os.path.join(self.root, "data"))
        for n in ("a.csv", "b.csv", "c", "d.csv"):
            self.put("data/" + n, CSV)
        self.put("data/notes.txt", "this is not a recording\n")

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, rel, text):
        p = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        return p

    def manifest(self, *rows, header=HEADER):
        return self.put("manifest.csv", header + "\n" + "\n".join(rows) + "\n")

    def problems(self, *rows, header=HEADER):
        with self.assertRaises(ManifestError) as cm:
            read_manifest(self.manifest(*rows, header=header))
        return "\n".join(cm.exception.problems)


class ValidationTest(Project):
    def test_valid_table_and_defaults(self):
        m = read_manifest(self.manifest(
            "a,data/a.csv,phantom,high,4,ml,3,,instructor table,",
            ",data/c,tumour,high,,g,,,file name (unconfirmed),",
            "ref,data/d.csv,reference,,,,,,none,"))
        self.assertEqual(list(m["id"]), ["a", "c", "ref"])          # blank id = file name without ending
        self.assertEqual(list(m["passes"]), [3, 1, 1])               # blank passes = 1
        self.assertEqual(list(m["sample"]), ["a", "c", "ref"])       # blank sample = id
        self.assertEqual(list(m["role"]), ["calibrate", "estimate", "reference"])
        self.assertEqual(m["amount"].iloc[0], 4.0)
        self.assertEqual(list(m["row"]), [2, 3, 4])

    def test_missing_columns(self):
        text = self.problems("a,data/a.csv,phantom", header="id,path,material")
        self.assertIn("missing column(s): concentration, amount, unit, passes, sample, source, notes", text)

    def test_duplicate_ids(self):
        text = self.problems("a,data/a.csv,phantom,high,1,ml,1,,x,", "A,data/b.csv,phantom,high,1,ml,1,,x,")
        self.assertIn("rows 2, 3", text)
        self.assertIn("used more than once", text)

    def test_path_does_not_exist(self):
        text = self.problems("a,data/missing.csv,phantom,high,1,ml,1,,x,")
        self.assertIn('row 2 (id a): the file "data/missing.csv" does not exist', text)

    def test_path_is_not_a_recording(self):
        text = self.problems("n,data/notes.txt,phantom,high,1,ml,1,,x,")
        self.assertIn('row 2 (id n): the file "data/notes.txt" does not look like a recording', text)
        self.assertIn('"this is not a recording"', text)

    def test_amount_not_a_number(self):
        self.assertIn('row 2 (id a): amount "four" is not a number',
                      self.problems("a,data/a.csv,phantom,high,four,ml,1,,x,"))

    def test_passes_below_one(self):
        self.assertIn("row 2 (id a): passes is 0", self.problems("a,data/a.csv,phantom,high,1,ml,0,,x,"))

    def test_passes_not_whole_number(self):
        self.assertIn("not a whole number", self.problems("a,data/a.csv,phantom,high,1,ml,two,,x,"))

    def test_unit_differs_within_material(self):
        text = self.problems("a,data/a.csv,phantom,high,1,ml,1,,x,", "b,data/b.csv,phantom,high,1,g,1,,x,")
        self.assertIn('material "phantom" has more than one unit (g in rows 3; ml in rows 2)', text)

    def test_concentration_differs_within_sample(self):
        text = self.problems("a,data/a.csv,tumour,high,1,g,1,s1,x,", "b,data/b.csv,tumour,middle,1,g,1,s1,x,")
        self.assertIn('sample "s1" has different concentrations', text)

    def test_amount_differs_within_sample(self):
        text = self.problems("a,data/a.csv,tumour,high,1,g,1,s1,x,", "b,data/b.csv,tumour,high,2,g,1,s1,x,")
        self.assertIn('sample "s1" has different amounts (row 2: 1, row 3: 2)', text)

    def test_several_problems_are_reported_together(self):
        text = self.problems("a,data/missing.csv,phantom,high,x,ml,0,,x,")
        self.assertIn("does not exist", text)
        self.assertIn("is not a number", text)
        self.assertIn("passes is 0", text)

    def test_validate_command(self):
        good = self.manifest("a,data/a.csv,phantom,high,1,ml,1,,x,")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["validate", "--manifest", good]), 0)
        self.assertIn("is valid: 1 recordings", out.getvalue())
        bad = self.manifest("a,data/missing.csv,phantom,high,1,ml,1,,x,")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["validate", "--manifest", bad]), 1)
        self.assertIn("does not exist", out.getvalue())


class DraftTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        data, tum = os.path.join(self.root, "data"), os.path.join(self.root, "tumour_data")
        os.makedirs(data)
        os.makedirs(tum)
        for name, *_ in PHANTOMS:
            self.put(os.path.join(data, name), CSV)
        for name in REFERENCES:
            self.put(os.path.join(data, name), CSV)
        self.put(os.path.join(data, ".DS_Store"), "\x00\x01junk")
        self.put(os.path.join(data, "readme.txt"), "not a recording\n")
        for name, *_ in TUMOURS:
            self.put(os.path.join(tum, name), CSV)
            os.symlink(name, os.path.join(tum, name + ".csv"))       # the links made earlier are skipped
        self.put(os.path.join(tum, ".DS_Store"), "\x00\x01junk")

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def put(p, text):
        with open(p, "w") as f:
            f.write(text)

    def draft(self):
        return draft_manifest([os.path.join(self.root, "data"), os.path.join(self.root, "tumour_data")], self.root)

    def test_draft_from_names(self):
        d = self.draft()
        self.assertEqual(d.written, os.path.join(self.root, "manifest.csv"))
        rows = {r["id"]: r for r in d.rows}
        self.assertEqual(len(rows), 9 + 3 + 10)
        for name, conc, amount, passes in PHANTOMS:
            r = rows[name[:-4]]
            self.assertEqual((r["material"], r["concentration"], r["amount"], r["unit"], r["passes"], r["source"]),
                             ("phantom", conc, amount, "ml", passes, UNCONFIRMED), name)
            self.assertEqual(r["path"], "data/" + name)
        for name, amount, sample in TUMOURS:
            r = rows[name]
            self.assertEqual((r["material"], r["concentration"], r["amount"], r["unit"], r["passes"], r["sample"],
                              r["source"]), ("tumour", "high", amount, "g", "1", sample, UNCONFIRMED), name)
            self.assertEqual(r["path"], "tumour_data/" + name)       # the file itself, not the .csv link
        for name in REFERENCES:
            r = rows[name[:-4]]
            self.assertEqual((r["material"], r["amount"], r["source"]), (REFERENCE, "", NO_SOURCE), name)
        self.assertEqual(len(d.links), 10)
        self.assertEqual(d.dot_files, 2)
        self.assertEqual([p for p, _ in d.skipped], ["data/readme.txt"])
        self.assertIn('"not a recording"', d.skipped[0][1])
        read_manifest(d.written)                                     # the draft is a valid manifest

    def test_draft_never_overwrites_manifest(self):
        p = os.path.join(self.root, "manifest.csv")
        self.put(p, "keep me\n")
        d = self.draft()
        self.assertEqual(d.written, os.path.join(self.root, "manifest.draft.csv"))
        with open(p) as f:
            self.assertEqual(f.read(), "keep me\n")
        with self.assertRaises(FileExistsError):
            self.draft()                                             # both exist: nothing is written
        with open(p) as f:
            self.assertEqual(f.read(), "keep me\n")

    def test_same_file_name_in_two_folders_gets_a_unique_id(self):
        other = os.path.join(self.root, "more")
        os.makedirs(other)
        self.put(os.path.join(other, "high_2gr"), CSV)
        d = draft_manifest([os.path.join(self.root, "tumour_data"), other], self.root)
        ids = [r["id"] for r in d.rows]
        self.assertIn("high_2gr_2", ids)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any("high_2gr_2" in n for n in d.notes))


if __name__ == "__main__":
    unittest.main()
