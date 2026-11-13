"""Tests for suctionpeaks.manifest: validation errors, defaults and the draft (no real data needed)."""
import contextlib
import io
import os
import tempfile
import unittest

from suctionpeaks.manifest import (ADDED_SOURCE, COLUMNS, NO_SOURCE, REFERENCE, UNCONFIRMED, ManifestError, add_rows,
                                   draft_manifest, main, read_manifest)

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
        with self.assertRaises(FileExistsError) as cm:
            self.draft()                                             # both exist: nothing is written
        self.assertIn("Move or rename manifest.draft.csv first.", str(cm.exception))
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


class AddTest(Project):
    """manifest add: rows are appended, the existing rows stay byte for byte."""

    ROWS = ["a,data/a.csv,tumour,high,1,g,1,s1,lab sheet,\"note, with a comma\""]

    def setUp(self):
        super().setUp()
        self.path = self.manifest(*self.ROWS)
        with open(self.path, "rb") as f:
            self.before = f.read()

    def p(self, rel):
        return os.path.join(self.root, rel)

    def data(self):
        with open(self.path, "rb") as f:
            return f.read()

    def refused(self, *args, **kw):
        with self.assertRaises(ManifestError) as cm:
            add_rows(self.path, *args, **kw)
        self.assertEqual(self.data(), self.before)                    # nothing written
        self.assertEqual([n for n in os.listdir(self.root) if n.endswith(".tmp")], [])
        return "\n".join(cm.exception.problems)

    def test_appends_a_row_with_the_defaults(self):
        added = add_rows(self.path, [self.p("data/b.csv")], "tumour", "high")
        after = self.data()
        self.assertTrue(after.startswith(self.before))
        self.assertEqual(after[len(self.before):],
                         f"b,data/b.csv,tumour,high,,,1,b,{ADDED_SOURCE},\n".encode())
        self.assertEqual(list(added["id"]), ["b"])
        self.assertEqual(list(added["role"]), ["estimate"])
        self.assertEqual(int(added["row"].iloc[0]), 3)
        m = read_manifest(self.path)
        self.assertEqual(list(m["id"]), ["a", "b"])

    def test_several_files_share_one_sample_and_keep_the_facts(self):
        add_rows(self.path, [self.p("data/b.csv"), self.p("data/c")], "tumour", "high", amount="2", unit="g", passes="2",
                 sample="s2", source="weighed", notes="two recordings")
        m = read_manifest(self.path)
        new = m[m["id"].isin(["b", "c"])]
        self.assertEqual(list(new["sample"]), ["s2", "s2"])
        self.assertEqual(list(new["path"]), ["data/b.csv", "data/c"])
        self.assertEqual(list(new["passes"]), [2, 2])
        self.assertEqual(list(new["amount"]), [2.0, 2.0])
        self.assertEqual(list(new["source"]), ["weighed", "weighed"])

    def test_own_id(self):
        add_rows(self.path, [self.p("data/b.csv")], "tumour", rid="new_tumour")
        self.assertIn("new_tumour", list(read_manifest(self.path)["id"]))

    def test_duplicate_ids_are_refused(self):
        text = self.refused([self.p("data/a.csv")], "tumour", "high")
        self.assertIn('the id "a" is used already', text)
        text = self.refused([self.p("data/b.csv")], "tumour", "high", rid="A")       # case does not matter
        self.assertIn('the id "A" is used already', text)
        self.put("other/b.csv", CSV)
        text = self.refused([self.p("data/b.csv"), self.p("other/b.csv")], "tumour", "high")
        self.assertIn('the id "b" is used already', text)

    def test_a_file_that_is_not_a_recording_is_refused(self):
        text = self.refused([self.p("data/notes.txt")], "tumour", "high")
        self.assertIn("does not look like a recording", text)
        text = self.refused([self.p("data/missing.csv")], "tumour", "high")
        self.assertIn("does not exist", text)

    def test_bad_options_are_refused(self):
        self.assertIn("--amount needs --unit", self.refused([self.p("data/b.csv")], "tumour", amount="2"))
        self.assertIn("is not a number", self.refused([self.p("data/b.csv")], "tumour", amount="x", unit="g"))
        self.assertIn("--id can only be used with one file",
                      self.refused([self.p("data/b.csv"), self.p("data/c")], "tumour", rid="x"))
        self.assertIn("is not a whole number", self.refused([self.p("data/b.csv")], "tumour", passes="two"))

    def test_an_invalid_result_puts_the_original_file_back(self):
        # tumour uses g; a tumour row in ml makes the whole manifest invalid only once it is written
        text = self.refused([self.p("data/b.csv")], "tumour", "high", amount="1", unit="ml")
        self.assertIn("the original file was put back", text)
        self.assertIn('material "tumour" has more than one unit', text)

    def test_existing_rows_stay_byte_for_byte_in_every_style(self):
        quoted = ",".join(f'"{c}"' for c in COLUMNS)
        styles = {
            "crlf, all quoted, BOM, no final line end": b"\xef\xbb\xbf" + quoted.encode() + b'\r\n"a","data/a.csv",'
            b'"tumour","high","1","g","1","s1","lab sheet","x, y"',
            "lf, minimal quoting": (HEADER + "\n" + self.ROWS[0] + "\n").encode(),
            "crlf, minimal quoting": (HEADER + "\r\n" + self.ROWS[0] + "\r\n").encode(),
        }
        for name, original in styles.items():
            with self.subTest(name):
                with open(self.path, "wb") as f:
                    f.write(original)
                add_rows(self.path, [self.p("data/b.csv")], "tumour", "high", notes="a, b")
                after = self.data()
                self.assertTrue(after.startswith(original))
                rest = after[len(original):]
                crlf = b"\r\n" in original
                ending = b"\r\n" if crlf else b"\n"
                if not original.endswith(b"\n"):
                    self.assertTrue(rest.startswith(ending))
                    rest = rest[len(ending):]
                self.assertTrue(rest.endswith(ending))
                self.assertEqual(rest.count(b"\n"), 1)
                if original.startswith(b"\xef\xbb\xbf"):
                    self.assertTrue(rest.startswith(b'"b","data/b.csv","tumour"'))
                else:
                    self.assertTrue(rest.startswith(b'b,data/b.csv,tumour,high,,,1,b,'))
                    self.assertIn(b'"a, b"', rest)
                self.assertEqual(list(read_manifest(self.path)["id"]), ["a", "b"])

    def test_command(self):
        code, out = self.run_main("add", self.p("data/b.csv"), "--material", "tumour", "--concentration", "high",
                                  "--manifest", self.path)
        self.assertEqual(code, 0, out)
        self.assertIn('Added 1 row(s)', out)
        self.assertIn('row 3: id "b", path "data/b.csv", tumour/high, amount blank (to estimate)', out)
        self.assertIn("Next: python -m suctionpeaks run", out)
        before = self.data()
        code, out = self.run_main("add", self.p("data/b.csv"), "--material", "tumour", "--manifest", self.path)
        self.assertEqual(code, 1)
        self.assertIn("Nothing was added.", out)
        self.assertEqual(self.data(), before)

    def test_reachable_from_the_main_command(self):
        from suctionpeaks import cli

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["manifest", "add", self.p("data/b.csv"), "--material", "tumour", "--manifest", self.path])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("b", list(read_manifest(self.path)["id"]))

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(list(argv))
        return code, out.getvalue()


if __name__ == "__main__":
    unittest.main()


class SuctionOrderTest(Project):
    """The optional suction_order column: blank, first or re-suction."""
    HEADER2 = "id,path,material,concentration,amount,unit,passes,suction_order,sample,source,notes"

    def test_old_manifest_without_the_column_is_valid(self):
        m = read_manifest(self.manifest("a,data/a.csv,phantom,high,4,ml,1,,instructor table,"))
        self.assertEqual(list(m["suction_order"]), [""])

    def test_values_are_read_in_lower_case(self):
        m = read_manifest(self.manifest("a,data/a.csv,tumour,high,1,g,1,First,s,weighed,",
                                        "b,data/b.csv,tumour,high,1,g,1,re-suction,s,weighed,",
                                        "c,data/c,tumour,high,2,g,1,,c,weighed,", header=self.HEADER2))
        self.assertEqual(list(m["suction_order"]), ["first", "re-suction", ""])

    def test_a_wrong_value_is_a_plain_problem(self):
        text = self.problems("a,data/a.csv,tumour,high,1,g,1,second,s,weighed,", header=self.HEADER2)
        self.assertIn('row 2 (id a): suction_order "second" must be blank, first or re-suction', text)

    def test_add_writes_the_suction_order(self):
        p = self.manifest("a,data/a.csv,tumour,high,1,g,1,first,s,weighed,", header=self.HEADER2)
        added = add_rows(p, [os.path.join(self.root, "data", "b.csv")], "tumour", "high", "1", "g", sample="s",
                         suction_order="re-suction")
        self.assertEqual(list(added["suction_order"]), ["re-suction"])
        with open(p) as f:
            self.assertTrue(f.read().endswith("b,data/b.csv,tumour,high,1,g,1,re-suction,s,entered by user (unconfirmed),\n"))

    def test_add_refuses_a_suction_order_without_the_column(self):
        p = self.manifest("a,data/a.csv,tumour,high,1,g,1,s,weighed,")
        with open(p, "rb") as f:
            before = f.read()
        with self.assertRaises(ManifestError) as cm:
            add_rows(p, [os.path.join(self.root, "data", "b.csv")], "tumour", "high", "1", "g", sample="s",
                     suction_order="first")
        self.assertIn("--suction-order needs a suction_order column", "\n".join(cm.exception.problems))
        with open(p, "rb") as f:
            self.assertEqual(f.read(), before)                       # nothing was written

    def test_add_refuses_a_wrong_suction_order(self):
        p = self.manifest("a,data/a.csv,tumour,high,1,g,1,first,s,weighed,", header=self.HEADER2)
        with self.assertRaises(ManifestError) as cm:
            add_rows(p, [os.path.join(self.root, "data", "b.csv")], "tumour", suction_order="later")
        self.assertIn('--suction-order "later" must be first or re-suction', "\n".join(cm.exception.problems))

    def test_add_command_option(self):
        p = self.manifest("a,data/a.csv,tumour,high,1,g,1,first,s,weighed,", header=self.HEADER2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["add", os.path.join(self.root, "data", "b.csv"), "--material", "tumour",
                                  "--suction-order", "re-suction", "--manifest", p])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("suction order re-suction", out.getvalue())


class DraftSuctionOrderTest(unittest.TestCase):
    setUp, tearDown, draft = DraftTest.setUp, DraftTest.tearDown, DraftTest.draft
    put = staticmethod(DraftTest.put)

    def test_draft_fills_suction_order_for_tumour_names_only(self):
        d = self.draft()
        rows = {r["id"]: r for r in d.rows}
        for name, *_ in TUMOURS:
            r = rows[name]
            self.assertEqual(r["suction_order"], "re-suction" if name.endswith("_resuc") else "first", name)
            self.assertEqual(r["source"], UNCONFIRMED, name)
        for name, *_ in PHANTOMS:
            self.assertEqual(rows[name[:-4]]["suction_order"], "", name)   # phantom names stay blank
        for name in REFERENCES:
            self.assertEqual(rows[name[:-4]]["suction_order"], "", name)   # unknown names stay blank
        with open(d.written) as f:
            self.assertEqual(f.readline().strip(),
                             "id,path,material,concentration,amount,unit,passes,suction_order,sample,source,notes")
        m = read_manifest(d.written)
        self.assertEqual(sorted(set(m["suction_order"])), ["", "first", "re-suction"])


class SentencesTest(unittest.TestCase):
    def test_each_problem_ends_with_a_full_stop(self):
        from suctionpeaks.manifest import sentences
        self.assertEqual(sentences(['row 2 (id a): the file "data/1.csv" does not exist', "done.", "why?"]),
                         'row 2 (id a): the file "data/1.csv" does not exist. done. why?')
