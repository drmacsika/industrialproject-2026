"""The results index page that run writes: <out>/index.html, built from what exists, with relative links only."""
import html
import json
import os
import shutil
import unittest
from html.parser import HTMLParser
from urllib.parse import unquote

from suctionpeaks import index_page
from test_run import Project

LONG_ID = "a_very_long_recording_id_that_goes_past_the_limit"        # longer than 32 characters


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.titles = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        for key in ("href", "src"):
            if key in a:
                self.links.append(a[key])
        if tag == "td" and "title" in a:
            self.titles.append(a["title"])


def parse(text):
    p = Links()
    p.feed(text)
    return p


class IndexPage(Project):
    def make_project(self, estimate=True, reference=True):
        self.add_group("tumour", "high", "g", [1, 2, 3], 60, seed=1)
        if estimate:
            self.real("rec/unknown sample (1).csv")
            self.row("unk", "rec/unknown sample (1).csv", sample="unk")           # no amount: to estimate
        if reference:
            self.tiny("rec/ref.csv", 9)
            self.row(LONG_ID, "rec/ref.csv", material="reference", conc="", unit="")
        self.write_manifest()

    def index(self, out=None):
        with open(os.path.join(out or self.out, "index.html"), encoding="utf-8") as f:
            return f.read()

    def assert_links_resolve(self, out, text):
        links = parse(text).links
        self.assertTrue(links)
        for href in links:
            self.assertFalse(href.startswith("/") or "://" in href or href.startswith("file:"), href)
            target = os.path.join(out, *unquote(href).rstrip("/").split("/"))
            self.assertTrue(os.path.exists(target), href)

    def test_page_has_the_summary_groups_estimates_and_every_id(self):
        self.make_project()
        strips = os.path.join(self.out, "tumour_high_0_0", "strips")
        os.makedirs(strips)
        open(os.path.join(strips, "pass1.png"), "w").close()
        code, out, _ = self.run_cmd()
        text = self.index()
        self.assertIn(f'Index of all results: "{os.path.join(self.out, "index.html")}"', out)
        self.assertIn("Manifest: " + html.escape(self.manifest), text)
        self.assertIn("Threshold 85.", text)
        self.assertIn("Recordings: 1 analysed, 3 up to date, 1 reference not analysed, 0 failed.", text)
        self.assertRegex(text, r"Checks: \d+ OK, \d+ WARN, \d+ FAIL\. <a href=\"check_report.txt\">")
        self.assertIn('href="calibration/tumour_high/report.html"', text)
        self.assertIn('href="estimates/report.html"', text)
        self.assertIn('href="tumour_high_0_0/strips/"', text)
        self.assertNotIn('href="tumour_high_1_0/strips/"', text)                # no folder, no link
        self.assertIn("unk (tumour/high): ", text)                             # the estimate line of the run
        for r in self.rows:
            self.assertIn(html.escape(r["id"]), text)
        self.assert_links_resolve(self.out, text)

    def test_the_sentences_and_numbers_are_the_runs_own(self):
        self.make_project()
        code, out, _ = self.run_cmd()
        text = self.index()
        sentence = next(x.strip() for x in out.splitlines() if x.startswith("    tumour/high: "))
        self.assertIn(html.escape(sentence) + ".", text)
        with open(os.path.join(self.out, "unk", "t85", "unk_summary.json")) as f:
            s = json.load(f)
        row = text.split("<td>unk</td>", 1)[1].split("</tr>", 1)[0]
        self.assertIn(f"<td>{s['peaks_valid']}</td><td>{s['clusters_valid']}</td>", row)

    def test_links_still_work_after_the_folder_is_moved(self):
        self.make_project()
        self.run_cmd()
        moved = os.path.join(self.root, "moved elsewhere [copy]", "results")
        shutil.copytree(self.out, moved)
        shutil.rmtree(self.out)
        self.assert_links_resolve(moved, self.index(moved))

    def test_long_id_is_cut_with_the_full_id_in_the_title(self):
        self.make_project()
        self.run_cmd()
        text = self.index()
        self.assertIn(f"<td title=\"{LONG_ID}\">{LONG_ID[:32]}...</td>", text)
        self.assertIn(LONG_ID, parse(text).titles)

    def test_written_with_only_too(self):
        self.make_project()
        self.run_cmd()
        os.remove(os.path.join(self.out, "index.html"))
        code, out, _ = self.run_cmd("--only", "unk")
        text = self.index()
        self.assertIn("not selected (--only)", text)
        self.assert_links_resolve(self.out, text)

    def test_no_estimates_link_without_an_estimates_report(self):
        self.make_project(estimate=False)
        self.run_cmd()
        text = self.index()
        self.assertNotIn("estimates/report.html", text)
        self.assertIn("No sample to estimate in this run.", text)

    def test_an_index_failure_does_not_change_the_exit_code(self):
        self.make_project(estimate=False, reference=False)

        def broken(*a, **k):
            raise RuntimeError("broken on purpose")

        real = index_page.write_index
        index_page.write_index = broken
        try:
            code, out, _ = self.run_cmd()
        finally:
            index_page.write_index = real
        self.assertEqual(code, 0, out)
        self.assertIn("Note: could not write index.html: broken on purpose", out)


class LinkHelper(unittest.TestCase):
    def test_link_only_when_the_target_exists_and_quoted(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "a (1)", "t85"))
            open(os.path.join(d, "a (1)", "t85", "x [y].png"), "w").close()
            self.assertEqual(index_page.link(d, "a (1)/t85/x [y].png", "pic"),
                             '<a href="a%20%281%29/t85/x%20%5By%5D.png">pic</a>')
            self.assertEqual(index_page.link(d, "missing.png", "pic"), "")
            self.assertEqual(index_page.link(d, "a (1)", "folder"), '<a href="a%20%281%29/">folder</a>')


if __name__ == "__main__":
    unittest.main()
