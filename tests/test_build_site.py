import datetime
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts.build_readme import Link, Paper, dump_papers
from scripts.build_site import DATA_FILE, DEFAULT_SITE, build, paper_record, site_data, venue_name


PAPER_FULL = Paper(
    "Paper A: A Study of “Quotes” </script>",
    "https://arxiv.org/abs/2403.00001",
    datetime.date(2024, 3, 5),
    "Ada Lovelace, et al.",
    (Link("Official Code - A", "https://example.com/code-a"),),
    "NeurIPS 2024 Workshop",
)
PAPER_PLAIN = Paper(
    "Paper B",
    "https://example.com/b",
    datetime.date(2023, 1, 2),
    "Alan Turing, et al.",
)


class VenueNameTest(unittest.TestCase):
    def test_drops_year_and_track(self):
        cases = {
            "ICLR 2026": "ICLR",
            "NeurIPS 2024 Workshop": "NeurIPS",
            "EMNLP 2025 Findings": "EMNLP",
            "ACM Computing Surveys 2021": "ACM Computing Surveys",
            "Machine Learning: Science and Technology 2025": "Machine Learning: Science and Technology",
        }
        for venue, expected in cases.items():
            with self.subTest(venue=venue):
                self.assertEqual(venue_name(venue), expected)

    def test_keeps_venue_without_a_name_before_the_year(self):
        self.assertEqual(venue_name("2025 Symposium"), "2025 Symposium")
        self.assertEqual(venue_name("Symposium"), "Symposium")


class PaperRecordTest(unittest.TestCase):
    def test_full_paper(self):
        self.assertEqual(
            paper_record(PAPER_FULL),
            {
                "title": "Paper A: A Study of “Quotes” </script>",
                "url": "https://arxiv.org/abs/2403.00001",
                "date": "2024-03-05",
                "authors": "Ada Lovelace, et al.",
                "venue": "NeurIPS 2024 Workshop",
                "venue_name": "NeurIPS",
                "links": [{"label": "Official Code - A", "url": "https://example.com/code-a"}],
            },
        )

    def test_optional_fields_are_left_out(self):
        self.assertEqual(
            paper_record(PAPER_PLAIN),
            {
                "title": "Paper B",
                "url": "https://example.com/b",
                "date": "2023-01-02",
                "authors": "Alan Turing, et al.",
            },
        )

    def test_site_data_is_json_in_the_given_order(self):
        text = site_data([PAPER_FULL, PAPER_PLAIN])
        self.assertIn("“Quotes”", text)
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual([paper["title"] for paper in data["papers"]], [PAPER_FULL.title, PAPER_PLAIN.title])


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.data = root / "papers.yaml"
        self.site = root / "site"
        self.out = root / "out"
        self.site.mkdir()
        (self.site / "index.html").write_text("<!doctype html>\n", encoding="utf-8")

    def run_build(self, out=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = build(self.data, self.site, out or self.out)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_copies_static_files_and_writes_sorted_data(self):
        self.data.write_text(dump_papers([PAPER_PLAIN, PAPER_FULL]), encoding="utf-8")
        status, stdout, stderr = self.run_build()
        self.assertEqual((status, stderr), (0, ""))
        self.assertIn("2 papers", stdout)
        self.assertEqual((self.out / "index.html").read_text(encoding="utf-8"), "<!doctype html>\n")
        data = json.loads((self.out / DATA_FILE).read_text(encoding="utf-8"))
        self.assertEqual([paper["date"] for paper in data["papers"]], ["2024-03-05", "2023-01-02"])

    def test_rebuilding_into_an_existing_directory_works(self):
        self.data.write_text(dump_papers([PAPER_FULL]), encoding="utf-8")
        self.assertEqual(self.run_build()[0], 0)
        self.data.write_text(dump_papers([PAPER_FULL, PAPER_PLAIN]), encoding="utf-8")
        self.assertEqual(self.run_build()[0], 0)
        data = json.loads((self.out / DATA_FILE).read_text(encoding="utf-8"))
        self.assertEqual(len(data["papers"]), 2)

    def test_invalid_data_fails_and_writes_nothing(self):
        self.data.write_text('- title: "Paper"\n', encoding="utf-8")
        status, _, stderr = self.run_build()
        self.assertEqual(status, 1)
        self.assertIn("problem(s)", stderr)
        self.assertFalse(self.out.exists())

    def test_missing_data_file_fails(self):
        status, _, stderr = self.run_build()
        self.assertEqual(status, 2)
        self.assertIn("error:", stderr)

    def test_output_inside_the_site_directory_is_rejected(self):
        self.data.write_text(dump_papers([PAPER_FULL]), encoding="utf-8")
        for out in (self.site, self.site / "out", self.site.parent):
            with self.subTest(out=out):
                status, _, stderr = self.run_build(out)
                self.assertEqual(status, 2)
                self.assertIn("must be separate", stderr)
        self.assertEqual([path.name for path in self.site.iterdir()], ["index.html"])


class SiteFilesTest(unittest.TestCase):
    def setUp(self):
        self.html = (DEFAULT_SITE / "index.html").read_text(encoding="utf-8")
        self.script = (DEFAULT_SITE / "app.js").read_text(encoding="utf-8")

    def test_page_has_every_element_the_script_looks_up(self):
        ids = set(re.findall(r'getElementById\("([^"]+)"\)', self.script))
        self.assertTrue(ids)
        missing = sorted(name for name in ids if f'id="{name}"' not in self.html)
        self.assertEqual(missing, [])

    def test_local_files_the_page_refers_to_exist(self):
        refs = re.findall(r'(?:href|src)="([^"#:]+)"', self.html)
        self.assertIn("app.js", refs)
        missing = sorted(ref for ref in refs if ref != DATA_FILE and not (DEFAULT_SITE / ref).is_file())
        self.assertEqual(missing, [])
        self.assertIn(f'fetch("{DATA_FILE}")', self.script)


if __name__ == "__main__":
    unittest.main()
