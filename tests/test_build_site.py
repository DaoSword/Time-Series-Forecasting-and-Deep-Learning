import datetime
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts.build_readme import (
    DEFAULT_MODELS,
    MODEL_COMMERCIAL_USE,
    MODEL_INPUTS,
    MODEL_OUTPUTS,
    TOPIC_GROUPS,
    TOPICS,
    VENUES_PATH,
    Link,
    Model,
    Paper,
    dump_models,
    dump_papers,
    load_models,
)
from scripts.build_site import (
    DATA_FILE,
    DEFAULT_SITE,
    MODELS_FILE,
    TEMPLATES_DIR,
    VENUES_TEMPLATE,
    build,
    largest_parameter_count,
    model_record,
    models_data,
    paper_record,
    site_data,
    topic_records,
)


PAPER_FULL = Paper(
    "Paper A: A Study of “Quotes” </script>",
    "https://arxiv.org/abs/2403.00001",
    datetime.date(2024, 3, 5),
    "Ada Lovelace, et al.",
    ("foundation-models", "probabilistic"),
    (Link("Official Code - A", "https://example.com/code-a"),),
    "NeurIPS 2024 Workshop",
)
PAPER_PLAIN = Paper(
    "Paper B",
    "https://example.com/b",
    datetime.date(2023, 1, 2),
    "Alan Turing, et al.",
    ("survey",),
)


MODEL_FULL = Model(
    "Model New",
    "Lab A, Lab B",
    "2026-03",
    "https://arxiv.org/abs/2603.00001",
    "Decoder-only Transformer",
    "10M, 100M",
    "1B time points",
    "Multivariate, covariates",
    "Quantiles",
    "Apache-2.0",
    "Allowed",
    (Link("Weights", "https://example.com/weights"),),
    "The larger size is `Model-New-L`.",
)
MODEL_PLAIN = Model(
    "API Model",
    "Company",
    "2024-11",
    "https://example.com/api-model",
    "Not disclosed",
    "Not disclosed",
    "Public series",
    "Univariate",
    "Point",
    "Proprietary",
    "API only",
)


TEMPLATE = "<title>$title</title>$description $url $current $eyebrow $heading $lead $stats $actions\n$main\n"


class PaperRecordTest(unittest.TestCase):
    def test_full_paper(self):
        self.assertEqual(
            paper_record(PAPER_FULL),
            {
                "title": "Paper A: A Study of “Quotes” </script>",
                "url": "https://arxiv.org/abs/2403.00001",
                "date": "2024-03-05",
                "authors": "Ada Lovelace, et al.",
                "topics": ["foundation-models", "probabilistic"],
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
                "topics": ["survey"],
            },
        )

    def test_site_data_is_json_in_the_given_order(self):
        text = site_data([PAPER_FULL, PAPER_PLAIN])
        self.assertIn("“Quotes”", text)
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual([paper["title"] for paper in data["papers"]], [PAPER_FULL.title, PAPER_PLAIN.title])

    def test_site_data_lists_every_topic_with_its_label_and_group(self):
        data = json.loads(site_data([PAPER_PLAIN]))

        self.assertEqual(data["topics"], topic_records())
        self.assertEqual([topic["key"] for topic in data["topics"]], list(TOPICS))
        self.assertEqual(
            data["topics"][0],
            {"key": "foundation-models", "label": "Foundation models", "group": "Model families"},
        )
        groups = [topic["group"] for topic in data["topics"]]
        self.assertEqual(list(dict.fromkeys(groups)), [group for group, _ in TOPIC_GROUPS])


class ModelRecordTest(unittest.TestCase):
    def test_largest_parameter_count(self):
        cases = {
            "84M": 84_000_000,
            "28M, 120M": 120_000_000,
            "8M to 1.5B, 5 sizes": 1_500_000_000,
            "200M, plus a 30M quantile head": 200_000_000,
            "9.1M, 18.5M": 18_500_000,
            "800K": 800_000,
            "Not disclosed": None,
            "5 sizes": None,
        }
        for parameters, expected in cases.items():
            with self.subTest(parameters=parameters):
                self.assertEqual(largest_parameter_count(parameters), expected)

    def test_full_model(self):
        self.assertEqual(
            model_record(MODEL_FULL),
            {
                "name": "Model New",
                "organization": "Lab A, Lab B",
                "released": "2026-03",
                "url": "https://arxiv.org/abs/2603.00001",
                "architecture": "Decoder-only Transformer",
                "parameters": "10M, 100M",
                "parameters_max": 100_000_000,
                "data": "1B time points",
                "inputs": "Multivariate, covariates",
                "output": "Quantiles",
                "license": "Apache-2.0",
                "commercial_use": "Allowed",
                "note": "The larger size is `Model-New-L`.",
                "links": [{"label": "Weights", "url": "https://example.com/weights"}],
            },
        )

    def test_optional_fields_are_left_out(self):
        record = model_record(MODEL_PLAIN)
        self.assertIsNone(record["parameters_max"])
        self.assertNotIn("note", record)
        self.assertNotIn("links", record)

    def test_models_data_is_json_in_the_given_order(self):
        text = models_data([MODEL_PLAIN, MODEL_FULL])
        self.assertTrue(text.endswith("\n"))
        data = json.loads(text)
        self.assertEqual([model["name"] for model in data["models"]], [MODEL_PLAIN.name, MODEL_FULL.name])

    def test_every_listed_size_has_a_count_to_sort_by(self):
        for model in load_models(DEFAULT_MODELS.read_text(encoding="utf-8")):
            with self.subTest(model=model.name):
                if model.parameters != "Not disclosed":
                    self.assertIsNotNone(largest_parameter_count(model.parameters))


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.data = root / "papers.yaml"
        self.site = root / "site"
        self.out = root / "out"
        self.template = self.site / TEMPLATES_DIR / VENUES_TEMPLATE
        self.template.parent.mkdir(parents=True)
        self.template.write_text(TEMPLATE, encoding="utf-8")
        (self.site / "index.html").write_text("<!doctype html>\n", encoding="utf-8")

    def run_build(self, out=None, models=None):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = build(self.data, self.site, out or self.out, models)
        return status, stdout.getvalue(), stderr.getvalue()

    def test_copies_static_files_and_writes_sorted_data(self):
        self.data.write_text(dump_papers([PAPER_PLAIN, PAPER_FULL]), encoding="utf-8")
        status, stdout, stderr = self.run_build()
        self.assertEqual((status, stderr), (0, ""))
        self.assertIn("2 papers", stdout)
        self.assertEqual((self.out / "index.html").read_text(encoding="utf-8"), "<!doctype html>\n")
        data = json.loads((self.out / DATA_FILE).read_text(encoding="utf-8"))
        self.assertEqual([paper["date"] for paper in data["papers"]], ["2024-03-05", "2023-01-02"])

    def test_writes_sorted_model_data_when_given_the_models(self):
        models = self.data.with_name("foundation_models.yaml")
        self.data.write_text(dump_papers([PAPER_FULL]), encoding="utf-8")
        models.write_text(dump_models([MODEL_PLAIN, MODEL_FULL]), encoding="utf-8")
        status, stdout, stderr = self.run_build(models=models)
        self.assertEqual((status, stderr), (0, ""))
        self.assertIn("1 papers, 2 foundation models and 1 venue pages", stdout)
        data = json.loads((self.out / MODELS_FILE).read_text(encoding="utf-8"))
        self.assertEqual([model["released"] for model in data["models"]], ["2026-03", "2024-11"])

    def test_model_data_is_not_written_without_the_models(self):
        self.data.write_text(dump_papers([PAPER_FULL]), encoding="utf-8")
        self.assertEqual(self.run_build()[0], 0)
        self.assertFalse((self.out / MODELS_FILE).exists())

    def test_invalid_models_fail_and_write_nothing(self):
        models = self.data.with_name("foundation_models.yaml")
        self.data.write_text(dump_papers([PAPER_FULL]), encoding="utf-8")
        models.write_text(dump_models([MODEL_FULL]).replace('"2026-03"', '"soon"'), encoding="utf-8")
        status, _, stderr = self.run_build(models=models)
        self.assertEqual(status, 1)
        self.assertIn("foundation_models.yaml: line", stderr)
        self.assertFalse(self.out.exists())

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
        self.assertEqual(sorted(path.name for path in self.site.iterdir()), ["index.html", TEMPLATES_DIR])

    def venue_papers(self, venue, count=5):
        date = datetime.date(2024, 1, 1)
        return [
            Paper(f"Paper {number}", f"https://example.com/{number}", date, "A, et al.", ("survey",), venue=venue)
            for number in range(count)
        ]

    def test_writes_the_venue_pages_and_not_the_template(self):
        self.data.write_text(dump_papers(self.venue_papers("Big 2024")), encoding="utf-8")
        status, stdout, stderr = self.run_build()
        self.assertEqual((status, stderr), (0, ""))
        self.assertIn("5 papers and 2 venue pages", stdout)
        self.assertEqual(
            sorted(path.name for path in (self.out / VENUES_PATH).iterdir()), ["big-2024.html", "index.html"]
        )
        page = (self.out / VENUES_PATH / "big-2024.html").read_text(encoding="utf-8")
        self.assertIn("<title>Time series papers from Big 2024 |", page)
        self.assertFalse((self.out / TEMPLATES_DIR).exists())

    def test_rebuilding_removes_a_venue_page_that_is_no_longer_built(self):
        self.data.write_text(dump_papers(self.venue_papers("Big 2024")), encoding="utf-8")
        self.assertEqual(self.run_build()[0], 0)
        self.data.write_text(dump_papers(self.venue_papers("Big 2024", count=4)), encoding="utf-8")
        self.assertEqual(self.run_build()[0], 0)
        self.assertEqual([path.name for path in (self.out / VENUES_PATH).iterdir()], ["index.html"])

    def test_missing_template_fails_and_writes_nothing(self):
        self.data.write_text(dump_papers([PAPER_FULL]), encoding="utf-8")
        self.template.unlink()
        status, _, stderr = self.run_build()
        self.assertEqual(status, 2)
        self.assertIn("error:", stderr)
        self.assertFalse(self.out.exists())

    def test_template_with_an_unknown_placeholder_fails_and_writes_nothing(self):
        self.data.write_text(dump_papers([PAPER_FULL]), encoding="utf-8")
        self.template.write_text(TEMPLATE + "$other\n", encoding="utf-8")
        status, _, stderr = self.run_build()
        self.assertEqual(status, 1)
        self.assertIn(f"{VENUES_TEMPLATE}: unknown or invalid placeholder: 'other'", stderr)
        self.assertFalse(self.out.exists())


class SiteFilesTest(unittest.TestCase):
    # Each page with its script and the data file the script loads.
    PAGES = (
        ("index.html", "app.js", DATA_FILE),
        ("models.html", "models.js", MODELS_FILE),
    )

    def read(self, name):
        return (DEFAULT_SITE / name).read_text(encoding="utf-8")

    def test_page_has_every_element_the_script_looks_up(self):
        for page, script, _ in self.PAGES:
            with self.subTest(page=page):
                html = self.read(page)
                ids = set(re.findall(r'getElementById\("([^"]+)"\)', self.read(script)))
                self.assertTrue(ids)
                missing = sorted(name for name in ids if f'id="{name}"' not in html)
                self.assertEqual(missing, [])

    def test_local_files_the_page_refers_to_exist(self):
        generated = {VENUES_PATH, *(data for _, _, data in self.PAGES)}
        for page, script, data in self.PAGES:
            with self.subTest(page=page):
                refs = re.findall(r'(?:href|src)="([^"#:?]+)(?:\?[^"#:]*)?"', self.read(page))
                self.assertIn(script, refs)
                missing = sorted(
                    ref
                    for ref in refs
                    if ref not in generated
                    and not (DEFAULT_SITE / ("index.html" if ref == "./" else ref)).is_file()
                )
                self.assertEqual(missing, [])
                self.assertIn(f'fetch("{data}")', self.read(script))

    def test_every_page_links_to_every_page(self):
        links = ["./", "models.html", VENUES_PATH]
        # The venue pages are one directory down.
        pages = {page: links for page, _, _ in self.PAGES}
        pages[f"{TEMPLATES_DIR}/{VENUES_TEMPLATE}"] = ["../", "../models.html", "./"]
        for page, expected in pages.items():
            with self.subTest(page=page):
                nav = re.search(r'<nav class="site-nav".*?</nav>', self.read(page), re.DOTALL).group()
                self.assertEqual(re.findall(r'href="([^"]+)"', nav), expected)
                self.assertEqual(nav.count("aria-current="), 1)

    def test_models_page_links_to_a_topic_that_exists(self):
        topics = re.findall(r'href="\./\?topic=([^"]+)"', self.read("models.html"))

        self.assertEqual(topics, ["foundation-models"])
        self.assertIn(topics[0], TOPICS)


class ModelsPageTest(unittest.TestCase):
    def setUp(self):
        self.html = (DEFAULT_SITE / "models.html").read_text(encoding="utf-8")
        self.script = (DEFAULT_SITE / "models.js").read_text(encoding="utf-8")

    def test_script_knows_every_value_of_the_data(self):
        for value in (*MODEL_OUTPUTS, *MODEL_COMMERCIAL_USE):
            with self.subTest(value=value):
                self.assertIn(f'"{value}"', self.script)

    def test_guide_explains_every_inputs_and_output_value(self):
        guide = self.html[self.html.index('<section class="guide"') :]
        values = set(MODEL_OUTPUTS)
        for inputs in MODEL_INPUTS:
            values.update(inputs.split(", "))
        for value in sorted(values):
            with self.subTest(value=value):
                self.assertIn(f"<code>{value}</code>", guide)

    def test_table_has_a_heading_for_every_cell_the_script_adds(self):
        headings = re.findall(r'<th scope="col"[^>]*>(?:<button[^>]*>)?([^<]+)', self.html)
        labels = re.findall(r'cell\("([^"]+)"', self.script)
        self.assertEqual(headings, ["Model", *labels])


if __name__ == "__main__":
    unittest.main()
