import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts.build_readme import (
    DEFAULT_DATA,
    DEFAULT_MODELS,
    DEFAULT_README,
    MODELS_END,
    MODELS_HEADER,
    MODELS_START,
    DataError,
    Link,
    Model,
    build,
    dump_models,
    link_key,
    lint_readme,
    load_models,
    load_papers,
    render_models,
    sort_models,
    update_models,
)
from tests.test_build_readme import EXPECTED_README, VALID_DATA


MODEL_NEW = Model(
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
    (
        Link("Weights", "https://example.com/weights"),
        Link("Code", "https://example.com/code"),
    ),
    "The larger size is `Model-New-L`.",
)
MODEL_API = Model(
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
MODEL_OLD = Model(
    "Older Model",
    "Lab C",
    "2024-11",
    "https://example.com/older-model",
    "MLP",
    "1M",
    "Synthetic series only",
    "Univariate",
    "Samples",
    "MIT",
    "Allowed",
    (Link("Weights", "https://example.com/older-weights"),),
)
MODELS = [MODEL_NEW, MODEL_API, MODEL_OLD]

VALID_MODELS = MODELS_HEADER + """
- name: "Model New"
  organization: "Lab A, Lab B"
  released: "2026-03"
  url: "https://arxiv.org/abs/2603.00001"
  architecture: "Decoder-only Transformer"
  parameters: "10M, 100M"
  data: "1B time points"
  inputs: "Multivariate, covariates"
  output: "Quantiles"
  license: "Apache-2.0"
  commercial_use: "Allowed"
  note: "The larger size is `Model-New-L`."
  links:
    - label: "Weights"
      url: "https://example.com/weights"
    - label: "Code"
      url: "https://example.com/code"

- name: "API Model"
  organization: "Company"
  released: "2024-11"
  url: "https://example.com/api-model"
  architecture: "Not disclosed"
  parameters: "Not disclosed"
  data: "Public series"
  inputs: "Univariate"
  output: "Point"
  license: "Proprietary"
  commercial_use: "API only"

- name: "Older Model"
  organization: "Lab C"
  released: "2024-11"
  url: "https://example.com/older-model"
  architecture: "MLP"
  parameters: "1M"
  data: "Synthetic series only"
  inputs: "Univariate"
  output: "Samples"
  license: "MIT"
  commercial_use: "Allowed"
  links:
    - label: "Weights"
      url: "https://example.com/older-weights"
"""

EXPECTED_BLOCK = f"""{MODELS_START}
<!-- Generated from data/foundation_models.yaml by scripts/build_readme.py. Do not edit this section by hand. -->

| Model | Architecture | Parameters | Pretraining data | Inputs and forecast | License and links |
| --- | --- | --- | --- | --- | --- |
| [Model New](https://arxiv.org/abs/2603.00001)<br>Lab A, Lab B<br>Mar 2026 | Decoder-only Transformer | 10M, 100M | 1B time points | Multivariate, covariates<br>Quantiles | Apache-2.0<br>[Weights](https://example.com/weights) · [Code](https://example.com/code) |
| [API Model](https://example.com/api-model)<br>Company<br>Nov 2024 | Not disclosed | Not disclosed | Public series | Univariate<br>Point | Proprietary |
| [Older Model](https://example.com/older-model)<br>Lab C<br>Nov 2024 | MLP | 1M | Synthetic series only | Univariate<br>Samples | MIT<br>[Weights](https://example.com/older-weights) |

Notes:

- **Model New**: The larger size is `Model-New-L`.

{MODELS_END}"""

README_TEMPLATE = EXPECTED_README.replace(
    "## Papers\n", f"## Foundation Model Comparison\n\n{MODELS_START}\nstale\n{MODELS_END}\n\n## Papers\n"
)
EXPECTED_MODELS_README = README_TEMPLATE.replace(
    f"{MODELS_START}\nstale\n{MODELS_END}", EXPECTED_BLOCK
)


class LoadModelsTests(unittest.TestCase):
    def assert_data_error(self, data: str, *fragments: str) -> None:
        with self.assertRaises(DataError) as caught:
            load_models(data)
        messages = caught.exception.messages
        for fragment in fragments:
            self.assertTrue(any(fragment in message for message in messages), (fragment, messages))

    def test_loads_valid_data(self) -> None:
        self.assertEqual(load_models(VALID_MODELS), MODELS)

    def test_rejects_file_without_a_list(self) -> None:
        self.assert_data_error("name: x\n", "must contain a list of models")

    def test_rejects_missing_and_unknown_keys(self) -> None:
        data = VALID_MODELS.replace('  license: "MIT"\n', '  licence: "MIT"\n')
        line = data.split("\n").index('- name: "Older Model"') + 1

        self.assert_data_error(
            data, f"line {line}: model has no `license`", "model has an unknown key `licence`"
        )

    def test_rejects_released_that_is_not_a_month(self) -> None:
        for released in ('"2026"', '"2026-13"', '"March 2026"', "2026-03-05"):
            with self.subTest(released=released):
                data = VALID_MODELS.replace('released: "2026-03"', f"released: {released}")

                self.assert_data_error(data, '`released` must be a month written as "YYYY-MM"')

    def test_rejects_inputs_and_output_outside_the_vocabulary(self) -> None:
        data = VALID_MODELS.replace('"Multivariate, covariates"', '"Multivariate with covariates"')
        data = data.replace('output: "Samples"', 'output: "Sample paths"')

        self.assert_data_error(
            data, "`inputs` must be one of `Univariate`", "`output` must be one of `Point`"
        )

    def test_rejects_commercial_use_outside_the_vocabulary(self) -> None:
        data = VALID_MODELS.replace('commercial_use: "Allowed"\n  links', 'commercial_use: "Yes"\n  links')

        self.assert_data_error(data, "`commercial_use` must be one of `Allowed`, `Limited`")

    def test_api_only_goes_with_a_proprietary_license_and_only_with_it(self) -> None:
        message = "`commercial_use` must be `API only` when `license` is `Proprietary`"
        weights_as_api = VALID_MODELS.replace('"Allowed"\n  links', '"API only"\n  links')
        proprietary_as_allowed = VALID_MODELS.replace('"API only"', '"Allowed"')

        for data in (weights_as_api, proprietary_as_allowed):
            self.assertNotEqual(data, VALID_MODELS)
            self.assert_data_error(data, message)

    def test_limited_commercial_use_needs_a_note(self) -> None:
        data = VALID_MODELS.replace('commercial_use: "Allowed"\n  links', 'commercial_use: "Limited"\n  links')

        self.assert_data_error(data, "`commercial_use: Limited` needs a `note`")
        self.assertEqual(
            load_models(VALID_MODELS.replace('"Allowed"\n  note', '"Limited"\n  note'))[0].commercial_use,
            "Limited",
        )

    def test_rejects_text_that_breaks_the_table(self) -> None:
        data = VALID_MODELS.replace('"1B time points"', '"1B | time points"')
        data = data.replace('name: "API Model"', 'name: "API [Model]"')

        self.assert_data_error(
            data, "`data` must not contain `|`", "`name` must not contain `[`, `]` or `|`"
        )

    def test_rejects_empty_text_and_bad_url(self) -> None:
        data = VALID_MODELS.replace('architecture: "MLP"', 'architecture: ""')
        data = data.replace('"https://example.com/api-model"', '"example.com/api-model"')

        self.assert_data_error(
            data, "`architecture` must be a non-empty string", "`url` must be an http(s) URL"
        )

    def test_rejects_duplicate_name(self) -> None:
        data = VALID_MODELS.replace('"Older Model"', '"api  model"')
        first = data.split("\n").index('- name: "API Model"') + 1

        self.assert_data_error(data, f"`name` repeats the model at line {first}")


class DumpModelsTests(unittest.TestCase):
    def test_dump_matches_canonical_layout(self) -> None:
        self.assertEqual(dump_models(MODELS), VALID_MODELS)

    def test_dump_round_trips(self) -> None:
        self.assertEqual(load_models(dump_models(MODELS)), MODELS)

    def test_sort_is_newest_first_then_by_name(self) -> None:
        self.assertEqual(sort_models([MODEL_OLD, MODEL_API, MODEL_NEW]), MODELS)


class RenderModelsTests(unittest.TestCase):
    def test_render_matches_expected_block(self) -> None:
        self.assertEqual(render_models([MODEL_OLD, MODEL_NEW, MODEL_API]), EXPECTED_BLOCK)

    def test_render_leaves_out_notes_when_there_are_none(self) -> None:
        self.assertNotIn("Notes:", render_models([MODEL_API, MODEL_OLD]))

    def test_update_models_rebuilds_the_block(self) -> None:
        self.assertEqual(update_models(README_TEMPLATE, MODELS), EXPECTED_MODELS_README)
        self.assertEqual(update_models(EXPECTED_MODELS_README, MODELS), EXPECTED_MODELS_README)

    def test_update_models_requires_markers(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            update_models(EXPECTED_README, MODELS)

    def test_lint_accepts_generated_readme(self) -> None:
        self.assertEqual(lint_readme(EXPECTED_MODELS_README), [])


class BuildWithModelsTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_path = Path(directory.name) / "papers.yaml"
        self.models_path = Path(directory.name) / "foundation_models.yaml"
        self.readme_path = Path(directory.name) / "README.md"

    def write(self, models: str, readme: str, data: str = VALID_DATA) -> None:
        self.data_path.write_text(data, encoding="utf-8")
        self.models_path.write_text(models, encoding="utf-8")
        self.readme_path.write_text(readme, encoding="utf-8")

    def run_build(self, check: bool) -> tuple[int, str]:
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            status = build(self.data_path, self.readme_path, check, self.models_path)
        return status, stderr.getvalue()

    def test_check_passes_when_up_to_date(self) -> None:
        self.write(VALID_MODELS, EXPECTED_MODELS_README)

        self.assertEqual(self.run_build(check=True)[0], 0)

    def test_check_fails_without_writing_when_table_is_stale(self) -> None:
        self.write(VALID_MODELS, README_TEMPLATE)

        self.assertEqual(self.run_build(check=True)[0], 1)
        self.assertEqual(self.readme_path.read_text(encoding="utf-8"), README_TEMPLATE)

    def test_check_fails_when_models_are_unsorted(self) -> None:
        self.write(dump_models([MODEL_OLD, MODEL_NEW, MODEL_API]), EXPECTED_MODELS_README)

        status, stderr = self.run_build(check=True)

        self.assertEqual(status, 1)
        self.assertIn("foundation_models.yaml is not sorted", stderr)

    def test_build_sorts_models_and_writes_readme(self) -> None:
        self.write(dump_models([MODEL_OLD, MODEL_NEW, MODEL_API]), README_TEMPLATE)

        self.assertEqual(self.run_build(check=False)[0], 0)
        self.assertEqual(self.models_path.read_text(encoding="utf-8"), VALID_MODELS)
        self.assertEqual(self.readme_path.read_text(encoding="utf-8"), EXPECTED_MODELS_README)
        self.assertEqual(self.run_build(check=True)[0], 0)

    def test_build_reports_problems_in_both_data_files_and_writes_nothing(self) -> None:
        invalid_models = VALID_MODELS.replace('"2026-03"', '"soon"')
        invalid_data = VALID_DATA.replace("2023-12-31", "soon")
        self.write(invalid_models, README_TEMPLATE, invalid_data)

        status, stderr = self.run_build(check=False)

        self.assertEqual(status, 1)
        self.assertIn("`date` must be", stderr)
        self.assertIn("`released` must be", stderr)
        self.assertEqual(self.models_path.read_text(encoding="utf-8"), invalid_models)
        self.assertEqual(self.readme_path.read_text(encoding="utf-8"), README_TEMPLATE)

    def test_build_fails_when_readme_has_no_model_markers(self) -> None:
        self.write(VALID_MODELS, EXPECTED_README)

        self.assertEqual(self.run_build(check=False)[0], 1)


class RepositoryModelsTests(unittest.TestCase):
    """Checks on the model data of this repository."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.models = load_models(DEFAULT_MODELS.read_text(encoding="utf-8"))
        cls.papers = load_papers(DEFAULT_DATA.read_text(encoding="utf-8"))

    def test_a_model_that_links_to_a_paper_has_that_paper_in_the_list(self) -> None:
        listed = {link_key(paper.url) for paper in self.papers}
        missing = [
            model.name
            for model in self.models
            if link_key(model.url).startswith("arxiv:") and link_key(model.url) not in listed
        ]

        self.assertEqual(missing, [], "add these papers to data/papers.yaml")

    def test_a_model_with_a_license_for_weights_links_to_the_weights(self) -> None:
        for model in self.models:
            labels = [link.label for link in model.links]
            with self.subTest(model=model.name):
                if model.license == "Proprietary":
                    self.assertNotIn("Weights", labels)
                else:
                    self.assertIn("Weights", labels)

    def test_readme_explains_every_inputs_and_output_value(self) -> None:
        readme = DEFAULT_README.read_text(encoding="utf-8")
        guide = readme[readme.index(MODELS_END) : readme.index("## Applications")]
        values = {model.output for model in self.models}
        for model in self.models:
            values.update(model.inputs.split(", "))

        for value in sorted(values):
            with self.subTest(value=value):
                self.assertIn(f"`{value}`", guide)


if __name__ == "__main__":
    unittest.main()
