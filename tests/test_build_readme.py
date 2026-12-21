import datetime
import io
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from scripts.build_readme import (
    DATA_HEADER,
    DEFAULT_DATA,
    MAX_TOPICS,
    MIN_ROUNDUP_PAPERS,
    PAPERS_END,
    PAPERS_START,
    ROOT,
    SITE_URL,
    TOPIC_GROUPS,
    TOPICS,
    VENUES_PATH,
    DataError,
    Link,
    Paper,
    build,
    dump_papers,
    link_key,
    lint_readme,
    load_papers,
    render_papers,
    sort_papers,
    update_readme,
    venue_counts,
    venue_name,
    venue_roundups,
)


PAPER_A = Paper(
    "Paper A: A Study",
    "https://arxiv.org/abs/2403.00001",
    datetime.date(2024, 3, 5),
    "Ada Lovelace, et al.",
    ("transformers", "multivariate"),
    (
        Link("Official Code - A", "https://example.com/code-a"),
        Link("Project Page", "https://example.com/a-page"),
    ),
)
PAPER_B = Paper(
    "Paper B",
    "https://example.com/b",
    datetime.date(2024, 3, 5),
    "Alan Turing, et al.",
    ("transformers",),
)
PAPER_C = Paper(
    "Paper C",
    "https://example.com/c",
    datetime.date(2023, 12, 31),
    "Grace Hopper, et al.",
    ("foundation-models", "llm", "survey"),
    venue="ICLR 2024",
)
PAPERS = [PAPER_A, PAPER_B, PAPER_C]

VALID_DATA = DATA_HEADER + """
- title: "Paper A: A Study"
  url: "https://arxiv.org/abs/2403.00001"
  date: 2024-03-05
  authors: "Ada Lovelace, et al."
  topics: [transformers, multivariate]
  links:
    - label: "Official Code - A"
      url: "https://example.com/code-a"
    - label: "Project Page"
      url: "https://example.com/a-page"

- title: "Paper B"
  url: "https://example.com/b"
  date: 2024-03-05
  authors: "Alan Turing, et al."
  topics: [transformers]

- title: "Paper C"
  url: "https://example.com/c"
  date: 2023-12-31
  authors: "Grace Hopper, et al."
  venue: "ICLR 2024"
  topics: [foundation-models, llm, survey]
"""

README_TEMPLATE = f"""# Example

## Table of Contents

- [Papers](#Papers)
  - [1999](#1999)
- [Blogs](#Blogs)

## Papers

{PAPERS_START}
stale
{PAPERS_END}

## Blogs

- [Not a paper](https://example.com/blog)
"""

EXPECTED_README = f"""# Example

## Table of Contents

- [Papers](#Papers)
  - [2024](#2024)
  - [2023](#2023)
- [Blogs](#Blogs)

## Papers

{PAPERS_START}
<!-- Generated from data/papers.yaml by scripts/build_readme.py. Do not edit this section by hand. -->
**Paper count:** **3**

| Year | Papers |
| --- | ---: |
| 2024 | 2 |
| 2023 | 1 |
| **Total** | **3** |

**Papers by topic**, on the website: [Foundation models]({SITE_URL}?topic=foundation-models) (1) · [Large language models]({SITE_URL}?topic=llm) (1) · [Transformers]({SITE_URL}?topic=transformers) (2) · [Cross-variable modeling]({SITE_URL}?topic=multivariate) (1) · [Surveys and position papers]({SITE_URL}?topic=survey) (1)

### 2024

- [Paper A: A Study](https://arxiv.org/abs/2403.00001)

  - 05 Mar 2024, Ada Lovelace, et al.

  - [[Official Code - A](https://example.com/code-a)] [[Project Page](https://example.com/a-page)]

- [Paper B](https://example.com/b)

  - 05 Mar 2024, Alan Turing, et al.

### 2023

- [Paper C](https://example.com/c) `ICLR 2024`

  - 31 Dec 2023, Grace Hopper, et al.

{PAPERS_END}

## Blogs

- [Not a paper](https://example.com/blog)
"""


class LoadPapersTests(unittest.TestCase):
    def assert_data_error(self, data: str, *expected: str) -> None:
        with self.assertRaises(DataError) as context:
            load_papers(data)

        self.assertEqual(len(context.exception.messages), len(expected), context.exception.messages)
        for message, fragment in zip(context.exception.messages, expected):
            self.assertIn(fragment, message)

    def test_loads_valid_data(self) -> None:
        self.assertEqual(load_papers(VALID_DATA), PAPERS)

    def test_accepts_unquoted_values_and_quoted_date(self) -> None:
        data = """
- title: Plain title
  url: https://example.com/p
  date: "2024-01-02"
  authors: Someone
  topics:
    - "survey"
    - llm
"""
        self.assertEqual(
            load_papers(data),
            [
                Paper(
                    "Plain title",
                    "https://example.com/p",
                    datetime.date(2024, 1, 2),
                    "Someone",
                    ("llm", "survey"),
                )
            ],
        )

    def test_rejects_file_that_is_not_a_list(self) -> None:
        self.assert_data_error("title: x\n", "must contain a list of papers")
        self.assert_data_error("", "must contain a list of papers")

    def test_rejects_invalid_yaml(self) -> None:
        self.assert_data_error('- title: "unterminated\n', "invalid YAML")

    def test_rejects_missing_key_with_line_number(self) -> None:
        data = VALID_DATA.replace('  authors: "Alan Turing, et al."\n', "")
        line = data.split("\n").index('- title: "Paper B"') + 1

        self.assert_data_error(data, f"line {line}: paper has no `authors`")

    def test_rejects_unknown_and_repeated_keys(self) -> None:
        data = VALID_DATA.replace(
            '  authors: "Alan Turing, et al."\n',
            '  authors: "Alan Turing, et al."\n  author: "x"\n  url: "https://example.com/b2"\n',
        )

        self.assert_data_error(data, "unknown key `author`", "has `url` more than once")

    def test_rejects_impossible_date(self) -> None:
        self.assert_data_error(VALID_DATA.replace("2023-12-31", "2023-02-31"), "invalid value")

    def test_rejects_malformed_date(self) -> None:
        self.assert_data_error(
            VALID_DATA.replace("2023-12-31", "31 Dec 2023"), "`date` must be a date written as"
        )

    def test_rejects_url_without_scheme(self) -> None:
        self.assert_data_error(
            VALID_DATA.replace('"https://example.com/c"', '"example.com/c"'),
            "`url` must be an http(s) URL",
        )

    def test_rejects_multiline_title(self) -> None:
        self.assert_data_error(
            VALID_DATA.replace('"Paper C"', '"Paper\\nC"'), "`title` must be a single line"
        )

    def test_rejects_venue_without_year(self) -> None:
        self.assert_data_error(
            VALID_DATA.replace('"ICLR 2024"', '"ICLR"'), "`venue` must name the venue and its year"
        )

    def test_rejects_venue_with_backtick(self) -> None:
        self.assert_data_error(
            VALID_DATA.replace('"ICLR 2024"', '"`ICLR 2024`"'), "`venue` must name the venue"
        )

    def test_rejects_date_after_the_venue_year(self) -> None:
        self.assert_data_error(
            VALID_DATA.replace("date: 2023-12-31", "date: 2025-01-01"),
            "`date` is in 2025, after the venue `ICLR 2024`",
        )

    def test_accepts_date_in_the_venue_year(self) -> None:
        papers = load_papers(VALID_DATA.replace("date: 2023-12-31", "date: 2024-12-31"))

        self.assertEqual(papers[2].date, datetime.date(2024, 12, 31))

    def test_accepts_venue_with_text_after_year(self) -> None:
        papers = load_papers(VALID_DATA.replace('"ICLR 2024"', '"NeurIPS 2023 Workshop"'))

        self.assertEqual(papers[2].venue, "NeurIPS 2023 Workshop")

    def test_rejects_topics_that_are_not_a_list_of_one_to_three(self) -> None:
        self.assertEqual(MAX_TOPICS, 3)
        for topics in ("transformers", "[]", "[llm, survey, finance, gnn]", "[llm, llm]"):
            with self.subTest(topics=topics):
                self.assert_data_error(
                    VALID_DATA.replace("  topics: [transformers]\n", f"  topics: {topics}\n"),
                    "`topics` must be a list of one to 3 different topics",
                )

    def test_rejects_unknown_topic_and_lists_the_choices(self) -> None:
        data = VALID_DATA.replace("  topics: [transformers]\n", "  topics: [transformers, LLM, 7]\n")

        with self.assertRaises(DataError) as context:
            load_papers(data)

        (message,) = context.exception.messages
        self.assertIn("`topics` has `LLM`, `7`, but a topic must be one of", message)
        for topic in TOPICS:
            self.assertIn(f"`{topic}`", message)

    def test_topics_are_stored_in_the_order_of_the_topic_list(self) -> None:
        data = VALID_DATA.replace(
            "  topics: [foundation-models, llm, survey]\n", "  topics: [survey, foundation-models, llm]\n"
        )

        self.assertEqual(load_papers(data), PAPERS)

    def test_topic_keys_and_labels_are_distinct(self) -> None:
        pairs = [pair for _, topics in TOPIC_GROUPS for pair in topics]

        self.assertEqual(len(TOPICS), len(pairs))
        self.assertEqual(len(set(TOPICS.values())), len(pairs))
        for key in TOPICS:
            self.assertRegex(key, r"^[a-z]+(-[a-z]+)*$")

    def test_contributing_guide_describes_every_topic(self) -> None:
        guide = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
        rows = re.findall(r"^\| `([a-z-]+)` \| ([^|]+) \| [^|]+ \|$", guide, flags=re.MULTILINE)

        self.assertEqual(rows, list(TOPICS.items()))

    def test_rejects_empty_links(self) -> None:
        data = VALID_DATA.replace(
            '  authors: "Alan Turing, et al."\n', '  authors: "Alan Turing, et al."\n  links: []\n'
        )

        self.assert_data_error(data, "`links` must be a non-empty list")

    def test_rejects_link_without_url(self) -> None:
        data = VALID_DATA.replace('      url: "https://example.com/a-page"\n', "")

        self.assert_data_error(data, "link has no `url`")

    def test_rejects_duplicate_title(self) -> None:
        data = VALID_DATA.replace('"Paper C"', '"paper  b"')
        first = data.split("\n").index('- title: "Paper B"') + 1

        self.assert_data_error(data, f"`title` repeats the paper at line {first}")

    def test_rejects_duplicate_link_in_another_form(self) -> None:
        data = VALID_DATA.replace('"https://example.com/c"', '"http://www.arxiv.org/pdf/2403.00001v2"')

        self.assert_data_error(data, "`url` repeats the paper at line")

    def test_reports_every_problem(self) -> None:
        data = VALID_DATA.replace('"https://example.com/b"', '"b"').replace("2023-12-31", "soon")

        self.assert_data_error(data, "`url` must be", "`date` must be")


class DumpPapersTests(unittest.TestCase):
    def test_dump_matches_canonical_layout(self) -> None:
        self.assertEqual(dump_papers(PAPERS), VALID_DATA)

    def test_dump_round_trips_awkward_text(self) -> None:
        papers = [
            Paper(
                'Quotes "inside", a colon: a backslash \\ and a # hash',
                "https://example.com/?q=a&b=c#fragment",
                datetime.date(2024, 1, 1),
                "Joni-Kristian Kämäräinen",
                ("training",),
                (Link("Code: 'unofficial'", "https://example.com/x"),),
                "KDD '24: Research Track 2024",
            )
        ]

        self.assertEqual(load_papers(dump_papers(papers)), papers)

    def test_sort_is_newest_first_and_stable(self) -> None:
        self.assertEqual(sort_papers([PAPER_C, PAPER_B, PAPER_A]), [PAPER_B, PAPER_A, PAPER_C])

    def test_link_key_ignores_arxiv_version_and_format(self) -> None:
        self.assertEqual(
            link_key("https://www.arxiv.org/pdf/2403.00131v2"),
            link_key("https://arxiv.org/abs/2403.00131"),
        )
        self.assertNotEqual(
            link_key("https://arxiv.org/abs/2403.00131"),
            link_key("https://arxiv.org/abs/2403.00132"),
        )


class ReadmeTests(unittest.TestCase):
    def test_update_readme_rebuilds_papers_and_year_links(self) -> None:
        self.assertEqual(update_readme(README_TEMPLATE, PAPERS), EXPECTED_README)

    def test_update_readme_is_idempotent(self) -> None:
        self.assertEqual(update_readme(EXPECTED_README, PAPERS), EXPECTED_README)

    def test_render_orders_unsorted_input(self) -> None:
        self.assertEqual(render_papers([PAPER_C, PAPER_A, PAPER_B]), render_papers(PAPERS))

    def test_update_readme_requires_markers(self) -> None:
        with self.assertRaisesRegex(ValueError, "exactly one"):
            update_readme(README_TEMPLATE.replace(PAPERS_END, ""), PAPERS)

    def test_update_readme_requires_papers_line_in_contents(self) -> None:
        with self.assertRaisesRegex(ValueError, "table of contents"):
            update_readme(README_TEMPLATE.replace("- [Papers](#Papers)\n", ""), PAPERS)

    def test_lint_accepts_generated_readme(self) -> None:
        self.assertEqual(lint_readme(EXPECTED_README), [])

    def test_lint_reports_formatting_problems(self) -> None:
        readme = (
            EXPECTED_README.replace("# Example\n", "# Example \n\n")
            .replace("- [Not a paper]", "* [Not\ta paper]")
            .rstrip("\n")
        )
        errors = lint_readme(readme)

        self.assertEqual(len(errors), 5, errors)
        for fragment in (
            "exactly one newline",
            "line 1: trailing whitespace",
            "line 3: more than one consecutive blank line",
            "tab character",
            "use `-` instead of `*`",
        ):
            self.assertTrue(any(fragment in error for error in errors), (fragment, errors))


class BuildTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data_path = Path(directory.name) / "papers.yaml"
        self.readme_path = Path(directory.name) / "README.md"

    def write(self, data: str, readme: str) -> None:
        self.data_path.write_text(data, encoding="utf-8")
        self.readme_path.write_text(readme, encoding="utf-8")

    def run_build(self, check: bool) -> int:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return build(self.data_path, self.readme_path, check)

    def test_check_passes_when_up_to_date(self) -> None:
        self.write(VALID_DATA, EXPECTED_README)

        self.assertEqual(self.run_build(check=True), 0)

    def test_check_fails_without_writing_when_readme_is_stale(self) -> None:
        self.write(VALID_DATA, README_TEMPLATE)

        self.assertEqual(self.run_build(check=True), 1)
        self.assertEqual(self.readme_path.read_text(encoding="utf-8"), README_TEMPLATE)

    def test_check_fails_when_data_is_unsorted(self) -> None:
        self.write(dump_papers([PAPER_C, PAPER_A, PAPER_B]), EXPECTED_README)

        self.assertEqual(self.run_build(check=True), 1)

    def test_build_sorts_data_and_writes_readme(self) -> None:
        self.write(dump_papers([PAPER_C, PAPER_A, PAPER_B]), README_TEMPLATE)

        self.assertEqual(self.run_build(check=False), 0)
        self.assertEqual(self.data_path.read_text(encoding="utf-8"), VALID_DATA)
        self.assertEqual(self.readme_path.read_text(encoding="utf-8"), EXPECTED_README)
        self.assertEqual(self.run_build(check=True), 0)

    def test_build_writes_nothing_when_data_is_invalid(self) -> None:
        invalid = VALID_DATA.replace("2023-12-31", "soon")
        self.write(invalid, README_TEMPLATE)

        self.assertEqual(self.run_build(check=False), 1)
        self.assertEqual(self.data_path.read_text(encoding="utf-8"), invalid)
        self.assertEqual(self.readme_path.read_text(encoding="utf-8"), README_TEMPLATE)

    def test_build_fails_on_readme_formatting_problem(self) -> None:
        self.write(VALID_DATA, EXPECTED_README.replace("- [Not a paper]", "* [Not a paper]"))

        self.assertEqual(self.run_build(check=True), 1)


def venue_paper(number: int, venue: str | None, day: int = 1) -> Paper:
    return Paper(
        f"Paper {number}",
        f"https://example.com/{number}",
        datetime.date(2024, 1, day),
        "Ada Lovelace, et al.",
        ("transformers",),
        venue=venue,
    )


class VenueTest(unittest.TestCase):
    def setUp(self) -> None:
        self.big = [venue_paper(number, "Big 2024", day=number) for number in range(1, MIN_ROUNDUP_PAPERS)]
        self.workshop = venue_paper(10, "Big 2024 Workshop", day=20)
        self.old = venue_paper(11, "Big 2023")
        self.small = [venue_paper(12, "Small 2024"), venue_paper(13, "Small 2025")]
        self.papers = [*self.big, self.workshop, self.old, *self.small, venue_paper(14, None)]

    def test_venue_name_drops_year_and_track(self) -> None:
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

    def test_venue_name_keeps_venue_without_a_name_before_the_year(self) -> None:
        self.assertEqual(venue_name("2025 Symposium"), "2025 Symposium")
        self.assertEqual(venue_name("Symposium"), "Symposium")

    def test_counts_papers_of_each_venue_largest_first(self) -> None:
        self.assertEqual(list(venue_counts(self.papers).items()), [("Big", MIN_ROUNDUP_PAPERS + 1), ("Small", 2)])

    def test_equal_counts_are_ordered_by_name(self) -> None:
        papers = [venue_paper(1, "b 2024"), venue_paper(2, "A 2024"), venue_paper(3, "C 2024")]

        self.assertEqual(list(venue_counts(papers)), ["A", "b", "C"])

    def test_roundup_needs_enough_papers_in_one_year(self) -> None:
        roundups = venue_roundups(self.papers)

        self.assertEqual(list(roundups), ["Big"])
        (roundup,) = roundups["Big"]
        self.assertEqual((roundup.name, roundup.year, roundup.label), ("Big", 2024, "Big 2024"))
        self.assertEqual(len(roundup.papers), MIN_ROUNDUP_PAPERS)

    def test_roundup_includes_other_tracks_and_is_newest_first(self) -> None:
        (roundup,) = venue_roundups(self.papers)["Big"]

        self.assertEqual(roundup.papers, (self.workshop, *reversed(self.big)))

    def test_one_paper_fewer_gives_no_roundup(self) -> None:
        self.assertEqual(venue_roundups(self.papers[1:]), {})

    def test_roundups_of_a_venue_are_newest_year_first(self) -> None:
        papers = [
            venue_paper(number, f"Big {year}")
            for year in (2023, 2025, 2024)
            for number in range(year * 10, year * 10 + MIN_ROUNDUP_PAPERS)
        ]

        self.assertEqual([roundup.year for roundup in venue_roundups(papers)["Big"]], [2025, 2024, 2023])

    def test_roundup_path_is_lower_case_with_hyphens(self) -> None:
        cases = {
            "NeurIPS 2024": "neurips-2024.html",
            "ACM Computing Surveys 2021": "acm-computing-surveys-2021.html",
            "Machine Learning: Science and Technology 2025": "machine-learning-science-and-technology-2025.html",
        }
        for venue, expected in cases.items():
            with self.subTest(venue=venue):
                papers = [venue_paper(number, venue) for number in range(MIN_ROUNDUP_PAPERS)]
                ((roundup,),) = venue_roundups(papers).values()
                self.assertEqual(roundup.path, VENUES_PATH + expected)

    def test_readme_lists_the_roundups_of_each_venue(self) -> None:
        more = [venue_paper(number, "Big 2025") for number in range(20, 20 + MIN_ROUNDUP_PAPERS)]
        block = render_papers([*self.papers, *more])

        self.assertIn(f"[venue page]({SITE_URL}{VENUES_PATH})", block)
        self.assertIn(
            "\n| Venue | Papers | By year |\n| --- | ---: | --- |\n"
            f"| Big | {2 * MIN_ROUNDUP_PAPERS + 1} | "
            f"[2025]({SITE_URL}{VENUES_PATH}big-2025.html) ({MIN_ROUNDUP_PAPERS}) · "
            f"[2024]({SITE_URL}{VENUES_PATH}big-2024.html) ({MIN_ROUNDUP_PAPERS}) |\n\n### 2024",
            block,
        )
        self.assertNotIn("| Small |", block)

    def test_readme_has_no_venue_table_without_roundups(self) -> None:
        self.assertNotIn("Papers by venue", render_papers(PAPERS))

    def test_roundups_of_the_list_have_distinct_paths(self) -> None:
        papers = load_papers(DEFAULT_DATA.read_text(encoding="utf-8"))
        paths = [roundup.path for roundups in venue_roundups(papers).values() for roundup in roundups]

        self.assertTrue(paths)
        self.assertEqual(len(set(paths)), len(paths))


if __name__ == "__main__":
    unittest.main()
