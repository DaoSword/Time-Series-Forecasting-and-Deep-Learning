import unittest

from scripts.check_readme_format import check_readme, link_key


VALID_README = """# Example

## Papers

**Paper count:** **3**

### 2024

- [Paper A](https://example.com/a)

  - 05 Mar 2024, Ada Lovelace, et al.

  - [[Official Code - A](https://example.com/code-a)] [[Project Page](https://example.com/a-page)]

- [Paper B](https://example.com/b)

  - 05 Mar 2024, Alan Turing, et al.

### 2023

- [Paper C](https://example.com/c)

  - 31 Dec 2023, Grace Hopper, et al.

## Blogs

- [Not a paper](https://example.com/blog)
"""


class ReadmeFormatTests(unittest.TestCase):
    def assert_single_error(self, readme: str, line: int, message: str) -> None:
        errors = check_readme(readme)

        self.assertEqual(len(errors), 1, errors)
        self.assertTrue(errors[0].startswith(f"line {line}: "), errors)
        self.assertIn(message, errors[0])

    def test_accepts_valid_readme(self) -> None:
        self.assertEqual(check_readme(VALID_README), [])

    def test_rejects_star_list_marker(self) -> None:
        readme = VALID_README.replace("- [Not a paper]", "* [Not a paper]")

        self.assert_single_error(readme, 27, "use `-` instead of `*`")

    def test_rejects_trailing_whitespace(self) -> None:
        readme = VALID_README.replace("# Example\n", "# Example \n")

        self.assert_single_error(readme, 1, "trailing whitespace")

    def test_rejects_consecutive_blank_lines(self) -> None:
        readme = VALID_README.replace("# Example\n\n", "# Example\n\n\n")

        self.assert_single_error(readme, 3, "consecutive blank line")

    def test_rejects_missing_final_newline(self) -> None:
        self.assert_single_error(VALID_README.rstrip("\n"), 27, "exactly one newline")

    def test_rejects_title_without_link(self) -> None:
        readme = VALID_README.replace("- [Paper A](https://example.com/a)", "- Paper A")

        self.assert_single_error(readme, 9, "malformed paper title")

    def test_rejects_unpadded_day(self) -> None:
        readme = VALID_README.replace("05 Mar 2024, Ada", "5 Mar 2024, Ada")

        self.assert_single_error(readme, 11, "malformed date line")

    def test_rejects_impossible_date(self) -> None:
        readme = VALID_README.replace("31 Dec 2023", "31 Feb 2023")

        self.assert_single_error(readme, 23, "not a valid date")

    def test_rejects_entry_without_date(self) -> None:
        readme = VALID_README.replace("  - 05 Mar 2024, Alan Turing, et al.\n\n", "")

        self.assert_single_error(readme, 15, "no date line")

    def test_rejects_date_outside_year_section(self) -> None:
        readme = VALID_README.replace("31 Dec 2023", "01 Jan 2024")

        self.assert_single_error(readme, 23, "is in 2024 but the entry is under 2023")

    def test_rejects_entries_out_of_order(self) -> None:
        readme = VALID_README.replace("05 Mar 2024, Alan", "06 Mar 2024, Alan")

        self.assert_single_error(readme, 17, "newest first")

    def test_rejects_year_headings_out_of_order(self) -> None:
        readme = VALID_README.replace("### 2023", "### 2025").replace(
            "31 Dec 2023", "31 Dec 2025"
        )

        self.assert_single_error(readme, 19, "year headings must be listed newest first")

    def test_rejects_malformed_links_line(self) -> None:
        readme = VALID_README.replace(
            "[[Official Code - A](https://example.com/code-a)]",
            "[[Official Code - A]](https://example.com/code-a)",
        )

        self.assert_single_error(readme, 13, "malformed links line")

    def test_rejects_extra_line_in_entry(self) -> None:
        readme = VALID_README.replace(
            "[[Project Page](https://example.com/a-page)]\n",
            "[[Project Page](https://example.com/a-page)]\n\n  - Accepted at a venue.\n",
        )

        self.assert_single_error(readme, 15, "unexpected line")

    def test_rejects_duplicate_paper_link(self) -> None:
        readme = VALID_README.replace(
            "[Paper C](https://example.com/c)", "[Paper C](http://www.example.com/a/)"
        )

        self.assert_single_error(readme, 21, "paper link is already listed at line 9")

    def test_rejects_duplicate_paper_title(self) -> None:
        readme = VALID_README.replace("[Paper C]", "[paper  a]")

        self.assert_single_error(readme, 21, "paper title is already listed at line 9")

    def test_link_key_ignores_arxiv_version_and_format(self) -> None:
        self.assertEqual(
            link_key("https://www.arxiv.org/pdf/2403.00131v2"),
            link_key("https://arxiv.org/abs/2403.00131"),
        )
        self.assertNotEqual(
            link_key("https://arxiv.org/abs/2403.00131"),
            link_key("https://arxiv.org/abs/2403.00132"),
        )

    def test_rejects_missing_blank_line_inside_entry(self) -> None:
        readme = VALID_README.replace(
            "- [Paper C](https://example.com/c)\n\n", "- [Paper C](https://example.com/c)\n"
        )

        self.assert_single_error(readme, 22, "add a blank line before this line")


if __name__ == "__main__":
    unittest.main()
