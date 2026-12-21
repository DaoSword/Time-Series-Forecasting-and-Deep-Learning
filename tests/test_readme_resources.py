import re
import unittest

from scripts.build_readme import DEFAULT_README


SECTIONS = ("Benchmarks", "Datasets")
ENTRY_RE = re.compile(r"^- \[(?P<name>[^\]]+)\]\((?P<url>https://[^)\s]+)\)$")
# A description starts with the name in backticks and ends with a full stop
# or with the links that follow it.
DESCRIPTION_RE = re.compile(r"^  - `(?P<name>[^`]+)` \S.*[.)]$")


def section_text(readme: str, heading: str) -> str:
    match = re.search(rf"^## {heading}\n(.*?)^## ", readme, re.MULTILINE | re.DOTALL)
    if match is None:
        raise AssertionError(f"README has no {heading} section")
    return match.group(1)


def groups(section: str) -> dict[str, list[str]]:
    """The lines of a section under each of its `###` headings, or under "" before the first one."""
    found: dict[str, list[str]] = {"": []}
    current = ""
    for line in section.split("\n"):
        if line.startswith("### "):
            current = line[4:]
            found[current] = []
        else:
            found[current].append(line)
    return found


class ResourceSectionsTest(unittest.TestCase):
    """Benchmarks and Datasets are written by hand, so check the form of their entries."""

    @classmethod
    def setUpClass(cls) -> None:
        readme = DEFAULT_README.read_text(encoding="utf-8")
        cls.sections = {heading: section_text(readme, heading) for heading in SECTIONS}

    def entries(self, lines: list[str]) -> list[tuple[str, str, list[str]]]:
        """Each entry as its name, its link and the lines that follow it up to the next entry."""
        found: list[tuple[str, str, list[str]]] = []
        for line in lines:
            if line.startswith("- "):
                match = ENTRY_RE.match(line)
                self.assertIsNotNone(match, f"not a linked name: {line}")
                found.append((match["name"], match["url"], []))
            elif found:
                found[-1][2].append(line)
        return found

    def test_every_entry_has_a_description_that_starts_with_its_name(self) -> None:
        for heading, section in self.sections.items():
            for name, _, rest in self.entries(section.split("\n")):
                with self.subTest(section=heading, entry=name):
                    self.assertGreaterEqual(len(rest), 2)
                    self.assertEqual(rest[0], "")
                    match = DESCRIPTION_RE.match(rest[1])
                    self.assertIsNotNone(match, f"not a description: {rest[1]}")
                    self.assertEqual(match["name"], name)

    def test_entries_are_in_alphabetical_order_within_each_group(self) -> None:
        for heading, section in self.sections.items():
            for group, lines in groups(section).items():
                with self.subTest(section=heading, group=group):
                    names = [name for name, _, _ in self.entries(lines)]
                    self.assertEqual(names, sorted(names, key=str.casefold))

    def test_groups_of_a_section_are_not_empty(self) -> None:
        for heading, section in self.sections.items():
            for group, lines in groups(section).items():
                if group:
                    with self.subTest(section=heading, group=group):
                        self.assertTrue(self.entries(lines))

    def test_no_link_is_listed_twice(self) -> None:
        urls = [
            url.rstrip("/").lower()
            for section in self.sections.values()
            for _, url, _ in self.entries(section.split("\n"))
        ]

        self.assertEqual(sorted(urls), sorted(set(urls)))


if __name__ == "__main__":
    unittest.main()
