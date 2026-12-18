import re
import unittest

from scripts.build_readme import DEFAULT_DATA, DEFAULT_README, load_papers


SECTION_RE = re.compile(r"^## Start Here\n(.*?)^## ", re.MULTILINE | re.DOTALL)
ENTRY_RE = re.compile(r"^- \[(?P<title>.+)\]\((?P<url>https?://\S+)\)(?: `(?P<venue>[^`]+)`)?$", re.MULTILINE)


class StartHereTest(unittest.TestCase):
    """The Start Here section is written by hand, so check it against the paper data."""

    def setUp(self):
        readme = DEFAULT_README.read_text(encoding="utf-8")
        match = SECTION_RE.search(readme)
        self.assertIsNotNone(match, "README has no Start Here section")
        self.section = match.group(1)
        self.entries = [entry.groupdict() for entry in ENTRY_RE.finditer(self.section)]
        self.papers = {paper.url: paper for paper in load_papers(DEFAULT_DATA.read_text(encoding="utf-8"))}

    def test_every_list_item_is_a_paper_entry(self):
        items = [line for line in self.section.split("\n") if line.startswith("- ")]
        self.assertTrue(items)
        self.assertEqual(len(self.entries), len(items))

    def test_entries_match_the_paper_data(self):
        for entry in self.entries:
            with self.subTest(url=entry["url"]):
                self.assertIn(entry["url"], self.papers, "paper is not in data/papers.yaml")
                paper = self.papers[entry["url"]]
                self.assertEqual(entry["title"], paper.title)
                self.assertEqual(entry["venue"], paper.venue)

    def test_no_paper_is_listed_twice(self):
        urls = [entry["url"] for entry in self.entries]
        self.assertEqual(len(urls), len(set(urls)))


if __name__ == "__main__":
    unittest.main()
