import re
import unittest
from collections import Counter

from scripts.build_readme import DEFAULT_README


HEADING_RE = re.compile(r"^#{1,6} (.+)$", re.MULTILINE)
IN_PAGE_LINK_RE = re.compile(r"\]\(#([^)\s]+)\)")


def anchor(heading: str) -> str:
    """The anchor GitHub gives a heading: lower case, punctuation dropped, spaces to hyphens."""
    kept = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return kept.replace(" ", "-")


class ReadmeLinksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        readme = DEFAULT_README.read_text(encoding="utf-8")
        cls.anchors = Counter(anchor(heading) for heading in HEADING_RE.findall(readme))
        cls.links = IN_PAGE_LINK_RE.findall(readme)

    def test_headings_have_distinct_anchors(self) -> None:
        # GitHub adds -1 to the anchor of a repeated heading, so a link to it
        # lands on the first heading with that text.
        repeated = sorted(name for name, count in self.anchors.items() if count > 1)

        self.assertEqual(repeated, [])

    def test_in_page_links_point_to_a_heading(self) -> None:
        self.assertGreater(len(self.links), 20)
        broken = sorted({link for link in self.links if link.lower() not in self.anchors})

        self.assertEqual(broken, [])


if __name__ == "__main__":
    unittest.main()
