import datetime
import re
import unittest
from string import Template
from urllib.parse import unquote

from scripts.build_readme import (
    DEFAULT_DATA,
    MIN_ROUNDUP_PAPERS,
    SITE_URL,
    TOPICS,
    VENUES_PATH,
    Link,
    Paper,
    load_papers,
    venue_counts,
    venue_roundups,
)
from scripts.build_site import DEFAULT_SITE, TEMPLATES_DIR, VENUES_TEMPLATE
from scripts.venue_pages import (
    CODE_LABEL_RE,
    format_day,
    has_code,
    papers_by_first_topic,
    render_index,
    render_roundup,
    venue_pages,
)


TEMPLATE_TEXT = (DEFAULT_SITE / TEMPLATES_DIR / VENUES_TEMPLATE).read_text(encoding="utf-8")
INDEX = f"{VENUES_PATH}index.html"


def paper(number, venue, topics=("transformers",), links=(), day=1):
    return Paper(
        f"Paper {number}",
        f"https://example.com/{number}",
        datetime.date(2024, 3, day),
        "Ada Lovelace, et al.",
        topics,
        links,
        venue,
    )


CODE = (Link("Official Code - X", "https://example.com/code?a=1&b=2"),)
SURVEY = paper(1, "Big 2024", ("survey",), day=9)
MODEL = paper(2, "Big 2024", ("foundation-models", "probabilistic", "benchmark"), CODE, day=8)
PAGE = (Link("Project Page", "https://example.com/page"),)
WORKSHOP = paper(3, "Big 2024 Workshop", ("foundation-models",), PAGE, day=7)
ESCAPED = Paper(
    'Paper <b> & "Quotes"',
    "https://example.com/4?a=1&b=2",
    datetime.date(2024, 3, 6),
    "O'Neil & Co, et al.",
    ("transformers",),
    CODE,
    "Big 2024",
)
PLAIN = paper(5, "Big 2024", ("transformers",), day=5)
BIG_2024 = [SURVEY, MODEL, WORKSHOP, ESCAPED, PLAIN]
BIG_2023 = [paper(number, "Big 2023") for number in range(10, 10 + MIN_ROUNDUP_PAPERS)]
OTHERS = [
    paper(20, "Big 2022"),
    paper(21, "ACM Computing Surveys 2021"),
    paper(22, "ACM Computing Surveys 2022"),
    paper(23, "R&D 2024"),
    paper(24, None),
]
PAPERS = [*BIG_2024, *BIG_2023, *OTHERS]


class HelpersTest(unittest.TestCase):
    def test_format_day_has_no_leading_zero(self):
        self.assertEqual(format_day(datetime.date(2024, 3, 5)), "5 Mar 2024")
        self.assertEqual(format_day(datetime.date(2026, 11, 23)), "23 Nov 2026")

    def test_has_code_counts_the_links_the_paper_search_counts(self):
        self.assertTrue(has_code(MODEL))
        self.assertFalse(has_code(WORKSHOP))
        self.assertFalse(has_code(PLAIN))
        script = (DEFAULT_SITE / "app.js").read_text(encoding="utf-8")
        self.assertIn(f"const CODE_LABEL = /{CODE_LABEL_RE.pattern}/i;", script)

    def test_groups_papers_by_first_topic_in_the_order_of_the_topic_list(self):
        groups = papers_by_first_topic(BIG_2024)

        self.assertEqual(list(groups), ["foundation-models", "transformers", "survey"])
        self.assertEqual(groups["foundation-models"], [MODEL, WORKSHOP])
        self.assertEqual(sum(len(members) for members in groups.values()), len(BIG_2024))


class RoundupPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = venue_pages(TEMPLATE_TEXT, PAPERS)
        cls.page = cls.pages[f"{VENUES_PATH}big-2024.html"]

    def test_there_is_an_index_and_a_page_for_each_roundup(self):
        self.assertEqual(
            list(self.pages), [INDEX, f"{VENUES_PATH}big-2024.html", f"{VENUES_PATH}big-2023.html"]
        )

    def test_head_names_the_roundup(self):
        url = f"{SITE_URL}{VENUES_PATH}big-2024.html"
        self.assertIn(
            "<title>Time series papers from Big 2024 | Time Series Forecasting and Deep Learning</title>",
            self.page,
        )
        self.assertIn("<h1>Time series papers from Big 2024</h1>", self.page)
        self.assertIn('content="5 time series papers from Big 2024, grouped by topic,', self.page)
        self.assertIn(f'<link rel="canonical" href="{url}">', self.page)
        self.assertIn(f'<meta property="og:url" content="{url}">', self.page)

    def test_stats_count_papers_code_and_topics(self):
        stats = re.findall(r"<li><strong>(\d+)</strong> ([^<]+)</li>", self.page)

        self.assertEqual(stats, [("5", "papers"), ("2", "with code"), ("3", "topics")])

    def test_papers_are_under_their_first_topic_newest_first(self):
        headings = re.findall(
            r'<section class="group" id="([^"]+)">\s*<h2>([^<]+) <span>([^<]+)</span>', self.page
        )
        self.assertEqual(
            headings,
            [
                ("foundation-models", "Foundation models", "2 papers"),
                ("transformers", "Transformers", "2 papers"),
                ("survey", "Surveys and position papers", "1 paper"),
            ],
        )
        titles = re.findall(r'<h3 class="paper-title"><a href="[^"]+">([^<]+)</a>', self.page)
        self.assertEqual(
            titles, ["Paper 2", "Paper 3", "Paper &lt;b&gt; &amp; &quot;Quotes&quot;", "Paper 5", "Paper 1"]
        )

    def test_topic_links_jump_to_the_groups(self):
        nav = re.search(r'<nav class="chips" aria-label="Topics on this page">.*?</nav>', self.page, re.DOTALL)

        self.assertEqual(
            re.findall(r'href="#([^"]+)">([^<]+) <span>(\d+)</span>', nav.group()),
            [
                ("foundation-models", "Foundation models", "2"),
                ("transformers", "Transformers", "2"),
                ("survey", "Surveys and position papers", "1"),
            ],
        )

    def test_page_with_one_topic_has_no_topic_links(self):
        page = self.pages[f"{VENUES_PATH}big-2023.html"]

        self.assertNotIn("Topics on this page", page)
        self.assertIn(f"<h2>Transformers <span>{MIN_ROUNDUP_PAPERS} papers</span></h2>", page)

    def test_other_topics_of_a_paper_link_to_the_paper_search(self):
        self.assertEqual(
            re.findall(r'<a class="topic" href="([^"]+)">([^<]+)</a>', self.page),
            [
                ("../?topic=probabilistic", "Probabilistic forecasting"),
                ("../?topic=benchmark", "Benchmarks and datasets"),
            ],
        )

    def test_only_a_paper_outside_the_main_track_shows_its_venue(self):
        self.assertEqual(re.findall(r'<span class="venue">([^<]+)</span>', self.page), ["Big 2024 Workshop"])

    def test_text_and_links_are_escaped(self):
        title = "Paper &lt;b&gt; &amp; &quot;Quotes&quot;"
        self.assertIn(f'<a href="https://example.com/4?a=1&amp;b=2">{title}</a>', self.page)
        self.assertIn("<span>O&#x27;Neil &amp; Co, et al.</span>", self.page)
        self.assertIn('<a href="https://example.com/code?a=1&amp;b=2">Official Code - X</a>', self.page)
        self.assertNotIn("<b>", self.page)

    def test_year_links_mark_the_year_of_the_page(self):
        nav = re.search(r'<nav class="chips" aria-label="Big by year">.*?</nav>', self.page, re.DOTALL).group()

        self.assertEqual(
            re.findall(r'<a class="chip" href="([^"]+)"( aria-current="page")?>(\d+)</a>', nav),
            [("big-2024.html", ' aria-current="page"', "2024"), ("big-2023.html", "", "2023")],
        )
        self.assertIn('<a href="./">All venues</a>', nav)

    def test_header_links_to_the_venue_in_the_paper_search(self):
        self.assertIn('<a class="button" href="../?venue=Big">Big papers from every year</a>', self.page)
        self.assertIn('<a href="./" aria-current="true">Venues</a>', self.page)


class IndexPageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = venue_pages(TEMPLATE_TEXT, PAPERS)[INDEX]

    def test_stats_count_papers_venues_and_roundups(self):
        stats = re.findall(r"<li><strong>(\d+)</strong> ([^<]+)</li>", self.page)

        self.assertEqual(
            stats, [(str(len(PAPERS) - 1), "papers with a venue"), ("3", "venues"), ("2", "roundups")]
        )

    def test_venue_with_roundups_links_to_each_of_them(self):
        self.assertIn(f"<h2>Big</h2>\n      <p>{2 * MIN_ROUNDUP_PAPERS + 1} papers in the list. ", self.page)
        self.assertIn('<a href="../?venue=Big">Search them all</a>', self.page)
        self.assertEqual(
            re.findall(r'<a class="chip" href="([^"]+)">(\d+) <span>([^<]+)</span></a>', self.page),
            [("big-2024.html", "2024", "5 papers"), ("big-2023.html", "2023", f"{MIN_ROUNDUP_PAPERS} papers")],
        )

    def test_other_venues_link_to_the_paper_search(self):
        self.assertIn("<h2>Other venues</h2>", self.page)
        self.assertEqual(
            re.findall(r'<li><a href="([^"]+)">([^<]+)</a> (\d+)</li>', self.page),
            [
                ("../?venue=ACM%20Computing%20Surveys", "ACM Computing Surveys", "2"),
                ("../?venue=R%26D", "R&amp;D", "1"),
            ],
        )
        self.assertIn('<a href="./" aria-current="page">Venues</a>', self.page)

    def test_index_without_roundups_lists_the_venues(self):
        page = render_index(Template(TEMPLATE_TEXT), OTHERS)

        self.assertIn("<h2>Venues</h2>", page)
        self.assertNotIn('class="chip"', page)
        self.assertIn("<li><strong>0</strong> roundups</li>", page)

    def test_index_without_venues_has_no_sections(self):
        page = render_index(Template(TEMPLATE_TEXT), [paper(1, None)])

        self.assertNotIn("<h2>", page)


class ListPagesTest(unittest.TestCase):
    """The venue pages of the real list."""

    @classmethod
    def setUpClass(cls):
        cls.papers = load_papers(DEFAULT_DATA.read_text(encoding="utf-8"))
        cls.pages = venue_pages(TEMPLATE_TEXT, cls.papers)

    def test_every_placeholder_is_filled(self):
        for name, page in self.pages.items():
            with self.subTest(page=name):
                self.assertNotRegex(page, r"\$[a-z]")

    def test_every_paper_of_a_roundup_is_on_its_page_once(self):
        for roundups in venue_roundups(self.papers).values():
            for roundup in roundups:
                with self.subTest(roundup=roundup.label):
                    page = render_roundup(Template(TEMPLATE_TEXT), roundup, roundups)
                    self.assertEqual(page.count('<li class="paper">'), len(roundup.papers))
                    self.assertGreaterEqual(len(roundup.papers), MIN_ROUNDUP_PAPERS)

    def test_links_within_the_site_lead_somewhere(self):
        venues = set(venue_counts(self.papers))
        files = {name.removeprefix(VENUES_PATH) for name in self.pages}
        for name, page in self.pages.items():
            ids = set(re.findall(r' id="([^"]+)"', page))
            for link in set(re.findall(r'href="([^":]+)"', page)):
                with self.subTest(page=name, link=link):
                    if link.startswith("#"):
                        self.assertIn(link[1:], ids)
                    elif link.startswith("../?topic="):
                        self.assertIn(link.removeprefix("../?topic="), TOPICS)
                    elif link.startswith("../?venue="):
                        self.assertIn(unquote(link.removeprefix("../?venue=")), venues)
                    elif link.startswith("../"):
                        target = link.removeprefix("../") or "index.html"
                        self.assertTrue(target == "papers.json" or (DEFAULT_SITE / target).is_file(), link)
                    else:
                        self.assertIn("index.html" if link == "./" else link, files)


if __name__ == "__main__":
    unittest.main()
