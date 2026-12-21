"""Render the venue pages of the website.

There is one index of the venues, and one roundup for each venue and year that
has enough papers in the list. Unlike the paper search, these pages are
complete HTML, so a search engine or a link preview can read them.
"""

from __future__ import annotations

import datetime
import html
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from string import Template
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_readme import (  # noqa: E402
    MIN_ROUNDUP_PAPERS,
    MONTHS,
    SITE_URL,
    TOPICS,
    VENUES_PATH,
    Paper,
    Roundup,
    venue_counts,
    venue_roundups,
)


SITE_NAME = "Time Series Forecasting and Deep Learning"
REPO_URL = "https://github.com/DaoSword/Time-Series-Forecasting-and-Deep-Learning"
SUGGEST_URL = f"{REPO_URL}/issues/new?template=suggest-paper.yml"
# The paper search counts the same links as code: CODE_LABEL in site/app.js.
CODE_LABEL_RE = re.compile(r"code|implementation", re.IGNORECASE)


def _text(value: object) -> str:
    return html.escape(str(value), quote=True)


def _count(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _file(roundup: Roundup) -> str:
    """The page of the roundup as a link from another venue page."""
    return roundup.path.removeprefix(VENUES_PATH)


def _search(name: str) -> str:
    """The paper search, showing one venue."""
    return f"../?venue={quote(name, safe='')}"


def _stat(number: int, label: str) -> str:
    return f"        <li><strong>{number}</strong> {label}</li>"


def _button(label: str, url: str) -> str:
    return f'        <a class="button" href="{_text(url)}">{_text(label)}</a>'


def has_code(paper: Paper) -> bool:
    return any(CODE_LABEL_RE.search(link.label) for link in paper.links)


def format_day(date: datetime.date) -> str:
    """Format a date as the paper search does, such as `5 Mar 2024`."""
    return f"{date.day} {MONTHS[date.month - 1]} {date.year}"


def papers_by_first_topic(papers: Sequence[Paper]) -> dict[str, list[Paper]]:
    """Group papers by their first topic, in the order of the topic list."""
    return {
        key: members
        for key in TOPICS
        if (members := [paper for paper in papers if paper.topics[0] == key])
    }


def _paper_item(paper: Paper, roundup: Roundup) -> list[str]:
    meta = [
        f"<span>{_text(paper.authors)}</span>",
        f'<time datetime="{paper.date.isoformat()}">{format_day(paper.date)}</time>',
    ]
    # Only a paper outside the main track, such as a workshop paper, needs its venue spelled out.
    if paper.venue != roundup.label:
        meta.append(f'<span class="venue">{_text(paper.venue)}</span>')

    lines = [
        '        <li class="paper">',
        f'          <h3 class="paper-title"><a href="{_text(paper.url)}">{_text(paper.title)}</a></h3>',
        f'          <p class="paper-meta">{"".join(meta)}</p>',
    ]
    # The first topic is the heading above the paper.
    if paper.topics[1:]:
        topics = "".join(
            f'<li><a class="topic" href="../?topic={key}">{_text(TOPICS[key])}</a></li>'
            for key in paper.topics[1:]
        )
        lines.append(f'          <ul class="paper-topics">{topics}</ul>')
    if paper.links:
        links = "".join(
            f'<li><a href="{_text(link.url)}">{_text(link.label)}</a></li>' for link in paper.links
        )
        lines.append(f'          <ul class="paper-links">{links}</ul>')
    lines.append("        </li>")
    return lines


def render_roundup(template: Template, roundup: Roundup, editions: Sequence[Roundup]) -> str:
    """Render the page of one roundup. `editions` are the roundups of the same venue."""
    groups = papers_by_first_topic(roundup.papers)
    total = len(roundup.papers)

    years = "".join(
        f'<a class="chip" href="{_file(edition)}"{current}>{edition.year}</a>'
        for edition in editions
        for current in (' aria-current="page"' if edition == roundup else "",)
    )
    main = [
        f'    <nav class="chips" aria-label="{_text(roundup.name)} by year">',
        f"      <strong>{_text(roundup.name)}</strong>{years}",
        '      <a href="./">All venues</a>',
        "    </nav>",
    ]
    if len(groups) > 1:
        topics = "".join(
            f'<a class="chip" href="#{key}">{_text(TOPICS[key])} <span>{len(members)}</span></a>'
            for key, members in groups.items()
        )
        main.extend(
            (
                '    <nav class="chips" aria-label="Topics on this page">',
                f"      <strong>Topics</strong>{topics}",
                "    </nav>",
            )
        )
    for key, members in groups.items():
        main.extend(
            (
                f'    <section class="group" id="{key}">',
                f"      <h2>{_text(TOPICS[key])} <span>{_count(len(members), 'paper')}</span></h2>",
                '      <ol class="papers">',
            )
        )
        for paper in members:
            main.extend(_paper_item(paper, roundup))
        main.extend(("      </ol>", "    </section>"))

    heading = f"Time series papers from {roundup.label}"
    return template.substitute(
        title=_text(f"{heading} | {SITE_NAME}"),
        description=_text(
            f"{_count(total, 'time series paper')} from {roundup.label}, grouped by topic, with "
            f"links to the papers and their official code. Part of a curated list of "
            f"deep learning papers on time series forecasting."
        ),
        url=_text(SITE_URL + roundup.path),
        current="true",
        eyebrow="Venue roundup",
        heading=_text(heading),
        lead=_text(
            f"The papers from {roundup.label} in this list, grouped by topic. The list is "
            f"curated, so this is a selection and not every time series paper of the venue."
        ),
        stats="\n".join(
            (
                _stat(total, "paper" if total == 1 else "papers"),
                _stat(sum(has_code(paper) for paper in roundup.papers), "with code"),
                _stat(len(groups), "topic" if len(groups) == 1 else "topics"),
            )
        ),
        actions="\n".join(
            (
                _button(f"{roundup.name} papers from every year", _search(roundup.name)),
                _button("Suggest a missing paper", SUGGEST_URL),
            )
        ),
        main="\n".join(main),
    )


def render_index(template: Template, papers: Sequence[Paper]) -> str:
    """Render the index of the venues."""
    counts = venue_counts(papers)
    roundups = venue_roundups(papers)
    pages = sum(len(editions) for editions in roundups.values())

    main = []
    for name, editions in roundups.items():
        years = "".join(
            f'<a class="chip" href="{_file(edition)}">{edition.year} '
            f"<span>{_count(len(edition.papers), 'paper')}</span></a>"
            for edition in editions
        )
        main.extend(
            (
                '    <section class="venue-row">',
                f"      <h2>{_text(name)}</h2>",
                f"      <p>{_count(counts[name], 'paper')} in the list. "
                f'<a href="{_search(name)}">Search them all</a></p>',
                f'      <nav class="chips" aria-label="{_text(name)} by year">{years}</nav>',
                "    </section>",
            )
        )

    others = [name for name in counts if name not in roundups]
    if others:
        links = "".join(
            f'<li><a href="{_search(name)}">{_text(name)}</a> {counts[name]}</li>' for name in others
        )
        main.extend(
            (
                '    <section class="venue-row">',
                f"      <h2>{'Other venues' if roundups else 'Venues'}</h2>",
                f"      <p>No year of these venues has {MIN_ROUNDUP_PAPERS} papers in the list yet. "
                "Each name opens the paper search for the venue.</p>",
                f'      <ul class="venue-links">{links}</ul>',
                "    </section>",
            )
        )

    heading = "Time series papers by venue"
    return template.substitute(
        title=_text(f"{heading} | {SITE_NAME}"),
        description=_text(
            "Deep learning papers on time series forecasting from NeurIPS, ICML, ICLR, AAAI, KDD "
            "and other venues, by venue and year, with links to the papers and their official code."
        ),
        url=_text(SITE_URL + VENUES_PATH),
        current="page",
        eyebrow="Venue roundups",
        heading=_text(heading),
        lead=_text(
            f"The papers in the list that appeared at a conference or in a journal. A venue and "
            f"year have their own page, grouped by topic, when the list has at least "
            f"{MIN_ROUNDUP_PAPERS} of their papers. The list is curated, so a page is a selection "
            f"and not every time series paper of the venue."
        ),
        stats="\n".join(
            (
                _stat(sum(counts.values()), "papers with a venue"),
                _stat(len(counts), "venue" if len(counts) == 1 else "venues"),
                _stat(pages, "roundup" if pages == 1 else "roundups"),
            )
        ),
        actions="\n".join(
            (
                _button("Search all papers", "../"),
                _button("Suggest a paper", SUGGEST_URL),
            )
        ),
        main="\n".join(main),
    )


def venue_pages(template_text: str, papers: Sequence[Paper]) -> dict[str, str]:
    """Return every venue page, keyed by its path from the root of the website."""
    template = Template(template_text)
    pages = {f"{VENUES_PATH}index.html": render_index(template, papers)}
    for editions in venue_roundups(papers).values():
        for roundup in editions:
            pages[roundup.path] = render_roundup(template, roundup, editions)
    return pages
