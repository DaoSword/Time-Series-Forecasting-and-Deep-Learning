#!/usr/bin/env python3
"""Build README.md from data/papers.yaml.

Validates the paper data, rewrites it in canonical form (newest first, one
fixed layout) and regenerates the Papers section of README.md. With --check
nothing is written, and the exit status says whether everything is up to date.
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "papers.yaml"
DEFAULT_README = ROOT / "README.md"

BUILD_COMMAND = "python3 scripts/build_readme.py"

DATA_HEADER = f"""\
# Papers listed in README.md.
#
# To add a paper, add an entry anywhere in this file and run
# `{BUILD_COMMAND}`. The script validates the entries, sorts them
# newest first, rewrites this file in a fixed layout and regenerates README.md.
# Comments other than this header are not kept. See CONTRIBUTING.md.
"""

PAPERS_START = "<!-- PAPERS_START -->"
PAPERS_END = "<!-- PAPERS_END -->"
GENERATED_NOTE = (
    "<!-- Generated from data/papers.yaml by scripts/build_readme.py. "
    "Do not edit this section by hand. -->"
)
TOC_PAPERS_LINE = "- [Papers](#Papers)"
TOC_YEAR_RE = re.compile(r"^  - \[\d{4}\]\(#\d{4}\)$")

REQUIRED_KEYS = ("title", "url", "date", "authors")
OPTIONAL_KEYS = ("venue", "links")
LINK_KEYS = ("label", "url")

URL_RE = re.compile(r"^https?://\S+$")
VENUE_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
ARXIV_RE = re.compile(r"^arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$")
STAR_MARKER_RE = re.compile(r"^\s*\*\s")

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class Link:
    label: str
    url: str


@dataclass(frozen=True)
class Paper:
    title: str
    url: str
    date: datetime.date
    authors: str
    links: tuple[Link, ...] = ()
    venue: str | None = None


class DataError(Exception):
    """The paper data is invalid. Carries one message per problem."""

    def __init__(self, messages: Sequence[str]) -> None:
        super().__init__("; ".join(messages))
        self.messages = list(messages)


def link_key(url: str) -> str:
    """Normalize a paper link so that variants of the same page compare equal."""
    key = re.sub(r"^https?://(?:www\.)?", "", url.lower()).rstrip("/")
    arxiv_match = ARXIV_RE.match(key)
    return f"arxiv:{arxiv_match.group(1)}" if arxiv_match else key


def title_key(title: str) -> str:
    return " ".join(title.casefold().split())


def _check_keys(
    node: yaml.MappingNode,
    required: Sequence[str],
    optional: Sequence[str],
    what: str,
    errors: list[str],
) -> bool:
    line = node.start_mark.line + 1
    keys = [key_node.value for key_node, _ in node.value]
    problems = []
    problems += [f"{what} has no `{key}`" for key in required if key not in keys]
    problems += [
        f"{what} has an unknown key `{key}`"
        for key in keys
        if key not in required and key not in optional
    ]
    problems += [
        f"{what} has `{key}` more than once" for key, count in Counter(keys).items() if count > 1
    ]
    errors.extend(f"line {line}: {problem}" for problem in problems)
    return not problems


def _check_text(value: object, name: str, line: int, errors: list[str]) -> bool:
    if not isinstance(value, str) or not value:
        errors.append(f"line {line}: `{name}` must be a non-empty string")
        return False
    if value != value.strip() or not value.isprintable():
        errors.append(
            f"line {line}: `{name}` must be a single line of plain text "
            "without leading or trailing spaces"
        )
        return False
    return True


def _check_url(value: object, name: str, line: int, errors: list[str]) -> bool:
    if not isinstance(value, str) or not URL_RE.match(value) or not value.isprintable():
        errors.append(f"line {line}: `{name}` must be an http(s) URL without spaces")
        return False
    return True


def _parse_date(value: object, line: int, errors: list[str]) -> datetime.date | None:
    if isinstance(value, datetime.date) and not isinstance(value, datetime.datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.date.fromisoformat(value)
        except ValueError:
            pass
    errors.append(f"line {line}: `date` must be a date written as YYYY-MM-DD")
    return None


def _check_venue(value: object, line: int, errors: list[str]) -> bool:
    if not _check_text(value, "venue", line, errors):
        return False
    if "`" in value or not VENUE_YEAR_RE.search(value):
        errors.append(
            f"line {line}: `venue` must name the venue and its year, such as `ICLR 2026`, "
            "without backticks"
        )
        return False
    return True


def _parse_links(
    node: yaml.Node, value: object, errors: list[str]
) -> tuple[Link, ...] | None:
    line = node.start_mark.line + 1
    if not isinstance(node, yaml.SequenceNode) or not node.value:
        errors.append(f"line {line}: `links` must be a non-empty list; omit it when there are none")
        return None

    links = []
    valid = True
    for link_node, link_value in zip(node.value, value):
        link_line = link_node.start_mark.line + 1
        if not isinstance(link_node, yaml.MappingNode):
            errors.append(f"line {link_line}: each link must have a `label` and a `url`")
            valid = False
            continue
        if not _check_keys(link_node, LINK_KEYS, (), "link", errors):
            valid = False
            continue
        label_ok = _check_text(link_value["label"], "label", link_line, errors)
        if label_ok and "]" in link_value["label"]:
            errors.append(f"line {link_line}: `label` must not contain `]`")
            label_ok = False
        url_ok = _check_url(link_value["url"], "url", link_line, errors)
        if label_ok and url_ok:
            links.append(Link(link_value["label"], link_value["url"]))
        else:
            valid = False
    return tuple(links) if valid else None


def _parse_paper(node: yaml.Node, value: object, errors: list[str]) -> Paper | None:
    line = node.start_mark.line + 1
    if not isinstance(node, yaml.MappingNode):
        errors.append(f"line {line}: each paper must be a mapping with {', '.join(REQUIRED_KEYS)}")
        return None
    if not _check_keys(node, REQUIRED_KEYS, OPTIONAL_KEYS, "paper", errors):
        return None

    title_ok = _check_text(value["title"], "title", line, errors)
    url_ok = _check_url(value["url"], "url", line, errors)
    date = _parse_date(value["date"], line, errors)
    authors_ok = _check_text(value["authors"], "authors", line, errors)

    venue_ok = "venue" not in value or _check_venue(value["venue"], line, errors)

    links: tuple[Link, ...] | None = ()
    if "links" in value:
        links_node = next(v for k, v in node.value if k.value == "links")
        links = _parse_links(links_node, value["links"], errors)

    if not (title_ok and url_ok and authors_ok and venue_ok) or date is None or links is None:
        return None
    return Paper(value["title"], value["url"], date, value["authors"], links, value.get("venue"))


def load_papers(text: str) -> list[Paper]:
    """Parse and validate the paper data. Raises DataError listing every problem."""
    errors: list[str] = []
    parsed: list[tuple[int, Paper | None]] = []

    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
        if not isinstance(root, yaml.SequenceNode):
            raise DataError(["the file must contain a list of papers"])
        for node in root.value:
            line = node.start_mark.line + 1
            try:
                value = loader.construct_object(node, deep=True)
            except ValueError as error:
                # PyYAML raises ValueError for impossible dates such as 2026-02-31.
                errors.append(f"line {line}: invalid value: {error}")
                continue
            parsed.append((line, _parse_paper(node, value, errors)))
    except yaml.YAMLError as error:
        raise DataError([f"invalid YAML: {' '.join(str(error).split())}"]) from error
    finally:
        loader.dispose()

    seen_titles: dict[str, int] = {}
    seen_links: dict[str, int] = {}
    for line, paper in parsed:
        if paper is None:
            continue
        for kind, key, seen in (
            ("title", title_key(paper.title), seen_titles),
            ("url", link_key(paper.url), seen_links),
        ):
            if key in seen:
                errors.append(
                    f"line {line}: `{kind}` repeats the paper at line {seen[key]}; "
                    "each paper is listed once"
                )
            else:
                seen[key] = line

    if errors:
        raise DataError(errors)
    return [paper for _, paper in parsed if paper is not None]


def sort_papers(papers: Sequence[Paper]) -> list[Paper]:
    """Order papers newest first, keeping the given order for equal dates."""
    return sorted(papers, key=lambda paper: paper.date, reverse=True)


def _quote(text: str) -> str:
    # A JSON string is a valid YAML double-quoted scalar.
    return json.dumps(text, ensure_ascii=False)


def dump_papers(papers: Sequence[Paper]) -> str:
    """Serialize papers in the canonical layout of data/papers.yaml."""
    blocks = []
    for paper in papers:
        lines = [
            f"- title: {_quote(paper.title)}",
            f"  url: {_quote(paper.url)}",
            f"  date: {paper.date.isoformat()}",
            f"  authors: {_quote(paper.authors)}",
        ]
        if paper.venue:
            lines.append(f"  venue: {_quote(paper.venue)}")
        if paper.links:
            lines.append("  links:")
            for link in paper.links:
                lines.append(f"    - label: {_quote(link.label)}")
                lines.append(f"      url: {_quote(link.url)}")
        blocks.append("\n".join(lines))
    return DATA_HEADER + "\n" + "\n\n".join(blocks) + "\n"


def papers_by_year(papers: Sequence[Paper]) -> dict[int, list[Paper]]:
    """Group papers by year, newest year first, newest paper first within a year."""
    grouped: dict[int, list[Paper]] = {}
    for paper in sort_papers(papers):
        grouped.setdefault(paper.date.year, []).append(paper)
    return grouped


def format_date(date: datetime.date) -> str:
    return f"{date.day:02d} {MONTHS[date.month - 1]} {date.year}"


def render_papers(papers: Sequence[Paper]) -> str:
    """Render the generated block of the Papers section, including its markers."""
    grouped = papers_by_year(papers)
    total = len(papers)

    lines = [
        PAPERS_START,
        GENERATED_NOTE,
        f"**Paper count:** **{total}**",
        "",
        "| Year | Papers |",
        "| --- | ---: |",
    ]
    lines.extend(f"| {year} | {len(entries)} |" for year, entries in grouped.items())
    lines.append(f"| **Total** | **{total}** |")

    for year, entries in grouped.items():
        lines.extend(("", f"### {year}"))
        for paper in entries:
            venue = f" `{paper.venue}`" if paper.venue else ""
            lines.extend(("", f"- [{paper.title}]({paper.url}){venue}"))
            lines.extend(("", f"  - {format_date(paper.date)}, {paper.authors}"))
            if paper.links:
                links = " ".join(f"[[{link.label}]({link.url})]" for link in paper.links)
                lines.extend(("", f"  - {links}"))

    lines.extend(("", PAPERS_END))
    return "\n".join(lines)


def update_readme(readme: str, papers: Sequence[Paper]) -> str:
    """Return the README with its generated parts rebuilt from the papers."""
    if readme.count(PAPERS_START) != 1 or readme.count(PAPERS_END) != 1:
        raise ValueError(f"README must contain exactly one {PAPERS_START} ... {PAPERS_END} block")
    start = readme.index(PAPERS_START)
    end = readme.index(PAPERS_END) + len(PAPERS_END)
    if end < start:
        raise ValueError(f"{PAPERS_END} must come after {PAPERS_START}")
    readme = readme[:start] + render_papers(papers) + readme[end:]

    lines = readme.split("\n")
    if lines.count(TOC_PAPERS_LINE) != 1:
        raise ValueError(f"README table of contents must contain the line `{TOC_PAPERS_LINE}` once")
    first = lines.index(TOC_PAPERS_LINE) + 1
    last = first
    while last < len(lines) and TOC_YEAR_RE.match(lines[last]):
        last += 1
    lines[first:last] = [f"  - [{year}](#{year})" for year in papers_by_year(papers)]
    return "\n".join(lines)


def lint_readme(readme: str) -> list[str]:
    """Return one message per formatting problem in the README."""
    errors: list[str] = []
    lines = readme.split("\n")

    if not readme.endswith("\n") or readme.endswith("\n\n"):
        errors.append(f"line {len(lines)}: file must end with exactly one newline")
    if lines and lines[-1] == "":
        lines.pop()

    for number, line in enumerate(lines, start=1):
        if line != line.rstrip():
            errors.append(f"line {number}: trailing whitespace")
        if "\t" in line:
            errors.append(f"line {number}: tab character; indent with spaces")
        if STAR_MARKER_RE.match(line):
            errors.append(f"line {number}: use `-` instead of `*` for list items")
        if number > 1 and line.strip() == "" and lines[number - 2].strip() == "":
            errors.append(f"line {number}: more than one consecutive blank line")
    return errors


def display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def build(data_path: Path, readme_path: Path, check: bool) -> int:
    data_name = display_path(data_path)
    readme_name = display_path(readme_path)

    try:
        data_text = data_path.read_text(encoding="utf-8")
        readme_text = readme_path.read_text(encoding="utf-8")
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    try:
        papers = sort_papers(load_papers(data_text))
    except DataError as error:
        for message in error.messages:
            print(f"{data_name}: {message}", file=sys.stderr)
        print(f"Found {len(error.messages)} problem(s) in {data_name}.", file=sys.stderr)
        return 1

    try:
        new_readme = update_readme(readme_text, papers)
    except ValueError as error:
        print(f"{readme_name}: {error}", file=sys.stderr)
        return 1
    new_data = dump_papers(papers)

    status = 0
    for message in lint_readme(new_readme):
        print(f"{readme_name}: {message}", file=sys.stderr)
        status = 1

    if check:
        if new_data != data_text:
            print(
                f"{data_name} is not sorted or not in the standard layout. "
                f"Run `{BUILD_COMMAND}` to rewrite it.",
                file=sys.stderr,
            )
            status = 1
        if new_readme != readme_text:
            print(
                f"{readme_name} does not match {data_name}. The Papers section is generated: "
                f"edit {data_name} and run `{BUILD_COMMAND}`.",
                file=sys.stderr,
            )
            status = 1
    else:
        try:
            for path, name, old, new in (
                (data_path, data_name, data_text, new_data),
                (readme_path, readme_name, readme_text, new_readme),
            ):
                if new != old:
                    path.write_text(new, encoding="utf-8")
                    print(f"Updated {name}.")
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2

    if status == 0:
        print(f"{len(papers)} papers. {data_name} and {readme_name} are up to date.")
    return status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build README.md from data/papers.yaml.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; fail when the data or the README is not up to date",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="paper data file")
    parser.add_argument("--readme", type=Path, default=DEFAULT_README, help="README file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return build(args.data.resolve(), args.readme.resolve(), args.check)


if __name__ == "__main__":
    raise SystemExit(main())
