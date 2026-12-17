#!/usr/bin/env python3
"""Verify that README.md follows the formatting rules in CONTRIBUTING.md."""

from __future__ import annotations

import argparse
import datetime
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_README = ROOT / "README.md"

PAPERS_HEADING = "## Papers"

SECTION_RE = re.compile(r"^##\s+")
YEAR_RE = re.compile(r"^###\s+((?:19|20)\d{2})\s*$")
STAR_MARKER_RE = re.compile(r"^\s*\*\s")
TITLE_RE = re.compile(r"^- \[(.+)\]\((https?://\S+)\)$")
DATE_RE = re.compile(r"^  - (\d{2}) ([A-Z][a-z]{2}) (\d{4}), \S")
LINKS_RE = re.compile(r"^  - \[\[[^\]]+\]\(https?://\S+\)\]( \[\[[^\]]+\]\(https?://\S+\)\])*$")
ARXIV_RE = re.compile(r"^arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$")

MONTHS = {
    name: number
    for number, name in enumerate(
        ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
        start=1,
    )
}

TITLE_HINT = "expected `- [Title](https://...)`"
DATE_HINT = "expected `  - DD Mon YYYY, First Author, et al.`"
LINKS_HINT = "expected `  - [[Label](https://...)]`"


def parse_date(day: str, month: str, year: str) -> datetime.date | None:
    """Return the date, or None when it is not a real calendar date."""
    if month not in MONTHS:
        return None
    try:
        return datetime.date(int(year), MONTHS[month], int(day))
    except ValueError:
        return None


def link_key(url: str) -> str:
    """Normalize a paper link so that variants of the same page compare equal."""
    key = re.sub(r"^https?://(?:www\.)?", "", url.lower()).rstrip("/")
    arxiv_match = ARXIV_RE.match(key)
    return f"arxiv:{arxiv_match.group(1)}" if arxiv_match else key


def title_key(title: str) -> str:
    return " ".join(title.casefold().split())


def check_readme(readme: str) -> list[str]:
    """Return one message per formatting problem, prefixed with its line number."""
    errors: list[str] = []
    lines = readme.split("\n")

    if not readme.endswith("\n") or readme.endswith("\n\n"):
        errors.append(f"line {len(lines)}: file must end with exactly one newline")
    if lines and lines[-1] == "":
        lines.pop()

    in_papers = False
    current_year: str | None = None
    previous_date: datetime.date | None = None
    # What the next non-blank line of the current paper entry must be.
    expected: str | None = None
    title_line = 0
    seen_links: dict[str, int] = {}
    seen_titles: dict[str, int] = {}

    def close_entry() -> None:
        if expected == "date":
            errors.append(f"line {title_line}: paper entry has no date line; {DATE_HINT}")

    for number, raw_line in enumerate(lines, start=1):
        # Trailing whitespace is reported once and then ignored, so that it does
        # not also surface as a cascade of structural errors.
        line = raw_line.rstrip()
        previous = lines[number - 2].rstrip() if number > 1 else None

        if line != raw_line:
            errors.append(f"line {number}: trailing whitespace")
        if "\t" in line:
            errors.append(f"line {number}: tab character; indent with spaces")
        if STAR_MARKER_RE.match(line):
            errors.append(f"line {number}: use `-` instead of `*` for list items")
        if line == "" and previous == "":
            errors.append(f"line {number}: more than one consecutive blank line")

        if line == PAPERS_HEADING:
            in_papers = True
            continue
        if not in_papers:
            continue
        if SECTION_RE.match(line):
            close_entry()
            in_papers = False
            continue

        year_match = YEAR_RE.match(line)
        if year_match:
            close_entry()
            if current_year is not None and year_match.group(1) >= current_year:
                errors.append(f"line {number}: year headings must be listed newest first")
            current_year = year_match.group(1)
            previous_date = None
            expected = None
            continue

        if current_year is None or line == "":
            continue

        if previous != "":
            errors.append(f"line {number}: add a blank line before this line")

        if line.startswith("- "):
            close_entry()
            title_line = number
            expected = "date"
            title_match = TITLE_RE.match(line)
            if not title_match:
                errors.append(f"line {number}: malformed paper title; {TITLE_HINT}")
                continue
            for kind, key, seen in (
                ("title", title_key(title_match.group(1)), seen_titles),
                ("link", link_key(title_match.group(2)), seen_links),
            ):
                if key in seen:
                    errors.append(
                        f"line {number}: paper {kind} is already listed at line {seen[key]}"
                    )
                else:
                    seen[key] = number
            continue

        if expected == "date":
            date_match = DATE_RE.match(line)
            if not date_match:
                errors.append(f"line {number}: malformed date line; {DATE_HINT}")
                expected = None if LINKS_RE.match(line) else "links"
                continue
            expected = "links"
            date = parse_date(*date_match.groups())
            if date is None:
                errors.append(f"line {number}: not a valid date; {DATE_HINT}")
                continue
            if str(date.year) != current_year:
                errors.append(
                    f"line {number}: date is in {date.year} but the entry is under {current_year}"
                )
                continue
            if previous_date is not None and date > previous_date:
                errors.append(
                    f"line {number}: entry is newer than the one above it; "
                    "list papers newest first"
                )
            previous_date = date
            continue

        if expected == "links":
            expected = None
            if not LINKS_RE.match(line):
                errors.append(f"line {number}: malformed links line; {LINKS_HINT}")
            continue

        errors.append(
            f"line {number}: unexpected line; a paper entry has a title, a date line "
            "and at most one links line"
        )

    close_entry()
    return errors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify the formatting of README.md.")
    parser.add_argument(
        "--readme",
        type=Path,
        default=DEFAULT_README,
        help="README file to check",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    readme_path = args.readme.resolve()

    try:
        readme = readme_path.read_text(encoding="utf-8")
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    errors = check_readme(readme)
    if not errors:
        print("README format is valid.")
        return 0

    for error in errors:
        print(f"{readme_path.name}: {error}", file=sys.stderr)
    print(
        f"Found {len(errors)} formatting problem(s). See CONTRIBUTING.md for the entry format.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
