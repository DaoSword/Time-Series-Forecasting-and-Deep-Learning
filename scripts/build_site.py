#!/usr/bin/env python3
"""Build the searchable website from data/papers.yaml.

Copies the static files in site/ to the output directory and writes the paper
data next to them as papers.json, which the page loads in the browser.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_readme import (  # noqa: E402
    DEFAULT_DATA,
    ROOT,
    VENUE_YEAR_RE,
    DataError,
    Paper,
    display_path,
    load_papers,
    sort_papers,
)


DEFAULT_SITE = ROOT / "site"
DEFAULT_OUT = ROOT / "_site"
DATA_FILE = "papers.json"


def venue_name(venue: str) -> str:
    """Return the venue without its year and track: `NeurIPS 2024 Workshop` gives `NeurIPS`."""
    match = VENUE_YEAR_RE.search(venue)
    name = venue[: match.start()].strip() if match else ""
    return name or venue


def paper_record(paper: Paper) -> dict[str, object]:
    record: dict[str, object] = {
        "title": paper.title,
        "url": paper.url,
        "date": paper.date.isoformat(),
        "authors": paper.authors,
    }
    if paper.venue:
        record["venue"] = paper.venue
        record["venue_name"] = venue_name(paper.venue)
    if paper.links:
        record["links"] = [{"label": link.label, "url": link.url} for link in paper.links]
    return record


def site_data(papers: Sequence[Paper]) -> str:
    data = {"papers": [paper_record(paper) for paper in papers]}
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"


def build(data_path: Path, site_path: Path, out_path: Path) -> int:
    data_name = display_path(data_path)

    if out_path == site_path or site_path in out_path.parents or out_path in site_path.parents:
        print("error: the output directory and the site directory must be separate", file=sys.stderr)
        return 2

    try:
        data_text = data_path.read_text(encoding="utf-8")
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
        shutil.copytree(site_path, out_path, dirs_exist_ok=True)
        (out_path / DATA_FILE).write_text(site_data(papers), encoding="utf-8")
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(f"Built the site with {len(papers)} papers in {display_path(out_path)}.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the searchable website from data/papers.yaml.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="paper data file")
    parser.add_argument("--site", type=Path, default=DEFAULT_SITE, help="directory with the static site files")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return build(args.data.resolve(), args.site.resolve(), args.out.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
