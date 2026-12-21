#!/usr/bin/env python3
"""Build the website from the data files.

Copies the static files in site/ to the output directory and writes the data
next to them, as papers.json and models.json, which the pages load in the
browser. Also writes the venue pages, which are built from the papers and the
page template in site/templates/.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_readme import (  # noqa: E402
    DEFAULT_DATA,
    DEFAULT_MODELS,
    ROOT,
    TOPIC_GROUPS,
    VENUES_PATH,
    DataError,
    Model,
    Paper,
    display_path,
    join_names,
    load_models,
    load_papers,
    sort_models,
    sort_papers,
    venue_name,
)
from venue_pages import venue_pages  # noqa: E402


DEFAULT_SITE = ROOT / "site"
DEFAULT_OUT = ROOT / "_site"
DATA_FILE = "papers.json"
MODELS_FILE = "models.json"
# Page templates are filled in by the build and are not pages themselves.
TEMPLATES_DIR = "templates"
VENUES_TEMPLATE = "venues.html"

PARAMETER_COUNT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)([KMB])\b")
PARAMETER_UNITS = {"K": 10**3, "M": 10**6, "B": 10**9}


def paper_record(paper: Paper) -> dict[str, object]:
    record: dict[str, object] = {
        "title": paper.title,
        "url": paper.url,
        "date": paper.date.isoformat(),
        "authors": paper.authors,
        "topics": list(paper.topics),
    }
    if paper.venue:
        record["venue"] = paper.venue
        record["venue_name"] = venue_name(paper.venue)
    if paper.links:
        record["links"] = [{"label": link.label, "url": link.url} for link in paper.links]
    return record


def topic_records() -> list[dict[str, str]]:
    """Return every topic with its label and group, in the order the page shows them."""
    return [
        {"key": key, "label": label, "group": group}
        for group, topics in TOPIC_GROUPS
        for key, label in topics
    ]


def site_data(papers: Sequence[Paper]) -> str:
    data = {"topics": topic_records(), "papers": [paper_record(paper) for paper in papers]}
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"


def largest_parameter_count(parameters: str) -> int | None:
    """Return the largest count in text such as `28M, 120M` or `8M to 1.5B, 5 sizes`.

    The page sorts models by this number. Text without a count, such as
    `Not disclosed`, gives None.
    """
    counts = [
        round(float(number) * PARAMETER_UNITS[unit])
        for number, unit in PARAMETER_COUNT_RE.findall(parameters)
    ]
    return max(counts, default=None)


def model_record(model: Model) -> dict[str, object]:
    record: dict[str, object] = {
        "name": model.name,
        "organization": model.organization,
        "released": model.released,
        "url": model.url,
        "architecture": model.architecture,
        "parameters": model.parameters,
        "parameters_max": largest_parameter_count(model.parameters),
        "data": model.data,
        "inputs": model.inputs,
        "output": model.output,
        "license": model.license,
        "commercial_use": model.commercial_use,
    }
    if model.note:
        record["note"] = model.note
    if model.links:
        record["links"] = [{"label": link.label, "url": link.url} for link in model.links]
    return record


def models_data(models: Sequence[Model]) -> str:
    data = {"models": [model_record(model) for model in models]}
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n"


def build(
    data_path: Path, site_path: Path, out_path: Path, models_path: Path | None = None
) -> int:
    """Build the site. Without models_path, models.json is not written."""
    data_name = display_path(data_path)

    if out_path == site_path or site_path in out_path.parents or out_path in site_path.parents:
        print("error: the output directory and the site directory must be separate", file=sys.stderr)
        return 2

    data_paths = [data_path] if models_path is None else [data_path, models_path]
    template_path = site_path / TEMPLATES_DIR / VENUES_TEMPLATE
    try:
        texts = {path: path.read_text(encoding="utf-8") for path in (*data_paths, template_path)}
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    papers: list[Paper] = []
    models: list[Model] = []
    invalid = False
    for path in data_paths:
        try:
            if path == data_path:
                papers = sort_papers(load_papers(texts[path]))
            else:
                models = sort_models(load_models(texts[path]))
        except DataError as error:
            name = display_path(path)
            for message in error.messages:
                print(f"{name}: {message}", file=sys.stderr)
            print(f"Found {len(error.messages)} problem(s) in {name}.", file=sys.stderr)
            invalid = True
    if invalid:
        return 1

    try:
        pages = venue_pages(texts[template_path], papers)
    except (KeyError, ValueError) as error:
        print(f"{display_path(template_path)}: unknown or invalid placeholder: {error}", file=sys.stderr)
        return 1

    try:
        shutil.copytree(
            site_path, out_path, dirs_exist_ok=True, ignore=shutil.ignore_patterns(TEMPLATES_DIR)
        )
        (out_path / DATA_FILE).write_text(site_data(papers), encoding="utf-8")
        if models_path is not None:
            (out_path / MODELS_FILE).write_text(models_data(models), encoding="utf-8")
        # Start the venue pages again, so that a page that is no longer built does not stay.
        shutil.rmtree(out_path / VENUES_PATH, ignore_errors=True)
        (out_path / VENUES_PATH).mkdir()
        for name, page in pages.items():
            (out_path / name).write_text(page, encoding="utf-8")
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    counts = [f"{len(papers)} papers"]
    if models_path is not None:
        counts.append(f"{len(models)} foundation models")
    counts.append(f"{len(pages)} venue pages")
    print(f"Built the site with {join_names(counts)} in {display_path(out_path)}.")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the website from the data files.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="paper data file")
    parser.add_argument(
        "--models", type=Path, default=DEFAULT_MODELS, help="foundation model data file"
    )
    parser.add_argument("--site", type=Path, default=DEFAULT_SITE, help="directory with the static site files")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return build(
        args.data.resolve(), args.site.resolve(), args.out.resolve(), args.models.resolve()
    )


if __name__ == "__main__":
    raise SystemExit(main())
