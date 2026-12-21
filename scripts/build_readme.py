#!/usr/bin/env python3
"""Build README.md from the data files.

Validates data/papers.yaml and data/foundation_models.yaml, rewrites each in
canonical form (newest first, one fixed layout) and regenerates the Papers
section and the foundation model table of README.md. With --check nothing is
written, and the exit status says whether everything is up to date.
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
DEFAULT_MODELS = ROOT / "data" / "foundation_models.yaml"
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

MODELS_HEADER = f"""\
# Time series foundation models compared in README.md.
#
# To add a model or correct a value, edit this file and run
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
MODELS_START = "<!-- MODELS_START -->"
MODELS_END = "<!-- MODELS_END -->"
MODELS_NOTE = (
    "<!-- Generated from data/foundation_models.yaml by scripts/build_readme.py. "
    "Do not edit this section by hand. -->"
)
SITE_URL = "https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/"
VENUES_PATH = "venues/"
# A venue and year get a roundup page on the website when the list has this many of their papers.
MIN_ROUNDUP_PAPERS = 5
TOC_PAPERS_LINE = "- [Papers](#Papers)"
TOC_YEAR_RE = re.compile(r"^  - \[\d{4}\]\(#\d{4}\)$")

REQUIRED_KEYS = ("title", "url", "date", "authors", "topics")
OPTIONAL_KEYS = ("venue", "links")
LINK_KEYS = ("label", "url")

# The topics a paper can have, as groups of (key, label). A paper has the keys
# in `topics`. This order is the order in which topics are written and shown.
# CONTRIBUTING.md says what each topic covers.
TOPIC_GROUPS = (
    (
        "Model families",
        (
            ("foundation-models", "Foundation models"),
            ("llm", "Large language models"),
            ("multimodal", "Multimodal"),
            ("transformers", "Transformers"),
            ("linear-mlp", "Linear and MLP models"),
            ("cnn-rnn", "CNNs and RNNs"),
            ("state-space", "Mamba and state space models"),
            ("gnn", "Graph neural networks"),
            ("generative", "Diffusion and generative models"),
        ),
    ),
    (
        "Problems and techniques",
        (
            ("probabilistic", "Probabilistic forecasting"),
            ("multivariate", "Cross-variable modeling"),
            ("decomposition", "Decomposition and frequency"),
            ("distribution-shift", "Distribution shift"),
            ("irregular", "Irregular and missing data"),
            ("spatio-temporal", "Spatio-temporal"),
            ("efficiency", "Efficient models"),
            ("training", "Training and loss functions"),
            ("representation-learning", "Representation learning"),
            ("interpretability", "Interpretability and causality"),
            ("automl", "AutoML and model selection"),
        ),
    ),
    (
        "Other tasks",
        (
            ("anomaly-detection", "Anomaly detection"),
            ("classification", "Classification"),
        ),
    ),
    (
        "Paper types and domains",
        (
            ("survey", "Surveys and position papers"),
            ("benchmark", "Benchmarks and datasets"),
            ("finance", "Finance"),
        ),
    ),
)
TOPICS = {key: label for _, topics in TOPIC_GROUPS for key, label in topics}
MAX_TOPICS = 3

MODEL_CELL_KEYS = ("organization", "architecture", "parameters", "data", "license")
MODEL_REQUIRED_KEYS = (
    "name",
    "organization",
    "released",
    "url",
    "architecture",
    "parameters",
    "data",
    "inputs",
    "output",
    "license",
    "commercial_use",
)
MODEL_OPTIONAL_KEYS = ("note", "links")
MODEL_INPUTS = ("Univariate", "Univariate, covariates", "Multivariate", "Multivariate, covariates")
MODEL_OUTPUTS = ("Point", "Intervals", "Quantiles", "Samples", "Distribution")
MODEL_COMMERCIAL_USE = ("Allowed", "Limited", "Not allowed", "API only")
MODEL_NO_WEIGHTS_LICENSE = "Proprietary"
# Nine columns do not fit the width of a README on GitHub, so related values share a cell.
MODEL_COLUMNS = (
    "Model",
    "Architecture",
    "Parameters",
    "Pretraining data",
    "Inputs and forecast",
    "License and links",
)

URL_RE = re.compile(r"^https?://\S+$")
VENUE_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
RELEASED_RE = re.compile(r"^((?:19|20)\d{2})-(0[1-9]|1[0-2])$")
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
    topics: tuple[str, ...]
    links: tuple[Link, ...] = ()
    venue: str | None = None


@dataclass(frozen=True)
class Model:
    name: str
    organization: str
    released: str
    url: str
    architecture: str
    parameters: str
    data: str
    inputs: str
    output: str
    license: str
    commercial_use: str
    links: tuple[Link, ...] = ()
    note: str | None = None


@dataclass(frozen=True)
class Roundup:
    """The papers of one venue in one year, such as NeurIPS 2024 with its workshops."""

    name: str
    year: int
    papers: tuple[Paper, ...]

    @property
    def label(self) -> str:
        return f"{self.name} {self.year}"

    @property
    def path(self) -> str:
        """The page of the roundup, from the root of the website."""
        slug = re.sub(r"[^a-z0-9]+", "-", self.label.lower()).strip("-")
        return f"{VENUES_PATH}{slug}.html"


class DataError(Exception):
    """A data file is invalid. Carries one message per problem."""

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


def _parse_topics(value: object, line: int, errors: list[str]) -> tuple[str, ...] | None:
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= MAX_TOPICS
        or len(set(map(str, value))) != len(value)
    ):
        errors.append(
            f"line {line}: `topics` must be a list of one to {MAX_TOPICS} different topics, "
            "such as `[transformers, multivariate]`"
        )
        return None
    unknown = [str(topic) for topic in value if not isinstance(topic, str) or topic not in TOPICS]
    if unknown:
        names = ", ".join(f"`{topic}`" for topic in unknown)
        choices = ", ".join(f"`{topic}`" for topic in TOPICS)
        errors.append(f"line {line}: `topics` has {names}, but a topic must be one of {choices}")
        return None
    return tuple(topic for topic in TOPICS if topic in value)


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
    topics = _parse_topics(value["topics"], line, errors)

    venue_ok = "venue" not in value or _check_venue(value["venue"], line, errors)
    if venue_ok and "venue" in value and date is not None:
        venue_year = int(VENUE_YEAR_RE.search(value["venue"]).group())
        if date.year > venue_year:
            errors.append(
                f"line {line}: `date` is in {date.year}, after the venue `{value['venue']}`; "
                "use the date of the venue: the first day of the conference, or the online "
                "publication date for a journal"
            )
            venue_ok = False

    links: tuple[Link, ...] | None = ()
    if "links" in value:
        links_node = next(v for k, v in node.value if k.value == "links")
        links = _parse_links(links_node, value["links"], errors)

    valid = title_ok and url_ok and authors_ok and venue_ok
    if not valid or date is None or topics is None or links is None:
        return None
    return Paper(
        value["title"], value["url"], date, value["authors"], topics, links, value.get("venue")
    )


def _parse_model(node: yaml.Node, value: object, errors: list[str]) -> Model | None:
    line = node.start_mark.line + 1
    if not isinstance(node, yaml.MappingNode):
        errors.append(
            f"line {line}: each model must be a mapping with {', '.join(MODEL_REQUIRED_KEYS)}"
        )
        return None
    if not _check_keys(node, MODEL_REQUIRED_KEYS, MODEL_OPTIONAL_KEYS, "model", errors):
        return None

    valid = _check_text(value["name"], "name", line, errors)
    if valid and any(character in value["name"] for character in "[]|"):
        errors.append(f"line {line}: `name` must not contain `[`, `]` or `|`")
        valid = False
    for key in MODEL_CELL_KEYS:
        cell_ok = _check_text(value[key], key, line, errors)
        if cell_ok and "|" in value[key]:
            errors.append(f"line {line}: `{key}` must not contain `|`")
            cell_ok = False
        valid = valid and cell_ok
    valid = _check_url(value["url"], "url", line, errors) and valid

    if not isinstance(value["released"], str) or not RELEASED_RE.match(value["released"]):
        errors.append(f'line {line}: `released` must be a month written as "YYYY-MM"')
        valid = False
    for key, allowed in (
        ("inputs", MODEL_INPUTS),
        ("output", MODEL_OUTPUTS),
        ("commercial_use", MODEL_COMMERCIAL_USE),
    ):
        if value[key] not in allowed:
            choices = ", ".join(f"`{choice}`" for choice in allowed)
            errors.append(f"line {line}: `{key}` must be one of {choices}")
            valid = False
    if (value["license"] == MODEL_NO_WEIGHTS_LICENSE) != (value["commercial_use"] == "API only"):
        errors.append(
            f"line {line}: `commercial_use` must be `API only` when `license` is "
            f"`{MODEL_NO_WEIGHTS_LICENSE}`, and only then"
        )
        valid = False
    if "note" in value and not _check_text(value["note"], "note", line, errors):
        valid = False
    if value["commercial_use"] == "Limited" and "note" not in value:
        errors.append(
            f"line {line}: a model with `commercial_use: Limited` needs a `note` that "
            "states the limit"
        )
        valid = False

    links: tuple[Link, ...] | None = ()
    if "links" in value:
        links_node = next(v for k, v in node.value if k.value == "links")
        links = _parse_links(links_node, value["links"], errors)

    if not valid or links is None:
        return None
    return Model(
        value["name"],
        value["organization"],
        value["released"],
        value["url"],
        value["architecture"],
        value["parameters"],
        value["data"],
        value["inputs"],
        value["output"],
        value["license"],
        value["commercial_use"],
        links,
        value.get("note"),
    )


def _parse_entries(text: str, plural: str, parse, errors: list[str]) -> list[tuple[int, object]]:
    """Parse a data file that holds one list. Returns each entry with its line number."""
    parsed = []

    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
        if not isinstance(root, yaml.SequenceNode):
            raise DataError([f"the file must contain a list of {plural}"])
        for node in root.value:
            line = node.start_mark.line + 1
            try:
                value = loader.construct_object(node, deep=True)
            except ValueError as error:
                # PyYAML raises ValueError for impossible dates such as 2026-02-31.
                errors.append(f"line {line}: invalid value: {error}")
                continue
            parsed.append((line, parse(node, value, errors)))
    except yaml.YAMLError as error:
        raise DataError([f"invalid YAML: {' '.join(str(error).split())}"]) from error
    finally:
        loader.dispose()
    return parsed


def load_papers(text: str) -> list[Paper]:
    """Parse and validate the paper data. Raises DataError listing every problem."""
    errors: list[str] = []
    parsed = _parse_entries(text, "papers", _parse_paper, errors)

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


def load_models(text: str) -> list[Model]:
    """Parse and validate the foundation model data. Raises DataError listing every problem."""
    errors: list[str] = []
    parsed = _parse_entries(text, "models", _parse_model, errors)

    seen_names: dict[str, int] = {}
    for line, model in parsed:
        if model is None:
            continue
        key = title_key(model.name)
        if key in seen_names:
            errors.append(
                f"line {line}: `name` repeats the model at line {seen_names[key]}; "
                "each model is listed once"
            )
        else:
            seen_names[key] = line

    if errors:
        raise DataError(errors)
    return [model for _, model in parsed if model is not None]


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
        lines.append(f"  topics: [{', '.join(paper.topics)}]")
        if paper.links:
            lines.append("  links:")
            for link in paper.links:
                lines.append(f"    - label: {_quote(link.label)}")
                lines.append(f"      url: {_quote(link.url)}")
        blocks.append("\n".join(lines))
    return DATA_HEADER + "\n" + "\n\n".join(blocks) + "\n"


def sort_models(models: Sequence[Model]) -> list[Model]:
    """Order models newest first, and by name within a month."""
    by_name = sorted(models, key=lambda model: model.name.casefold())
    return sorted(by_name, key=lambda model: model.released, reverse=True)


def dump_models(models: Sequence[Model]) -> str:
    """Serialize models in the canonical layout of data/foundation_models.yaml."""
    blocks = []
    for model in models:
        lines = [f"- name: {_quote(model.name)}"]
        lines.extend(
            f"  {key}: {_quote(getattr(model, key))}" for key in MODEL_REQUIRED_KEYS[1:]
        )
        if model.note:
            lines.append(f"  note: {_quote(model.note)}")
        if model.links:
            lines.append("  links:")
            for link in model.links:
                lines.append(f"    - label: {_quote(link.label)}")
                lines.append(f"      url: {_quote(link.url)}")
        blocks.append("\n".join(lines))
    return MODELS_HEADER + "\n" + "\n\n".join(blocks) + "\n"


def papers_by_year(papers: Sequence[Paper]) -> dict[int, list[Paper]]:
    """Group papers by year, newest year first, newest paper first within a year."""
    grouped: dict[int, list[Paper]] = {}
    for paper in sort_papers(papers):
        grouped.setdefault(paper.date.year, []).append(paper)
    return grouped


def venue_name(venue: str) -> str:
    """Return the venue without its year and track: `NeurIPS 2024 Workshop` gives `NeurIPS`."""
    match = VENUE_YEAR_RE.search(venue)
    name = venue[: match.start()].strip() if match else ""
    return name or venue


def venue_counts(papers: Sequence[Paper]) -> dict[str, int]:
    """Count the papers of each venue, largest venue first and then by name."""
    counts = Counter(venue_name(paper.venue) for paper in papers if paper.venue)
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0].lower())))


def venue_roundups(papers: Sequence[Paper]) -> dict[str, list[Roundup]]:
    """Group the papers of each venue by the year of the venue.

    Keeps the years with at least MIN_ROUNDUP_PAPERS papers, newest first, and
    the venues that have such a year, in the order of venue_counts.
    """
    editions: dict[tuple[str, int], list[Paper]] = {}
    for paper in sort_papers(papers):
        if paper.venue:
            year = int(VENUE_YEAR_RE.search(paper.venue).group())
            editions.setdefault((venue_name(paper.venue), year), []).append(paper)

    roundups: dict[str, list[Roundup]] = {}
    for name in venue_counts(papers):
        years = sorted((year for venue, year in editions if venue == name), reverse=True)
        kept = [
            Roundup(name, year, tuple(editions[name, year]))
            for year in years
            if len(editions[name, year]) >= MIN_ROUNDUP_PAPERS
        ]
        if kept:
            roundups[name] = kept
    return roundups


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

    counts = Counter(topic for paper in papers for topic in paper.topics)
    topic_links = [
        f"[{label}]({SITE_URL}?topic={key}) ({counts[key]})"
        for key, label in TOPICS.items()
        if counts[key]
    ]
    if topic_links:
        lines.extend(("", "**Papers by topic**, on the website: " + " · ".join(topic_links)))

    roundups = venue_roundups(papers)
    if roundups:
        totals = venue_counts(papers)
        lines.extend(
            (
                "",
                f"**Papers by venue**, on the website. A year is listed when the list has at least "
                f"{MIN_ROUNDUP_PAPERS} of its papers. The [venue page]({SITE_URL}{VENUES_PATH}) "
                "has every venue.",
                "",
                "| Venue | Papers | By year |",
                "| --- | ---: | --- |",
            )
        )
        for name, editions in roundups.items():
            years = " · ".join(
                f"[{edition.year}]({SITE_URL}{edition.path}) ({len(edition.papers)})"
                for edition in editions
            )
            lines.append(f"| {name} | {totals[name]} | {years} |")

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


def format_month(released: str) -> str:
    year, month = RELEASED_RE.match(released).groups()
    return f"{MONTHS[int(month) - 1]} {year}"


def render_models(models: Sequence[Model]) -> str:
    """Render the generated foundation model table, including its markers."""
    models = sort_models(models)

    lines = [
        MODELS_START,
        MODELS_NOTE,
        "",
        "| " + " | ".join(MODEL_COLUMNS) + " |",
        "|" + " --- |" * len(MODEL_COLUMNS),
    ]
    for model in models:
        links = " · ".join(f"[{link.label}]({link.url})" for link in model.links)
        cells = (
            f"[{model.name}]({model.url})<br>{model.organization}"
            f"<br>{format_month(model.released)}",
            model.architecture,
            model.parameters,
            model.data,
            f"{model.inputs}<br>{model.output}",
            f"{model.license}<br>{links}" if links else model.license,
        )
        lines.append("| " + " | ".join(cells) + " |")

    notes = [f"- **{model.name}**: {model.note}" for model in models if model.note]
    if notes:
        lines.extend(("", "Notes:", "", *notes))

    lines.extend(("", MODELS_END))
    return "\n".join(lines)


def _replace_block(readme: str, start_marker: str, end_marker: str, block: str) -> str:
    if readme.count(start_marker) != 1 or readme.count(end_marker) != 1:
        raise ValueError(f"README must contain exactly one {start_marker} ... {end_marker} block")
    start = readme.index(start_marker)
    end = readme.index(end_marker) + len(end_marker)
    if end < start:
        raise ValueError(f"{end_marker} must come after {start_marker}")
    return readme[:start] + block + readme[end:]


def update_models(readme: str, models: Sequence[Model]) -> str:
    """Return the README with its foundation model table rebuilt from the models."""
    return _replace_block(readme, MODELS_START, MODELS_END, render_models(models))


def update_readme(readme: str, papers: Sequence[Paper]) -> str:
    """Return the README with its generated parts rebuilt from the papers."""
    readme = _replace_block(readme, PAPERS_START, PAPERS_END, render_papers(papers))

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


def join_names(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def build(
    data_path: Path, readme_path: Path, check: bool, models_path: Path | None = None
) -> int:
    """Rebuild or check the data files and the README. Without models_path, only the papers."""
    data_paths = [data_path] if models_path is None else [data_path, models_path]
    names = {path: display_path(path) for path in (*data_paths, readme_path)}
    readme_name = names[readme_path]

    try:
        old = {path: path.read_text(encoding="utf-8") for path in names}
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    papers: list[Paper] = []
    models: list[Model] = []
    invalid = False
    for path in data_paths:
        try:
            if path == data_path:
                papers = sort_papers(load_papers(old[path]))
            else:
                models = sort_models(load_models(old[path]))
        except DataError as error:
            for message in error.messages:
                print(f"{names[path]}: {message}", file=sys.stderr)
            print(f"Found {len(error.messages)} problem(s) in {names[path]}.", file=sys.stderr)
            invalid = True
    if invalid:
        return 1

    new = {data_path: dump_papers(papers)}
    try:
        new[readme_path] = update_readme(old[readme_path], papers)
        if models_path is not None:
            new[models_path] = dump_models(models)
            new[readme_path] = update_models(new[readme_path], models)
    except ValueError as error:
        print(f"{readme_name}: {error}", file=sys.stderr)
        return 1

    status = 0
    for message in lint_readme(new[readme_path]):
        print(f"{readme_name}: {message}", file=sys.stderr)
        status = 1

    if check:
        for path in data_paths:
            if new[path] != old[path]:
                print(
                    f"{names[path]} is not sorted or not in the standard layout. "
                    f"Run `{BUILD_COMMAND}` to rewrite it.",
                    file=sys.stderr,
                )
                status = 1
        if new[readme_path] != old[readme_path]:
            data_names = join_names([names[path] for path in data_paths])
            print(
                f"{readme_name} does not match {data_names}. Its generated sections are "
                f"built from the data: edit the data and run `{BUILD_COMMAND}`.",
                file=sys.stderr,
            )
            status = 1
    else:
        try:
            for path in (*data_paths, readme_path):
                if new[path] != old[path]:
                    path.write_text(new[path], encoding="utf-8")
                    print(f"Updated {names[path]}.")
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2

    if status == 0:
        counts = f"{len(papers)} papers"
        if models_path is not None:
            counts += f" and {len(models)} foundation models"
        print(f"{counts}. {join_names(list(names.values()))} are up to date.")
    return status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build README.md from the data files.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="write nothing; fail when the data or the README is not up to date",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="paper data file")
    parser.add_argument(
        "--models", type=Path, default=DEFAULT_MODELS, help="foundation model data file"
    )
    parser.add_argument("--readme", type=Path, default=DEFAULT_README, help="README file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return build(args.data.resolve(), args.readme.resolve(), args.check, args.models.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
