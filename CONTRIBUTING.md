# Contributing

Suggestions and corrections are welcome. This list is curated: every entry is checked against its source before it is merged, so a suggestion may be declined when it is out of scope or cannot be verified.

## What belongs here

The list primarily covers time series forecasting with deep learning. It also covers adjacent time series tasks, including anomaly detection, classification, imputation, generation, and representation learning.

A paper is a good fit when it:

- is about time series, not a general method that only uses a time series dataset as one of several examples,
- is publicly readable on arXiv, in conference or journal proceedings, or on OpenReview, and
- has not been added already. Search `README.md` for the title and for the arXiv ID before you suggest it.

Libraries, datasets, benchmarks, courses, books, blogs, tutorials, and competitions are welcome in their own sections.

## How to contribute

- **Open an issue.** Use the "Suggest a paper" or "Suggest a resource" form. This is the quickest way if you do not want to edit the list yourself.
- **Open a pull request.** Edit `README.md` following the format below, run the checks, and describe where the entry comes from.

Corrections to existing entries, such as a broken link, a missing code repository, or a wrong date, can be sent the same way.

## Paper entry format

Papers are listed under `## Papers`, grouped by year, newest first.

```markdown
- [Paper Title](https://arxiv.org/abs/0000.00000)

  - 05 Mar 2026, First Author, et al.

  - [[Official Code - ModelName](https://github.com/owner/repo)]

```

- **Title line.** The full paper title, linked to the paper. Prefer the arXiv abstract page (`https://arxiv.org/abs/...`, without a version suffix). When there is no arXiv version, link to the proceedings page or the DOI.
- **Date line.** `DD Mon YYYY` with a two-digit day and a three-letter English month, followed by the first author and `et al.`
  - For a paper on arXiv, use the date of its latest arXiv version.
  - For a paper that is only in proceedings, use the first day of the conference, or the online publication date for a journal.
- **Links line.** Optional. Add it when there is an official code repository, and omit the line otherwise. Use `[[Official Code - Name](url)]`, and separate several links with a single space.
- **Position.** Place the entry under the year of its date, so that dates within a year run from newest to oldest.
- **Spacing.** Keep one blank line between the lines of an entry and between entries. Use `-` for list items and two spaces to indent.

## Other sections

Entries in the other sections are a linked name, followed by an indented one-sentence description where the section uses one:

```markdown
- [Name](https://example.com)

  - `Name` is a one-sentence description of what it is.

```

Keep each of these sections in alphabetical order.

## Run the checks

The checks need only Python 3 and no extra packages:

```bash
python3 scripts/update_paper_stats.py
python3 scripts/check_readme_format.py
python3 -m unittest discover -s tests
```

`update_paper_stats.py` regenerates the paper count table under `## Papers`. Do not edit that table by hand. `check_readme_format.py` reports any entry that does not follow the format above, or that repeats the title or link of a paper already in the list, with its line number. The same checks run on every pull request that changes the list.

## License

By contributing, you agree that your changes to the list are licensed under [CC BY 4.0](LICENSE) and your changes to the code under the [MIT License](LICENSE-CODE).
