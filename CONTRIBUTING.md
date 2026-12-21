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
- **Open a pull request.** Follow the format below, run the build, and describe where the entry comes from.

Corrections to existing entries, such as a broken link, a missing code repository, or a wrong date, can be sent the same way.

## Adding a paper

Papers live in [`data/papers.yaml`](data/papers.yaml). The Papers section of `README.md` is generated from that file, so do not edit it by hand.

Add an entry anywhere in `data/papers.yaml`:

```yaml
- title: "Paper Title"
  url: "https://arxiv.org/abs/0000.00000"
  date: 2026-03-05
  authors: "First Author, et al."
  venue: "ICLR 2026"
  topics: [transformers, multivariate]
  links:
    - label: "Official Code - ModelName"
      url: "https://github.com/owner/repo"
```

- **`title`.** The full paper title.
- **`url`.** Prefer the arXiv abstract page (`https://arxiv.org/abs/...`, without a version suffix). When there is no arXiv version, link to the proceedings page or the DOI.
- **`date`.** Written as `YYYY-MM-DD`.
  - For a paper on arXiv, use the date of its first arXiv version (v1), so that the year is the year the paper first came out. Do not change it when the paper is revised.
  - For a paper that is only in proceedings, use the first day of the conference, or the online publication date for a journal.
  - For a paper that reached arXiv in a later year than its venue, use the date of the venue in the same way, so that the paper is not listed after the year it was published. The build rejects a date in a later year than the venue.
- **`authors`.** The first author followed by `et al.`
- **`venue`.** Optional. Where the paper was published, as the common abbreviation and the year, such as `NeurIPS 2024`, `KDD 2025` or `TMLR 2025`. For a journal, use the year of the volume. For a paper outside the main track, add the track after the year, such as `NeurIPS 2024 Workshop` or `EMNLP 2025 Findings`. Add it only when the acceptance is confirmed by the proceedings, the venue's website, or the authors' note on arXiv, and leave the key out otherwise.
- **`topics`.** One to three keys from the [list of topics](#topics), in any order. The website filters the papers by them.
- **`links`.** Optional. Add it when there is an official code repository, and leave the key out otherwise. Use the label `Official Code - Name`.

Then run the build:

```bash
pip install -r requirements.txt
python3 scripts/build_readme.py
```

The build validates every entry and reports problems with their line numbers, including a paper whose title or link is already in the list and a topic that is not in the list of topics. It then sorts `data/papers.yaml` newest first, rewrites it in a fixed layout, and regenerates the paper list, the paper counts, the year links and the topic links in `README.md`. Commit both files.

### Topics

Give a paper a topic when a reader who filters by that topic would expect to find the paper. Decide from the abstract, and choose what the paper is mainly about: one or two topics is usual, and three is the limit.

- A paper that introduces a general deep learning method, such as Mamba or the Kolmogorov-Arnold network, gets the topic of its model family only.
- A model that handles several tasks at once gets topics for its method, not one topic for each task.
- A survey, position paper or benchmark gets `survey` or `benchmark`, plus the topic it is about.

| Key | Name on the website | What it covers |
| --- | --- | --- |
| `foundation-models` | Foundation models | Pretrained models that forecast series from data sets they were not trained on, and work that adapts, evaluates or analyses such models or builds their pretraining data. Pre-training on the data set that the model is then tested on is `representation-learning`. |
| `llm` | Large language models | A pretrained language model as the forecaster, as a backbone that is aligned or fine-tuned, for reasoning or question answering about series, or as an agent. |
| `multimodal` | Multimodal | Series combined with text, images or another modality, and series turned into images for a vision model. |
| `transformers` | Transformers | An attention-based architecture for time series as the main contribution, or an analysis of Transformers for time series. Not for a foundation model or a language model method that only has a Transformer backbone. |
| `linear-mlp` | Linear and MLP models | Linear models, MLPs, MLP-Mixers, Kolmogorov-Arnold networks and fully connected stacks such as N-BEATS. |
| `cnn-rnn` | CNNs and RNNs | Convolutional and recurrent architectures, such as TCN, LSTM, GRU, xLSTM, RWKV and spiking networks. |
| `state-space` | Mamba and state space models | Mamba and other state space models as the architecture. |
| `gnn` | Graph neural networks | Graph and hypergraph neural networks. |
| `generative` | Diffusion and generative models | Diffusion models, flow matching, VAEs, GANs and normalizing flows, and time series generation. |
| `probabilistic` | Probabilistic forecasting | Forecasts as distributions, quantiles, samples or intervals, conformal prediction, calibration and uncertainty quantification. Not for a model whose output only happens to be quantiles. |
| `multivariate` | Cross-variable modeling | How the variables depend on each other: channel-independent and channel-dependent strategies, exogenous variables and covariates, and high-dimensional series. Not for a paper that only uses multivariate data sets. |
| `decomposition` | Decomposition and frequency | Seasonal-trend decomposition, frequency-domain and wavelet methods, periodicity, and multi-scale modeling. |
| `distribution-shift` | Distribution shift | Non-stationarity, normalization against shift, concept drift, and online, test-time and domain adaptation. |
| `irregular` | Irregular and missing data | Irregularly sampled series, missing values, imputation, and continuous-time models such as neural ODEs. |
| `spatio-temporal` | Spatio-temporal | Series tied to locations or a sensor network, such as traffic, weather, air quality and urban flow. |
| `efficiency` | Efficient models | Lightweight models, distillation, pruning and low-cost inference, when small size or low cost is the point of the paper. |
| `training` | Training and loss functions | Loss functions, training objectives and strategies, data augmentation, meta-learning, and robustness to noisy training data. |
| `representation-learning` | Representation learning | Self-supervised and contrastive learning, masked modeling, and pre-training within a data set. |
| `interpretability` | Interpretability and causality | Explanations of forecasts, models built to be interpretable, and causal discovery and inference. |
| `automl` | AutoML and model selection | AutoML, architecture search, hyperparameter optimization, model selection, ensembles of forecasters, and forecasting tools. |
| `anomaly-detection` | Anomaly detection | Anomaly detection as a main task of the paper. |
| `classification` | Classification | Classification as a main task of the paper, and segmentation and alignment of series. |
| `survey` | Surveys and position papers | Surveys, reviews, tutorials and position papers. |
| `benchmark` | Benchmarks and datasets | Benchmarks, data sets, evaluation methods and large empirical comparisons. |
| `finance` | Finance | Stock prices, returns, volatility and other financial series. |

The list of topics is fixed so that the filter stays useful. To propose a new topic, open an issue and name the papers in the list that it would cover.

## Adding or correcting a foundation model

The table in the Foundation Model Comparison section of `README.md` is generated from [`data/foundation_models.yaml`](data/foundation_models.yaml), so do not edit it by hand. Each entry is one model generation:

```yaml
- name: "Model Name"
  organization: "Organization"
  released: "2026-03"
  url: "https://arxiv.org/abs/0000.00000"
  architecture: "Decoder-only Transformer"
  parameters: "10M, 100M"
  data: "Corpus name, 100B time points"
  inputs: "Multivariate, covariates"
  output: "Quantiles"
  license: "Apache-2.0"
  commercial_use: "Allowed"
  note: "One or two sentences about what a reader would otherwise get wrong."
  links:
    - label: "Weights"
      url: "https://huggingface.co/owner/model"
    - label: "Code"
      url: "https://github.com/owner/repo"
```

- **`name`.** One entry for each generation, such as `Chronos` and `Chronos-2`. The sizes of one generation share an entry.
- **`organization`.** The companies or universities that released the model.
- **`released`.** The month of the first arXiv version of the paper, written as `"YYYY-MM"`. For a model that has no paper, or whose weights came out before the paper, use the month the weights were published.
- **`url`.** The paper, or the model card when there is no paper. A paper linked here must also be in `data/papers.yaml`.
- **`architecture`.** A few words, such as `Decoder-only Transformer on patches`.
- **`parameters`.** The total parameters of each released size, such as `28M, 120M` or `8M to 709M, 5 sizes`. Write `Not disclosed` when the number is not public.
- **`data`.** The pretraining corpus as the paper or the model card describes it.
- **`inputs`.** What the pretrained model reads without fine-tuning: `Univariate`, `Univariate, covariates`, `Multivariate` or `Multivariate, covariates`.
- **`output`.** The form of the forecast: `Point`, `Intervals`, `Quantiles`, `Samples` or `Distribution`. The Foundation Model Comparison section of `README.md` explains each value.
- **`license`.** The license of the released weights, which can differ from the license of the code. Write `Proprietary` when no weights are released.
- **`commercial_use`.** What the license of the weights means for commercial use. The website shows it as a label and filters by it.
  - `Allowed`: the license allows commercial use, as Apache-2.0 and MIT do.
  - `Limited`: the license allows it only under a condition, such as a revenue limit. State the condition in `note`.
  - `Not allowed`: the license is for non-commercial use.
  - `API only`: no weights are released, so `license` is `Proprietary`.
- **`note`.** Optional. It is printed under the table. Use it for a restriction in the license or another fact that the cells cannot hold.
- **`links`.** Optional. Use the labels `Weights`, `Code` and `API`.

Take every value from the paper, the model card or the license file, and name these sources in the pull request. Leave a model out when a value cannot be checked. Then run `python3 scripts/build_readme.py` and commit `data/foundation_models.yaml` and `README.md`.

## Other sections

The other sections are edited directly in `README.md`. An entry is a linked name, followed by an indented one-sentence description where the section uses one:

```markdown
- [Name](https://example.com)

  - `Name` is a one-sentence description of what it is.

```

Keep each of these sections in alphabetical order. Use `-` for list items and two spaces to indent.

In Benchmarks and Datasets, every entry has a description, and a test checks this and the order. Link the name to the place where the benchmark or the data can be used: the leaderboard, the repository or the dataset page. Say in the description what it contains, such as the number of datasets, series or tasks and the domains, and take every number from the paper, the repository or the dataset card. Links to the paper, the code or the leaderboard can follow the description:

```markdown
- [Name](https://example.com)

  - `Name` has 100 forecasting tasks in seven domains. [Code](https://example.com/code) · [Paper](https://arxiv.org/abs/0000.00000)

```

Datasets has three groups: pretraining corpora, forecasting datasets, and data for classification, anomaly detection and irregular series. Add a dataset to the group it fits and keep the group in alphabetical order. A library that loads datasets belongs in Libraries.

The Start Here section is a hand-picked reading path, kept short on purpose. Every paper in it must also be in `data/papers.yaml`, and its title, link and venue must be the same in both places; a test checks this. To propose a change to the selection, open an issue first.

## The website

The [website](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/) is built from the same data files and is redeployed whenever they change on `main`, so a paper or a model needs no extra step to appear there. It has:

- the paper search, built from `data/papers.yaml`,
- the [foundation model comparison](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/models.html), built from `data/foundation_models.yaml`, and
- the [venue pages](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/), built from the `venue` of each paper. A venue and year, such as NeurIPS 2024, get their own page once the list has 5 of their papers, and a workshop paper is on the page of its conference.

The pages, styles and scripts are the static files in `site/`. The venue pages are written by the build from the template in `site/templates/`. To preview the website locally:

```bash
python3 scripts/build_site.py
python3 -m http.server 8000 --directory _site
```

Then open <http://localhost:8000>.

## Run the checks

```bash
python3 scripts/build_readme.py --check
python3 -m unittest discover -s tests
```

`--check` writes nothing and fails when `data/papers.yaml` or `data/foundation_models.yaml` is invalid or unsorted, when `README.md` does not match them, or when `README.md` has formatting problems such as trailing whitespace or `*` list markers. The same checks run on every pull request that changes the list.

## License

By contributing, you agree that your changes to the list are licensed under [CC BY 4.0](LICENSE) and your changes to the code under the [MIT License](LICENSE-CODE).
