<div align="center">

# Time Series Forecasting and Deep Learning

A curated, searchable list of deep learning papers and resources for time series forecasting.

[![GitHub Repo stars](https://img.shields.io/github/stars/DaoSword/Time-Series-Forecasting-and-Deep-Learning?style=flat-square)](https://github.com/DaoSword/Time-Series-Forecasting-and-Deep-Learning)
[![GitHub forks](https://img.shields.io/github/forks/DaoSword/Time-Series-Forecasting-and-Deep-Learning?style=flat-square)](https://github.com/DaoSword/Time-Series-Forecasting-and-Deep-Learning/forks)
[![Papers](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fdaosword.github.io%2FTime-Series-Forecasting-and-Deep-Learning%2Fpapers.json&query=%24.papers.length&label=papers&color=3157d5&style=flat-square)](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/)
[![GitHub last commit](https://img.shields.io/github/last-commit/DaoSword/Time-Series-Forecasting-and-Deep-Learning?style=flat-square)](https://github.com/DaoSword/Time-Series-Forecasting-and-Deep-Learning/commits/main)
[![License: CC BY 4.0](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey?style=flat-square)](LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat-square)](CONTRIBUTING.md)

**[Search the papers](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/)** · [Compare foundation models](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/models.html) · [Papers by venue](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/) · [Start here](#Start-Here) · [Papers](#Papers) · [Libraries](#Libraries) · [Datasets](#Datasets) · [Contribute](#Contributing)

<a href="https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/website-dark.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/website-light.png" />
    <img alt="The website, showing the papers on foundation models" src="assets/website-light.png" width="860" />
  </picture>
</a>

</div>

## What Is Here

- **Papers from 2017 to today**, newest first. Each one has its first author and date, and where they exist its publication venue and official code.
- **A [website](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/)** that searches the papers by keyword and filters them by topic, year, venue and code availability.
- **[Venue roundups](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/):** the papers from NeurIPS, ICML, ICLR, AAAI and KDD, one page for each year, grouped by topic.
- **A [reading path](#Start-Here)** through the papers that shaped the field, for anyone new to it.
- **A [comparison of time series foundation models](#Foundation-Model-Comparison):** architecture, size, pretraining data, inputs, forecast type and license, each checked against the paper, the model card and the license file. On the website it is a [table you can sort and filter](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/models.html).
- **More than papers:** [benchmarks](#Benchmarks), [libraries](#Libraries), [datasets](#Datasets), [courses](#Courses), [books](#Books), [competitions](#Competitions) and [tutorials](#Tutorials).
- **Open data:** the paper list is one file, [`data/papers.yaml`](data/papers.yaml), also served as [JSON](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/papers.json). The model comparison is [`data/foundation_models.yaml`](data/foundation_models.yaml), also served as [JSON](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/models.json). Duplicates are rejected when a paper is added, and every link is checked weekly.

If the list helps your work, a star helps other people find it.

## Table of Contents

- [Scope](#Scope)
- [Start Here](#Start-Here)
- [Foundation Model Comparison](#Foundation-Model-Comparison)
- [Applications](#Applications)
- [Benchmarks](#Benchmarks)
- [Papers](#Papers)
  - [2026](#2026)
  - [2025](#2025)
  - [2024](#2024)
  - [2023](#2023)
  - [2022](#2022)
  - [2021](#2021)
  - [2020](#2020)
  - [2019](#2019)
  - [2018](#2018)
  - [2017](#2017)
- [Blogs](#Blogs)
- [Competitions](#Competitions)
- [Courses](#Courses)
- [Libraries](#Libraries)
- [Datasets](#Datasets)
  - [Pretraining corpora](#Pretraining-corpora)
  - [Forecasting datasets](#Forecasting-datasets)
  - [Classification, anomaly detection and irregular data](#Classification-anomaly-detection-and-irregular-data)
- [Books](#Books)
- [Repositories](#Repositories)
- [Tutorials](#Tutorials)
- [Contributing](#Contributing)
- [License](#License)

## Scope

This collection primarily focuses on time series forecasting. It also covers adjacent time series tasks, including anomaly detection, classification, imputation, generation, and representation learning.

## Start Here

A short reading path through the papers that shaped deep learning for time series forecasting, oldest first within each group. All of them are in the [paper list](#Papers) below. The selection is a judgment call, so open an issue if something important is missing.

### Foundations

- [DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks](https://arxiv.org/abs/1704.04110) `IJF 2020`

  - `DeepAR` is an autoregressive recurrent network, trained across many related series, that outputs a full predictive distribution instead of a point forecast.

- [N-BEATS: Neural basis expansion analysis for interpretable time series forecasting](https://arxiv.org/abs/1905.10437) `ICLR 2020`

  - `N-BEATS` is a deep stack of fully connected blocks with backward and forward residual links. It showed that a pure deep learning model with no time-series-specific components could beat the winner of the M4 competition.

- [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363) `IJF 2021`

  - `TFT` combines recurrent layers and attention for multi-horizon forecasting with static covariates and known future inputs, and shows which variables and time steps drive a forecast.

### Transformers for long-horizon forecasting

- [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436) `AAAI 2021`

  - `Informer` makes Transformers practical for long sequences with ProbSparse attention and a decoder that predicts the whole horizon in one pass. It also introduced the ETT datasets that most later papers evaluate on.

- [Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://arxiv.org/abs/2106.13008) `NeurIPS 2021`

  - `Autoformer` builds trend-seasonal decomposition into the network and replaces self-attention with an Auto-Correlation mechanism that connects similar sub-series.

- [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730) `ICLR 2023`

  - `PatchTST` uses patches of a series as tokens and processes every channel independently with shared weights. Both ideas became standard in later models, including foundation models.

- [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625) `ICLR 2024`

  - `iTransformer` inverts the usual design: the whole series of each variate becomes one token, so attention models the relations between variates and a feed-forward network models each series.

### Linear, MLP and convolutional models

- [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504) `AAAI 2023`

  - `DLinear`, a one-layer linear model with trend-seasonal decomposition, beat the Transformer forecasters of its time on the standard long-term benchmarks and reset what counts as a baseline.

- [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://arxiv.org/abs/2210.02186) `ICLR 2023`

  - `TimesNet` folds a series into 2D tensors along its main periods and applies 2D convolutions, as one backbone for forecasting, imputation, classification and anomaly detection.

- [Long-term Forecasting with TiDE: Time-series Dense Encoder](https://arxiv.org/abs/2304.08424) `TMLR 2023`

  - `TiDE` is an MLP encoder-decoder that handles covariates and matches Transformer models on long-term forecasting at a fraction of the cost.

- [TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting](https://arxiv.org/abs/2405.14616) `ICLR 2024`

  - `TimeMixer` is an all-MLP model that decomposes a series at several sampling scales and mixes the seasonal and trend parts across them.

### Diffusion models

- [Autoregressive Denoising Diffusion Models for Multivariate Probabilistic Time Series Forecasting](https://arxiv.org/abs/2101.12072) `ICML 2021`

  - `TimeGrad` is an early diffusion model for forecasting: it samples each time step from a denoising diffusion process conditioned on the state of a recurrent network.

- [CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation](https://arxiv.org/abs/2107.03502) `NeurIPS 2021`

  - `CSDI` is a score-based diffusion model conditioned on the observed values, built for probabilistic imputation and also usable for forecasting.

### Foundation models

- [Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2310.08278)

  - `Lag-Llama` is a decoder-only Transformer that uses lagged values as covariates and is pretrained on a large corpus of series for zero-shot probabilistic forecasting.

- [A decoder-only foundation model for time-series forecasting](https://arxiv.org/abs/2310.10688) `ICML 2024`

  - `TimesFM` is a patched decoder-only model from Google, pretrained on real and synthetic series, whose zero-shot forecasts come close to models trained on each dataset.

- [Unified Training of Universal Time Series Forecasting Transformers](https://arxiv.org/abs/2402.02592) `ICML 2024`

  - `Moirai` is a masked encoder that handles any number of variates and any frequency in one model, trained on the LOTSA archive released with it.

- [MOMENT: A Family of Open Time-series Foundation Models](https://arxiv.org/abs/2402.03885) `ICML 2024`

  - `MOMENT` is a family of open pretrained models for forecasting, classification, anomaly detection and imputation, released with the Time Series Pile of public data they are trained on.

- [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815) `TMLR 2024`

  - `Chronos` turns values into tokens by scaling and quantization and trains T5 language model architectures on them, with synthetic series added to the training data.

- [Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts](https://arxiv.org/abs/2409.16040) `ICLR 2025`

  - `Time-MoE` is a decoder-only family with a sparse mixture of experts, pretrained on Time-300B, a corpus of more than 300 billion time points.

- [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821)

  - `Chronos-2` extends Chronos from univariate series to multivariate series and covariates, which it handles zero-shot through in-context learning.

### Language models for forecasting

- [One Fits All:Power General Time Series Analysis by Pretrained LM](https://arxiv.org/abs/2302.11939) `NeurIPS 2023`

  - `GPT4TS` keeps the self-attention and feed-forward layers of a pretrained GPT-2 frozen and fine-tunes the rest, as one backbone for the main time series tasks.

- [Time-LLM: Time Series Forecasting by Reprogramming Large Language Models](https://arxiv.org/abs/2310.01728) `ICLR 2024`

  - `Time-LLM` reprograms patches of a series into text prototypes and adds a prompt prefix, so that a frozen language model produces the forecast.

- [Large Language Models Are Zero-Shot Time Series Forecasters](https://arxiv.org/abs/2310.07820) `NeurIPS 2023`

  - `LLMTime` encodes numbers as strings of digits, so that GPT-3 and LLaMA-2 forecast zero-shot by continuing the text.

- [Are Language Models Actually Useful for Time Series Forecasting?](https://arxiv.org/abs/2406.16964) `NeurIPS 2024`

  - An ablation study of forecasters built on language models: removing the language model, or replacing it with a basic attention layer, does not hurt the results and often improves them.

### Surveys and benchmarks

- [Transformers in Time Series: A Survey](https://arxiv.org/abs/2202.07125) `IJCAI 2023`

  - Reviews Transformer variants for time series, by how they change the network and by the task they are applied to.

- [Foundation Models for Time Series Analysis: A Tutorial and Survey](https://arxiv.org/abs/2403.14735) `KDD 2024`

  - Organizes foundation models for time series by architecture, pre-training, adaptation and data modality.

- [TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods](https://arxiv.org/abs/2403.20150) `VLDB 2024`

  - `TFB` compares statistical, machine learning and deep learning methods on univariate and multivariate datasets in one pipeline built to avoid common evaluation pitfalls.

- [Deep Time Series Models: A Comprehensive Survey and Benchmark](https://arxiv.org/abs/2407.13278) `TPAMI 2026`

  - Reviews deep time series models by basic module and architecture, and benchmarks them across tasks with the Time Series Library (`TSLib`).

## Foundation Model Comparison

Pretrained models that forecast series they were not trained on, one row for each model generation, newest first. Every value comes from the paper, the model card or the license file of the model, as of December 2026. The table describes the models and does not rank their accuracy; for that, see the leaderboards under [Benchmarks](#Benchmarks).

The [website](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/models.html) has the same table with a column for each value. There you can sort the models by release date, name or size, and filter them by inputs, forecast type and what the license means for commercial use.

<!-- MODELS_START -->
<!-- Generated from data/foundation_models.yaml by scripts/build_readme.py. Do not edit this section by hand. -->

| Model | Architecture | Parameters | Pretraining data | Inputs and forecast | License and links |
| --- | --- | --- | --- | --- | --- |
| [Chronos-3](https://huggingface.co/amazon/chronos-3-base)<br>Amazon<br>Dec 2026 | Encoder-only Transformer with time and group attention | 25M to 1.5B, 5 sizes | Real and synthetic series | Multivariate, covariates<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/amazon/chronos-3-base) · [Code](https://github.com/amazon-science/chronos-forecasting) |
| [Timestral](https://arxiv.org/abs/2610.37585)<br>Mistral AI<br>Oct 2026 | Transformer with time and variate attention | 5M to 209M, 4 sizes | Synthetic series, then real and synthetic series | Multivariate, covariates<br>Quantiles | Modified MIT<br>[Weights](https://huggingface.co/mistralai/Timestral-209M) · [Code](https://github.com/mistralai/timestral) |
| [TimesFM 3.0](https://huggingface.co/google/timesfm-3.0-pytorch)<br>Google<br>Aug 2026 | Stacked mixing Transformer with variate attention | 331M | GIFT-Eval Pretrain, Wikipedia page views, Google Trends, synthetic series | Multivariate, covariates<br>Quantiles | TimesFM Non-Commercial License v1.0<br>[Weights](https://huggingface.co/google/timesfm-3.0-pytorch) · [Code](https://github.com/google-research/timesfm) |
| [TiRex-2](https://arxiv.org/abs/2607.01204)<br>NXAI<br>Jun 2026 | xLSTM with a group-attention variate mixer | 83M | Chronos data, synthetic series, subset of GIFT-Eval Pretrain | Multivariate, covariates<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/NX-AI/TiRex-2) · [Code](https://github.com/NX-AI/tirex-2) |
| [Toto 2.0](https://arxiv.org/abs/2605.20119)<br>Datadog<br>Apr 2026 | Decoder-only Transformer alternating time and variate attention | 4M to 2.5B, 5 sizes | Up to 5.04T points: Datadog telemetry, synthetic series | Multivariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/Datadog/Toto-2.0-313m) · [Code](https://github.com/DataDog/toto) |
| [Timer-S1](https://arxiv.org/abs/2603.04791)<br>Tsinghua University, ByteDance<br>Mar 2026 | Decoder-only Transformer with a mixture of experts and serial-token prediction | 8.3B | TimeBench, 1 trillion time points | Univariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/bytedance-research/Timer-S1) |
| [PatchTST-FM](https://arxiv.org/abs/2602.06909)<br>IBM, Rensselaer Polytechnic Institute<br>Feb 2026 | Encoder-only Transformer on patches | 258M, 385M | Subset of GIFT-Eval Pretrain, synthetic series | Univariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/ibm-granite/granite-timeseries-patchtst-fm-r2) · [Code](https://github.com/ibm-granite/granite-tsfm) |
| [TTM r3](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3)<br>IBM<br>Feb 2026 | Mixture of MLP-Mixer experts with a router | 1M to 35M | Subsets of GIFT-Eval Pretrain and GIFT-Eval Train, synthetic series | Univariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3) · [Code](https://github.com/ibm-granite/granite-tsfm) |
| [Chronos-2](https://arxiv.org/abs/2510.15821)<br>Amazon<br>Oct 2025 | Encoder-only Transformer with time and group attention | 28M, 120M | Subsets of the Chronos data and GIFT-Eval Pretrain, synthetic series | Multivariate, covariates<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/amazon/chronos-2) · [Code](https://github.com/amazon-science/chronos-forecasting) |
| [TempoPFN](https://arxiv.org/abs/2510.25502)<br>University of Freiburg<br>Oct 2025 | Linear RNN (GatedDeltaProduct) | 38M | Synthetic series only | Univariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/AutoML-org/TempoPFN) · [Code](https://github.com/automl/TempoPFN) |
| [Kairos](https://arxiv.org/abs/2509.25826)<br>ShanghaiTech University, Ant Group<br>Sep 2025 | Transformer with mixed patch sizes and a multi-patch decoder | 10M, 23M, 50M | PreSTS, over 300B time points | Univariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/mldi-lab/Kairos_50m) · [Code](https://github.com/foundation-model-research/Kairos) |
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch)<br>Google<br>Sep 2025 | Decoder-only Transformer on patches | 200M, plus a 30M quantile head | GIFT-Eval Pretrain, Wikimedia page views, Google Trends, synthetic series | Univariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/google/timesfm-2.5-200m-pytorch) · [Code](https://github.com/google-research/timesfm) |
| [FlowState](https://arxiv.org/abs/2508.05287)<br>IBM<br>Aug 2025 | State space model encoder with a functional basis decoder | 9.1M, 18.5M | GIFT-Eval Pretrain, Chronos data, synthetic series | Univariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/ibm-granite/granite-timeseries-flowstate-r1) · [Code](https://github.com/ibm-granite/granite-tsfm) |
| [Moirai 2.0](https://arxiv.org/abs/2511.11698)<br>Salesforce<br>Aug 2025 | Decoder-only Transformer with multi-token prediction | 11M | 36M series: GIFT-Eval Pretrain, Chronos mixup, KernelSynth, internal Salesforce data | Univariate<br>Quantiles | CC BY-NC 4.0<br>[Weights](https://huggingface.co/Salesforce/moirai-2.0-R-small) · [Code](https://github.com/SalesforceAIResearch/uni2ts) |
| [TiRex](https://arxiv.org/abs/2505.23719)<br>NXAI<br>May 2025 | xLSTM | 35M | Chronos data with TSMixup, synthetic series, subset of GIFT-Eval Pretrain | Univariate<br>Quantiles | NXAI Community License<br>[Weights](https://huggingface.co/NX-AI/TiRex) · [Code](https://github.com/NX-AI/tirex) |
| [Toto](https://arxiv.org/abs/2505.14766)<br>Datadog<br>May 2025 | Decoder-only Transformer with factorized time and variate attention | 151M | 2.36T points: Datadog metrics, GIFT-Eval Pretrain, Chronos data, synthetic series | Multivariate<br>Distribution | Apache-2.0<br>[Weights](https://huggingface.co/Datadog/Toto-Open-Base-1.0) · [Code](https://github.com/DataDog/toto) |
| [Sundial](https://arxiv.org/abs/2502.00816)<br>Tsinghua University<br>Feb 2025 | Decoder-only Transformer with a flow-matching head | 128M | TimeBench, 1 trillion time points | Univariate<br>Samples | Apache-2.0<br>[Weights](https://huggingface.co/thuml/sundial-base-128m) · [Code](https://github.com/thuml/Sundial) |
| [TabPFN-TS](https://arxiv.org/abs/2501.02945)<br>University of Freiburg, Prior Labs<br>Jan 2025 | Tabular Transformer (TabPFN-v2) on time features | 11M | Synthetic tables, no time series | Univariate, covariates<br>Quantiles | Prior Labs License<br>[Weights](https://huggingface.co/Prior-Labs/TabPFN-v2-reg) · [Code](https://github.com/PriorLabs/tabpfn-time-series) |
| [TimesFM 2.0](https://huggingface.co/google/timesfm-2.0-500m-pytorch)<br>Google<br>Dec 2024 | Decoder-only Transformer on patches | 500M | TimesFM 1.0 data and a subset of LOTSA | Univariate<br>Point | Apache-2.0<br>[Weights](https://huggingface.co/google/timesfm-2.0-500m-pytorch) · [Code](https://github.com/google-research/timesfm) |
| [Chronos-Bolt](https://huggingface.co/amazon/chronos-bolt-base)<br>Amazon<br>Nov 2024 | T5 encoder-decoder on patches | 9M to 205M, 4 sizes | Nearly 100B observations | Univariate<br>Quantiles | Apache-2.0<br>[Weights](https://huggingface.co/amazon/chronos-bolt-base) · [Code](https://github.com/amazon-science/chronos-forecasting) |
| [Moirai-MoE](https://arxiv.org/abs/2410.10469)<br>Salesforce<br>Oct 2024 | Decoder-only Transformer with a sparse mixture of experts | 117M, 935M | LOTSA, over 27B observations | Multivariate, covariates<br>Distribution | CC BY-NC 4.0<br>[Weights](https://huggingface.co/Salesforce/moirai-moe-1.0-R-base) · [Code](https://github.com/SalesforceAIResearch/uni2ts) |
| [Time-MoE](https://arxiv.org/abs/2409.16040)<br>Xiaohongshu, Princeton University, Squirrel Ai Learning, Griffith University<br>Sep 2024 | Decoder-only Transformer with a sparse mixture of experts | 113M, 453M | Time-300B, over 300B time points | Univariate<br>Point | Apache-2.0<br>[Weights](https://huggingface.co/Maple728/TimeMoE-200M) · [Code](https://github.com/Time-MoE/Time-MoE) |
| [VisionTS](https://arxiv.org/abs/2408.17253)<br>Zhejiang University, State Street, Salesforce<br>Aug 2024 | Masked autoencoder for images, applied to series drawn as images | 112M | ImageNet images, no time series | Univariate<br>Point | CC BY-NC 4.0<br>[Weights](https://github.com/facebookresearch/mae) · [Code](https://github.com/Keytoyze/VisionTS) |
| [Chronos](https://arxiv.org/abs/2403.07815)<br>Amazon<br>Mar 2024 | T5 encoder-decoder on quantized values | 8M to 709M, 5 sizes | Public datasets with TSMixup, KernelSynth synthetic series | Univariate<br>Samples | Apache-2.0<br>[Weights](https://huggingface.co/amazon/chronos-t5-large) · [Code](https://github.com/amazon-science/chronos-forecasting) |
| [Moirai](https://arxiv.org/abs/2402.02592)<br>Salesforce<br>Feb 2024 | Masked encoder Transformer with any-variate attention | 14M, 91M, 311M | LOTSA, over 27B observations | Multivariate, covariates<br>Distribution | CC BY-NC 4.0<br>[Weights](https://huggingface.co/Salesforce/moirai-1.1-R-large) · [Code](https://github.com/SalesforceAIResearch/uni2ts) |
| [MOMENT](https://arxiv.org/abs/2402.03885)<br>Carnegie Mellon University<br>Feb 2024 | T5 encoder trained to reconstruct masked patches | 40M, 125M, 385M | Time Series Pile: 13M series, 1.23B timestamps | Univariate<br>Point | MIT<br>[Weights](https://huggingface.co/AutonLab/MOMENT-1-large) · [Code](https://github.com/moment-timeseries-foundation-model/moment) |
| [Timer](https://arxiv.org/abs/2402.02368)<br>Tsinghua University<br>Feb 2024 | Decoder-only Transformer | 84M | 260B time points | Univariate<br>Point | Apache-2.0<br>[Weights](https://huggingface.co/thuml/timer-base-84m) · [Code](https://github.com/thuml/Large-Time-Series-Model) |
| [TTM](https://arxiv.org/abs/2401.03955)<br>IBM<br>Jan 2024 | MLP-Mixer with adaptive patching | 1M to 5M | Monash and LibCity datasets, up to 1B samples | Univariate<br>Point | Apache-2.0<br>[Weights](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2) · [Code](https://github.com/ibm-granite/granite-tsfm) |
| [Lag-Llama](https://arxiv.org/abs/2310.08278)<br>ServiceNow, Morgan Stanley, Mila<br>Oct 2023 | Decoder-only Transformer on lagged values | 2.4M | 7,965 series, 352M data windows | Univariate<br>Distribution | Apache-2.0<br>[Weights](https://huggingface.co/time-series-foundation-models/Lag-Llama) · [Code](https://github.com/time-series-foundation-models/lag-llama) |
| [TimeGPT-1](https://arxiv.org/abs/2310.03589)<br>Nixtla<br>Oct 2023 | Encoder-decoder Transformer | Not disclosed | Over 100B data points from public series | Univariate, covariates<br>Intervals | Proprietary<br>[API](https://docs.nixtla.io/) |
| [TimesFM 1.0](https://arxiv.org/abs/2310.10688)<br>Google<br>Oct 2023 | Decoder-only Transformer on patches | 200M | About 100B time points: Google Trends, Wikipedia page views, synthetic series | Univariate<br>Point | Apache-2.0<br>[Weights](https://huggingface.co/google/timesfm-1.0-200m) · [Code](https://github.com/google-research/timesfm) |

Notes:

- **Timestral**: The license gives no rights to a company with more than 20 million US dollars of monthly revenue. Such a company needs a commercial license. The code is Apache-2.0.
- **TimesFM 3.0**: The code is Apache-2.0. Commercial use of the model is offered through Google Cloud.
- **Timer-S1**: 0.75B parameters are active for a token.
- **PatchTST-FM**: The 385M model (r2) is under OpenMDW-1.0 or Apache-2.0. The first release, `ibm-research/patchtst-fm-r1`, is under CC BY-NC-SA 4.0.
- **TTM r3**: The first release, `ibm-research/ttm-r3`, is under CC BY-NC-SA 4.0.
- **TiRex**: A company with more than 100 million euros of annual revenue needs a commercial license to use it in a commercial product or service.
- **TabPFN-TS**: The license is Apache-2.0 with an attribution requirement and covers the TabPFN-v2 weights of the paper. Since version 1.3.0 the package runs newer TabPFN models by default. The weights of TabPFN-3.5, its local default, are for non-commercial use.
- **Moirai-MoE**: A token uses 2 of the 32 experts, so 11M and 86M parameters are active.
- **Time-MoE**: 50M and 200M parameters are active for a token, which gives the checkpoints their names.
- **VisionTS**: The weights are the MAE checkpoint of Meta, which is CC BY-NC 4.0. The VisionTS code is MIT.
- **MOMENT**: Forecasting needs a linear head trained on the target data.
- **Timer**: The numbers describe the released checkpoint. The paper pretrains on up to 1B time points.
- **TTM**: Channel mixing and exogenous variables are available after fine-tuning.

<!-- MODELS_END -->

How to read the table:

- **Model** links to the paper, or to the model card when there is no paper. Under the name are the organization and the release month. That month is the first arXiv version of the paper. For a model that has no paper, or whose weights came out before the paper, it is the month the weights were published.
- **Parameters** are the total parameters of each released size.
- **Pretraining data** is the corpus as the paper or the model card describes it.
- **Inputs** are what the pretrained model reads without fine-tuning. A `Univariate` model forecasts each series on its own, and a `Multivariate` model forecasts related series together. With `covariates`, the model also reads other variables that help the forecast.
- **Forecast** is the form of the output. `Point` is one value for each step. `Intervals` is a point forecast with prediction intervals from conformal prediction. `Quantiles`, `Samples` and `Distribution` are probabilistic forecasts, given as fixed quantile levels, as sample paths or as the parameters of a distribution.
- **License** is the license of the released weights, which can differ from the license of the code. `Proprietary` means that no weights are released. Read the license text before you use a model in a product.

The table lists general-purpose forecasting models that have a paper or a model card, and that anyone can use through released weights or a public API. It is a selection and not a complete list. To add a model or correct a value, edit [`data/foundation_models.yaml`](data/foundation_models.yaml) as [CONTRIBUTING.md](CONTRIBUTING.md) describes.

## Applications

- [TimeGPT](https://docs.nixtla.io/)

  - Nixtla’s `TimeGPT` is a generative pre-trained forecasting model for time series data.

## Benchmarks

Public benchmarks for forecasting and for the adjacent tasks, in alphabetical order. Each number comes from the paper, the repository or the dataset card, as of December 2026.

- [BOOM](https://huggingface.co/datasets/Datadog/BOOM)

  - `BOOM` is a benchmark of observability metrics from Datadog's own systems: 2,807 series with 32,887 variates and about 350 million points. [Leaderboard](https://huggingface.co/spaces/Datadog/BOOM) · [Paper](https://arxiv.org/abs/2505.14766)

- [BuildingsBench](https://github.com/NatLabRockies/BuildingsBench)

  - `BuildingsBench` tests short-term load forecasting on more than 1,900 real buildings, zero-shot and after fine-tuning, and comes with Buildings-900K, a pretraining set of 900,000 simulated buildings. [Paper](https://arxiv.org/abs/2307.00142)

- [Context is Key](https://github.com/ServiceNow/context-is-key-forecasting)

  - `Context is Key` pairs numerical series with written context, and every task needs the text to be solved. [Website](https://servicenow.github.io/context-is-key-forecasting/) · [Data](https://huggingface.co/datasets/ServiceNow/context-is-key) · [Paper](https://arxiv.org/abs/2410.18959)

- [fev-bench](https://huggingface.co/spaces/autogluon/fev-bench)

  - `fev-bench` has 100 forecasting tasks in seven domains, 46 of them with covariates, and reports win rates and skill scores with bootstrapped confidence intervals. [Code](https://github.com/autogluon/fev) · [Paper](https://arxiv.org/abs/2509.26468)

- [FinTSB](https://github.com/TongjiFinLab/FinTSB)

  - `FinTSB` is a benchmark for stock forecasting that sorts the data into four movement patterns and evaluates with trading constraints such as transaction fees. [Paper](https://arxiv.org/abs/2502.18834)

- [GIFT-Eval](https://huggingface.co/spaces/Salesforce/GIFT-Eval)

  - `GIFT-Eval` is a leaderboard for general forecasting models over 23 datasets with more than 144,000 series and 177 million points, in seven domains and 10 frequencies. [Code](https://github.com/SalesforceAIResearch/gift-eval) · [Paper](https://arxiv.org/abs/2410.10393)

- [ProbTS](https://github.com/microsoft/ProbTS)

  - `ProbTS` evaluates point and distributional forecasts over short and long horizons in one pipeline, for models trained on one dataset and for foundation models. [Paper](https://arxiv.org/abs/2310.07446)

- [QuitoBench](https://hq-bench.github.io/quito/)

  - `QuitoBench` balances its test data over eight regimes of trend, seasonality and forecastability, and is built on Quito, a corpus of application traffic from Alipay. [Code](https://github.com/alipay/quito) · [Paper](https://arxiv.org/abs/2603.26017)

- [TFB](https://github.com/decisionintelligence/TFB)

  - `TFB` compares statistical, machine learning and deep learning methods on 8,068 univariate series and 25 multivariate datasets from 10 domains. [Leaderboard](https://decisionintelligence.github.io/OpenTS/leaderboards/) · [Paper](https://arxiv.org/abs/2403.20150)

- [TIME](https://github.com/zqiao11/TIME)

  - `TIME` tests foundation models zero-shot on 98 forecasting tasks from 50 new datasets, chosen so that no test data leaks from pretraining. [Leaderboard](https://huggingface.co/spaces/Real-TSF/TIME-leaderboard) · [Paper](https://arxiv.org/abs/2602.12147)

- [TSB-AD](https://github.com/TheDatumOrg/TSB-AD)

  - `TSB-AD` is an anomaly detection benchmark of 1,070 curated series from 40 datasets. [Leaderboard](https://thedatumorg.github.io/TSB-AD/)

- [TSI-Bench](https://github.com/WenjieDu/Awesome_Imputation)

  - `TSI-Bench` compares 28 imputation algorithms on 8 datasets under different missing rates and patterns. [Paper](https://arxiv.org/abs/2406.12747)

- [WeatherBench 2](https://sites.research.google/weatherbench)

  - `WeatherBench 2` is a benchmark for global weather forecasts 1 to 14 days ahead, with an evaluation framework, ground truth and baseline data, and a website with the scores of current models. [Code](https://github.com/google-research/weatherbench2) · [Paper](https://arxiv.org/abs/2308.15560)

## Papers

<!-- PAPERS_START -->
<!-- Generated from data/papers.yaml by scripts/build_readme.py. Do not edit this section by hand. -->
**Paper count:** **961**

| Year | Papers |
| --- | ---: |
| 2026 | 209 |
| 2025 | 247 |
| 2024 | 195 |
| 2023 | 150 |
| 2022 | 78 |
| 2021 | 44 |
| 2020 | 11 |
| 2019 | 17 |
| 2018 | 5 |
| 2017 | 5 |
| **Total** | **961** |

**Papers by topic**, on the website: [Foundation models](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=foundation-models) (151) · [Large language models](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=llm) (94) · [Multimodal](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=multimodal) (51) · [Transformers](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=transformers) (128) · [Linear and MLP models](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=linear-mlp) (65) · [CNNs and RNNs](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=cnn-rnn) (63) · [Mamba and state space models](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=state-space) (29) · [Graph neural networks](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=gnn) (51) · [Diffusion and generative models](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=generative) (73) · [Probabilistic forecasting](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=probabilistic) (84) · [Cross-variable modeling](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=multivariate) (127) · [Decomposition and frequency](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=decomposition) (178) · [Distribution shift](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=distribution-shift) (81) · [Irregular and missing data](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=irregular) (65) · [Spatio-temporal](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=spatio-temporal) (48) · [Efficient models](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=efficiency) (73) · [Training and loss functions](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=training) (85) · [Representation learning](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=representation-learning) (55) · [Interpretability and causality](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=interpretability) (53) · [AutoML and model selection](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=automl) (24) · [Anomaly detection](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=anomaly-detection) (27) · [Classification](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=classification) (22) · [Surveys and position papers](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=survey) (36) · [Benchmarks and datasets](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=benchmark) (77) · [Finance](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/?topic=finance) (30)

**Papers by venue**, on the website. A year is listed when the list has at least 5 of its papers. The [venue page](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/) has every venue.

| Venue | Papers | By year |
| --- | ---: | --- |
| NeurIPS | 209 | [2026](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/neurips-2026.html) (95) · [2025](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/neurips-2025.html) (51) · [2024](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/neurips-2024.html) (24) · [2023](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/neurips-2023.html) (16) · [2022](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/neurips-2022.html) (11) · [2019](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/neurips-2019.html) (5) |
| ICML | 198 | [2026](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/icml-2026.html) (100) · [2025](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/icml-2025.html) (49) · [2024](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/icml-2024.html) (19) · [2023](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/icml-2023.html) (15) · [2022](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/icml-2022.html) (11) |
| ICLR | 144 | [2026](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/iclr-2026.html) (67) · [2025](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/iclr-2025.html) (31) · [2024](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/iclr-2024.html) (28) · [2023](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/iclr-2023.html) (10) · [2022](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/iclr-2022.html) (5) |
| AAAI | 69 | [2026](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/aaai-2026.html) (12) · [2025](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/aaai-2025.html) (22) · [2024](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/aaai-2024.html) (14) · [2023](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/aaai-2023.html) (10) · [2022](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/aaai-2022.html) (5) |
| KDD | 31 | [2025](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/kdd-2025.html) (8) · [2024](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/kdd-2024.html) (9) · [2023](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/kdd-2023.html) (5) |
| TKDE | 9 | [2024](https://daosword.github.io/Time-Series-Forecasting-and-Deep-Learning/venues/tkde-2024.html) (5) |

### 2026

- [Spectral Energy Allocation Enables Source-Free Domain Adaptation in Time Series Forecasting](https://arxiv.org/abs/2612.27960) `NeurIPS 2026`

  - 17 Dec 2026, Zhimin Mei, et al.

- [DynaPFN: Zero-Shot Dynamical System Forecasting with Tabular Prior-Fitted Networks](https://openreview.net/forum?id=m581slK2rD) `NeurIPS 2026`

  - 06 Dec 2026, Chiara Roverato, et al.

- [Learning Continuously Evolving Spatio-Temporal Explanations for Traffic Flow Forecasting](https://openreview.net/forum?id=FTEcriFiDS) `NeurIPS 2026`

  - 06 Dec 2026, Cuiying Huo, et al.

- [Knowing When Multivariate Forecasts Are Wrong](https://openreview.net/forum?id=B9zr3wpMiV) `NeurIPS 2026`

  - 06 Dec 2026, Binli Luo, et al.

- [Beyond Linear Decoders: Dynamic Expert-Coupled Optimal Decoding for Time Series Forecasting](https://openreview.net/forum?id=IVoznSuKtE) `NeurIPS 2026`

  - 06 Dec 2026, Binwu Wang, et al.

- [CREF: Forecasting Benchmarks for the Age of Agents](https://openreview.net/forum?id=QrrgR9gtNJ) `NeurIPS 2026`

  - 06 Dec 2026, Andreas Auer, et al.

- [Forecasting Microbial Dynamics: Evaluation Protocol and Prior-Spectrum Benchmark](https://openreview.net/forum?id=BxpHKQSVDH) `NeurIPS 2026`

  - 06 Dec 2026, Fedor Sergeev, et al.

- [Stability-Constrained Regime-Aware Forecasting for Heterogeneous Panel Time Series](https://openreview.net/forum?id=IJ0jP4TvfO) `NeurIPS 2026`

  - 06 Dec 2026, Dmitry Zaytsev, et al.

  - [[Official Code - PANAR-X](https://github.com/vkuskova/NeurIPS-18877)]

- [PAS²: Physics-Anchored Spectral Reasoning for Air Quality Forecasting](https://openreview.net/forum?id=vqRvL96UZ4) `NeurIPS 2026`

  - 06 Dec 2026, Haofeng Ying, et al.

- [Filter Banks: from Low-Rank Representations to Deep Models for Efficient Time Series Forecasting](https://openreview.net/forum?id=VuOChaTi6n) `NeurIPS 2026`

  - 06 Dec 2026, Ashutosh Vaishnav, et al.

  - [[Official Code - FilterBanks](https://github.com/ashutoshvai1/FilterBanks)]

- [WILD: Widely Linear Conditioning for Time Series Forecasting](https://openreview.net/forum?id=uQqn3Dq2Xm) `NeurIPS 2026`

  - 06 Dec 2026, Binli Luo, et al.

- [GAPS: Gradient-Aware Adaptation-Gap Scoring for Time-Series Anomaly Detection with Foundation Models](https://openreview.net/forum?id=ewNIO4p75i) `NeurIPS 2026`

  - 06 Dec 2026, Jongwon Kim, et al.

- [Understanding and Mitigating Structural Forgetting in Fine-Tuned Time Series Foundation Models](https://openreview.net/forum?id=xOIgmApw6e) `NeurIPS 2026`

  - 06 Dec 2026, ZEYU SHI, et al.

- [Visual Anchoring for Scenario-Guided Forecasting](https://openreview.net/forum?id=cINiv4G0rX) `NeurIPS 2026`

  - 06 Dec 2026, Patara Trirat, et al.

- [SDHilb: Schrödinger Dynamics-Guided Neural Network with Adaptive Multi-Scale Hilbert Transform for Time Series Forecasting](https://openreview.net/forum?id=QhvWgfIvTX) `NeurIPS 2026`

  - 06 Dec 2026, Caihua He, et al.

- [Online Change-point Detection using Foundation Probabilistic Forecasting Models](https://openreview.net/forum?id=xIyD2dHHEW) `NeurIPS 2026`

  - 06 Dec 2026, Alan Moore, et al.

- [Beyond Isolation: Neighbor-Consistent Data Pruning for Multivariate Time Series Forecasting](https://openreview.net/forum?id=B5ACjqvQ2x) `NeurIPS 2026`

  - 06 Dec 2026, Zi Yang, et al.

- [FISC: Time-Series Forecasting via First-Layer Statistical Calibration Constraints](https://openreview.net/forum?id=pAAOZakP4Y) `NeurIPS 2026`

  - 06 Dec 2026, Hua Wang, et al.

- [HAMSTAR: Hamiltonian Structured Inter-Period Refinement for Long-Term Time Series Forecasting](https://openreview.net/forum?id=eEsQ0do6ZT) `NeurIPS 2026`

  - 06 Dec 2026, Jaeyo Chang, et al.

- [BucpTSF: Breaking the Uniform Computation Paradigm in Time-Series Forecasting](https://openreview.net/forum?id=zMcy2fY2hW) `NeurIPS 2026`

  - 06 Dec 2026, Hua Wang, et al.

  - [[Official Code - BucpTSF](https://github.com/SIXLJH/BucpTSF)]

- [TailFix: Mitigating Error Accumulation and Correcting Tail Deterioration in Long-Horizon Forecasting](https://openreview.net/forum?id=As8bch5HUh) `NeurIPS 2026`

  - 06 Dec 2026, Hua Wang, et al.

- [DSR-TSF: Spectrum-Driven Dynamic Routing for Efficient Long-Horizon Time Series Forecasting](https://openreview.net/forum?id=PwJVOO6ibd) `NeurIPS 2026`

  - 06 Dec 2026, Hua Wang, et al.

  - [[Official Code - DSR-TSF](https://github.com/leyiice/DSR-TSF)]

- [Volatility-Whitened Probabilistic Residual Modeling for Long-Term Time Series Forecasting](https://openreview.net/forum?id=6UKbpYP6hi) `NeurIPS 2026`

  - 06 Dec 2026, Fan Zhang, et al.

- [QWaveNet: Quantum-Enhanced Wavelet Network for Time Series Forecasting](https://openreview.net/forum?id=Q75FP4Lcsi) `NeurIPS 2026`

  - 06 Dec 2026, Fan Zhang, et al.

- [ToLD: Efficient Time Series Forecasting via Tokenized Truncated Latent Diffusion](https://openreview.net/forum?id=0Gm2nx7nXH) `NeurIPS 2026`

  - 06 Dec 2026, Jiayi Tian, et al.

- [MDK-MoE: Multi-view Decomposed Kalman Mixture of Experts Framework for Non-stationary Time Series Forecasting](https://openreview.net/forum?id=cj2uMjP8zE) `NeurIPS 2026`

  - 06 Dec 2026, Rui Hou, et al.

  - [[Official Code - MDK-MoE](https://github.com/HRFarsighted/MDK-MOE)]

- [IMTS-Tokenizer: Time-Aware Tokenization for Irregular Multivariate Time Series Forecasting](https://openreview.net/forum?id=ByB7qk2CMI) `NeurIPS 2026`

  - 06 Dec 2026, Bin Xu, et al.

  - [[Official Code - IMTS-Tokenizer](https://github.com/baimao00001/IMTS-Tokenizer)]

- [REACT: A Lightweight Reliability-Aware Framework for Spatio-Temporal Out-of-Distribution Prediction](https://openreview.net/forum?id=QhZRZ8Fqcc) `NeurIPS 2026`

  - 06 Dec 2026, Yongfeng Su, et al.

- [Time–Frequency Non-Stationary Modeling for Multivariate Time Series Forecasting](https://openreview.net/forum?id=ToQ5pSsGvK) `NeurIPS 2026`

  - 06 Dec 2026, Haoyi Zhao, et al.

  - [[Official Code - TFNS](https://github.com/Yoon1230/TFNS)]

- [FedCAG: Federated Causality-Aware Graph Learning for Multi-Cloud Workload Forecasting](https://openreview.net/forum?id=IvCj0BCLBL) `NeurIPS 2026`

  - 06 Dec 2026, Yongcan Luo, et al.

- [DSSNet: Deep Spectral Structure Profiling Network for Traffic Flow Prediction](https://openreview.net/forum?id=GLEaq95PAw) `NeurIPS 2026`

  - 06 Dec 2026, Tao Wang, et al.

- [Decomposing Temporal and Job-Induced Dynamics for Probabilistic Computing Workload Forecasting via Graph-Conditioned Dual-Branch Diffusion](https://openreview.net/forum?id=PQGRbKCkdM) `NeurIPS 2026`

  - 06 Dec 2026, Baozhen Luo, et al.

  - [[Official Code - GD-Diff](https://github.com/linb21/GD-Diff)]

- [Rubato: Signature Attention for Irregular Multivariate Time Series Forecasting](https://openreview.net/forum?id=O1QyK9MzL5) `NeurIPS 2026`

  - 06 Dec 2026, Jintao Yang, et al.

- [OTformer: Non-Stationarity-Aware Adaptive Optimal Transport Attention for Time Series Forecasting](https://openreview.net/forum?id=vNR0rYjfuq) `NeurIPS 2026`

  - 06 Dec 2026, Zhaowei Liu, et al.

- [Nuwa: Evaluation-Grounded Agentic Construction of Time Series Forecasting Systems](https://openreview.net/forum?id=M7a9vo8Nj6) `NeurIPS 2026`

  - 06 Dec 2026, Fanda Fan, et al.

- [TimeOperator: A Function-to-Function Approach to Time Series Modeling](https://openreview.net/forum?id=5xJlZgQDqJ) `NeurIPS 2026`

  - 06 Dec 2026, SheoYon Jhin, et al.

- [OrangeTree: A Linear and Tree-based Time Series Forecasting Model Supporting Multiple Input and Output Lengths](https://arxiv.org/abs/2611.31905) `NeurIPS 2026`

  - 24 Nov 2026, Yiqi Tang, et al.

  - [[Official Code - OrangeTree](https://github.com/Tang-Yiqi/OrangeTree)]

- [MSAR: Next-Scale Autoregressive Forecasting for Time Series via Modular Multi-Scale Decoupling](https://arxiv.org/abs/2611.20714) `NeurIPS 2026`

  - 16 Nov 2026, Fanda Fan, et al.

  - [[Official Code - MSAR](https://github.com/BenchCouncil/MSAR)]

- [SLiDE: Structured Linear Dynamics for Forecasting with Exogenous Inputs](https://arxiv.org/abs/2611.19586) `NeurIPS 2026`

  - 14 Nov 2026, Sebastian Pütz, et al.

- [SIMBAD: Spatio-Temporal Traffic Forecasting Robust to Aperiodicity](https://arxiv.org/abs/2611.09015) `NeurIPS 2026`

  - 06 Nov 2026, Daniel Y. Lee, et al.

- [Echoes of Error: Residual-Directional Local Rollout Consistency for Timeseries Forecasting](https://arxiv.org/abs/2611.07473) `NeurIPS 2026`

  - 05 Nov 2026, Zheng Wang, et al.

  - [[Official Code - Echoes-Of-Error](https://github.com/Wangzzzzzzzz/Echoes-Of-Error)]

- [Koopman Generative Operators for Efficient Probabilistic Time-Series Forecasting](https://arxiv.org/abs/2611.04760) `NeurIPS 2026`

  - 03 Nov 2026, Raz Marshanski, et al.

  - [[Official Code - KGO](https://github.com/azencot-group/KGO)]

- [TSFM Meets LLM: Context as Covariates](https://arxiv.org/abs/2611.05515) `NeurIPS 2026`

  - 03 Nov 2026, Hemanth Ram, et al.

- [Evaluating Uncertainty Calibration in Probabilistic Time Series Foundation Models](https://arxiv.org/abs/2611.03592) `NeurIPS 2026`

  - 02 Nov 2026, Thomas Decker, et al.

  - [[Official Code - tsfm-calibration](https://github.com/thomdeck/tsfm-calibration)]

- [Timestral](https://arxiv.org/abs/2610.37585)

  - 27 Oct 2026, Adrien Petralia, et al.

  - [[Official Code - timestral](https://github.com/mistralai/timestral)]

- [TimePrune: Budgeted Temporal Pruning for Efficient Multimodal Time Series Analysis](https://aclanthology.org/2026.emnlp-main.805/) `EMNLP 2026`

  - 24 Oct 2026, Chenghao Liu, et al.

  - [[Official Code - TimePrune](https://github.com/coenliu/timeprune)]

- [When to Trust Memory: Retrieval-Guided Probabilistic Spatiotemporal Forecasting under Distribution Shift](https://arxiv.org/abs/2610.32329) `NeurIPS 2026`

  - 23 Oct 2026, Haochen Lv, et al.

  - [[Official Code - REMIND](https://github.com/LvHaochenBANG/REMIND)]

- [Dynamic Dual-Feedback Conformal Inference for Time Series Forecasting](https://arxiv.org/abs/2610.26987) `NeurIPS 2026`

  - 19 Oct 2026, Songlin Du, et al.

  - [[Official Code - DDCI](https://github.com/sdu1998/DDCI)]

- [From Retrieval to Recognition:Knowledge-Enhanced Post-training of Time Series Foundation Models for Classification](https://arxiv.org/abs/2610.26114) `NeurIPS 2026`

  - 19 Oct 2026, Zhen Liu, et al.

  - [[Official Code - R2R](https://github.com/ZLiu21/R2R)]

- [CVTA: Cross-Variable Temporal Attention for Multivariate Irregular Time Series Prediction](https://arxiv.org/abs/2610.25584) `NeurIPS 2026`

  - 18 Oct 2026, Ankitkumar Joshi, et al.

- [Paloma: Phase-Conditioned Residual Modulation for Time Series Forecasting](https://arxiv.org/abs/2610.25392) `NeurIPS 2026`

  - 18 Oct 2026, Jingru Fei, et al.

  - [[Official Code - Paloma](https://github.com/TSTS13/Paloma)]

- [OliO: ODE-based Linear Transition Operator for Self-Supervised Time Series Forecasting](https://arxiv.org/abs/2610.23345) `NeurIPS 2026`

  - 16 Oct 2026, Kwangryeol Park, et al.

  - [[Official Code - OliO](https://github.com/eai-lab/OliO)]

- [TStruct: Learning Shared Temporal Structures for Long-Term Time Series Forecasting](https://arxiv.org/abs/2610.17864) `NeurIPS 2026`

  - 13 Oct 2026, Yangze Li, et al.

  - [[Official Code - TStruct](https://github.com/yangzeli/TStruct)]

- [MMTA: Benchmarking Multimodal Temporal Analysis with Time Series, Text, and Vision](https://arxiv.org/abs/2610.17856) `NeurIPS 2026`

  - 13 Oct 2026, Ziyang Zhang, et al.

- [AeroChem: Closed-loop Physics-Informed State Space Modeling for Long-term Chemically-Reactive Air Quality Forecasting](https://arxiv.org/abs/2610.16630) `NeurIPS 2026`

  - 12 Oct 2026, Kien Le Trung, et al.

- [SteerCast: Retrieval-Based Latent Steering for Decoder-Only Time Series Forecasting](https://arxiv.org/abs/2610.11229) `NeurIPS 2026`

  - 08 Oct 2026, Van Dai Do, et al.

- [Raw-Routed Mixture of Adapters: A Causal Intervention for Routing Collapse in Time Series Foundation Models](https://arxiv.org/abs/2609.39445) `NeurIPS 2026`

  - 30 Sep 2026, Hung Phan, et al.

- [ZeroDiff: Zero-Shot Time Series Reconstruction via Informed-Prior Diffusion](https://arxiv.org/abs/2609.37078) `ICML 2026`

  - 29 Sep 2026, Yingda Fan, et al.

  - [[Official Code - ZeroDiff](https://github.com/YingdaFan/ZeroDiff-ICML2026)]

- [AdaST: Adaptive Coupling for Spatial-Temporal Forecasting](https://arxiv.org/abs/2609.36119) `NeurIPS 2026`

  - 28 Sep 2026, Zhenyu Lei, et al.

- [DiffPTS: Rethinking Diffusion ELBO for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2609.32363) `NeurIPS 2026`

  - 26 Sep 2026, Weiwei Ye, et al.

  - [[Official Code - DiffPTS](https://github.com/wwy155/DiffPTS)]

- [TimeES: Probabilistic and Deterministic Time Series Forecasting via Evolutionary Spectra](https://arxiv.org/abs/2609.32384) `NeurIPS 2026`

  - 26 Sep 2026, Weiwei Ye, et al.

  - [[Official Code - TimeES](https://github.com/wwy155/TimeES)]

- [Memory in Deep Time-Series Models](https://arxiv.org/abs/2609.06006)

  - 05 Sep 2026, Minh Hoang Nguyen, et al.

  - [[Official Code - Time-series-memory](https://github.com/DA2I2-SLM/Time-series-memory)]

- [MetaCaster: Meta-Harness-Optimized Agent for End-to-End Few-Shot Learning of Lightweight Time Series Forecasters](https://arxiv.org/abs/2608.23473) `EMNLP 2026`

  - 24 Aug 2026, ChengAo Shen, et al.

  - [[Official Code - MetaCaster](https://github.com/D2I-Group/metacaster)]

- [Multivariate Time Series Forecasting needs Cross Variable Loss](https://arxiv.org/abs/2608.05742) `NeurIPS 2026`

  - 06 Aug 2026, Kuiye Ding, et al.

  - [[Official Code - CvLoss](https://github.com/Day333/CvLoss)]

- [Align-RAG: Alignment Is All You Need for TSFM In-Context Learning](https://arxiv.org/abs/2608.05571) `NeurIPS 2026`

  - 06 Aug 2026, Mohammad Asadi, et al.

  - [[Official Code - Align-RAG](https://github.com/masadi-99/align-rag)]

- [Residual-Guided Multi-Resolution Refinement of Foundation Models: A Case Study in Drought Forecasting](https://arxiv.org/abs/2607.17507) `ICML 2026`

  - 20 Jul 2026, Wentao Gao, et al.

- [Rethinking Multimodal Time-Series Forecasting Evaluation](https://arxiv.org/abs/2607.06973) `ICML 2026`

  - 08 Jul 2026, Haoxin Liu, et al.

- [Channel Adapter for Time Series Foundation Models in Zero-Shot Multivariate Forecasting](https://proceedings.mlr.press/v306/li26bu.html) `ICML 2026`

  - 06 Jul 2026, Dongyuan Li, et al.

  - [[Official Code - ChaTSFM](https://github.com/Clearloveyuan/ChaTSFM)]

- [DualTimesField: Rethinking Time Series as Continuous-Time Trends and Events](https://icml.cc/virtual/2026/poster/60845) `ICML 2026`

  - 06 Jul 2026, Wencheng Zhang, et al.

  - [[Official Code - DualTimesField](https://github.com/WisdomTogether/DualTimesField)]

- [Information Geometry Loss for Time Series Forecasting](https://openreview.net/forum?id=2NbXZDl4nB) `ICML 2026`

  - 06 Jul 2026, Jiayu Fang, et al.

- [ConFlux: Multivariate Time Series in Flux, One Unified Forecast in Confluence](https://openreview.net/forum?id=qugRvYjaFx) `ICML 2026`

  - 06 Jul 2026, Shiyu Wang, et al.

- [Generative Modeling of Irregular Time Series via SDE-Induced Continuous-Discrete Variational Inference](https://openreview.net/forum?id=IXdjkxDXI0) `ICML 2026`

  - 06 Jul 2026, Zexin Yuan, et al.

  - [[Official Code - SDE-VI](https://github.com/SamoyedY/SDE-VI)]

- [One Batch Is Enough: A Unified Dataset Condensation Framework for General Time Series Analysis](https://openreview.net/forum?id=i8FO7f2OYJ) `ICML 2026`

  - 06 Jul 2026, Wei Shao, et al.

- [Robust Inter-Series Dependency Modeling for Time Series Forecasting via Information-Theoretic Alignment](https://openreview.net/forum?id=YQPQuHVLLQ) `ICML 2026`

  - 06 Jul 2026, Wuqing Yu, et al.

  - [[Official Code - Consistent-CGTFra](https://github.com/05Pikachu24/Consistent-CGTFra)]

- [Time-Series Decomposition as a Standalone Task: A Mechanism-Driven Diagnostic Benchmark](https://openreview.net/forum?id=U5ZRwmfhTF) `ICML 2026`

  - 06 Jul 2026, Zipeng Wu, et al.

- [FIPN: Forward Self-Organizing Interpretable Polynomial Networks for Time Series Forecasting](https://openreview.net/forum?id=QlLPY2cWh4) `ICML 2026`

  - 06 Jul 2026, YiZhen Wang, et al.

- [See More, Forecast Better and Faster: Enhancing Time Series Foundation Models via Inference-Time Plug-and-Play Downsampling](https://openreview.net/forum?id=Ql4P9hu3Pa) `ICML 2026`

  - 06 Jul 2026, Longlong Xu, et al.

  - [[Official Code - SPRINT](https://github.com/NetManAIOps/SPRINT)]

- [Parameter Decorrelation via Transition-Variance Alignment for Multivariate Time-series Forecasting](https://openreview.net/forum?id=LIQfBYvHei) `ICML 2026`

  - 06 Jul 2026, Ji-Eun Choi, et al.

- [KITE: Knowledge-Guided Probabilistic Modeling for Time Series Forecasting with Exogenous Variables](https://openreview.net/forum?id=FYkXNAqq2D) `ICML 2026`

  - 06 Jul 2026, Hanyin Cheng, et al.

- [LagLLM: LLM-empowered lead–lag dependency learning for spatial-temporal time series forecasting](https://openreview.net/forum?id=64LGgWZ47X) `ICML 2026`

  - 06 Jul 2026, Binqing Wu, et al.

  - [[Official Code - LagLLM](https://github.com/w2obin/LagLLM-2026)]

- [KineFlow: Kinematic Second-Order Flow Matching for Time-Series Forecasting](https://openreview.net/forum?id=5uxdusZsa7) `ICML 2026`

  - 06 Jul 2026, Haiqi Jiang, et al.

- [TSFAdv: Frequency-Guided Black-Box Adversarial Attacks on Time Series Forecasting](https://openreview.net/forum?id=5i3hT9eZCT) `ICML 2026`

  - 06 Jul 2026, Qizhuo Han, et al.

- [Not All Frequencies Are Equal: Energy-Adaptive Diffusion for Time Series Forecasting](https://openreview.net/forum?id=4kdkm56U5b) `ICML 2026`

  - 06 Jul 2026, Zining Qin, et al.

  - [[Official Code - EADiff](https://github.com/KurohaneReko/EADiff)]

- [Position: Time-Series Foundation Models Require Explicit Domain-Level Benchmarks](https://openreview.net/forum?id=W2eEMPjzIQ) `ICML 2026`

  - 06 Jul 2026, Md Asif Bin Syed, et al.

- [Revealing Scaling Paradox in Large-scale Time Series Models: Implications for More Efficient and Accurate Forecasting](https://openreview.net/forum?id=YmFkYtD6wO) `ICML 2026`

  - 06 Jul 2026, Xin Qiu, et al.

- [Time-PEFT: Temporal and Multichannel Complexity-Based Fine-Tuning for Time-Series Foundation Models](https://openreview.net/forum?id=n8seTOinYs) `ICML 2026`

  - 06 Jul 2026, Jihye Na, et al.

- [TimeSeed: Effective Time Series Forecasting with Sparse Endogenous Variables](https://openreview.net/forum?id=p6VlvdOky9) `ICML 2026`

  - 06 Jul 2026, Zhaowang Wu, et al.

- [Conditional Quantile Adjusted Conformal Prediction for Time Series](https://openreview.net/forum?id=I7qW7mXhRF) `ICML 2026`

  - 06 Jul 2026, Cheng Yu, et al.

- [TimeMRA: LLM-Empowered Time Series Forecasting via Multi-Scale Retrieval-Augmented Representations](https://openreview.net/forum?id=h3HLLGCfVy) `ICML 2026`

  - 06 Jul 2026, Zongjiang Shang, et al.

  - [[Official Code - TimeMRA](https://github.com/shangzongjiang/TimeMRA)]

- [Crisp: A Spectral-Based Interaction Strategy for Multivariate Time Series Forecasting](https://openreview.net/forum?id=avYLuILgcr) `ICML 2026`

  - 06 Jul 2026, Binwu Wang, et al.

- [DSENet: A Novel Dual-Stream Enhancement Network for Multi-Scale Non-Stationary Time Series Forecasting](https://openreview.net/forum?id=jAJJfsEwtd) `ICML 2026`

  - 06 Jul 2026, Yuhan Wang, et al.

- [Anti-Aliasing Matters: A Dynamic Network for Time Series Forecasting](https://openreview.net/forum?id=fvfJWiTrfF) `ICML 2026`

  - 06 Jul 2026, Heng Zhou, et al.

  - [[Official Code - DMANet](https://github.com/HenryZhou2024/DMANet)]

- [Decoupling Universal Laws and Environmental Heterogeneity: A Physics-Inspired Framework for Robust Spatio-Temporal Forecasting](https://openreview.net/forum?id=qiy68EEwhh) `ICML 2026`

  - 06 Jul 2026, Aoyu Liu, et al.

- [KUMA: A Novel Framework with Koopman Separation and Efficient Multilevel Extraction in Time Series Forecasting](https://openreview.net/forum?id=KIJq2riCoy) `ICML 2026`

  - 06 Jul 2026, Sijie Xiong, et al.

- [Bridging Dynamics and Data: A Unified Diffusion Framework for Mechanistically-Informed Epidemic Forecasting](https://openreview.net/forum?id=AY7L7acRtD) `ICML 2026`

  - 06 Jul 2026, Guanghui Min, et al.

- [Bootstrapped Exploration with Causal Reasoning: A Training Paradigm for Adaptive Forecasting Agent](https://openreview.net/forum?id=8d2LLxwU1r) `ICML 2026`

  - 06 Jul 2026, Qingwen Zeng, et al.

- [Taming the Recent-Data Bias: Towards Robust Time Series Forecasting with Global Context](https://openreview.net/forum?id=gDA03Yn3fi) `ICML 2026`

  - 06 Jul 2026, Longlong Xu, et al.

  - [[Official Code - TameR](https://github.com/NetManAIOps/TameR)]

- [Zeus: Towards Tuning-Free Foundation Model for Time Series Analysis](https://arxiv.org/abs/2607.01918) `ICML 2026`

  - 02 Jul 2026, Yisong Fu, et al.

  - [[Official Code - Zeus](https://github.com/GestaltCogTeam/Zeus)]

- [TiRex-2: Generalizing TiRex to Multivariate Data and Streaming](https://arxiv.org/abs/2607.01204) `NeurIPS 2026`

  - 01 Jul 2026, Patrick Podest, et al.

  - [[Official Code - tirex-2](https://github.com/NX-AI/tirex-2)]

- [Re-Diffusion: Modeling Latent Residuals with Diffusion for Time-Series Forecasting](https://doi.org/10.1145/3774904.3792539) `WWW 2026`

  - 29 Jun 2026, Boning Zhang, et al.

- [PMDformer: Patch-Mean Decoupling Information Transformer for Long-term Forecasting](https://arxiv.org/abs/2606.26549) `ICLR 2026`

  - 25 Jun 2026, Ao Hu, et al.

  - [[Official Code - PMDformer](https://github.com/aohu1105/PMDformer)]

- [Filtered Conformal Ellipsoids for Graph-Native Time Series](https://arxiv.org/abs/2606.17014) `NeurIPS 2026`

  - 15 Jun 2026, Yannick Limmer

  - [[Official Code - filter-cp](https://github.com/YannickLimmer/filter-cp)]

- [Differencing the Diffusion Trajectory toward Uncertain Components for Time Series Forecasting](https://arxiv.org/abs/2607.22599) `NeurIPS 2026`

  - 12 Jun 2026, Chen Su, et al.

  - [[Official Code - DiffDiff](https://github.com/synlp/DiffDiff)]

- [Learning the Context of Errors: Black-Box Online Adaptation of Time Series Foundation Models](https://arxiv.org/abs/2606.14222) `NeurIPS 2026`

  - 12 Jun 2026, Xilin Dai, et al.

  - [[Official Code - ORCA](https://github.com/Fifthky/ORCA)]

- [Existence Precedes Value: Joint Modeling of Observational Existence and Evolving States in Time Series Forecasting](https://arxiv.org/abs/2606.13571) `NeurIPS 2026`

  - 11 Jun 2026, Yifan Hu, et al.

- [Dirichlet-Guided Group Forecasting for Alleviating Over-smoothing in Time Series Forecasting](https://arxiv.org/abs/2606.10592) `NeurIPS 2026`

  - 09 Jun 2026, Xingyu Zhang, et al.

  - [[Official Code - DGF](https://github.com/Zh-XY22/DGF)]

- [Lost in the Non-convex Loss Landscape: How to Fine-tune the Large Time Series Model?](https://arxiv.org/abs/2606.08578) `ICLR 2026`

  - 07 Jun 2026, Xu Zhang, et al.

  - [[Official Code - SFF](https://github.com/Meteor-Stars/SFF)]

- [GlucoFM-Bench: Benchmarking Time-Series Foundation Models for Blood Glucose Forecasting](https://arxiv.org/abs/2606.06881) `NeurIPS 2026`

  - 05 Jun 2026, Baiying Lu, et al.

  - [[Official Code - GlucoFM-Bench](https://github.com/Augmented-Health-Lab/GlucoseML_benchmark)]

- [TS-ICL: A Flexible Time-Indexed Foundation Model for Time Series via In-Context Learning](https://arxiv.org/abs/2606.05878) `NeurIPS 2026`

  - 04 Jun 2026, Etienne Le Naour, et al.

  - [[Official Code - TS-ICL](https://github.com/EDF-Lab/ts-icl)]

- [TSQAgent: Rating Time Series Data Quality via Dedicated Agentic Reasoning](https://arxiv.org/abs/2606.03629) `NeurIPS 2026`

  - 02 Jun 2026, Shunyu Wu, et al.

- [RESCAST-100K: A Comprehensive Dataset for Cross-Domain Residential Load and Indoor Temperature Forecasting](https://arxiv.org/abs/2606.02852) `NeurIPS 2026`

  - 01 Jun 2026, Jainam Dhruva, et al.

  - [[Official Code - RESCAST-100K](https://github.com/jdhruva03/RESCAST-100K)]

- [Why Do Time Series Models Need Long Context Windows?](https://arxiv.org/abs/2606.01999) `NeurIPS 2026`

  - 01 Jun 2026, Luca Butera, et al.

  - [[Official Code - wlcw](https://github.com/LucaButera/wlcw)]

- [DistMatch: Adaptive Binning via Distribution Matching for Robust Sequential Conformal Prediction](https://arxiv.org/abs/2606.00690) `ICML 2026`

  - 30 May 2026, Enver Menadjiev, et al.

  - [[Official Code - DistMatch](https://github.com/enver1323/dist_match_conformal)]

- [Generalizing Multi-Scale Time-Series Modeling with a Single Operator](https://arxiv.org/abs/2605.31129) `ICML 2026`

  - 29 May 2026, Cheonwoo Lee, et al.

  - [[Official Code - SiGMA](https://github.com/cheonwoolee/SiGMA)]

- [Rethinking Post-Training Recipes for Multimodal Time-Series Forecasting](https://arxiv.org/abs/2605.29401) `NeurIPS 2026`

  - 28 May 2026, Haoxin Liu, et al.

- [Falcon-X: A Time Series Foundation Model for Heterogeneous Multivariate Modeling](https://arxiv.org/abs/2605.27286) `NeurIPS 2026`

  - 26 May 2026, Yiding Liu, et al.

  - [[Official Code - Falcon-TST](https://github.com/ant-intl/Falcon-TST)]

- [Beyond Holistic Models: Systematic Component-level Benchmarking of Deep Multivariate Time-Series Forecasting](https://arxiv.org/abs/2605.26562) `KDD 2026`

  - 26 May 2026, Shuang Liang, et al.

  - [[Official Code - TSCOMP](https://github.com/SUFE-AILAB/TSCOMP)]

- [AME-TS: Anchored Mixture-of-Experts for Time Series Forecasting](https://arxiv.org/abs/2605.25166) `NeurIPS 2026`

  - 24 May 2026, Rui Wang, et al.

- [Parametric Prior Mapping Framework for Non-stationary Probabilistic Time Series Forecasting](https://arxiv.org/abs/2605.23402) `ICML 2026`

  - 22 May 2026, Jinglin Li, et al.

  - [[Official Code - PPM](https://github.com/ljl8336/PPM)]

- [TimeGuard: Channel-wise Pool Training for Backdoor Defense in Time Series Forecasting](https://arxiv.org/abs/2605.22365) `ICML 2026`

  - 21 May 2026, Quang Duc Nguyen, et al.

  - [[Official Code - TimeGuard](https://github.com/qducnguyen/TimeGuard)]

- [Dynamic TMoE: A Drift-Aware Dynamic Mixture of Experts Framework for Non-Stationary Time Series Forecasting](https://arxiv.org/abs/2605.20678) `ICML 2026`

  - 20 May 2026, Jiawen Zhu, et al.

  - [[Official Code - Dynamic TMoE](https://github.com/andone-07/Dynamic-TMoE)]

- [Reviving Error Correction in Modern Deep Time-Series Forecasting](https://arxiv.org/abs/2605.21088) `ICML 2026`

  - 20 May 2026, Minh Hoang Nguyen, et al.

- [Toto 2.0: Time Series Forecasting Enters the Scaling Era](https://arxiv.org/abs/2605.20119)

  - 19 May 2026, Emaad Khwaja, et al.

  - [[Official Code - toto](https://github.com/DataDog/toto)]

- [Latent Laplace Diffusion for Irregular Multivariate Time Series](https://arxiv.org/abs/2605.19805) `ICML 2026`

  - 19 May 2026, Zinuo You, et al.

  - [[Official Code - LLapDiffusion](https://github.com/pixelhero98/LLapDiffusion)]

- [Beyond Extrapolation: Knowledge Utilization Paradigm with Bidirectional Inspiration for Time Series Forecasting](https://arxiv.org/abs/2605.19249) `ICML 2026`

  - 19 May 2026, Liu Chong, et al.

- [L-Drive: Beyond a Single Mapping-Latent Context Drives Time Series Forecasting](https://arxiv.org/abs/2605.17730) `ICML 2026`

  - 18 May 2026, Fan Zhang, et al.

- [Olivia: Harmonizing Time Series Foundation Models with Power Spectral Density](https://arxiv.org/abs/2605.17340) `ICML 2026`

  - 17 May 2026, Jingru Fei, et al.

  - [[Official Code - Olivia](https://github.com/TSTS13/Olivia)]

- [PULSE: Generative Phase Evolution for Non-Stationary Time Series Forecasting](https://arxiv.org/abs/2605.16793) `ICML 2026`

  - 16 May 2026, Yangyou Liu, et al.

  - [[Official Code - PULSE](https://github.com/Gemost/PULSE)]

- [Nested Spatio-Temporal Time Series Forecasting](https://arxiv.org/abs/2605.16447) `ICML 2026`

  - 15 May 2026, Yinghao Ai, et al.

- [PESD-TSF: A Period-Aware and Explicit Structured Decomposition Framework for Long-Term Time Series Forecasting](https://arxiv.org/abs/2605.16449) `ICML 2026`

  - 15 May 2026, Hua Wang, et al.

- [SeesawNet: Towards Non-stationary Time Series Forecasting with Balanced Modeling of Common and Specific Dependencies](https://arxiv.org/abs/2605.14551) `IJCAI 2026`

  - 14 May 2026, Hao Li, et al.

  - [[Official Code - SeesawNet](https://github.com/dreamone-Lee/SeesawNet)]

- [What if Tomorrow is the World Cup Final? Counterfactual Time Series Forecasting with Textual Conditions](https://arxiv.org/abs/2605.14422) `ICML 2026`

  - 14 May 2026, Shuqi Gu, et al.

- [DRL-STAF: A Deep Reinforcement Learning Framework for State-Aware Forecasting of Complex Multivariate Hidden Markov Processes](https://arxiv.org/abs/2605.14632) `ICML 2026`

  - 14 May 2026, Manrui Jiang, et al.

  - [[Official Code - DRL-STAF](https://github.com/Jiangmanrui/DRL-STAF)]

- [Benchmarking Sensor-Fault Robustness in Forecasting](https://arxiv.org/abs/2605.10822) `NeurIPS 2026`

  - 11 May 2026, Alexander Windmann, et al.

  - [[Official Code - SensorFault-Bench](https://github.com/awindmann/SensorFault-Bench)]

- [TimeClaw: A Time-Series AI Agent with Exploratory Execution Learning](https://arxiv.org/abs/2605.10038) `NeurIPS 2026`

  - 11 May 2026, Hangchen Liu, et al.

- [What If We Let Forecasting Forget? A Sparse Bottleneck for Cross-Variable Dependencies](https://arxiv.org/abs/2605.08289) `ICML 2026`

  - 08 May 2026, Fan Zhang, et al.

- [SpatialEpiBench: Benchmarking Spatial Information and Epidemic Priors in Forecasting](https://arxiv.org/abs/2605.06530) `NeurIPS 2026`

  - 07 May 2026, Ruiqi Lyu, et al.

  - [[Official Code - SpatialEpiBench](https://github.com/Rachel-Lyu/SpatialEpiBench)]

- [Does Synthetic Data Help? Empirical Evidence from Deep Learning Time Series Forecasters](https://arxiv.org/abs/2605.06032) `NeurIPS 2026`

  - 07 May 2026, Hugo Cazaux, et al.

  - [[Official Code - synthetic-ts](https://github.com/hugoiscracked/synthetic-ts)]

- [Delving into Non-Exchangeability for Conformal Prediction in Graph-Structured Multivariate Time Series](https://arxiv.org/abs/2605.04957) `ICML 2026`

  - 06 May 2026, Ruichao Guo, et al.

- [HELIX: Hybrid Encoding with Learnable Identity and Cross-dimensional Synthesis for Time Series Imputation](https://arxiv.org/abs/2605.02278) `ICML 2026`

  - 04 May 2026, Fengming Zhang, et al.

  - [[Official Code - HELIX](https://github.com/milaogou/HELIX)]

- [CombinationTS: A Modular Framework for Understanding Time-Series Forecasting Models](https://arxiv.org/abs/2605.01231) `ICML 2026`

  - 02 May 2026, Xiaorui Wang, et al.

  - [[Official Code - CombinationTS](https://github.com/BenchCouncil/CombinationTS)]

- [PAMod: Modeling Cyclical Shifts via Phase-Amplitude Modulation for Non-stationary Time Series Forecasting](https://arxiv.org/abs/2605.00466) `NeurIPS 2026`

  - 01 May 2026, Yingbo Zhou, et al.

  - [[Official Code - PAMod](https://github.com/ZYBOBO/PAMod_NeurIPS)]

- [Probabilistic Circuits for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2604.27814) `NeurIPS 2026`

  - 30 Apr 2026, Christian Klötergens, et al.

  - [[Official Code - CircuITS-for-IMTS](https://github.com/kloetergensc/CircuITS-for-IMTS)]

- [TEDM: Time Series Forecasting with Elucidated Diffusion Models](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0ba40a7aaea28fb9b4fc4a2229fddb71-Abstract-Conference.html) `ICLR 2026`

  - 23 Apr 2026, Edgardo Solano Carrillo, et al.

  - [[Official Code - TEDM](https://gitlab.com/dlr-dw/tedm)]

- [FACT: Fine-grained Across-variable Convolution for Multivariate Time Series Forecasting](https://openreview.net/forum?id=j3gNYqrHtl) `ICLR 2026`

  - 23 Apr 2026, Huiqiang Wang, et al.

- [PINFDiT: Energy-Based Physics-Informed Diffusion Transformers for General-purpose Time Series Tasks](https://openreview.net/forum?id=EphTlUJ4XN) `ICLR 2026`

  - 23 Apr 2026, Defu Cao, et al.

- [When Foundation Models are One-Liners: Limitations and Future Directions for Time Series Anomaly Detection](https://openreview.net/forum?id=H27kvyG4qf) `ICLR 2026`

  - 23 Apr 2026, Xiaokun Zhu, et al.

- [Reliable Probabilistic Forecasting of Irregular Time Series through Marginalization-Consistent Flows](https://openreview.net/forum?id=awWi4hJI7O) `ICLR 2026`

  - 23 Apr 2026, Vijaya Krishna Yalavarthi, et al.

  - [[Official Code - separable_flows](https://github.com/yalavarthivk/separable_flows)]

- [MMPD: Diverse Time Series Forecasting via Multi-Mode Patch Diffusion Loss](https://openreview.net/forum?id=NEUgHT8dvH) `ICLR 2026`

  - 23 Apr 2026, Yunhao Zhang, et al.

  - [[Official Code - MMPD](https://github.com/Thinklab-SJTU/MMPD)]

- [A General Spatio-Temporal Backbone with Scalable Contextual Pattern Bank for Urban Continual Forecasting](https://openreview.net/forum?id=LHSea6DI8U) `ICLR 2026`

  - 23 Apr 2026, Aoyu Liu, et al.

  - [[Official Code - STBP](https://github.com/Aoyu-Liu/STBP)]

- [Understanding Transformers for Time Series Forecasting: A Case Study on Moirai](https://openreview.net/forum?id=iAPSx90gwJ) `ICLR 2026`

  - 23 Apr 2026, Yu-Hsuan Wu, et al.

- [Local Geometry Attention for Time Series Forecasting under Realistic Corruptions](https://openreview.net/forum?id=NCQPCxN7ds) `ICLR 2026`

  - 23 Apr 2026, Dongbin Kim, et al.

  - [[Official Code - LGA](https://github.com/dongbeank/LGA)]

- [COSA: Context-aware Output-Space Adapter for Test-Time Adaptation in Time Series Forecasting](https://openreview.net/forum?id=L7Z5wBMPrW) `ICLR 2026`

  - 23 Apr 2026, Jeonghwan Im, et al.

  - [[Official Code - COSA](https://github.com/bigbases/COSA_ICLR2026)]

- [Are Global Dependencies Necessary? Scalable Time Series Forecasting via Local Cross-Variate Modeling](https://openreview.net/forum?id=CNVL194fO5) `ICLR 2026`

  - 23 Apr 2026, Kun Liu, et al.

  - [[Official Code - VPNet](https://github.com/iuaku/VPNet)]

- [Complexity- and Statistics-Guided Anomaly Detection in Time Series Foundation Models](https://openreview.net/forum?id=rBt9aW3Mx7) `ICLR 2026`

  - 23 Apr 2026, Jongwon Kim, et al.

- [Beyond Accuracy: Are Time Series Foundation Models Well-Calibrated?](https://openreview.net/forum?id=nGBN7UjHcy) `ICLR 2026`

  - 23 Apr 2026, Coen Adler, et al.

  - [[Official Code - Beyond-Accuracy-TSFM-Calibration](https://github.com/Coaster41/Beyond-Accuracy-TSFM-Calibration)]

- [Adaptive Conformal Anomaly Detection with Time Series Foundation Models for Signal Monitoring](https://arxiv.org/abs/2604.20122) `ICLR 2026`

  - 22 Apr 2026, Natalia Martinez Gil, et al.

  - [[Official Code - granite-tsfm](https://github.com/ibm-granite/granite-tsfm)]

- [TimeSeriesExamAgent: Creating Time Series Reasoning Benchmarks at Scale](https://arxiv.org/abs/2604.10291) `ICLR 2026`

  - 11 Apr 2026, Malgorzata Gwiazda, et al.

  - [[Official Code - TimeSeriesExamAgent](https://github.com/magwiazda/TimeSeriesExamAgent)]

- [TFRBench: A Reasoning Benchmark for Evaluating Forecasting Systems](https://arxiv.org/abs/2604.05364) `ICML 2026`

  - 07 Apr 2026, Md Atik Ahamed, et al.

- [CoRA: Boosting Time Series Foundation Models for Multivariate Forecasting through Correlation-aware Adapter](https://arxiv.org/abs/2603.21828) `ICLR 2026`

  - 23 Mar 2026, Hanyin Cheng, et al.

  - [[Official Code - CoRA](https://github.com/decisionintelligence/CoRA)]

- [Baguan-TS: A Sequence-Native In-Context Learning Model for Time Series Forecasting with Covariates](https://arxiv.org/abs/2603.17439) `ICML 2026`

  - 18 Mar 2026, Linxiao Yang, et al.

- [Unlocking the Value of Text: Event-Driven Reasoning and Multi-Level Alignment for Time Series Forecasting](https://arxiv.org/abs/2603.15452) `ICLR 2026`

  - 16 Mar 2026, Siyuan Wang, et al.

  - [[Official Code - VoT](https://github.com/decisionintelligence/VoT)]

- [Routing Channel-Patch Dependencies in Time Series Forecasting with Graph Spectral Decomposition](https://arxiv.org/abs/2603.13702) `ICLR 2026`

  - 14 Mar 2026, Dongyuan Li, et al.

  - [[Official Code - xCPD](https://github.com/Clearloveyuan/xCPD)]

- [From Text to Forecasts: Bridging Modality Gap with Temporal Evolution Semantic Space](https://arxiv.org/abs/2603.12664) `ICML 2026`

  - 13 Mar 2026, Lehui Li, et al.

- [Overcoming the Modality Gap in Context-Aided Forecasting](https://arxiv.org/abs/2603.12451) `ICML 2026`

  - 12 Mar 2026, Vincent Zhihao Zheng, et al.

- [GCGNet: Graph-Consistent Generative Network for Time Series Forecasting with Exogenous Variables](https://arxiv.org/abs/2603.08032) `ICLR 2026`

  - 09 Mar 2026, Zhengyu Li, et al.

- [Timer-S1: A Billion-Scale Time Series Foundation Model with Serial Scaling](https://arxiv.org/abs/2603.04791)

  - 05 Mar 2026, Yong Liu, et al.

  - [[Official Code - Timer-S1](https://huggingface.co/bytedance-research/Timer-S1)]

- [Adapt Data to Model: Adaptive Transformation Optimization for Domain-shared Time Series Foundation Models](https://arxiv.org/abs/2603.00629) `ICLR 2026`

  - 28 Feb 2026, Yunzhong Qiu, et al.

  - [[Official Code - TATO](https://github.com/thulab/TATO)]

- [PATRA: Pattern-Aware Alignment and Balanced Reasoning for Time Series Question Answering](https://arxiv.org/abs/2602.23161) `ICML 2026`

  - 26 Feb 2026, Junkai Lu, et al.

- [TiMi: Empower Time Series Transformers with Multimodal Mixture of Experts](https://arxiv.org/abs/2602.21693) `ICML 2026`

  - 25 Feb 2026, Jiafeng Lin, et al.

- [HEARTS: Benchmarking LLM Reasoning on Health Time Series](https://arxiv.org/abs/2603.06638) `ICML 2026`

  - 25 Feb 2026, Sirui Li, et al.

- [Learning Recursive Multi-Scale Representations for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2602.21498) `ICLR 2026`

  - 25 Feb 2026, Boyuan Li, et al.

  - [[Official Code - PyOmniTS](https://github.com/Ladbaby/PyOmniTS)]

- [Adaptive Time Series Reasoning via Segment Selection](https://arxiv.org/abs/2602.18645) `ICML 2026`

  - 20 Feb 2026, Shvat Messica, et al.

- [TimeOmni-VL: Unified Models for Time Series Understanding and Generation](https://arxiv.org/abs/2602.17149) `ICML 2026`

  - 19 Feb 2026, Tong Guan, et al.

  - [[Official Code - TimeOmni-VL](https://github.com/AntonGuan/TimeOmni-VL)]

- [VETime: Vision Enhanced Zero-Shot Time Series Anomaly Detection](https://arxiv.org/abs/2602.16681) `NeurIPS 2026`

  - 18 Feb 2026, Yingyuan Yang, et al.

- [Position: A Dynamical Systems Perspective is Needed to Advance Time Series Modeling](https://arxiv.org/abs/2602.16864) `ICML 2026`

  - 18 Feb 2026, Daniel Durstewitz, et al.

- [SEMixer: Semantics Enhanced MLP-Mixer for Multiscale Mixing and Long-term Time Series Forecasting](https://arxiv.org/abs/2602.16220) `WWW 2026`

  - 18 Feb 2026, Xu Zhang, et al.

  - [[Official Code - SEMixer](https://github.com/Meteor-Stars/SEMixer)]

- [It's TIME: Towards the Next Generation of Time Series Forecasting Benchmarks](https://arxiv.org/abs/2602.12147) `ICML 2026`

  - 12 Feb 2026, Zhongzheng Qiao, et al.

- [Enhancing Multivariate Time Series Forecasting with Global Temporal Retrieval](https://arxiv.org/abs/2602.10847) `ICLR 2026`

  - 11 Feb 2026, Fanpu Cao, et al.

  - [[Official Code - GTR](https://github.com/macovaseas/GTR)]

- [Signature-Kernel Based Evaluation Metrics for Robust Probabilistic and Tail-Event Forecasting](https://arxiv.org/abs/2602.10182) `NeurIPS 2026`

  - 10 Feb 2026, Benjamin R. Redhead, et al.

  - [[Official Code - CSigSuite](https://github.com/BenjaminRedhead/CSigSuite)]

- [StretchTime: Adaptive Time Series Forecasting via Symplectic Attention](https://arxiv.org/abs/2602.08983) `ICML 2026`

  - 09 Feb 2026, Yubin Kim, et al.

- [AnomSeer: Reinforcing Multimodal LLMs to Reason for Time-Series Anomaly Detection](https://arxiv.org/abs/2602.08868) `ICML 2026`

  - 09 Feb 2026, Junru Zhang, et al.

- [Decentralized Attention Fails Centralized Signals: Rethinking Transformers for Medical Time Series](https://arxiv.org/abs/2602.18473) `ICLR 2026`

  - 09 Feb 2026, Guoqi Yu, et al.

  - [[Official Code - TeCh](https://github.com/Levi-Ackman/TeCh)]

- [Time Series Reasoning via Process-Verifiable Thinking Data Synthesis and Scheduling for Tailored LLM Reasoning](https://arxiv.org/abs/2602.07830) `ICML 2026`

  - 08 Feb 2026, Jiahui Zhou, et al.

- [Revisiting the Generic Transformer: Deconstructing a Strong Baseline for Time Series Foundation Models](https://arxiv.org/abs/2602.06909) `NeurIPS 2026`

  - 06 Feb 2026, Yunshi Wen, et al.

  - [[Official Code - PatchTST-FM](https://github.com/ibm-granite/granite-tsfm)]

- [How (Not) to Hybridize Neural and Mechanistic Models for Epidemiological Forecasting](https://arxiv.org/abs/2602.06323) `ICML 2026`

  - 06 Feb 2026, Yiqi Su, et al.

- [Empowering Time Series Analysis with Large-Scale Multimodal Pretraining](https://arxiv.org/abs/2602.05646) `NeurIPS 2026`

  - 05 Feb 2026, Peng Chen, et al.

  - [[Official Code - HORAI](https://github.com/decisionintelligence/HORAI)]

- [Multi-scale hypergraph meets LLMs: Aligning large language models for time series analysis](https://arxiv.org/abs/2602.04369) `ICLR 2026`

  - 04 Feb 2026, Zongjiang Shang, et al.

  - [[Official Code - MSH-LLM](https://github.com/shangzongjiang/MSH-LLM)]

- [CoGenCast: A Coupled Autoregressive-Flow Generative Framework for Time Series Forecasting](https://arxiv.org/abs/2602.03564) `ICML 2026`

  - 03 Feb 2026, Mingyue Cheng, et al.

  - [[Official Code - CoGenCast](https://github.com/ustc-time-series/CoGenCast)]

- [MemCast: Memory-Driven Time Series Forecasting with Experience-Conditioned Reasoning](https://arxiv.org/abs/2602.03164) `ICML 2026`

  - 03 Feb 2026, Xiaoyu Tao, et al.

  - [[Official Code - MemCast](https://github.com/ustc-time-series/MemCast)]

- [The Label Horizon Paradox: Rethinking Supervision Targets in Financial Forecasting](https://arxiv.org/abs/2602.03395) `ICML 2026`

  - 03 Feb 2026, Chen-Hui Song, et al.

- [Universal Redundancies in Time Series Foundation Models](https://arxiv.org/abs/2602.01605) `ICML 2026`

  - 02 Feb 2026, Anthony Bao, et al.

  - [[Official Code - tsfm-lens](https://github.com/abao1999/tsfm-lens)]

- [Interpretability in Deep Time Series Models Demands Semantic Alignment](https://arxiv.org/abs/2602.02239) `ICML 2026`

  - 02 Feb 2026, Giovanni De Felice, et al.

- [Position: Beyond Model-Centric Prediction -- Agentic Time Series Forecasting](https://arxiv.org/abs/2602.01776)

  - 02 Feb 2026, Mingyue Cheng, et al.

- [Position: The Inevitable End of One-Architecture-Fits-All-Domains in Time Series Forecasting](https://arxiv.org/abs/2602.01736)

  - 02 Feb 2026, Qinwei Ma, et al.

- [PHAT: Modeling Period Heterogeneity for Multivariate Time Series Forecasting](https://arxiv.org/abs/2602.00654) `ICLR 2026`

  - 31 Jan 2026, Jiaming Ma, et al.

- [SEER: Transformer-based Robust Time Series Forecasting via Automated Patch Enhancement and Replacement](https://arxiv.org/abs/2602.00589) `ICML 2026`

  - 31 Jan 2026, Xiangfei Qiu, et al.

- [Bridging Time and Frequency: A Joint Modeling Framework for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2602.00582) `ICML 2026`

  - 31 Jan 2026, Xiangfei Qiu, et al.

- [From Observations to States: Latent Time Series Forecasting](https://arxiv.org/abs/2602.00297) `ICML 2026`

  - 30 Jan 2026, Jie Yang, et al.

  - [[Official Code - LatentTSF](https://github.com/Muyiiiii/LatentTSF)]

- [To See Far, Look Close: Evolutionary Forecasting for Long-term Time Series](https://arxiv.org/abs/2601.23114) `NeurIPS 2026`

  - 30 Jan 2026, Jiaming Ma, et al.

  - [[Official Code - EvolutionaryForecasting](https://github.com/PoorOtterBob/EvolutionaryForecasting)]

- [DropoutTS: Sample-Adaptive Dropout for Robust Time Series Forecasting](https://arxiv.org/abs/2601.21726) `ICML 2026`

  - 29 Jan 2026, Siru Zhong, et al.

  - [[Official Code - DropoutTS](https://github.com/CityMind-Lab/DropoutTS)]

- [CPiRi: Channel Permutation-Invariant Relational Interaction for Multivariate Time Series Forecasting](https://arxiv.org/abs/2601.20318) `ICLR 2026`

  - 28 Jan 2026, Jiyuan Xu, et al.

  - [[Official Code - CPiRi](https://github.com/JasonStraka/CPiRi)]

- [The Forecast After the Forecast: A Post-Processing Shift in Time Series](https://arxiv.org/abs/2601.20280) `ICLR 2026`

  - 28 Jan 2026, Daojun Liang, et al.

  - [[Official Code - Adapter](https://github.com/Anoise/Adapter)]

- [OATS: Online Data Augmentation for Time Series Foundation Models](https://arxiv.org/abs/2601.19040) `NeurIPS 2026`

  - 26 Jan 2026, Junwei Deng, et al.

  - [[Official Code - OATS](https://github.com/microsoft/TimeCraft)]

- [TSRBench: A Comprehensive Multi-task Multi-modal Time Series Reasoning Benchmark for Generalist Models](https://arxiv.org/abs/2601.18744) `ICML 2026`

  - 26 Jan 2026, Fangxu Yu, et al.

- [Conformal Prediction Algorithms for Time Series Forecasting: Methods and Benchmarking](https://arxiv.org/abs/2601.18509)

  - 26 Jan 2026, Andro Sabashvili, et al.

- [Time series forecasting with Hahn Kolmogorov-Arnold networks](https://arxiv.org/abs/2601.18837)

  - 25 Jan 2026, Md Zahidul Hasan, et al.

  - [[Official Code - HaKAN](https://github.com/zadidhasan/HaKAN)]

- [TimeCAP: A Channel-Aware Pre-Training Framework for Multivariate Time Series Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/39700) `AAAI 2026`

  - 20 Jan 2026, Chuanru Ren, et al.

  - [[Official Code - TimeCAP](https://github.com/RCR-LYY/TimeCAP)]

- [Zero-shot Forecasting by Simulation Alone](https://arxiv.org/abs/2601.00970) `ICLR 2026`

  - 02 Jan 2026, Boris N. Oreshkin, et al.

### 2025

- [Robust Residual Correction via Selective Deployment for Time Series Forecasting](https://arxiv.org/abs/2512.22428) `NeurIPS 2026`

  - 27 Dec 2025, Jianxiang Xie, et al.

  - [[Official Code - CRC](https://github.com/cruiseresearchgroup/CRC)]

- [Position: Current Benchmarking Hinders Real Progress in Deep Learning for Time Series Forecasting](https://arxiv.org/abs/2512.22702) `ICML 2026`

  - 27 Dec 2025, Valentina Moretti, et al.

  - [[Official Code - deep-forecasting-benchmarking-issues](https://github.com/valentina-moretti/deep-forecasting-benchmarking-issues)]

- [TimePerceiver: An Encoder-Decoder Framework for Generalized Time-Series Forecasting](https://arxiv.org/abs/2512.22550) `NeurIPS 2025`

  - 27 Dec 2025, Jaebin Lee, et al.

  - [[Official Code - TimePerceiver](https://github.com/efficient-learning-lab/TimePerceiver)]

- [FLAME: Flow Enhanced Legendre Memory Models for General Time Series Forecasting](https://arxiv.org/abs/2512.14253) `NeurIPS 2026`

  - 16 Dec 2025, Xingjian Wu, et al.

- [FusAD: Time-Frequency Fusion with Adaptive Denoising for General Time Series Analysis](https://arxiv.org/abs/2512.14078) `ICDE 2026`

  - 16 Dec 2025, Da Zhang, et al.

  - [[Official Code - FusAD](https://github.com/zhangda1018/FusAD)]

- [TwinFormer: A Dual-Level Transformer for Long-Sequence Time-Series Forecasting](https://arxiv.org/abs/2512.12301)

  - 13 Dec 2025, Mahima Kumavat, et al.

  - [[Official Code - TwinFormer](https://github.com/Mahimakumavat1205/TwinFormer)]

- [AliO: Output Alignment Matters in Long-Term Time Series Forecasting](https://arxiv.org/abs/2610.11213) `NeurIPS 2025`

  - 02 Dec 2025, Kwangryeol Park, et al.

  - [[Official Code - AliO](https://github.com/eai-lab/AliO)]

- [Bridging Time and Linguistics: LLMs as Time Series Analyzer through Symbolization and Segmentation](https://openreview.net/forum?id=nOv6z9RHA5) `NeurIPS 2025`

  - 02 Dec 2025, Jianyang Qin, et al.

  - [[Official Code - S2TS-LLM](https://github.com/JianyangQin/S2TS-LLM)]

- [Delving into Large Language Models for Effective Time-Series Anomaly Detection](https://openreview.net/forum?id=6rpy7X1Of8) `NeurIPS 2025`

  - 02 Dec 2025, JUN WOO PARK, et al.

  - [[Official Code - LLM-TSAD](https://github.com/junwoopark92/LLM-TSAD)]

- [Unified Transferability Metrics for Time Series Foundation Models](https://openreview.net/forum?id=atY7t0Krp6) `NeurIPS 2025`

  - 02 Dec 2025, Weiyang Zhang, et al.

- [Towards Accurate Time Series Forecasting via Implicit Decoding](https://openreview.net/forum?id=gqoeQPhQcE) `NeurIPS 2025`

  - 02 Dec 2025, Xinyu Li, et al.

  - [[Official Code - Implicit-Forecaster](https://github.com/rakuyorain/Implicit-Forecaster)]

- [DecompNet: Enhancing Time Series Forecasting Models with Implicit Decomposition](https://openreview.net/forum?id=ioXn68lBjO) `NeurIPS 2025`

  - 02 Dec 2025, Donghao Luo, et al.

- [Less but More: Linear Adaptive Graph Learning Empowering Spatiotemporal Forecasting](https://openreview.net/forum?id=jCGwSLwOt9) `NeurIPS 2025`

  - 02 Dec 2025, Jiaming Ma, et al.

  - [[Official Code - MAGE](https://github.com/PoorOtterBob/MAGE)]

- [MoFo: Empowering Long-term Time Series Forecasting with Periodic Pattern Modeling](https://openreview.net/forum?id=sbvLts2HqR) `NeurIPS 2025`

  - 02 Dec 2025, Jiaming Ma, et al.

  - [[Official Code - MoFo](https://github.com/PoorOtterBob/MoFo)]

- [Many Minds, One Goal: Time Series Forecasting via Sub-task Specialization and Inter-agent Cooperation](https://openreview.net/forum?id=Uon41HfqR3) `NeurIPS 2025`

  - 02 Dec 2025, Qihe Huang, et al.

- [Enhancing the Maximum Effective Window for Long-Term Time Series Forecasting](https://openreview.net/forum?id=Gmwsy7TlFI) `NeurIPS 2025`

  - 02 Dec 2025, Jiahui Zhang, et al.

  - [[Official Code - PIH](https://github.com/forever-ly/PIH)]

- [Investigating Hallucinations of Time Series Foundation Models through Signal Subspace Analysis](https://openreview.net/forum?id=vgfG8sEVf9) `NeurIPS 2025`

  - 02 Dec 2025, Yufeng Zou, et al.

- [Learning to Factorize Spatio-Temporal Foundation Models](https://openreview.net/forum?id=d4CZoiaXeC) `NeurIPS 2025`

  - 02 Dec 2025, Siru Zhong, et al.

- [Self-Perturbed Anomaly-Aware Graph Dynamics for Multivariate Time-Series Anomaly Detection](https://openreview.net/forum?id=hJJnwcvE2M) `NeurIPS 2025`

  - 02 Dec 2025, Jinyu Cai, et al.

- [Time Series Forecasting via Direct Per-Step Probability Distribution Modeling](https://arxiv.org/abs/2511.23260) `AAAI 2026`

  - 28 Nov 2025, Linghao Kong, et al.

  - [[Official Code - interPDN](https://github.com/leonardokong486/interPDN)]

- [TARFVAE: Efficient One-Step Generative Time Series Forecasting via TARFLOW based VAE](https://arxiv.org/abs/2511.22853) `NeurIPS 2025`

  - 28 Nov 2025, Jiawen Wei, et al.

  - [[Official Code - TARFVAE](https://github.com/Gavine77/TARFVAE)]

- [SimDiff: Simpler Yet Better Diffusion Model for Time Series Point Forecasting](https://arxiv.org/abs/2511.19256) `AAAI 2026`

  - 24 Nov 2025, Hang Ding, et al.

- [Adapformer: Adaptive Channel Management for Multivariate Time Series Forecasting](https://arxiv.org/abs/2511.14632) `Neural Networks 2026`

  - 18 Nov 2025, Yuchen Luo, et al.

- [ReCast: Reliability-aware Codebook Assisted Lightweight Time Series Forecasting](https://arxiv.org/abs/2511.11991) `AAAI 2026`

  - 15 Nov 2025, Xiang Ma, et al.

- [RI-Loss: A Learnable Residual-Informed Loss for Time Series Forecasting](https://arxiv.org/abs/2511.10130) `AAAI 2026`

  - 13 Nov 2025, Jieting Wang, et al.

  - [[Official Code - RI-Loss](https://github.com/shang-xl/RI-Loss)]

- [Beyond MSE: Ordinal Cross-Entropy for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2511.10200) `AAAI 2026`

  - 13 Nov 2025, Jieting Wang, et al.

  - [[Official Code - OCE-TS](https://github.com/Shi-hm/OCE-TS)]

- [MDMLP-EIA: Multi-domain Dynamic MLPs with Energy Invariant Attention for Time Series Forecasting](https://arxiv.org/abs/2511.09924) `AAAI 2026`

  - 13 Nov 2025, Hu Zhang, et al.

  - [[Official Code - MDMLP-EIA](https://github.com/zh1985csuccsu/MDMLP-EIA)]

- [AlphaCast: A Human Wisdom-LLM Intelligence Co-Reasoning Framework for Time Series Forecasting](https://arxiv.org/abs/2511.08947) `CIKM 2026`

  - 12 Nov 2025, Xiaohan Zhang, et al.

  - [[Official Code - AlphaCast](https://github.com/echo01-ai/AlphaCast)]

- [Trend-Aware Multi-Task Learning for Short-Term Energy Forecasting](https://arxiv.org/abs/2511.09789)

  - 12 Nov 2025, Fulong Yao, et al.

- [Moirai 2.0: When Less Is More for Time Series Forecasting](https://arxiv.org/abs/2511.11698)

  - 12 Nov 2025, Chenghao Liu, et al.

  - [[Official Code - uni2ts](https://github.com/SalesforceAIResearch/uni2ts)]

- [EMAformer: Enhancing Transformer through Embedding Armor for Time Series Forecasting](https://arxiv.org/abs/2511.08396) `AAAI 2026`

  - 11 Nov 2025, Zhiwei Zhang, et al.

  - [[Official Code - EMAformer](https://github.com/PlanckChang/EMAformer)]

- [Reasoning on Time-Series for Financial Technical Analysis](https://arxiv.org/abs/2511.08616) `ICLR 2026`

  - 06 Nov 2025, Kelvin J. L. Koa, et al.

  - [[Official Code - VTA](https://github.com/chen-jan/VTA)]

- [LEAF: Large Language Diffusion Model for Time Series Forecasting](https://aclanthology.org/2025.findings-emnlp.58/) `EMNLP 2025 Findings`

  - 04 Nov 2025, Yuhang Pei, et al.

  - [[Official Code - LEAF](https://github.com/YushengZhao/LEAF)]

- [DoFlow: Flow-based Generative Models for Interventional and Counterfactual Forecasting on Time Series](https://arxiv.org/abs/2511.02137) `ICLR 2026`

  - 04 Nov 2025, Dongze Wu, et al.

- [TempoPFN: Synthetic Pre-training of Linear RNNs for Zero-shot Time Series Forecasting](https://arxiv.org/abs/2510.25502) `NeurIPS 2026`

  - 29 Oct 2025, Vladyslav Moroshan, et al.

- [Selective Learning for Deep Time Series Forecasting](https://arxiv.org/abs/2510.25207) `NeurIPS 2025`

  - 29 Oct 2025, Yisong Fu, et al.

  - [[Official Code - selective-learning](https://github.com/GestaltCogTeam/selective-learning)]

- [DistDF: Time-Series Forecasting Needs Joint-Distribution Wasserstein Alignment](https://arxiv.org/abs/2510.24574) `ICLR 2026`

  - 28 Oct 2025, Hao Wang, et al.

  - [[Official Code - DistDF](https://github.com/Master-PLC/DistDF)]

- [Quadratic Direct Forecast for Training Multi-Step Time-Series Forecast Models](https://arxiv.org/abs/2511.00053) `ICLR 2026`

  - 28 Oct 2025, Hao Wang, et al.

  - [[Official Code - QDF](https://github.com/Master-PLC/QDF)]

- [SwiftTS: A Swift Selection Framework for Time Series Pre-trained Models via Multi-task Meta-Learning](https://arxiv.org/abs/2510.23051) `ICLR 2026`

  - 27 Oct 2025, Tengxue Zhang, et al.

- [DBLoss: Decomposition-based Loss Function for Time Series Forecasting](https://arxiv.org/abs/2510.23672) `NeurIPS 2025`

  - 27 Oct 2025, Xiangfei Qiu, et al.

  - [[Official Code - DBLoss](https://github.com/decisionintelligence/DBLoss)]

- [Abstain Mask Retain Core: Time Series Prediction by Adaptive Masking Loss with Representation Consistency](https://arxiv.org/abs/2510.19980) `NeurIPS 2025`

  - 22 Oct 2025, Renzhao Liang, et al.

  - [[Official Code - AMRC](https://github.com/MazelTovy/AMRC)]

- [SEMPO: Lightweight Foundation Models for Time Series Forecasting](https://arxiv.org/abs/2510.19710) `NeurIPS 2025`

  - 22 Oct 2025, Hui He, et al.

  - [[Official Code - SEMPO](https://github.com/mala-lab/SEMPO)]

- [Understanding the Implicit Biases of Design Choices for Time Series Foundation Models](https://arxiv.org/abs/2510.19236) `ICLR 2026`

  - 22 Oct 2025, Annan Yu, et al.

  - [[Official Code - TSFM-Biases](https://github.com/amazon-science/TSFM-Biases)]

- [Online Time Series Forecasting with Theoretical Guarantees](https://arxiv.org/abs/2510.18281) `NeurIPS 2025`

  - 21 Oct 2025, Zijian Li, et al.

- [Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821)

  - 17 Oct 2025, Abdul Fatir Ansari, et al.

  - [[Official Code - chronos-2](https://huggingface.co/amazon/chronos-2)]

- [Tackling Time-Series Forecasting Generalization via Mitigating Concept Drift](https://arxiv.org/abs/2510.14814) `ICLR 2026`

  - 16 Oct 2025, Zhiyuan Zhao, et al.

  - [[Official Code - ShifTS](https://github.com/AdityaLab/ShifTS)]

- [Enhancing Time Series Forecasting through Selective Representation Spaces: A Patch Perspective](https://arxiv.org/abs/2510.14510) `NeurIPS 2025`

  - 16 Oct 2025, Xingjian Wu, et al.

  - [[Official Code - SRSNet](https://github.com/decisionintelligence/SRSNet)]

- [Rethinking Evaluation in the Era of Time Series Foundation Models: (Un)known Information Leakage Challenges](https://arxiv.org/abs/2510.13654)

  - 15 Oct 2025, Marcel Meyer, et al.

- [STAR: Boosting Time Series Foundation Models for Anomaly Detection through State-aware Adapter](https://arxiv.org/abs/2510.16014) `NeurIPS 2026`

  - 15 Oct 2025, Hanyin Cheng, et al.

- [Synthetic Series-Symbol Data Generation for Time Series Foundation Models](https://arxiv.org/abs/2510.08445) `NeurIPS 2025`

  - 09 Oct 2025, Wenxuan Wang, et al.

  - [[Official Code - SymTime](https://github.com/wwhenxuan/SymTime)]

- [StarEmbed: Benchmarking Time Series Foundation Models on Astronomical Observations of Variable Stars](https://arxiv.org/abs/2510.06200) `ICML 2026`

  - 07 Oct 2025, Weijian Li, et al.

- [Invariant Representation Learning for Source-Free Time Series Forecasting with LLM-Centric Proxy Denoising](https://arxiv.org/abs/2510.05589) `ICML 2026`

  - 07 Oct 2025, Kangjia Yan, et al.

  - [[Official Code - TimeID](https://github.com/decisionintelligence/TimeID)]

- [TelecomTS: A Multi-Modal Observability Dataset for Time Series and Language Analysis](https://arxiv.org/abs/2510.06063) `ICML 2026`

  - 07 Oct 2025, Austin Feng, et al.

  - [[Official Code - TelecomTS](https://github.com/Ali-maatouk/TelecomTS)]

- [Test-Time Efficient Pretrained Model Portfolios for Time Series Forecasting](https://arxiv.org/abs/2510.06419) `ICLR 2026`

  - 07 Oct 2025, Mert Kayaalp, et al.

- [Benchmarking M-LTSF: Frequency and Noise-Based Evaluation of Multivariate Long Time Series Forecasting Models](https://arxiv.org/abs/2510.04900)

  - 06 Oct 2025, Nick Janßen, et al.

- [ResCP: Reservoir Conformal Prediction for Time Series Forecasting](https://arxiv.org/abs/2510.05060) `ICLR 2026`

  - 06 Oct 2025, Roberto Neglia, et al.

  - [[Official Code - ResCP](https://github.com/RobertoNeglia/reservoir-conformal-prediction)]

- [How Different from the Past? Spatio-Temporal Time Series Forecasting with Self-Supervised Deviation Learning](https://arxiv.org/abs/2510.04908) `NeurIPS 2025`

  - 06 Oct 2025, Haotian Gao, et al.

  - [[Official Code - ST-SSDL](https://github.com/Jimmy-7664/ST-SSDL)]

- [PhaseFormer: From Patches to Phases for Efficient and Effective Time Series Forecasting](https://arxiv.org/abs/2510.04134) `ICLR 2026`

  - 05 Oct 2025, Yiming Niu, et al.

  - [[Official Code - PhaseFormer_TSL](https://github.com/neumyor/PhaseFormer_TSL)]

- [OpenTSLM: Time-Series Language Models for Reasoning over Multivariate Medical Text- and Time-Series Data](https://arxiv.org/abs/2510.02410) `ICML 2026`

  - 02 Oct 2025, Patrick Langer, et al.

- [Understanding Transformers for Time Series: Rank Structure, Flow-of-ranks, and Compressibility](https://arxiv.org/abs/2510.03358) `ICLR 2026`

  - 02 Oct 2025, Annan Yu, et al.

- [TsLLM: Augmenting LLMs for General Time Series Understanding and Prediction](https://arxiv.org/abs/2510.01111) `ICML 2026`

  - 01 Oct 2025, Felix Parker, et al.

- [TimeEmb: A Lightweight Static-Dynamic Disentanglement Framework for Time Series Forecasting](https://arxiv.org/abs/2510.00461) `NeurIPS 2025`

  - 01 Oct 2025, Mingyuan Xia, et al.

  - [[Official Code - TimeEmb](https://github.com/showmeon/TimeEmb)]

- [fev-bench: A Realistic Benchmark for Time Series Forecasting](https://arxiv.org/abs/2509.26468) `NeurIPS 2026`

  - 30 Sep 2025, Oleksandr Shchur, et al.

- [Kairos: Toward Adaptive and Parameter-Efficient Time Series Foundation Models](https://arxiv.org/abs/2509.25826) `NeurIPS 2026`

  - 30 Sep 2025, Kun Feng, et al.

  - [[Official Code - Kairos](https://github.com/foundation-model-research/Kairos)]

- [ReNF: Rethinking the Design of Neural Long-Term Time Series Forecasters](https://arxiv.org/abs/2509.25914) `ICML 2026`

  - 30 Sep 2025, Yihang Lu, et al.

  - [[Official Code - ReNF](https://github.com/Luoauoa/ReNF)]

- [TimeOmni-1: Incentivizing Complex Reasoning with Time Series in Large Language Models](https://arxiv.org/abs/2509.24803) `ICLR 2026`

  - 29 Sep 2025, Tong Guan, et al.

  - [[Official Code - TimeOmni-1](https://github.com/AntonGuan/TimeOmni-1)]

- [MAESTRO : Adaptive Sparse Attention and Robust Learning for Multimodal Dynamic Time Series](https://arxiv.org/abs/2509.25278) `NeurIPS 2025`

  - 29 Sep 2025, Payal Mohapatra, et al.

- [Characteristic Root Analysis and Regularization for Linear Time Series Forecasting](https://arxiv.org/abs/2509.23597) `ICLR 2026`

  - 28 Sep 2025, Zheng Wang, et al.

  - [[Official Code - RootPurge](https://github.com/Wangzzzzzzzz/RootPurge)]

- [Hermes: A Multi-Scale Spatial-Temporal Hypergraph Network for Stock Time Series Forecasting](https://arxiv.org/abs/2509.23668) `NeurIPS 2026`

  - 28 Sep 2025, Xiangfei Qiu, et al.

- [Beyond Model Ranking: Predictability-Aligned Evaluation for Time Series Forecasting](https://arxiv.org/abs/2509.23074) `ICML 2026`

  - 27 Sep 2025, Wanjin Feng, et al.

  - [[Official Code - TS_Predictability](https://github.com/WanjinVon/TS_Predictability)]

- [ASTGI: Adaptive Spatio-Temporal Graph Interactions for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2509.23313) `ICLR 2026`

  - 27 Sep 2025, Xvyuan Liu, et al.

- [ProtoTS: Learning Hierarchical Prototypes for Explainable Time Series Forecasting](https://arxiv.org/abs/2509.23159) `ICLR 2026`

  - 27 Sep 2025, Ziheng Peng, et al.

  - [[Official Code - ProtoTS](https://github.com/SKURA502/ProtoTS)]

- [Aurora: Towards Universal Generative Multimodal Time Series Forecasting](https://arxiv.org/abs/2509.22295) `ICLR 2026`

  - 26 Sep 2025, Xingjian Wu, et al.

- [SciTS: Scientific Time Series Understanding and Generation with LLMs](https://arxiv.org/abs/2510.03255) `ICLR 2026`

  - 26 Sep 2025, Wen Wu, et al.

- [ChaosNexus: A Foundation Model for ODE-based Chaotic System Forecasting with Hierarchical Multi-scale Awareness](https://arxiv.org/abs/2509.21802) `ICML 2026`

  - 26 Sep 2025, Chang Liu, et al.

  - [[Official Code - ChaosNexus](https://github.com/tsinghua-fib-lab/ChaosNexus)]

- [Numerion: A Multi-Hypercomplex Model for Time Series Forecasting](https://arxiv.org/abs/2510.03251) `ICLR 2026`

  - 26 Sep 2025, Hanzhong Cao, et al.

- [Towards Foundation Models for Zero-Shot Time Series Anomaly Detection: Leveraging Synthetic Data and Relative Context Discrepancy](https://arxiv.org/abs/2509.21190) `ICML 2026`

  - 25 Sep 2025, Tian Lan, et al.

  - [[Official Code - Time-RCD](https://github.com/thu-sail-lab/Time-RCD)]

- [Conditionally Whitened Generative Models for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2509.20928) `ICLR 2026`

  - 25 Sep 2025, Yanfeng Yang, et al.

- [Why Attention Fails: The Degeneration of Transformers into MLPs in Time Series Forecasting](https://arxiv.org/abs/2509.20942)

  - 25 Sep 2025, Zida Liang, et al.

  - [[Official Code - TST-Degeneration](https://github.com/Greek-Guardian/TST-Degeneration)]

- [From Samples to Scenarios: A New Paradigm for Probabilistic Forecasting](https://arxiv.org/abs/2509.19975) `ICLR 2026`

  - 24 Sep 2025, Xilin Dai, et al.

  - [[Official Code - TimePrism](https://github.com/Fifthky/TimePrism)]

- [Super-Linear: A Lightweight Pretrained Mixture of Linear Experts for Time Series Forecasting](https://arxiv.org/abs/2509.15105) `TMLR 2026`

  - 18 Sep 2025, Liran Nochumsohn, et al.

  - [[Official Code - SuperLinear](https://github.com/azencot-group/SuperLinear)]

- [DAG: A Dual Correlation Network for Time Series Forecasting with Exogenous Variables](https://arxiv.org/abs/2509.14933) `ICML 2026`

  - 18 Sep 2025, Xiangfei Qiu, et al.

  - [[Official Code - DAG](https://github.com/decisionintelligence/DAG)]

- [DPANet: Dual Pyramid Attention Network for Multivariate Time Series Forecasting](https://arxiv.org/abs/2509.14868) `ICASSP 2026`

  - 18 Sep 2025, Qianyang Li, et al.

  - [[Official Code - DPANet](https://github.com/hit636/DPANet)]

- [Bridging Past and Future: Distribution-Aware Alignment for Time Series Forecasting](https://arxiv.org/abs/2509.14181) `ICLR 2026`

  - 17 Sep 2025, Yifan Hu, et al.

  - [[Official Code - TimeAlign](https://github.com/TROUBADOUR000/TimeAlign)]

- [Dynamic Relational Priming Improves Transformer in Multivariate Time Series](https://arxiv.org/abs/2509.12196) `ICML 2026`

  - 15 Sep 2025, Hunjae Lee, et al.

- [Online time series prediction using feature adjustment](https://arxiv.org/abs/2509.03810) `ICLR 2026`

  - 04 Sep 2025, Xiannan Huang, et al.

  - [[Official Code - ADAPT-Z](https://github.com/xiannanhuang/ADAPT-Z)]

- [Conformal Prediction for Time-series Forecasting with Change Points](https://arxiv.org/abs/2509.02844) `NeurIPS 2025`

  - 02 Sep 2025, Sophia Sun, et al.

- [Text Reinforcement for Multimodal Time Series Forecasting](https://arxiv.org/abs/2509.00687)

  - 31 Aug 2025, Chen Su, et al.

  - [[Official Code - TeR-TSF](https://github.com/synlp/TeR-TSF)]

- [FinCast: A Foundation Model for Financial Time-Series Forecasting](https://arxiv.org/abs/2508.19609) `CIKM 2025`

  - 27 Aug 2025, Zhuohang Zhu, et al.

- [FLAIRR-TS -- Forecasting LLM-Agents with Iterative Refinement and Retrieval for Time Series](https://arxiv.org/abs/2508.19279) `EMNLP 2025 Findings`

  - 24 Aug 2025, Gunjan Jalori, et al.

- [Dynamic Sector Fusion Transformer for Stock Index Prediction](https://dl.acm.org/doi/10.1145/3772726.3772794) `ICDA 2025`

  - 22 Aug 2025, Xu Wang, et al.

- [EventTSF: Event-Aware Non-Stationary Time Series Forecasting](https://arxiv.org/abs/2508.13434) `IJCAI 2026`

  - 19 Aug 2025, Yunfeng Ge, et al.

  - [[Official Code - EventTSF](https://github.com/WinfredGe/EventTSF)]

- [Interpreting Time Series Forecasts with LIME and SHAP: A Case Study on the Air Passengers Dataset](https://arxiv.org/abs/2508.12253)

  - 17 Aug 2025, Manish Shukla, et al.

- [Wavelet Mixture of Experts for Time Series Forecasting](https://arxiv.org/abs/2508.08825) `Expert Systems with Applications 2026`

  - 12 Aug 2025, Zheng Zhou, et al.

- [Semantic-Enhanced Time-Series Forecasting via Large Language Models](https://arxiv.org/abs/2508.07697) `ICLR 2026`

  - 11 Aug 2025, Hao Liu, et al.

  - [[Official Code - SE-LLM](https://github.com/LH325/SE-LLM)]

- [From Values to Tokens: An LLM-Driven Framework for Context-aware Time Series Forecasting via Symbolic Discretization](https://arxiv.org/abs/2508.09191) `IJCAI 2026`

  - 08 Aug 2025, Xiaoyu Tao, et al.

  - [[Official Code - TokenCast](https://github.com/Xiaoyu-Tao/TokenCast)]

- [FlowState: Sampling-Rate-Equivariant Time-Series Forecasting](https://arxiv.org/abs/2508.05287) `ICML 2026`

  - 07 Aug 2025, Lars Graf, et al.

  - [[Official Code - FlowState](https://github.com/ibm-granite/granite-tsfm/tree/main/tsfm_public/models/flowstate)]

- [FeDaL: Federated Dataset Learning for General Time Series Foundation Models](https://arxiv.org/abs/2508.04045) `ICLR 2026`

  - 06 Aug 2025, Shengchao Chen, et al.

  - [[Official Code - FeDaL](https://github.com/shengchaochen82/FeDaL)]

- [T3Time: Tri-Modal Time Series Forecasting via Adaptive Multi-Head Alignment and Residual Fusion](https://arxiv.org/abs/2508.04251) `AAAI 2026`

  - 06 Aug 2025, Abdul Monaf Chowdhury, et al.

  - [[Official Code - T3Time](https://github.com/monaf-chowdhury/T3Time)]

- [SpikeSTAG: A Dendritic Compartmental Spiking Graph Network for Multivariate Time-Series Forecasting](https://arxiv.org/abs/2508.02069) `NeurIPS 2026`

  - 04 Aug 2025, Bang Hu, et al.

- [CauKer: Classification Time Series Foundation Models Can Be Pretrained on Synthetic Data](https://arxiv.org/abs/2508.02879) `ICLR 2026`

  - 04 Aug 2025, Shifeng Xie, et al.

- [DMSC: Dynamic Multi-Scale Coordination Framework for Time Series Forecasting](https://arxiv.org/abs/2508.02753) `TKDD 2026`

  - 03 Aug 2025, Haonan Yang, et al.

  - [[Official Code - DMSC](https://github.com/1327679995/DMSC)]

- [OccamVTS: Distilling Vision Models to 1% Parameters for Time Series Forecasting](https://arxiv.org/abs/2508.01727) `AAAI 2026`

  - 03 Aug 2025, Sisuo Lyu, et al.

  - [[Official Code - OccamVTS](https://github.com/sisuolv/OccamVTS)]

- [CMA: A Unified Contextual Meta-Adaptation Methodology for Time-Series Denoising and Prediction](https://dl.acm.org/doi/10.1145/3711896.3736881) `KDD 2025`

  - 03 Aug 2025, Haiqi Jiang, et al.

  - [[Official Code - CMA_KDD_2025](https://github.com/FancyAI-SCNU/CMA_KDD_2025)]

- [Enhancer: A Distribution-Aware Framework with Temporal-Relational Meta-Learning for Stock Prediction](https://dl.acm.org/doi/10.1145/3711896.3736934) `KDD 2025`

  - 03 Aug 2025, Weijun Chen, et al.

- [Multi-period Learning for Financial Time Series Forecasting](https://dl.acm.org/doi/10.1145/3690624.3709422) `KDD 2025`

  - 03 Aug 2025, Xu Zhang, et al.

  - [[Official Code - MLF](https://github.com/Meteor-Stars/MLF)]

- [Time Series Forecasting Through the Lens of Dynamics](https://arxiv.org/abs/2507.15774) `ICML 2026`

  - 21 Jul 2025, Alexis-Raja Brachet, et al.

- [U-Cast: Learning Hierarchical Structures for High-Dimensional Time Series Forecasting](https://arxiv.org/abs/2507.15119)

  - 20 Jul 2025, Juntong Ni, et al.

  - [[Official Code - Time-HD-Lib](https://github.com/UnifiedTSAI/Time-HD-Lib)]

- [FLDmamba: Integrating Fourier and Laplace Transform Decomposition with Mamba for Enhanced Time Series Prediction](https://arxiv.org/abs/2507.12803) `Neural Networks 2027`

  - 17 Jul 2025, Qianru Zhang, et al.

- [The Power of Architecture: Deep Dive into Transformer Architectures for Long-Term Time Series Forecasting](https://arxiv.org/abs/2507.13043)

  - 17 Jul 2025, Lefei Shen, et al.

  - [[Official Code - TSF_architecture](https://github.com/HALF111/TSF_architecture)]

- [Robust Causal Discovery in Real-World Time Series with Power-Laws](https://arxiv.org/abs/2507.12257) `ICML 2026`

  - 16 Jul 2025, Matteo Tusoni, et al.

  - [[Official Code - PLACy](https://github.com/matteotusoni/PLACy)]

- [A Generalizable Physics-Enhanced State Space Model for Long-Term Dynamics Forecasting in Complex Environments](https://arxiv.org/abs/2507.10792) `ICML 2025`

  - 14 Jul 2025, Yuchen Wang, et al.

- [Fourier Basis Mapping: A Time-Frequency Learning Framework for Time Series Forecasting](https://arxiv.org/abs/2507.09445)

  - 13 Jul 2025, Runze Yang, et al.

  - [[Official Code - FBM-S](https://github.com/runze1223/FBM-S)]

- [TimeBase: The Power of Minimalism in Efficient Long-term Time Series Forecasting](https://proceedings.mlr.press/v267/huang25az.html) `ICML 2025`

  - 13 Jul 2025, Qihe Huang, et al.

  - [[Official Code - TimeBase](https://github.com/hqh0728/TimeBase)]

- [Conditional Diffusion Model with Nonlinear Data Transformation for Time Series Forecasting](https://openreview.net/forum?id=kcUNMKqrCg) `ICML 2025`

  - 13 Jul 2025, RISHI JINKA, et al.

- [Shifting Time: Time-series Forecasting with Khatri-Rao Neural Operators](https://openreview.net/forum?id=emkdmORaj4) `ICML 2025`

  - 13 Jul 2025, Srinath Dama, et al.

  - [[Official Code - ShiftingTime](https://github.com/srinathdama/ShiftingTime)]

- [FSTLLM: Spatio-Temporal LLM for Few Shot Time Series Forecasting](https://openreview.net/forum?id=oyoiHf51es) `ICML 2025`

  - 13 Jul 2025, Yue Jiang, et al.

  - [[Official Code - FSTLLM](https://github.com/JIANGYUE61610306/FSTLLM)]

- [CFPT: Empowering Time Series Forecasting through Cross-Frequency Interaction and Periodic-Aware Timestamp Modeling](https://openreview.net/forum?id=hHYjiOJFum) `ICML 2025`

  - 13 Jul 2025, Feifei Kou, et al.

  - [[Official Code - CFPT](https://github.com/BUPT-SN/CFPT)]

- [Slimming the Fat-Tail: Morphing-Flow for Adaptive Time Series Modeling](https://openreview.net/forum?id=gwlJgoq5QZ) `ICML 2025`

  - 13 Jul 2025, Tianyu Liu, et al.

- [TimeStacker: A Novel Framework with Multilevel Observation for Capturing Nonstationary Patterns in Time Series Forecasting](https://openreview.net/forum?id=5RYSqSKz9b) `ICML 2025`

  - 13 Jul 2025, Qinglong Liu, et al.

- [SpikF: Spiking Fourier Network for Efficient Long-term Prediction](https://openreview.net/forum?id=5jlvLwoO1n) `ICML 2025`

  - 13 Jul 2025, Wenjie Wu, et al.

  - [[Official Code - SpikF](https://github.com/WWJ-creator/SpikF)]

- [Information Bottleneck-guided MLPs for Robust Spatial-temporal Forecasting](https://openreview.net/forum?id=pqSLcEbk5X) `ICML 2025`

  - 13 Jul 2025, Min Chen, et al.

  - [[Official Code - RSTIB](https://github.com/mchen644/RSTIB)]

- [A Closer Look at Transformers for Time Series Forecasting: Understanding Why They Work and Where They Struggle](https://openreview.net/forum?id=kHEVCfES4Q) `ICML 2025`

  - 13 Jul 2025, Yu Chen, et al.

- [Hi-Patch: Hierarchical Patch GNN for Irregular Multivariate Time Series](https://openreview.net/forum?id=nBgQ66iEUu) `ICML 2025`

  - 13 Jul 2025, Yicheng Luo, et al.

  - [[Official Code - Hi-Patch](https://github.com/easonLuo2001/Hi-Patch)]

- [MoFE-Time: Mixture of Frequency Domain Experts for Time-Series Forecasting Models](https://arxiv.org/abs/2507.06502)

  - 09 Jul 2025, Yiwen Liu, et al.

  - [[Official Code - mofe-time](https://github.com/alg-znsy-li/mofe-time)]

- [When Will It Fail?: Anomaly to Prompt for Forecasting Future Anomalies in Time Series](https://arxiv.org/abs/2506.23596) `ICML 2025`

  - 30 Jun 2025, Min-Yeong Park, et al.

- [The language of time: a language model perspective on time-series foundation models](https://arxiv.org/abs/2507.00078)

  - 29 Jun 2025, Yi Xie, et al.

- [UniCA: Unified Covariate Adaptation for Time Series Foundation Model](https://arxiv.org/abs/2506.22039) `ICLR 2026`

  - 27 Jun 2025, Lu Han, et al.

  - [[Official Code - UniCA](https://github.com/hanlu-nju/UniCA)]

- [ITFormer: Bridging Time Series and Natural Language for Multi-Modal QA with Large-Scale Multitask Dataset](https://arxiv.org/abs/2506.20093) `ICML 2025`

  - 25 Jun 2025, Yilin Wang, et al.

- [Multi-Scale Finetuning for Encoder-based Time Series Foundation Models](https://arxiv.org/abs/2506.14087) `NeurIPS 2025`

  - 17 Jun 2025, Zhongzheng Qiao, et al.

  - [[Official Code - MSFT](https://github.com/zqiao11/MSFT)]

- [SKOLR: Structured Koopman Operator Linear RNN for Time-Series Forecasting](https://arxiv.org/abs/2506.14113) `ICML 2025`

  - 17 Jun 2025, Yitian Zhang, et al.

  - [[Official Code - SKOLR](https://github.com/networkslab/SKOLR)]

- [Time Series Forecasting via Reasoning: A Slow-Thinking Approach with Reinforcement Fine-Tuned LLMs](https://arxiv.org/abs/2506.10630) `CIKM 2026`

  - 12 Jun 2025, Yitong Zhou, et al.

  - [[Official Code - Time-R1](https://github.com/lqzxt/Time-R1)]

- [Time-IMM: A Dataset and Benchmark for Irregular Multimodal Multivariate Time Series](https://arxiv.org/abs/2506.10412) `NeurIPS 2025`

  - 12 Jun 2025, Ching Chang, et al.

  - [[Official Code - IMM-TSF](https://github.com/blacksnail789521/IMM-TSF)]

- [Towards Robust Real-World Multivariate Time Series Forecasting: A Unified Framework for Dependency, Asynchrony, and Missingness](https://arxiv.org/abs/2506.08660) `ICLR 2026`

  - 10 Jun 2025, Jinkwan Jang, et al.

- [TRACE: Grounding Time Series in Context for Multimodal Embedding and Retrieval](https://arxiv.org/abs/2506.09114) `NeurIPS 2025`

  - 10 Jun 2025, Jialin Chen, et al.

- [Explore the Time Series Forecasting Potential of TabPFN Leveraging the Intrinsic Periodicity of Data](https://openreview.net/forum?id=7JGD1kNlzU)

  - 10 Jun 2025, Sibo Cai, et al.

  - [[Official Code - TabPFN-TSP](https://github.com/sibo-cai/TabPFN-TSP)]

- [KARMA: A Multilevel Decomposition Hybrid Mamba Framework for Multivariate Long-Term Time Series Forecasting](https://arxiv.org/abs/2506.08939) `WASA 2025`

  - 10 Jun 2025, Hang Ye, et al.

  - [[Official Code - KARMA](https://github.com/yedadasd/KARMA)]

- [MIRA: Medical Time Series Foundation Model for Real-World Health Data](https://arxiv.org/abs/2506.07584) `NeurIPS 2025`

  - 09 Jun 2025, Hao Li, et al.

- [TimeRecipe: A Time-Series Forecasting Recipe via Benchmarking Module Level Effectiveness](https://arxiv.org/abs/2506.06482) `ICLR 2026`

  - 06 Jun 2025, Zhiyuan Zhao, et al.

  - [[Official Code - TimeRecipe](https://github.com/AdityaLab/TimeRecipe)]

- [TimeWak: Temporal Chained-Hashing Watermark for Time Series Data](https://arxiv.org/abs/2506.06407) `NeurIPS 2025`

  - 06 Jun 2025, Zhi Wen Soi, et al.

- [LETS Forecast: Learning Embedology for Time Series Forecasting](https://arxiv.org/abs/2506.06454) `ICML 2025`

  - 06 Jun 2025, Abrar Majeedi, et al.

- [LightGTS: A Lightweight General Time Series Forecasting Model](https://arxiv.org/abs/2506.06005) `ICML 2025`

  - 06 Jun 2025, Yihang Wang, et al.

  - [[Official Code - LightGTS](https://github.com/decisionintelligence/LightGTS)]

- [Neural MJD: Neural Non-Stationary Merton Jump Diffusion for Time Series Prediction](https://arxiv.org/abs/2506.04542) `NeurIPS 2025`

  - 05 Jun 2025, Yuanpei Gao, et al.

  - [[Official Code - Neural MJD](https://github.com/DSL-Lab/neural-MJD)]

- [Winner-takes-all for Multivariate Probabilistic Time Series Forecasting](https://arxiv.org/abs/2506.05515) `ICML 2025`

  - 05 Jun 2025, Adrien Cortés, et al.

  - [[Official Code - timeMCL](https://github.com/Victorletzelter/timeMCL)]

- [TIMING: Temporality-Aware Integrated Gradients for Time Series Explanation](https://arxiv.org/abs/2506.05035) `ICML 2025`

  - 05 Jun 2025, Hyeongwon Jang, et al.

  - [[Official Code - TIMING](https://github.com/drumpt/TIMING)]

- [Rating Quality of Diverse Time Series Data by Meta-learning from LLM Judgment](https://arxiv.org/abs/2506.01290) `ICLR 2026`

  - 02 Jun 2025, Shunyu Wu, et al.

  - [[Official Code - TSRating](https://github.com/clsr1008/TSRating)]

- [Learning with Calibration: Exploring Test-Time Computing of Spatio-Temporal Forecasting](https://arxiv.org/abs/2506.00635) `NeurIPS 2025`

  - 31 May 2025, Wei Chen, et al.

  - [[Official Code - ST-TTC](https://github.com/Onedean/ST-TTC)]

- [Can Slow-thinking LLMs Reason Over Time? Empirical Studies in Time Series Forecasting](https://arxiv.org/abs/2505.24511) `WSDM 2026`

  - 30 May 2025, Jiahao Wang, et al.

  - [[Official Code - TimeReasoner](https://github.com/realwangjiahao/TimeReasoner)]

- [Timing is Important: Risk-aware Fund Allocation based on Time-Series Forecasting](https://arxiv.org/abs/2505.24835) `KDD 2025`

  - 30 May 2025, Fuyuan Lyu, et al.

  - [[Official Code - RTS-PnO](https://github.com/fuyuanlyu/RTS-PnO)]

- [Less is More: Unlocking Specialization of Time Series Foundation Models via Structured Pruning](https://arxiv.org/abs/2505.23195) `NeurIPS 2025`

  - 29 May 2025, Lifan Zhao, et al.

- [Improving Time Series Forecasting via Instance-aware Post-hoc Revision](https://arxiv.org/abs/2505.23583) `NeurIPS 2025`

  - 29 May 2025, Zhiding Liu, et al.

  - [[Official Code - PIR](https://github.com/icantnamemyself/PIR)]

- [TiRex: Zero-Shot Forecasting Across Long and Short Horizons with Enhanced In-Context Learning](https://arxiv.org/abs/2505.23719) `NeurIPS 2025`

  - 29 May 2025, Andreas Auer, et al.

  - [[Official Code - tirex](https://github.com/NX-AI/tirex)]

- [Multi-Modal View Enhanced Large Vision Models for Long-Term Time Series Forecasting](https://arxiv.org/abs/2505.24003) `NeurIPS 2025`

  - 29 May 2025, ChengAo Shen, et al.

  - [[Official Code - dmmv](https://github.com/D2I-Group/dmmv)]

- [K²VAE: A Koopman-Kalman Enhanced Variational AutoEncoder for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2505.23017) `ICML 2025`

  - 29 May 2025, Xingjian Wu, et al.

  - [[Official Code - K2VAE](https://github.com/decisionintelligence/K2VAE)]

- [Non-collective Calibrating Strategy for Time Series Forecasting](https://arxiv.org/abs/2506.03176) `IJCAI 2025`

  - 29 May 2025, Bin Wang, et al.

  - [[Official Code - SoP](https://github.com/hanyuki23/SoP)]

- [IMTS is Worth Time × Channel Patches: Visual Masked Autoencoders for Irregular Multivariate Time Series Prediction](https://arxiv.org/abs/2505.22815) `ICML 2025`

  - 28 May 2025, Zhangyi Hu, et al.

  - [[Official Code - VIMTS](https://github.com/WHU-HZY/VIMTS)]

- [TimePro: Efficient Multivariate Long-term Time Series Forecasting with Variable- and Time-Aware Hyper-state](https://arxiv.org/abs/2505.20774) `ICML 2025`

  - 27 May 2025, Xiaowen Ma, et al.

  - [[Official Code - TimePro](https://github.com/xwmaxwma/TimePro)]

- [CMoS: Rethinking Time Series Prediction Through the Lens of Chunk-wise Spatial Correlations](https://arxiv.org/abs/2505.19090) `ICML 2025`

  - 25 May 2025, Haotian Si, et al.

  - [[Official Code - CMoS](https://github.com/CSTCloudOps/CMoS)]

- [Breaking Silos: Adaptive Model Fusion Unlocks Better Time Series Forecasting](https://arxiv.org/abs/2505.18442) `ICML 2025`

  - 24 May 2025, Zhining Liu, et al.

  - [[Official Code - TimeFuse](https://github.com/ZhiningLiu1998/TimeFuse)]

- [Time-o1: Time-Series Forecasting Needs Transformed Label Alignment](https://arxiv.org/abs/2505.17847) `NeurIPS 2025`

  - 23 May 2025, Hao Wang, et al.

  - [[Official Code - Time-o1](https://github.com/Master-PLC/Time-o1)]

- [Ellipsoidal Time Series Forecasting](https://arxiv.org/abs/2505.17370) `ICML 2026`

  - 23 May 2025, Qilin Wang

- [BLAST: Balanced Sampling Time Series Corpus for Universal Forecasting Models](https://arxiv.org/abs/2505.17871) `KDD 2025`

  - 23 May 2025, Zezhi Shao, et al.

  - [[Official Code - BLAST](https://github.com/GestaltCogTeam/BLAST)]

- [HyperIMTS: Hypergraph Neural Network for Irregular Multivariate Time Series Forecasting](https://arxiv.org/abs/2505.17431) `ICML 2025`

  - 23 May 2025, Boyuan Li, et al.

  - [[Official Code - PyOmniTS](https://github.com/Ladbaby/PyOmniTS)]

- [FlowMixer: A Depth-Agnostic Neural Architecture for Interpretable Spatiotemporal Forecasting](https://arxiv.org/abs/2505.16786) `NeurIPS 2025`

  - 22 May 2025, Fares B. Mehouachi, et al.

  - [[Official Code - FlowMixer](https://github.com/FaresBMehouachi/FlowMixer)]

- [Time Tracker: Mixture-of-Experts-Enhanced Foundation Time Series Forecasting Model with Decoupled Training Pipelines](https://arxiv.org/abs/2505.15151)

  - 21 May 2025, Aobo Liang, et al.

- [Sonnet: Spectral Operator Neural Network for Multivariable Time Series Forecasting](https://arxiv.org/abs/2505.15312) `AAAI 2026`

  - 21 May 2025, Yuxuan Shu, et al.

  - [[Official Code - Sonnet](https://github.com/ClaudiaShu/Sonnet)]

- [Forging Time Series with Language: A Large Language Model Approach to Synthetic Data Generation](https://arxiv.org/abs/2505.17103) `NeurIPS 2025`

  - 21 May 2025, Cécile Rousseau, et al.

- [Byte Pair Encoding for Efficient Time Series Forecasting](https://arxiv.org/abs/2505.14411) `ICML 2026`

  - 20 May 2025, Leon Götz, et al.

- [This Time is Different: An Observability Perspective on Time Series Foundation Models](https://arxiv.org/abs/2505.14766) `NeurIPS 2025`

  - 20 May 2025, Ben Cohen, et al.

  - [[Official Code - toto](https://github.com/DataDog/toto)]

- [Output Scaling: YingLong-Delayed Chain of Thought in a Large Pretrained Time Series Forecasting Model](https://arxiv.org/abs/2506.11029)

  - 20 May 2025, Xue Wang, et al.

  - [[Official Code - YingLong](https://github.com/wxie9/YingLong)]

- [Lightweight and Interpretable Transformer via Mixed Graph Algorithm Unrolling for Traffic Forecast](https://arxiv.org/abs/2505.13102) `ICML 2026`

  - 19 May 2025, Ji Qi, et al.

  - [[Official Code - Unrolling-GSP-STForecast](https://github.com/SingularityUndefined/Unrolling-GSP-STForecast)]

- [Time series saliency maps: explaining models across multiple domains](https://arxiv.org/abs/2505.13100) `ICML 2026`

  - 19 May 2025, Christodoulos Kechris, et al.

- [Panda: A pretrained forecast model for chaotic dynamics](https://arxiv.org/abs/2505.13755) `ICLR 2026`

  - 19 May 2025, Jeffrey Lai, et al.

- [TSPulse: Tiny Pre-Trained Models with Disentangled Representations for Rapid Time-Series Analysis](https://arxiv.org/abs/2505.13033) `ICLR 2026`

  - 19 May 2025, Vijay Ekambaram, et al.

- [True Zero-Shot Inference of Dynamical Systems Preserving Long-Term Statistics](https://arxiv.org/abs/2505.13192) `NeurIPS 2025`

  - 19 May 2025, Christoph Jürgen Hemmer, et al.

- [Temporal Query Network for Efficient Multivariate Time Series Forecasting](https://arxiv.org/abs/2505.12917) `ICML 2025`

  - 19 May 2025, Shengsheng Lin, et al.

  - [[Official Code - TQNet](https://github.com/ACAT-SCUT/TQNet)]

- [Context parroting: A simple but tough-to-beat baseline for foundation models in scientific machine learning](https://arxiv.org/abs/2505.11349) `ICLR 2026`

  - 16 May 2025, Yuanzhao Zhang, et al.

- [Rethinking Irregular Time Series Forecasting: A Simple yet Effective Baseline](https://arxiv.org/abs/2505.11250) `AAAI 2026`

  - 16 May 2025, Xvyuan Liu, et al.

  - [[Official Code - APN](https://github.com/decisionintelligence/APN)]

- [OLinear: A Linear Model for Time Series Forecasting in Orthogonally Transformed Domain](https://arxiv.org/abs/2505.08550) `NeurIPS 2025`

  - 12 May 2025, Wenzhen Yue, et al.

  - [[Official Code - OLinear](https://github.com/jackyue1994/OLinear)]

- [DELPHYNE: A Pre-Trained Model for General and Financial Time Series](https://arxiv.org/abs/2506.06288)

  - 12 May 2025, Xueying Ding, et al.

- [Learning Soft Sparse Shapes for Efficient Time-Series Classification](https://arxiv.org/abs/2505.06892) `ICML 2025`

  - 11 May 2025, Zhen Liu, et al.

  - [[Official Code - SoftShape](https://github.com/qianlima-lab/SoftShape)]

- [Non-stationary Diffusion For Probabilistic Time Series Forecasting](https://arxiv.org/abs/2505.04278) `ICML 2025`

  - 07 May 2025, Weiwei Ye, et al.

  - [[Official Code - NsDiff](https://github.com/wwy155/NsDiff)]

- [FilterTS: Comprehensive Frequency Filtering for Multivariate Time Series Forecasting](https://arxiv.org/abs/2505.04158) `AAAI 2025`

  - 07 May 2025, Yulong Wang, et al.

  - [[Official Code - FilterTS](https://github.com/wyl010607/FilterTS)]

- [Retrieval Augmented Time Series Forecasting](https://arxiv.org/abs/2505.04163) `ICML 2025`

  - 07 May 2025, Sungwon Han, et al.

  - [[Official Code - RAFT](https://github.com/archon159/RAFT)]

- [Efficient Multivariate Time Series Forecasting via Calibrated Language Models with Privileged Knowledge Distillation](https://arxiv.org/abs/2505.02138) `ICDE 2025`

  - 04 May 2025, Chenxi Liu, et al.

  - [[Official Code - TimeKD](https://github.com/ChenxiLiu-HNU/TimeKD)]

- [CASA: CNN Autoencoder-based Score Attention for Efficient Multivariate Long-term Time-series Forecasting](https://arxiv.org/abs/2505.02011) `IJCAI 2025`

  - 04 May 2025, Minhyuk Lee, et al.

- [KooNPro: A Variance-Aware Koopman Probabilistic Model Enhanced by Neural Process for Time Series Forecasting](https://openreview.net/forum?id=5oSUgTzs8Y) `ICLR 2025`

  - 24 Apr 2025, Ronghua Zheng, et al.

  - [[Official Code - KooNPro](https://github.com/Rrh-Zheng/Koonpro)]

- [Locally Connected Echo State Networks for Time Series Forecasting](https://openreview.net/forum?id=KeRwLLwZaw) `ICLR 2025`

  - 24 Apr 2025, Filip Matzner, et al.

  - [[Official Code - echo-state-networks](https://github.com/FloopCZ/echo-state-networks)]

- [Root Cause Analysis of Anomalies in Multivariate Time Series through Granger Causal Discovery](https://openreview.net/forum?id=k38Th3x4d9) `ICLR 2025`

  - 24 Apr 2025, Xiao Han, et al.

  - [[Official Code - AERCA](https://github.com/hanxiao0607/AERCA)]

- [CoMRes: Semi-Supervised Time Series Forecasting Utilizing Consensus Promotion of Multi-Resolution](https://openreview.net/forum?id=bRa4JLPzii) `ICLR 2025`

  - 24 Apr 2025, Yunju Cho, et al.

- [PPT: Patch Order Do Matters In Time Series Pretext Task](https://openreview.net/forum?id=7zwIEbSTDy) `ICLR 2025`

  - 24 Apr 2025, Jaeho Kim, et al.

  - [[Official Code - PPT](https://github.com/eai-lab/PPT)]

- [SimpleTM: A Simple Baseline for Multivariate Time Series Forecasting](https://openreview.net/forum?id=oANkBaVci5) `ICLR 2025`

  - 24 Apr 2025, Hui Chen, et al.

  - [[Official Code - SimpleTM](https://github.com/vsingh-group/SimpleTM)]

- [Investigating Pattern Neurons in Urban Time Series Forecasting](https://openreview.net/forum?id=a9vey6B54y) `ICLR 2025`

  - 24 Apr 2025, Chengxin Wang, et al.

  - [[Official Code - PN-Train](https://github.com/cwang-nus/PN-Train)]

- [Fast and Slow Streams for Online Time Series Forecasting Without Information Leakage](https://openreview.net/forum?id=I0n3EyogMi) `ICLR 2025`

  - 24 Apr 2025, Ying-yee Ava Lau, et al.

  - [[Official Code - iclr2025_dsof](https://github.com/yyalau/iclr2025_dsof)]

- [Diffusion-based Decoupled Deterministic and Uncertain Framework for Probabilistic Multivariate Time Series Forecasting](https://openreview.net/forum?id=HdUkF1Qk7g) `ICLR 2025`

  - 24 Apr 2025, Qi Li, et al.

- [TVNet: A Novel Time Series Analysis Method Based on Dynamic Convolution and 3D-Variation](https://openreview.net/forum?id=MZDdTzN6Cy) `ICLR 2025`

  - 24 Apr 2025, Chenghan Li, et al.

- [ms-Mamba: Multi-scale Mamba for Time-Series Forecasting](https://arxiv.org/abs/2504.07654) `Neurocomputing 2026`

  - 10 Apr 2025, Yusuf Meric Karadag, et al.

- [A Comprehensive Survey of Time Series Forecasting: Concepts, Challenges, and Future Directions](https://www.techrxiv.org/users/909144/articles/1283131-a-comprehensive-survey-of-time-series-forecasting-concepts-challenges-and-future-directions) `TKDE 2026`

  - 10 Apr 2025, Mingyue Cheng, et al.

  - [[Official Code - Awesome-Papers-Time-Series-Forecasting](https://github.com/USTCAGI/Awesome-Papers-Time-Series-Forecasting)]

- [From Tokenizer Bias to Backbone Capability: A Controlled Study of LLMs for Time Series Forecasting](https://arxiv.org/abs/2504.08818) `KDD 2026`

  - 09 Apr 2025, Xinyu Zhang, et al.

- [Foundation Models for Time Series: A Survey](https://arxiv.org/abs/2504.04011)

  - 05 Apr 2025, Siva Rama Krishna Kottapalli, et al.

- [Integrating Quantum-Classical Attention in Patch Transformers for Enhanced Time Series Forecasting](https://arxiv.org/abs/2504.00068)

  - 31 Mar 2025, Sanjay Chakraborty, et al.

  - [[Official Code - QCAAPatchTF](https://github.com/sanjaylopa22/QCAAPatchTF)]

- [CausalRivers -- Scaling up benchmarking of causal discovery for real-world time-series](https://arxiv.org/abs/2503.17452) `ICLR 2025`

  - 21 Mar 2025, Gideon Stein, et al.

- [ChronosX: Adapting Pretrained Time Series Models with Exogenous Variables](https://arxiv.org/abs/2503.12107) `AISTATS 2025`

  - 15 Mar 2025, Sebastian Pineda Arango, et al.

  - [[Official Code - chronosx](https://github.com/amazon-science/chronos-forecasting/tree/chronosx)]

- [Mamba time series forecasting with uncertainty quantification](https://arxiv.org/abs/2503.10873) `Machine Learning: Science and Technology 2025`

  - 13 Mar 2025, Pedro Pessoa, et al.

  - [[Official Code - Mamba-ProbTSF](https://github.com/PessoaP/Mamba-ProbTSF)]

- [Minimal Time Series Transformer](https://arxiv.org/abs/2503.09791)

  - 12 Mar 2025, Joni-Kristian Kämäräinen

  - [[Official Code - minimal_time_series_transformer](https://github.com/kamarain/minimal_time_series_transformer)]

- [LangTime: A Language-Guided Unified Model for Time Series Forecasting with Proximal Policy Optimization](https://arxiv.org/abs/2503.08271) `ICML 2025`

  - 11 Mar 2025, Wenzhe Niu, et al.

  - [[Official Code - LangTime](https://github.com/niuwz/LangTime)]

- [TS-LIF: A Temporal Segment Spiking Neuron Network for Time Series Forecasting](https://arxiv.org/abs/2503.05108) `ICLR 2025`

  - 07 Mar 2025, Shibo Feng, et al.

  - [[Official Code - TS-LIF](https://github.com/kkking-kk/TS-LIF)]

- [TS-RAG: Retrieval-Augmented Generation based Time Series Foundation Models are Stronger Zero-Shot Forecaster](https://arxiv.org/abs/2503.07649) `NeurIPS 2025`

  - 06 Mar 2025, Kanghui Ning, et al.

  - [[Official Code - TS-RAG](https://github.com/UConn-DSIS/TS-RAG)]

- [TimeFound: A Foundation Model for Time Series Forecasting](https://arxiv.org/abs/2503.04118)

  - 06 Mar 2025, Congxi Xiao, et al.

- [TimeXL: Explainable Multi-modal Time Series Prediction with LLM-in-the-Loop](https://arxiv.org/abs/2503.01013) `NeurIPS 2025`

  - 02 Mar 2025, Yushan Jiang, et al.

- [Patch-wise Structural Loss for Time Series Forecasting](https://arxiv.org/abs/2503.00877) `ICML 2025`

  - 02 Mar 2025, Dilfira Kudrat, et al.

  - [[Official Code - PS_Loss](https://github.com/Dilfiraa/PS_Loss)]

- [S4M: S4 for multivariate time series forecasting with Missing values](https://arxiv.org/abs/2503.00900) `ICLR 2025`

  - 02 Mar 2025, Jing Peng, et al.

  - [[Official Code - S4M](https://github.com/WINTERWEEL/S4M)]

- [TimesBERT: A BERT-Style Foundation Model for Time Series Understanding](https://arxiv.org/abs/2502.21245) `ACM MM 2025`

  - 28 Feb 2025, Haoran Zhang, et al

- [Efficient Time Series Forecasting via Hyper-Complex Models and Frequency Aggregation](https://arxiv.org/abs/2502.19983)

  - 27 Feb 2025, Eyal Yakir, et al.

- [TSKANMixer: Kolmogorov-Arnold Networks with MLP-Mixer Model for Time Series Forecasting](https://arxiv.org/abs/2502.18410) `AAAI 2025 Workshop`

  - 25 Feb 2025, Young-Chae Hong, et al.

- [TimePFN: Effective Multivariate Time Series Forecasting with Synthetic Data](https://arxiv.org/abs/2502.16294) `AAAI 2025`

  - 22 Feb 2025, Ege Onur Taga, et al.

  - [[Official Code - TimePFN](https://github.com/egetaga/TimePFN)]

- [Mantis: Lightweight Foundation Model for Time Series Classification](https://arxiv.org/abs/2502.15637) `ICML 2026`

  - 21 Feb 2025, Vasilii Feofanov, et al.

- [TimeDistill: Efficient Long-Term Time Series Forecasting with MLP via Cross-Architecture Distillation](https://arxiv.org/abs/2502.15016) `KDD 2026`

  - 20 Feb 2025, Juntong Ni, et al.

  - [[Official Code - TimeDistill](https://github.com/LingFengGold/TimeDistill)]

- [Not All Data are Good Labels: On the Self-supervised Labeling for Time Series Forecasting](https://arxiv.org/abs/2502.14704) `NeurIPS 2025`

  - 20 Feb 2025, Yuxuan Yang, et al.

  - [[Official Code - SCAM](https://github.com/Dutch-voyage/SCAM)]

- [Adapting Large Language Models for Time Series Modeling via a Novel Parameter-efficient Adaptation Method](https://arxiv.org/abs/2502.13725) `ACL 2025 Workshop`

  - 19 Feb 2025, Juyuan Zhang, et al.

- [Lightweight Online Adaption for Time Series Foundation Model Forecasts](https://arxiv.org/abs/2502.12920) `ICML 2025`

  - 18 Feb 2025, Thomas L. Lee, et al.

- [TimeCAP: Learning to Contextualize, Augment, and Predict Time Series Events with Large Language Model Agents](https://arxiv.org/abs/2502.11418) `AAAI 2025`

  - 17 Feb 2025, Geon Lee, et al.

- [A Comprehensive Survey of Deep Learning for Multivariate Time Series Forecasting: A Channel Strategy Perspective](https://arxiv.org/abs/2502.10721) `IJCAI 2026`

  - 15 Feb 2025, Xiangfei Qiu, et al.

  - [[Official Code - CS4TS](https://github.com/decisionintelligence/CS4TS)]

- [AdaPTS: Adapting Univariate Foundation Models to Probabilistic Multivariate Time Series Forecasting](https://arxiv.org/abs/2502.10235) `ICML 2025`

  - 14 Feb 2025, Abdelhakim Benechehab, et al.

  - [[Official Code - AdaPTS](https://github.com/abenechehab/AdaPTS)]

- [Language in the Flow of Time: Time-Series-Paired Texts Weaved into a Unified Temporal Narrative](https://arxiv.org/abs/2502.08942) `ICLR 2026`

  - 13 Feb 2025, Zihao Li, et al.

  - [[Official Code - TaTS](https://github.com/iDEA-iSAIL-Lab-UIUC/TaTS)]

- [Harnessing Vision Models for Time Series Analysis: A Survey](https://arxiv.org/abs/2502.08869) `IJCAI 2025`

  - 13 Feb 2025, Jingchao Ni, et al.

  - [[Official Code - awesome-vision-time-series](https://github.com/D2I-Group/awesome-vision-time-series)]

- [Relational Conformal Prediction for Correlated Time Series](https://arxiv.org/abs/2502.09443) `ICML 2025`

  - 13 Feb 2025, Andrea Cini, et al.

  - [[Official Code - corel](https://github.com/andreacini/corel)]

- [HDT: Hierarchical Discrete Transformer for Multivariate Time Series Forecasting](https://arxiv.org/abs/2502.08302) `AAAI 2025`

  - 12 Feb 2025, Shibo Feng, et al.

  - [[Official Code - HDT](https://github.com/hdtkk/HDT)]

- [Physiome-ODE: A Benchmark for Irregularly Sampled Multivariate Time Series Forecasting Based on Biological ODEs](https://arxiv.org/abs/2502.07489) `ICLR 2025`

  - 11 Feb 2025, Christian Klötergens, et al.

  - [[Official Code - Physiome-ODE](https://github.com/kloetergensc/Physiome-ODE)]

- [Linear Transformers as VAR Models: Aligning Autoregressive Attention Mechanisms with Autoregressive Forecasting](https://arxiv.org/abs/2502.07244) `ICML 2025`

  - 11 Feb 2025, Jiecheng Lu, et al.

- [TimeKAN: KAN-based Frequency Decomposition Learning Architecture for Long-term Time Series Forecasting](https://arxiv.org/abs/2502.06910) `ICLR 2025`

  - 10 Feb 2025, Songtao Huang, et al.

  - [[Official Code - TimeKAN](https://github.com/huangst21/TimeKAN)]

- [Flow-based Conformal Prediction for Multi-dimensional Time Series](https://arxiv.org/abs/2502.05709) `ICLR 2026`

  - 08 Feb 2025, Junghwan Lee, et al.

  - [[Official Code - flow_cp](https://github.com/Jayaos/flow_cp)]

- [Time-VLM: Exploring Multimodal Vision-Language Models for Augmented Time Series Forecasting](https://arxiv.org/abs/2502.04395) `ICML 2025`

  - 06 Feb 2025, Siru Zhong, et al.

  - [[Official Code - Time-VLM](https://github.com/CityMind-Lab/ICML25-TimeVLM)]

- [GTM: A General Time-series Model for Enhanced Representation Learning of Time-Series Data](https://arxiv.org/abs/2502.03264) `ICLR 2026`

  - 05 Feb 2025, Cheng He, et al.

- [Privacy Amplification by Structured Subsampling for Deep Differentially Private Time Series Forecasting](https://arxiv.org/abs/2502.02410) `ICML 2025`

  - 04 Feb 2025, Jan Schuchardt, et al.

- [Sundial: A Family of Highly Capable Time Series Foundation Models](https://arxiv.org/abs/2502.00816) `ICML 2025`

  - 02 Feb 2025, Yong Liu, et al.

  - [[Official Code - Sundial](https://github.com/thuml/Sundial)]

- [Error-quantified Conformal Inference for Time Series](https://arxiv.org/abs/2502.00818) `ICLR 2025`

  - 02 Feb 2025, Junxi Wu, et al.

  - [[Official Code - Error-quantified-Conformal-Inference](https://github.com/creator-xi/Error-quantified-Conformal-Inference)]

- [Amplifier: Bringing Attention to Neglected Low-Energy Components in Time Series Forecasting](https://arxiv.org/abs/2501.17216) `AAAI 2025`

  - 28 Jan 2025, Jingru Fei, et al.

  - [[Official Code - Amplifier](https://github.com/aikunyi/Amplifier)]

- [Tailored Forecasting from Short Time Series via Meta-learning](https://arxiv.org/abs/2501.16325) `Science Advances 2026`

  - 27 Jan 2025, Declan A. Norton, et al.

- [FreqMoE: Enhancing Time Series Forecasting through Frequency Decomposition Mixture of Experts](https://arxiv.org/abs/2501.15125) `AISTATS 2025`

  - 25 Jan 2025, Ziqi Liu.

  - [[Official Code - FreqMoE-main](https://github.com/sunbus100/FreqMoE-main)]

- [FreEformer: Frequency Enhanced Transformer for Multivariate Time Series Forecasting](https://arxiv.org/abs/2501.13989) `IJCAI 2025`

  - 23 Jan 2025, Wenzhen Yue, et al.

  - [[Official Code - FreEformer](https://github.com/jackyue1994/FreEformer)]

- [TimeFilter: Patch-Specific Spatial-Temporal Graph Filtration for Time Series Forecasting](https://arxiv.org/abs/2501.13041) `ICML 2025`

  - 22 Jan 2025, Yifan Hu, et al.

  - [[Official Code - TimeFilter](https://github.com/TROUBADOUR000/TimeFilter)]

- [Towards Lightweight Time Series Forecasting: a Patch-wise Transformer with Weak Data Enriching](https://arxiv.org/abs/2501.10448) `ICDE 2025`

  - 14 Jan 2025, Meng Wang, et al.

- [Battling the Non-stationarity in Time Series Forecasting via Test-time Adaptation](https://arxiv.org/abs/2501.04970) `AAAI 2025`

  - 09 Jan 2025, HyunGi Kim, et al.

  - [[Official Code - TAFAS](https://github.com/kimanki/TAFAS)]

- [Context-Alignment: Activating and Enhancing LLM Capabilities in Time Series](https://arxiv.org/abs/2501.03747) `ICLR 2025`

  - 07 Jan 2025, Yuxiao Hu, et al.

- [From Tables to Time: Extending TabPFN-v2 to Time Series Forecasting](https://arxiv.org/abs/2501.02945) `TMLR 2026`

  - 06 Jan 2025, Shi Bin Hoo, et al.

  - [[Official Code - tabpfn-time-series](https://github.com/PriorLabs/tabpfn-time-series)]

- [Sequence Complementor: Complementing Transformers For Time Series Forecasting with Learnable Sequences](https://arxiv.org/abs/2501.02735) `AAAI 2025`

  - 06 Jan 2025, Xiwen Chen, et al.

### 2024

- [AverageTime: Enhance Long-Term Time Series Forecasting with Simple Averaging](https://arxiv.org/abs/2412.20727)

  - 30 Dec 2024, Gaoxiang Zhao, et al.

  - [[Official Code - AverageTime](https://github.com/UniqueoneZ/AverageTime)]

- [TimeRAF: Retrieval-Augmented Foundation model for Zero-shot Time Series Forecasting](https://arxiv.org/abs/2412.20810) `TKDE 2025`

  - 30 Dec 2024, Huanyu Zhang, et al.

- [xPatch: Dual-Stream Time Series Forecasting with Exponential Seasonal-Trend Decomposition](https://arxiv.org/abs/2412.17323) `AAAI 2025`

  - 23 Dec 2024, Artyom Stitsyuk, et al.

  - [[Official Code - xPatch](https://github.com/stitsyuk/xPatch)]

- [WPMixer: Efficient Multi-Resolution Mixing for Long-Term Time Series Forecasting](https://arxiv.org/abs/2412.17176) `AAAI 2025`

  - 22 Dec 2024, Md Mahmuddun Nabi Murad, et al.

  - [[Official Code - WPMixer](https://github.com/Secure-and-Intelligent-Systems-Lab/WPMixer)]

- [TimeRAG: BOOSTING LLM Time Series Forecasting via Retrieval-Augmented Generation](https://arxiv.org/abs/2412.16643) `ICASSP 2025`

  - 21 Dec 2024, Silin Yang, et al.

- [Cherry-Picking in Time Series Forecasting: How to Select Datasets to Make Your Model Shine](https://arxiv.org/abs/2412.14435) `AAAI 2025`

  - 19 Dec 2024, Luis Roque, et al.

  - [[Official Code - bench](https://github.com/luisroque/bench)]

- [TimeCHEAT: A Channel Harmony Strategy for Irregularly Sampled Multivariate Time Series Analysis](https://arxiv.org/abs/2412.12886) `AAAI 2025`

  - 17 Dec 2024, Jiexi Liu, et al.

  - [[Official Code - TimeCHEAT](https://github.com/Alrash/TimeCHEAT)]

- [ChatTime: A Unified Multimodal Time Series Foundation Model Bridging Numerical and Textual Data](https://arxiv.org/abs/2412.11376) `AAAI 2025`

  - 16 Dec 2024, Chengsen Wang, et al.

  - [[Official Code - ChatTime](https://github.com/forestsking/chattime)]

- [DUET: Dual Clustering Enhanced Multivariate Time Series Forecasting](https://arxiv.org/abs/2412.10859) `KDD 2025`

  - 14 Dec 2024, Xiangfei Qiu, et al.

  - [[Official Code - DUET](https://github.com/decisionintelligence/duet)]

- [Auto-Regressive Moving Diffusion Models for Time Series Forecasting](https://arxiv.org/abs/2412.09328) `AAAI 2025`

  - 12 Dec 2024, Jiaxin Gao, et al.

  - [[Official Code - ARMD](https://github.com/daxin007/ARMD)]

- [Adversarial Vulnerabilities in Large Language Models for Time Series Forecasting](https://arxiv.org/abs/2412.08099) `AISTATS 2025`

  - 11 Dec 2024, Fuqiang Liu, et al.

  - [[Official Code - AdvAttack_LLM4TS](https://github.com/JohnsonJiang1996/AdvAttack_LLM4TS)]

- [LMS-AutoTSF: Learnable Multi-Scale Decomposition and Integrated Autocorrelation for Time Series Forecasting](https://arxiv.org/abs/2412.06866) `Engineering Applications of Artificial Intelligence 2026`

  - 09 Dec 2024, Ibrahim Delibasoglu, et al.

  - [[Official Code - LMS-TSF](https://github.com/mribrahim/LMS-TSF)]

- [NeST: Neighborhood-aware semantic alignment and temporal modulation for LLM based time series forecasting](https://arxiv.org/abs/2412.04806)

  - 06 Dec 2024, Jayanie Bogahawatte, et al.

- [Enhancing Foundation Models for Time Series Forecasting via Wavelet-based Tokenization](https://arxiv.org/abs/2412.05244) `ICML 2025`

  - 06 Dec 2024, Luca Masserano, et al.

- [ChatTS: Aligning Time Series with LLMs via Synthetic Data for Enhanced Understanding and Reasoning](https://arxiv.org/abs/2412.03104) `VLDB 2025`

  - 04 Dec 2024, Zhe Xie, et al.

  - [[Official Code - ChatTS](https://github.com/NetManAIOps/ChatTS)]

- [Area2Area Forecasting: Looser Constraints, Better Predictions](https://doi.org/10.1016/j.ins.2024.121715) `Information Sciences 2025`

  - 29 Nov 2024, Yuning Wei, et al.

  - [[Official Code](https://github.com/OrigamiSL/A2A)]

- [Disentangled Parameter-Efficient Linear Model for Long-Term Time Series Forecasting](https://arxiv.org/abs/2411.17257) `DASFAA 2026`

  - 26 Nov 2024, Yuang Zhao, et al.

  - [[Official Code - DiPE-Linear](https://github.com/wintertee/dipe-linear)]

- [Diffusion Transformers as Open-World Spatiotemporal Foundation Models](https://arxiv.org/abs/2411.12164) `NeurIPS 2025`

  - 19 Nov 2024, Yuan Yuan, et al.

  - [[Official Code - UrbanDiT](https://github.com/tsinghua-fib-lab/UrbanDiT)]

- [EffiCANet: Efficient Time Series Forecasting with Convolutional Attention](https://arxiv.org/abs/2411.04669)

  - 07 Nov 2024, Xinxing Zhou, et al.

- [Peri-midFormer: Periodic Pyramid Transformer for Time Series Analysis](https://arxiv.org/abs/2411.04554) `NeurIPS 2024`

  - 07 Nov 2024, Qiang Wu, et al.

  - [[Official Code - Peri-midFormer](https://github.com/WuQiangXDU/Peri-midFormer)]

- [A Mamba Foundation Model for Time Series Forecasting](https://arxiv.org/abs/2411.02941)

  - 05 Nov 2024, Haoyu Ma, et al.

- [ElasTST: Towards Robust Varied-Horizon Forecasting with Elastic Time-Series Transformer](https://arxiv.org/abs/2411.01842) `NeurIPS 2024`

  - 04 Nov 2024, Jiawen Zhang, et al.

  - [[Official Code - ElasTST](https://github.com/microsoft/ProbTS/tree/elastst)]

- [FilterNet: Harnessing Frequency Filters for Time Series Forecasting](https://arxiv.org/abs/2411.01623) `NeurIPS 2024`

  - 03 Nov 2024, Kun Yi, et al.

  - [[Official Code - FilterNet](https://github.com/aikunyi/filternet)]

- [Ada-MSHyper: Adaptive Multi-Scale Hypergraph Transformer for Time Series Forecasting](https://arxiv.org/abs/2410.23992) `NeurIPS 2024`

  - 31 Oct 2024, Zongjiang Shang, et al.

  - [[Official Code - Ada-MSHyper](https://github.com/shangzongjiang/Ada-MSHyper)]

- [In-Context Fine-Tuning for Time-Series Foundation Models](https://arxiv.org/abs/2410.24087) `ICML 2025`

  - 31 Oct 2024, Abhimanyu Das, et al.

- [FlexTSF: A Flexible Forecasting Model for Time Series with Variable Regularities](https://arxiv.org/abs/2410.23160) `TKDE 2026`

  - 30 Oct 2024, Jingge Xiao, et al.

  - [[Official Code - FlexTSF](https://github.com/jingge326/flextsf)]

- [Sequential Order-Robust Mamba for Time Series Forecasting](https://arxiv.org/abs/2410.23356) `NeurIPS 2024 Workshop`

  - 30 Oct 2024, Seunghan Lee, et al.

- [Air Quality Prediction with Physics-Guided Dual Neural ODEs in Open Systems](https://arxiv.org/abs/2410.19892) `ICLR 2025`

  - 25 Oct 2024, Jindong Tian, et al.

  - [[Official Code - Air-DualODE](https://github.com/decisionintelligence/Air-DualODE)]

- [Context is Key: A Benchmark for Forecasting with Essential Textual Information](https://arxiv.org/abs/2410.18959) `ICML 2025`

  - 24 Oct 2024, Andrew Robert Williams, et al.

- [xLSTM-Mixer: Multivariate Time Series Forecasting by Mixing via Scalar Memories](https://arxiv.org/abs/2410.16928) `NeurIPS 2025`

  - 22 Oct 2024, Maurice Kraus, et al.

- [LiNo: Advancing Recursive Residual Decomposition of Linear and Nonlinear Patterns for Robust Time Series Forecasting](https://arxiv.org/abs/2410.17159)

  - 22 Oct 2024, Guoqi Yu, et al.

  - [[Official Code - LiNo](https://github.com/levi-ackman/lino)]

- [TimeMixer++: A General Time Series Pattern Machine for Universal Predictive Analysis](https://arxiv.org/abs/2410.16032) `ICLR 2025`

  - 21 Oct 2024, Shiyu Wang, et al.

  - [[Official Code - TimeMixer](https://github.com/kwuking/TimeMixer)]

- [LTBoost: Boosted Hybrids of Ensemble Linear and Gradient Algorithms for the Long-term Time Series Forecasting](https://dl.acm.org/doi/10.1145/3627673.3679527) `CIKM 2024`

  - 21 Oct 2024, Hubert Truchan, et al.

  - [[Official Code - LTBoost](https://github.com/hubtru/LTBoost)]

- [HiPPO-KAN: Efficient KAN Model for Time Series Analysis](https://arxiv.org/abs/2410.14939)

  - 19 Oct 2024, SangJong Lee, et al.

- [Expand and Compress: Exploring Tuning Principles for Continual Spatio-Temporal Graph Forecasting](https://arxiv.org/abs/2410.12593) `ICLR 2025`

  - 16 Oct 2024, Wei Chen, et al.

  - [[Official Code - EAC](https://github.com/Onedean/EAC)]

- [Towards Neural Scaling Laws for Time Series Foundation Models](https://arxiv.org/abs/2410.12360) `ICLR 2025`

  - 16 Oct 2024, Qingren Yao, et al.

  - [[Official Code - TSFM-ScalingLaws](https://github.com/Qingrenn/TSFM-ScalingLaws)]

- [TSFM-Bench: A Comprehensive and Unified Benchmark of Foundation Models for Time Series Forecasting](https://arxiv.org/abs/2410.11802) `KDD 2025`

  - 15 Oct 2024, Zhe Li, et al.

  - [[Official Code - TSFM-Bench](https://github.com/decisionintelligence/TSFM-Bench)]

- [LLM-Mixer: Multiscale Mixing in LLMs for Time Series Forecasting](https://arxiv.org/abs/2410.11674) `ACL 2025 Workshop`

  - 15 Oct 2024, Md Kowsher, et al.

  - [[Official Code - LLMMixer](https://github.com/Kowsher/LLMMixer)]

- [Moirai-MoE: Empowering Time Series Foundation Models with Sparse Mixture of Experts](https://arxiv.org/abs/2410.10469) `ICML 2025`

  - 14 Oct 2024, Xu Liu, et al.

  - [[Official Code - moirai-moe-1](https://github.com/SalesforceAIResearch/uni2ts/tree/main/project/moirai-moe-1)]

- [Learning Pattern-Specific Experts for Time Series Forecasting Under Patch-level Distribution Shift](https://arxiv.org/abs/2410.09836) `NeurIPS 2025`

  - 13 Oct 2024, Yanru Sun, et al.

  - [[Official Code - TFPS](https://github.com/syrGitHub/TFPS)]

- [Mamba4Cast: Efficient Zero-Shot Time Series Forecasting with State Space Models](https://arxiv.org/abs/2410.09385)

  - 12 Oct 2024, Sathya Kamesh Bhethanabhotla, et al.

  - [[Official Code - Mamba4Cast](https://github.com/automl/mamba4cast)]

- [TimeDART: A Diffusion Autoregressive Transformer for Self-Supervised Time Series Representation](https://arxiv.org/abs/2410.05711) `ICML 2025`

  - 08 Oct 2024, Daoyu Wang, et al.

  - [[Official Code - TimeDART](https://github.com/Melmaphother/TimeDART)]

- [Amortized Control of Continuous State Space Feynman-Kac Model for Irregular Time Series](https://arxiv.org/abs/2410.05602) `ICLR 2025`

  - 08 Oct 2024, Byoungwoo Park, et al.

- [Can LLMs Understand Time Series Anomalies?](https://arxiv.org/abs/2410.05440) `ICLR 2025`

  - 07 Oct 2024, Zihao Zhou, et al.

  - [[Official Code - AnomLLM](https://github.com/Rose-STL-Lab/AnomLLM)]

- [Timer-XL: Long-Context Transformers for Unified Time Series Forecasting](https://arxiv.org/abs/2410.04803) `ICLR 2025`

  - 07 Oct 2024, Yong Liu, et al.

- [TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting](https://arxiv.org/abs/2410.04442) `ICML 2025`

  - 06 Oct 2024, Peiyuan Liu, et al.

  - [[Official Code - TimeBridge](https://github.com/hank0626/timebridge)]

- [WAVE: Weighted Autoregressive Varying Gate for Time Series Forecasting](https://arxiv.org/abs/2410.03159) `ICML 2025`

  - 04 Oct 2024, Jiecheng Lu, et al.

  - [[Official Code - ARMA-Attention](https://github.com/ljc-fvnr/arma-attention)]

- [Repurposing Foundation Model for Generalizable Medical Time Series Classification](https://arxiv.org/abs/2410.03794) `ICLR 2026`

  - 03 Oct 2024, Nan Huang, et al.

  - [[Official Code - FORMED](https://github.com/DL4mHealth/FORMED)]

- [Flow Matching with Gaussian Process Priors for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2410.03024) `ICLR 2025`

  - 03 Oct 2024, Marcel Kollovieh, et al.

- [MixLinear: Extreme Low Resource Multivariate Time Series Forecasting with 0.1K Parameters](https://arxiv.org/abs/2410.02081) `ICLR 2026`

  - 02 Oct 2024, Aitian Ma, et al.

  - [[Official Code - MixLinear](https://github.com/aitianma/MixLinear)]

- [MMFNet: Multi-Scale Frequency Masking Neural Network for Multivariate Time Series Forecasting](https://arxiv.org/abs/2410.02070) `SAC 2026`

  - 02 Oct 2024, Aitian Ma, et al.

- [Frequency Adaptive Normalization For Non-stationary Time Series Forecasting](https://arxiv.org/abs/2409.20371) `NeurIPS 2024`

  - 30 Sep 2024, Weiwei Ye, et al.

  - [[Official Code - FAN](https://github.com/wayne155/FAN)]

- [Evolving Multi-Scale Normalization for Time Series Forecasting under Distribution Shifts](https://arxiv.org/abs/2409.19718)

  - 29 Sep 2024, Dalin Qin, et al.

  - [[Official Code - EvoMSN](https://github.com/qindalin/evomsn)]

- [Rethinking the Power of Timestamps for Robust Time Series Forecasting: A Global-Local Fusion Perspective](https://arxiv.org/abs/2409.18696) `NeurIPS 2024`

  - 27 Sep 2024, Chengsen Wang, et al.

  - [[Official Code - GLAFF](https://github.com/ForestsKing/GLAFF)]

- [CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns](https://arxiv.org/abs/2409.18479) `NeurIPS 2024`

  - 27 Sep 2024, Shengsheng Lin, et al.

  - [[Official Code - CycleNet](https://github.com/ACAT-SCUT/CycleNet)]

- [From News to Forecast: Integrating Event Analysis in LLM-Based Time Series Forecasting with Reflection](https://arxiv.org/abs/2409.17515) `NeurIPS 2024`

  - 26 Sep 2024, Xinlei Wang, et al.

  - [[Official Code - From_News_to_Forecast](https://github.com/ameliawong1996/From_News_to_Forecast)]

- [PGN: The RNN's New Successor is Effective for Long-Range Time Series Forecasting](https://arxiv.org/abs/2409.17703) `NeurIPS 2024`

  - 26 Sep 2024, Yuxin Jia, et al.

  - [[Official Code - TPGN](https://github.com/Water2sea/TPGN)]

- [Zero-shot forecasting of chaotic systems](https://arxiv.org/abs/2409.15771) `ICLR 2025`

  - 24 Sep 2024, Yuanzhao Zhang, et al.

  - [[Official Code - dysts](https://github.com/GilpinLab/dysts)]

- [Time-MoE: Billion-Scale Time Series Foundation Models with Mixture of Experts](https://arxiv.org/abs/2409.16040) `ICLR 2025`

  - 24 Sep 2024, Xiaoming Shi, et al.

  - [[Official Code - Time-MoE](https://github.com/time-moe/time-moe)]

- [Double-Path Adaptive-correlation Spatial-Temporal Inverted Transformer for Stock Time Series Forecasting](https://arxiv.org/abs/2409.15662) `ECAI 2025`

  - 24 Sep 2024, Wenbo Yan, et al.

- [Exploring Representations and Interventions in Time Series Foundation Models](https://arxiv.org/abs/2409.12915) `ICML 2025`

  - 19 Sep 2024, Michał Wiliński, et al.

- [D2Vformer: A Flexible Time Series Prediction Model Based on Time Position Embedding](https://arxiv.org/abs/2409.11024) `TNNLS 2026`

  - 17 Sep 2024, Xiaobao Song, et al.

  - [[Official Code - D2Vformer](https://github.com/TeamofHaoWang/D2Vformer)]

- [ReAugment: Model Zoo-Guided RL for Few-Shot Time Series Augmentation and Forecasting](https://arxiv.org/abs/2409.06282) `ICML 2026`

  - 10 Sep 2024, Haochen Yuan, et al.

- [TimeDiT: General-purpose Diffusion Transformers for Time Series Foundation Model](https://arxiv.org/abs/2409.02322) `ICML 2024 Workshop`

  - 03 Sep 2024, Defu Cao, et al.

- [VisionTS: Visual Masked Autoencoders Are Free-Lunch Zero-Shot Time Series Forecasters](https://arxiv.org/abs/2408.17253) `ICML 2025`

  - 30 Aug 2024, Mouxiang Chen, et al.

  - [[Official Code - VisionTS](https://github.com/keytoyze/visionts)]

- [Mamba or Transformer for Time Series Forecasting? Mixture of Universals (MoU) Is All You Need](https://arxiv.org/abs/2408.15997)

  - 28 Aug 2024, Sijia Peng, et al.

  - [[Official Code - mou](https://github.com/lunaaa95/mou)]

- [Channel Matters: Estimating Channel Influence for Multivariate Time Series](https://arxiv.org/abs/2408.14763) `NeurIPS 2025`

  - 27 Aug 2024, Muyao Wang, et al.

  - [[Official Code - ChInf](https://github.com/flare200020/Chinf)]

- [Are KANs Effective for Multivariate Time Series Forecasting?](https://arxiv.org/abs/2408.11306)

  - 21 Aug 2024, Xiao Han, et al.

  - [[Official Code - EasyTSF](https://github.com/smilehanCN/EasyTSF)]

- [PRformer: Pyramidal Recurrent Transformer for Multivariate Time Series Forecasting](https://arxiv.org/abs/2408.10483) `Neural Networks 2025`

  - 20 Aug 2024, Yongbo Yu, et al.

  - [[Official Code - PRformer](https://github.com/usualheart/prformer)]

- [On the Integration of Spatial-Temporal Knowledge: A Lightweight Approach to Atmospheric Time Series Forecasting](https://arxiv.org/abs/2408.09695) `NeurIPS 2025`

  - 19 Aug 2024, Yisong Fu, et al.

- [Unlocking the Power of LSTM for Long Term Time Series Forecasting](https://arxiv.org/abs/2408.10006) `AAAI 2025`

  - 19 Aug 2024, Yaxuan Kong, et al.

- [Scalable Transformer for High Dimensional Multivariate Time Series Forecasting](https://arxiv.org/abs/2408.04245) `CIKM 2024`

  - 08 Aug 2024, Xin Zhou, et al.

  - [[Official Code - ScalableTransformer4HighDimensionMTSF](https://github.com/xinzzzhou/scalabletransformer4highdimensionmtsf)]

- [RHiOTS: A Framework for Evaluating Hierarchical Time Series Forecasting Algorithms](https://arxiv.org/abs/2408.03399) `KDD 2024`

  - 06 Aug 2024, Luis Roque, et al.

  - [[Official Code - robustness_hierarchical_time_series_forecasting_algorithms](https://github.com/luisroque/robustness_hierarchical_time_series_forecasting_algorithms)]

- [DAM: Towards A Foundation Model for Time Series Forecasting](https://arxiv.org/abs/2407.17880) `ICLR 2024`

  - 25 Jul 2024, Luke Darlow, et al.

- [A Survey of Explainable Artificial Intelligence (XAI) in Financial Time Series Forecasting](https://arxiv.org/abs/2407.15909) `ACM Computing Surveys 2025`

  - 22 Jul 2024, Pierre-Daniel Arsenault, et al.

- [Irregular Multivariate Time Series Forecasting: A Transformable Patching Graph Neural Networks Approach](https://openreview.net/forum?id=UZlMXUGI6e) `ICML 2024`

  - 21 Jul 2024, Weijia Zhang, et al.

- [Deep Time Series Models: A Comprehensive Survey and Benchmark](https://arxiv.org/abs/2407.13278) `TPAMI 2026`

  - 18 Jul 2024, Yuxuan Wang, et al.

  - [[Official Code - Time-Series-Library](https://github.com/thuml/Time-Series-Library)]

- [Long Input Sequence Network for Long Time Series Forecasting](https://arxiv.org/abs/2407.15869)

  - 18 Jul 2024, Chao Ma, et al.

- [Revisiting Attention for Multivariate Time Series Forecasting](https://arxiv.org/abs/2407.13806) `AAAI 2025`

  - 18 Jul 2024, Haixiang Wu, et al.

  - [[Official Code - FSatten-SOatten](https://github.com/Joeland4/FSatten-SOatten)]

- [Not All Frequencies Are Created Equal:Towards a Dynamic Fusion of Frequencies in Time-Series Forecasting](https://arxiv.org/abs/2407.12415) `ACM MM 2024`

  - 17 Jul 2024, Xingyu Zhang, et al.

  - [[Official Code - FreDF](https://github.com/Zh-XY22/FreDF)]

- [Omni-Dimensional Frequency Learner for General Time Series Analysis](https://arxiv.org/abs/2407.10419)

  - 15 Jul 2024, Xianing Chen, et al.

- [ViTime: Foundation Model for Time Series Forecasting Powered by Vision Intelligence](https://arxiv.org/abs/2407.07311) `TMLR 2025`

  - 10 Jul 2024, Luoxiao Yang, et al.

  - [[Official Code - ViTime](https://github.com/IkeYang/ViTime)]

- [Addressing Prediction Delays in Time Series Forecasting: A Continuous GRU Approach with Derivative Regularization](https://arxiv.org/abs/2407.01622) `KDD 2024`

  - 29 Jun 2024, SheoYon Jhin, et al.

  - [[Official Code - CONTIME](https://github.com/sheoyon-jhin/contime)]

- [Deep Frequency Derivative Learning for Non-stationary Time Series Forecasting](https://arxiv.org/abs/2407.00502) `IJCAI 2024`

  - 29 Jun 2024, Wei Fan, et al.

- [SigKAN: Signature-Weighted Kolmogorov-Arnold Networks for Time Series](https://arxiv.org/abs/2406.17890)

  - 25 Jun 2024, Hugo Inzirillo, et al.

  - [[Official Code - SigKAN](https://github.com/remigenet/SigKAN)]

- [Are Language Models Actually Useful for Time Series Forecasting?](https://arxiv.org/abs/2406.16964) `NeurIPS 2024`

  - 22 Jun 2024, Mingtian Tan, et al.

  - [[Official Code - TS_Models](https://github.com/bennytmt/ts_models)]

- [Fine-grained Attention in Hierarchical Transformers for Tabular Time-series](https://arxiv.org/abs/2406.15327)

  - 21 Jun 2024, Raphael Azorin, et al.

  - [[Official Code - fieldy](https://github.com/raphaaal/fieldy)]

- [Benchmarking Physics-Informed Time-Series Models for Operational Global Station Weather Forecasting](https://arxiv.org/abs/2406.14399) `ICML 2026`

  - 20 Jun 2024, Tao Han, et al.

  - [[Official Code - WEATHER-5K](https://github.com/taohan10200/WEATHER-5K)]

- [LTSM-Bundle: A Toolbox and Benchmark on Large Language Models for Time Series Forecasting](https://arxiv.org/abs/2406.14045)

  - 20 Jun 2024, Yu-Neng Chuang, et al.

  - [[Official Code - ltsm](https://github.com/daochenzha/ltsm/)]

- [DeciMamba: Exploring the Length Extrapolation Potential of Mamba](https://arxiv.org/abs/2406.14528) `ICLR 2025`

  - 20 Jun 2024, Assaf Ben-Kish, et al.

  - [[Official Code - DeciMamba](https://github.com/assafbk/decimamba)]

- [LLMFactor: Extracting Profitable Factors through Prompts for Explainable Stock Movement Prediction](https://arxiv.org/abs/2406.10811) `ACL 2024 Findings`

  - 16 Jun 2024, Meiyun Wang, et al.

- [Fredformer: Frequency Debiased Transformer for Time Series Forecasting](https://arxiv.org/abs/2406.09009) `KDD 2024`

  - 13 Jun 2024, Xihao Piao, et al.

  - [[Official Code - Fredformer](https://github.com/chenzrg/fredformer)]

- [Time-MMD: Multi-Domain Multimodal Dataset for Time Series Analysis](https://arxiv.org/abs/2406.08627) `NeurIPS 2024`

  - 12 Jun 2024, Haoxin Liu, et al.

  - [[Official Code - Time-MMD](https://github.com/adityalab/time-mmd)]

- [CMamba: Channel Correlation Enhanced State Space Models for Multivariate Time Series Forecasting](https://arxiv.org/abs/2406.05316)

  - 08 Jun 2024, Chaolv Zeng, et al.

  - [[Official Code - CMamba](https://github.com/zclzcl0223/CMamba)]

- [Adaptive Multi-Scale Decomposition Framework for Time Series Forecasting](https://arxiv.org/abs/2406.03751) `AAAI 2025`

  - 06 Jun 2024, Yifan Hu, et al.

  - [[Official Code - AMD](https://github.com/troubadour000/amd)]

- [Kolmogorov-Arnold Networks for Time Series: Bridging Predictive Power and Interpretability](https://arxiv.org/abs/2406.02496)

  - 04 Jun 2024, Kunpeng Xu, et al.

- [TimeCMA: Towards LLM-Empowered Multivariate Time Series Forecasting via Cross-Modality Alignment](https://arxiv.org/abs/2406.01638) `AAAI 2025`

  - 03 Jun 2024, Chenxi Liu, et al.

  - [[Official Code - TimeCMA](https://github.com/ChenxiLiu-HNU/TimeCMA)]

- [Hierarchical Classification Auxiliary Network for Time Series Forecasting](https://arxiv.org/abs/2405.18975) `AAAI 2025`

  - 29 May 2024, Yanru Sun, et al.

  - [[Official Code - HCAN](https://github.com/syrgithub/hcan)]

- [ForecastGrapher: Redefining Multivariate Time Series Forecasting with Graph Neural Networks](https://arxiv.org/abs/2405.18036)

  - 28 May 2024, Wanlin Cai, et al.

- [Kernel-based Optimally Weighted Conformal Time-Series Prediction](https://arxiv.org/abs/2405.16828) `ICLR 2025`

  - 27 May 2024, Jonghyeok Lee, et al.

- [Are Self-Attentions Effective for Time Series Forecasting?](https://arxiv.org/abs/2405.16877) `NeurIPS 2024`

  - 27 May 2024, Dongbin Kim, et al.

  - [[Official Code - CATS](https://github.com/dongbeank/cats)]

- [MambaTS: Improved Selective State Space Models for Long-term Time Series Forecasting](https://arxiv.org/abs/2405.16440) `Pattern Recognition 2026`

  - 26 May 2024, Xiuding Cai, et al.

  - [[Official Code - MambaTS-pytorch](https://github.com/XiudingCai/MambaTS-pytorch)]

- [Towards a General Time Series Forecasting Model with Unified Representation and Adaptive Transfer](https://arxiv.org/abs/2405.17478) `ICML 2025`

  - 24 May 2024, Yihang Wang, et al.

- [Scaling Law for Time Series Forecasting](https://arxiv.org/abs/2405.15124) `NeurIPS 2024`

  - 24 May 2024, Jingzhe Shi, et al.

  - [[Official Code - ScalingLawForTimeSeriesForecasting](https://github.com/jingzheshi/scalinglawfortimeseriesforecasting)]

- [NuwaTS: a Foundation Model Mending Every Incomplete Time Series](https://arxiv.org/abs/2405.15317)

  - 24 May 2024, Jinguo Cheng, et al.

  - [[Official Code - NuwaTS](https://github.com/chengyui/nuwats)]

- [In-context Time Series Predictor](https://arxiv.org/abs/2405.14982) `ICLR 2025`

  - 23 May 2024, Jiecheng Lu, et al.

  - [[Official Code - In-context-Time-Series-Predictor](https://github.com/LJC-FVNR/In-context-Time-Series-Predictor)]

- [Time-FFM: Towards LM-Empowered Federated Foundation Model for Time Series Forecasting](https://arxiv.org/abs/2405.14252) `NeurIPS 2024`

  - 23 May 2024, Qingxiang Liu, et al.

- [TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting](https://arxiv.org/abs/2405.14616) `ICLR 2024`

  - 23 May 2024, Shiyu Wang, et al.

  - [[Official Code - TimeMixer](https://github.com/kwuking/TimeMixer)]

- [Intervention-Aware Forecasting: Breaking Historical Limits from a System Perspective](https://arxiv.org/abs/2405.13522)

  - 22 May 2024, Zhijian Xu, et al.

  - [[Official Code - TGTSF](https://github.com/VEWOXIC/TGTSF)]

- [Unlocking the Power of Patch: Patch-Based MLP for Long-Term Time Series Forecasting](https://arxiv.org/abs/2405.13575) `AAAI 2025`

  - 22 May 2024, Peiwang Tang, et al.

- [GinAR: An End-To-End Multivariate Time Series Forecasting Model Suitable for Variable Missing](https://arxiv.org/abs/2405.11333) `KDD 2024`

  - 18 May 2024, Chengqing Yu, et al.

  - [[Official Code - GinAR](https://github.com/chengqingyu/ginar)]

- [Kolmogorov-Arnold Networks (KANs) for Time Series Analysis](https://arxiv.org/abs/2405.08790) `GLOBECOM 2024 Workshop`

  - 14 May 2024, Cristian J. Vaca-Rubio, et al.

- [DGCformer: Deep Graph Clustering Transformer for Multivariate Time Series Forecasting](https://arxiv.org/abs/2405.08440)

  - 14 May 2024, Qinshuo Liu, et al.

- [TKAN: Temporal Kolmogorov-Arnold Networks](https://arxiv.org/abs/2405.07344)

  - 12 May 2024, Remi Genet, et al.

  - [[Official Code - TKAN](https://github.com/remigenet/tkan)]

- [DTMamba : Dual Twin Mamba for Time Series Forecasting](https://arxiv.org/abs/2405.07022) `Tsinghua Science and Technology 2026`

  - 11 May 2024, Zexue Wu, et al.

- [Time Evidence Fusion Network: Multi-source View in Long-Term Time Series Forecasting](https://arxiv.org/abs/2405.06419) `TPAMI 2025`

  - 10 May 2024, Tianxiang Zhan, et al.

  - [[Official Code - TEFN](https://github.com/ztxtech/Time-Evidence-Fusion-Network)]

- [Multi-Scale Dilated Convolution Network for Long-Term Time Series Forecasting](https://arxiv.org/abs/2405.05499)

  - 09 May 2024, Feifei Li, et al

- [Biased Temporal Convolution Graph Network for Time Series Forecasting with Missing Values](https://openreview.net/forum?id=O9nZCwdGcG) `ICLR 2024`

  - 07 May 2024, Xiaodan Chen, et al.

  - [[Official Code - BiTGraph](https://github.com/chenxiaodanhit/BiTGraph)]

- [Towards Transparent Time Series Forecasting](https://openreview.net/forum?id=TYXtXLYHpR) `ICLR 2024`

  - 07 May 2024, Krzysztof Kacprzyk, et al.

- [ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis](https://openreview.net/forum?id=vpJMJerXHU) `ICLR 2024`

  - 07 May 2024, Donghao Luo, et al.

  - [[Official Code - ModernTCN](https://github.com/luodhhh/ModernTCN)]

- [Periodicity Decoupling Framework for Long-term Series Forecasting](https://openreview.net/forum?id=dp27P5HBBt) `ICLR 2024`

  - 07 May 2024, Tao Dai, et al.

  - [[Official Code - PDF](https://github.com/Hank0626/PDF)]

- [CNN Kernels Can Be the Best Shapelets](https://openreview.net/forum?id=O8ouVV8PjF) `ICLR 2024`

  - 07 May 2024, Eric Qu, et al.

- [GAFormer: Enhancing Timeseries Transformers Through Group-Aware Embeddings](https://openreview.net/forum?id=c56TWtYp0W) `ICLR 2024`

  - 07 May 2024, Jingyun Xiao, et al.

  - [[Official Code - GAFormer](https://github.com/nerdslab/GAFormer)]

- [Generative Learning for Financial Time Series with Irregular and Scale-Invariant Patterns](https://openreview.net/forum?id=CdjnzWsQax) `ICLR 2024`

  - 07 May 2024, Hongbin Huang, et al.

- [Interpretable Sparse System Identification: Beyond Recent Deep Learning Techniques on Time-Series Prediction](https://openreview.net/forum?id=aFWUY3E7ws) `ICLR 2024`

  - 07 May 2024, Xiaoyi Liu, et al.

- [Leveraging Generative Models for Unsupervised Alignment of Neural Time Series Data](https://openreview.net/forum?id=9zhHVyLY4K) `ICLR 2024`

  - 07 May 2024, Ayesha Vermani, et al.

- [Self-Supervised Contrastive Learning for Long-term Forecasting](https://openreview.net/forum?id=nBCuRzjqK7) `ICLR 2024`

  - 07 May 2024, Junwoo Park, et al.

  - [[Official Code - Self-Supervised-Contrastive-Forecsating](https://github.com/junwoopark92/Self-Supervised-Contrastive-Forecsating)]

- [SocioDojo: Building Lifelong Analytical Agents with Real-world Text and Time Series](https://openreview.net/forum?id=s9z0HzWJJp) `ICLR 2024`

  - 07 May 2024, Junyan Cheng, et al.

- [Transformer-Modulated Diffusion Models for Probabilistic Multivariate Time Series Forecasting](https://openreview.net/forum?id=qae04YACHs) `ICLR 2024`

  - 07 May 2024, Yuxin Li, et al.

- [Empowering Time Series Analysis with Foundation Models: A Comprehensive Survey](https://arxiv.org/abs/2405.02358)

  - 03 May 2024, Jiexia Ye, et al.

  - [[Official Code - Awesome-TimeSeries-LLM-FM](https://github.com/start2020/awesome-timeseries-llm-fm)]

- [SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters](https://arxiv.org/abs/2405.00946) `ICML 2024`

  - 02 May 2024, Shengsheng Lin, et al.

  - [[Official Code - SparseTSF](https://github.com/lss-1138/SparseTSF)]

- [A Survey on Diffusion Models for Time Series and Spatio-Temporal Data](https://arxiv.org/abs/2404.18886) `ACM Computing Surveys 2026`

  - 29 Apr 2024, Yiyuan Yang, et al.

  - [[Official Code - Awesome-TimeSeries-SpatioTemporal-Diffusion-Model](https://github.com/yyysjz1997/awesome-timeseries-spatiotemporal-diffusion-model)]

- [Bi-Mamba+: Bidirectional Mamba for Time Series Forecasting](https://arxiv.org/abs/2404.15772)

  - 24 Apr 2024, Aobo Liang, et al.

- [SST: Multi-Scale Hybrid Mamba-Transformer Experts for Time Series Forecasting](https://arxiv.org/abs/2404.14757) `CIKM 2025`

  - 23 Apr 2024, Xiongxiao Xu, et al.

  - [[Official Code - SST](https://github.com/XiongxiaoXu/SST)]

- [SOFTS: Efficient Multivariate Time Series Forecasting with Series-Core Fusion](https://arxiv.org/abs/2404.14197) `NeurIPS 2024`

  - 22 Apr 2024, Lu Han, et al.

  - [[Official Code - SOFTS](https://github.com/secilia-cxy/softs)]

- [TSLANet: Rethinking Transformers for Time Series Representation Learning](https://arxiv.org/abs/2404.08472) `ICML 2024`

  - 12 Apr 2024, Emadeldeen Eldele, et al.

  - [[Official Code - TSLANet](https://github.com/emadeldeen24/tslanet)]

- [ATFNet: Adaptive Time-Frequency Ensembled Network for Long-term Time Series Forecasting](https://arxiv.org/abs/2404.05192)

  - 08 Apr 2024, Hengyu Ye, et al.

  - [[Official Code - ATFNet](https://github.com/yhyhyhyhyhy/atfnet)]

- [From Similarity to Superiority: Channel Clustering for Time Series Forecasting](https://arxiv.org/abs/2404.01340) `NeurIPS 2024`

  - 31 Mar 2024, Jialin Chen, et al.

  - [[Official Code - TimeSeriesCCM](https://github.com/graph-and-geometric-learning/timeseriesccm)]

- [TFB: Towards Comprehensive and Fair Benchmarking of Time Series Forecasting Methods](https://arxiv.org/abs/2403.20150) `VLDB 2024`

  - 29 Mar 2024, Xiangfei Qiu, et al.

  - [[Official Code - TFB](https://github.com/decisionintelligence/TFB)]

- [MambaMixer: Efficient Selective State Space Models with Dual Token and Channel Selection](https://arxiv.org/abs/2403.19888)

  - 29 Mar 2024, Ali Behrouz, et al.

- [SiMBA: Simplified Mamba-Based Architecture for Vision and Multivariate Time series](https://arxiv.org/abs/2403.15360)

  - 22 Mar 2024, Badri N. Patro, et al.

  - [[Official Code - simba](https://github.com/badripatro/simba)]

- [Foundation Models for Time Series Analysis: A Tutorial and Survey](https://arxiv.org/abs/2403.14735) `KDD 2024`

  - 21 Mar 2024, Yuxuan Liang, et al.

- [An Analysis of Linear Time Series Forecasting Models](https://arxiv.org/abs/2403.14587) `ICML 2024`

  - 21 Mar 2024, William Toner, et al.

  - [[Official Code - linear-forecasting](https://github.com/sir-lab/linear-forecasting)]

- [Cross-Domain Pre-training with Language Models for Transferable Time Series Representations](https://arxiv.org/abs/2403.12372) `WSDM 2025`

  - 19 Mar 2024, Mingyue Cheng, et al.

  - [[Official Code - CrossTimeNet](https://github.com/mingyue-cheng/crosstimenet)]

- [Is Mamba Effective for Time Series Forecasting?](https://arxiv.org/abs/2403.11144) `Neurocomputing 2025`

  - 17 Mar 2024, Zihan Wang, et al.

  - [[Official Code - S-D-Mamba](https://github.com/wzhwzhwzh0921/S-D-Mamba)]

- [TimeMachine: A Time Series is Worth 4 Mambas for Long-term Forecasting](https://arxiv.org/abs/2403.09898) `ECAI 2024`

  - 14 Mar 2024, Md Atik Ahamed, et al.

  - [[Official Code - TimeMachine](https://github.com/atik-ahamed/timemachine)]

- [CALF: Aligning LLMs for Time Series Forecasting via Cross-modal Fine-Tuning](https://arxiv.org/abs/2403.07300) `AAAI 2025`

  - 12 Mar 2024, Peiyuan Liu, et al.

  - [[Official Code - CALF](https://github.com/Hank0626/CALF)]

- [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815) `TMLR 2024`

  - 12 Mar 2024, Abdul Fatir Ansari, et al.

  - [[Official Code - chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)]

- [S2IP-LLM: Semantic Space Informed Prompt Learning with LLM for Time Series Forecasting](https://arxiv.org/abs/2403.05798) `ICML 2024`

  - 09 Mar 2024, Zijie Pan, et al.

  - [[Official Code - S2IP-LLM](https://github.com/panzijie825/s2ip-llm)]

- [MG-TSD: Multi-Granularity Time Series Diffusion Models with Guided Learning Process](https://arxiv.org/abs/2403.05751) `ICLR 2024`

  - 09 Mar 2024, Xinyao Fan, et al.

  - [[Official Code - MG-TSD](https://github.com/hundredl/mg-tsd)]

- [Considering Nonstationary within Multivariate Time Series with Variational Hierarchical Transformer for Forecasting](https://arxiv.org/abs/2403.05406) `AAAI 2024`

  - 08 Mar 2024, Muyao Wang, et al.

  - [[Official Code - HTV_Trans](https://github.com/flare200020/HTV_Trans)]

- [InjectTST: A Transformer Method of Injecting Global Information into Independent Channels for Long Time Series Forecasting](https://arxiv.org/abs/2403.02814) `ICASSP 2025`

  - 05 Mar 2024, Ce Chi, et al.

- [CATS: Enhancing Multivariate Time Series Forecasting by Constructing Auxiliary Time Series as Exogenous Variables](https://arxiv.org/abs/2403.01673) `ICML 2024`

  - 04 Mar 2024, Jiecheng Lu, et al.

  - [[Official Code - CATS](https://github.com/LJC-FVNR/CATS)]

- [Diffusion-TS: Interpretable Diffusion for General Time Series Generation](https://arxiv.org/abs/2403.01742) `ICLR 2024`

  - 04 Mar 2024, Xinyu Yuan, et al.

  - [[Official Code - Diffusion-TS](https://github.com/y-debug-sys/diffusion-ts)]

- [ConvTimeNet: A Deep Hierarchical Fully Convolutional Model for Multivariate Time Series Analysis](https://arxiv.org/abs/2403.01493) `WWW 2025 Companion`

  - 03 Mar 2024, Mingyue Cheng, et al.

  - [[Official Code - ConvTimeNet](https://github.com/Mingyue-Cheng/ConvTimeNet)]

- [UniTS: A Unified Multi-Task Time Series Model](https://arxiv.org/abs/2403.00131) `NeurIPS 2024`

  - 29 Feb 2024, Shanghua Gao, et al.

  - [[Official Code - UniTS](https://github.com/mims-harvard/UniTS)]

- [TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables](https://arxiv.org/abs/2402.19072) `NeurIPS 2024`

  - 29 Feb 2024, Yuxuan Wang, et al.

  - [[Official Code - TimeXer](https://github.com/thuml/timexer)]

- [TOTEM: TOkenized Time Series EMbeddings for General Time Series Analysis](https://arxiv.org/abs/2402.16412) `TMLR 2024`

  - 26 Feb 2024, Sabera Talukder, et al.

  - [[Official Code - TOTEM](https://github.com/saberatalukder/totem)]

- [Generative Pretrained Hierarchical Transformer for Time Series Forecasting](https://arxiv.org/abs/2402.16516) `KDD 2024`

  - 26 Feb 2024, Zhiding Liu, et al.

  - [[Official Code - GPHT](https://github.com/icantnamemyself/gpht)]

- [LSTPrompt: Large Language Models as Zero-Shot Time Series Forecasters by Long-Short-Term Prompting](https://arxiv.org/abs/2402.16132) `ACL 2024 Findings`

  - 25 Feb 2024, Haoxin Liu, et al.

  - [[Official Code - lstprompt](https://github.com/AdityaLab/lstprompt)]

- [Deep Coupling Network For Multivariate Time Series Forecasting](https://arxiv.org/abs/2402.15134) `TOIS 2024`

  - 23 Feb 2024, Kun Yi, et al.

- [HDMixer: Hierarchical Dependency with Extendable Patch for Multivariate Time Series Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/29155) `AAAI 2024`

  - 20 Feb 2024, Qihe Huang, et al.

- [Latent Diffusion Transformer for Probabilistic Time Series Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/29085) `AAAI 2024`

  - 20 Feb 2024, Shibo Feng, et al.

- [StockMixer: A Simple Yet Strong MLP-Based Architecture for Stock Price Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/28681) `AAAI 2024`

  - 20 Feb 2024, Jinyong Fan, et al.

  - [[Official Code - StockMixer](https://github.com/SJTU-Quant/StockMixer)]

- [Nonstationary Time Series Forecasting via Unknown Distribution Adaptation](https://arxiv.org/abs/2402.12767)

  - 20 Feb 2024, Zijian Li, et al.

- [Revitalizing Multivariate Time Series Forecasting: Learnable Decomposition with Inter-Series Dependencies and Intra-Series Variations Modeling](https://arxiv.org/abs/2402.12694) `ICML 2024`

  - 20 Feb 2024, Guoqi Yu, et al.

  - [[Official Code - Leddam](https://github.com/Levi-Ackman/Leddam)]

- [RPMixer: Shaking Up Time Series Forecasting with Random Projections for Large Spatial-Temporal Data](https://arxiv.org/abs/2402.10487) `KDD 2024`

  - 16 Feb 2024, Chin-Chia Michael Yeh, et al.

- [SAMformer: Unlocking the Potential of Transformers in Time Series Forecasting with Sharpness-Aware Minimization and Channel-Wise Attention](https://arxiv.org/abs/2402.10198) `ICML 2024`

  - 15 Feb 2024, Romain Ilbert, et al.

  - [[Official Code - samformer](https://github.com/romilbert/samformer)]

- [Large Language Models for Forecasting and Anomaly Detection: A Systematic Literature Review](https://arxiv.org/abs/2402.10350)

  - 15 Feb 2024, Jing Su, et al.

- [Bidirectional Generative Pre-training for Improving Healthcare Time-series Representation Learning](https://arxiv.org/abs/2402.09558)

  - 14 Feb 2024, Ziyang Song, et al.

  - [[Official Code - BiTimelyGPT](https://github.com/li-lab-mcgill/bitimelygpt)]

- [Loss Shaping Constraints for Long-Term Time Series Forecasting](https://arxiv.org/abs/2402.09373) `ICML 2024`

  - 14 Feb 2024, Ignacio Hounie, et al.

- [Multi-Patch Prediction: Adapting LLMs for Time Series Representation Learning](https://arxiv.org/abs/2402.04852) `ICML 2024`

  - 07 Feb 2024, Yuxuan Bian, et al.

  - [[Official Code - aLLM4TS](https://github.com/yxbian23/aLLM4TS)]

- [MOMENT: A Family of Open Time-series Foundation Models](https://arxiv.org/abs/2402.03885) `ICML 2024`

  - 06 Feb 2024, Mononito Goswami, et al.

  - [[Official Code - MOMENT](https://github.com/moment-timeseries-foundation-model/moment)]

- [Learning to Generate Explainable Stock Predictions using Self-Reflective Large Language Models](https://arxiv.org/abs/2402.03659) `WWW 2024`

  - 06 Feb 2024, Kelvin Koa, et al.

  - [[Official Code - SEP](https://github.com/koa-fin/sep)]

- [Position: What Can Large Language Models Tell Us about Time Series Analysis](https://arxiv.org/abs/2402.02713) `ICML 2024`

  - 05 Feb 2024, Ming Jin, et al.

- [DiffsFormer: A Diffusion Transformer on Stock Factor Augmentation](https://arxiv.org/abs/2402.06656)

  - 05 Feb 2024, Yuan Gao, et al.

- [FreDF: Learning to Forecast in the Frequency Domain](https://arxiv.org/abs/2402.02399) `ICLR 2025`

  - 04 Feb 2024, Hao Wang, et al.

  - [[Official Code - FreDF](https://github.com/Master-PLC/FreDF)]

- [AutoTimes: Autoregressive Time Series Forecasters via Large Language Models](https://arxiv.org/abs/2402.02370) `NeurIPS 2024`

  - 04 Feb 2024, Yong Liu, et al.

  - [[Official Code - AutoTimes](https://github.com/thuml/AutoTimes)]

- [Timer: Generative Pre-trained Transformers Are Large Time Series Models](https://arxiv.org/abs/2402.02368) `ICML 2024`

  - 04 Feb 2024, Yong Liu, et al.

  - [[Official Code - Large-Time-Series-Model](https://github.com/thuml/Large-Time-Series-Model)]

- [Pathformer: Multi-scale Transformers with Adaptive Pathways for Time Series Forecasting](https://arxiv.org/abs/2402.05956) `ICLR 2024`

  - 04 Feb 2024, Peng Chen, et al.

  - [[Official Code - pathformer](https://github.com/decisionintelligence/pathformer)]

- [Unified Training of Universal Time Series Forecasting Transformers](https://arxiv.org/abs/2402.02592) `ICML 2024`

  - 04 Feb 2024, Gerald Woo, et al.

  - [[Official Code - uni2ts](https://github.com/SalesforceAIResearch/uni2ts)]

- [RobustTSF: Towards Theory and Design of Robust Time Series Forecasting with Anomalies](https://arxiv.org/abs/2402.02032) `ICLR 2024`

  - 03 Feb 2024, Hao Cheng, et al.

  - [[Official Code - RobustTSF](https://github.com/haochenglouis/robusttsf)]

- [Efficient and Effective Time-Series Forecasting with Spiking Neural Networks](https://arxiv.org/abs/2402.01533) `ICML 2024`

  - 02 Feb 2024, Changze Lv, et al.

  - [[Official Code - SeqSNN](https://github.com/microsoft/seqsnn)]

- [Large Language Models for Time Series: A Survey](https://arxiv.org/abs/2402.01801) `IJCAI 2024`

  - 02 Feb 2024, Xiyuan Zhang, et al.

  - [[Official Code - awesome-llm-time-series](https://github.com/xiyuanzh/awesome-llm-time-series)]

- [Rethinking Channel Dependence for Multivariate Time Series Forecasting: Learning from Leading Indicators](https://arxiv.org/abs/2401.17548) `ICLR 2024`

  - 31 Jan 2024, Lifan Zhao, et al.

  - [[Official Code - LIFT](https://github.com/sjtu-dmtai/lift)]

- [IN-Flow: Instance Normalization Flow for Non-stationary Time Series Forecasting](https://arxiv.org/abs/2401.16777) `KDD 2025`

  - 30 Jan 2024, Wei Fan, et al.

- [A Survey of Deep Learning and Foundation Models for Time Series Forecasting](https://arxiv.org/abs/2401.13912)

  - 25 Jan 2024, John A. Miller, et al.

- [Parsimony or Capability? Decomposition Delivers Both in Long-term Time Series Forecasting](https://arxiv.org/abs/2401.11929) `NeurIPS 2024`

  - 22 Jan 2024, Jinliang Deng, et al.

- [MSHyper: Multi-Scale Hypergraph Transformer for Long-Range Time Series Forecasting](https://arxiv.org/abs/2401.09261) `Information Sciences 2027`

  - 17 Jan 2024, Zongjiang Shang, et al.

- [RWKV-TS: Beyond Traditional Recurrent Neural Network for Time Series Tasks](https://arxiv.org/abs/2401.09093)

  - 17 Jan 2024, Haowen Hou, et al.

  - [[Official Code - RWKV-TS](https://github.com/howard-hou/RWKV-TS)]

- [HiMTM: Hierarchical Multi-Scale Masked Time Series Modeling with Self-Distillation for Long-Term Forecasting](https://arxiv.org/abs/2401.05012) `CIKM 2024`

  - 10 Jan 2024, Shubao Zhao, et al.

- [Universal Time-Series Representation Learning: A Survey](https://arxiv.org/abs/2401.03717) `ACM Computing Surveys 2026`

  - 08 Jan 2024, Patara Trirat, et al.

  - [[Official Code - awesome-deep-time-series-representations](https://github.com/itouchz/awesome-deep-time-series-representations)]

- [Tiny Time Mixers (TTMs): Fast Pre-trained Models for Enhanced Zero/Few-Shot Forecasting of Multivariate Time Series](https://arxiv.org/abs/2401.03955) `NeurIPS 2024`

  - 08 Jan 2024, Vijay Ekambaram, et al.

  - [[Official Code - granite-tsfm](https://github.com/ibm-granite/granite-tsfm)]

- [UnetTSF: A Better Performance Linear Complexity Time Series Prediction Model](https://arxiv.org/abs/2401.03001)

  - 05 Jan 2024, Chu Li, et al.

  - [[Official Code - UnetTSF](https://github.com/lichuustc/UnetTSF)]

- [U-Mixer: An Unet-Mixer Architecture with Stationarity Correction for Time Series Forecasting](https://arxiv.org/abs/2401.02236) `AAAI 2024`

  - 04 Jan 2024, Xiang Ma, et al.

  - [[Official Code - U-Mixer](https://github.com/XiangMa-Shaun/U-Mixer)]

### 2023

- [MSGNet: Learning Multi-Scale Inter-Series Correlations for Multivariate Time Series Forecasting](https://arxiv.org/abs/2401.00423) `AAAI 2024`

  - 31 Dec 2023, Wanlin Cai, et al.

  - [[Official Code - MSGNet](https://github.com/yozhibo/msgnet)]

- [TSPP: A Unified Benchmarking Tool for Time-series Forecasting](https://arxiv.org/abs/2312.17100)

  - 28 Dec 2023, Jan Bączek, et al.

  - [[Official Code - TimeSeriesPredictionPlatform](https://github.com/NVIDIA/DeepLearningExamples/tree/master/Tools/PyTorch/TimeSeriesPredictionPlatform)]

- [Learning the Dynamic Correlations and Mitigating Noise by Hierarchical Convolution for Long-term Sequence Forecasting](https://arxiv.org/abs/2312.16790)

  - 28 Dec 2023, Zhihao Yu, et al.

  - [[Official Code - HMNet](https://github.com/yzhhoward/hmnet)]

- [Continuous-time Autoencoders for Regular and Irregular Time Series Imputation](https://arxiv.org/abs/2312.16581) `WSDM 2024`

  - 27 Dec 2023, Hyowon Wi, et al.

- [Learning to Embed Time Series Patches Independently](https://arxiv.org/abs/2312.16427) `ICLR 2024`

  - 27 Dec 2023, Seunghan Lee, et al.

  - [[Official Code - pits](https://github.com/seunghan96/pits)]

- [TimesURL: Self-supervised Contrastive Learning for Universal Time Series Representation Learning](https://arxiv.org/abs/2312.15709) `AAAI 2024`

  - 25 Dec 2023, Jiexi Liu, et al.

- [AutoXPCR: Automated Multi-Objective Model Selection for Time Series Forecasting](https://arxiv.org/abs/2312.13038) `KDD 2024`

  - 20 Dec 2023, Raphael Fischer, et al.

  - [[Official Code - xpcr](https://github.com/raphischer/xpcr)]

- [CGS-Mask: Making Time Series Predictions Intuitive for All](https://arxiv.org/abs/2312.09513) `AAAI 2024`

  - 15 Dec 2023, Feng Lu, et al.

- [Learning from Polar Representation: An Extreme-Adaptive Model for Long-Term Time Series Forecasting](https://arxiv.org/abs/2312.08763) `AAAI 2024`

  - 14 Dec 2023, Yanhong Li, et al.

  - [[Official Code - DAN](https://github.com/davidanastasiu/dan)]

- [CSformer: Combining Channel Independence and Mixing for Robust Multivariate Time Series Forecasting](https://arxiv.org/abs/2312.06220) `AAAI 2025`

  - 11 Dec 2023, Haoxin Wang, et al.

- [ContiFormer: Continuous-Time Transformer for Irregular Time Series Modeling](https://arxiv.org/abs/2402.10635) `NeurIPS 2023`

  - 10 Dec 2023, Yuqi Chen, et al.

  - [[Official Code - ContiFormer](https://github.com/microsoft/SeqML/tree/main/ContiFormer)]

- [SimPSI: A Simple Strategy to Preserve Spectral Information in Time Series Data Augmentation](https://arxiv.org/abs/2312.05790) `AAAI 2024`

  - 10 Dec 2023, Hyun Ryu, et al.

  - [[Official Code - simpsi](https://github.com/hyun-ryu/simpsi)]

- [Adaptive Normalization for Non-stationary Time Series Forecasting: A Temporal Slice Perspective](https://openreview.net/forum?id=5BqDSw8r5j) `NeurIPS 2023`

  - 10 Dec 2023, Zhiding Liu, et al.

- [TimeDRL: Disentangled Representation Learning for Multivariate Time-Series](https://arxiv.org/abs/2312.04142) `ICDE 2024`

  - 07 Dec 2023, Ching Chang, et al.

  - [[Official Code - TimeDRL](https://github.com/blacksnail789521/timedrl)]

- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) `COLM 2024`

  - 01 Dec 2023, Albert Gu, et al.

  - [[Official Code - mamba](https://github.com/state-spaces/mamba)]

- [MultiResFormer: Transformer with Adaptive Multi-Resolution Modeling for General Time Series Forecasting](https://arxiv.org/abs/2311.18780)

  - 30 Nov 2023, Linfeng Du, et al.

- [An End-to-End Structure with Novel Position Mechanism and Improved EMD for Stock Forecasting](https://arxiv.org/abs/2404.07969) `ICONIP 2023`

  - 20 Nov 2023, Chufeng Li, et al.

  - [[Official Code - ACEFormer](https://github.com/durandallee/aceformer)]

- [Large Pre-trained time series models for cross-domain Time series analysis tasks](https://arxiv.org/abs/2311.11413) `NeurIPS 2024`

  - 19 Nov 2023, Harshavardhan Kamarthi, et al.

- [FourierGNN: Rethinking Multivariate Time Series Forecasting from a Pure Graph Perspective](https://arxiv.org/abs/2311.06190) `NeurIPS 2023`

  - 10 Nov 2023, Kun Yi, et al.

  - [[Official Code - FourierGNN](https://github.com/aikunyi/fouriergnn)]

- [Frequency-domain MLPs are More Effective Learners in Time Series Forecasting](https://arxiv.org/abs/2311.06184) `NeurIPS 2023`

  - 10 Nov 2023, Kun Yi, et al.

  - [[Official Code - FreTS](https://github.com/aikunyi/frets)]

- [Multi-resolution Time-Series Transformer for Long-term Forecasting](https://arxiv.org/abs/2311.04147) `AISTATS 2024`

  - 07 Nov 2023, Yitian Zhang, et al.

  - [[Official Code - MTST](https://github.com/networkslab/MTST)]

- [PT-Tuning: Bridging the Gap between Time Series Masked Reconstruction and Forecasting via Prompt Token Tuning](https://arxiv.org/abs/2311.03768) `DASFAA 2024`

  - 07 Nov 2023, Hao Liu, et al.

- [BasisFormer: Attention-based Time Series Forecasting with Learnable and Interpretable Basis](https://arxiv.org/abs/2310.20496) `NeurIPS 2023`

  - 31 Oct 2023, Zelin Ni, et al.

  - [[Official Code - Basisformer](https://github.com/nzl5116190/basisformer)]

- [Progressive Neural Network for Multi-Horizon Time Series Forecasting](https://arxiv.org/abs/2310.19322) `Information Sciences 2024`

  - 30 Oct 2023, Yang Lin

- [Hierarchical Ensemble-Based Feature Selection for Time Series Forecasting](https://arxiv.org/abs/2310.17544)

  - 26 Oct 2023, Ayşın Tümay, et al.

- [Attention-Based Ensemble Pooling for Time Series Forecasting](https://arxiv.org/abs/2310.16231)

  - 24 Oct 2023, Dhruvit Patel, et al.

  - [[Official Code - denpool](https://github.com/awikner/denpool)]

- [Calibration of Time-Series Forecasting: Detecting and Adapting Context-Driven Distribution Shift](https://arxiv.org/abs/2310.14838) `KDD 2024`

  - 23 Oct 2023, Mouxiang Chen, et al.

  - [[Official Code - Calibration-CDS](https://github.com/half111/calibration_cds)]

- [A Multi-Scale Decomposition MLP-Mixer for Time Series Analysis](https://arxiv.org/abs/2310.11959) `VLDB 2024`

  - 18 Oct 2023, Shuhan Zhong, et al.

  - [[Official Code - MSD-Mixer](https://github.com/zshhans/msd-mixer)]

- [Large Models for Time Series and Spatio-Temporal Data: A Survey and Outlook](https://arxiv.org/abs/2310.10196) `ACM Computing Surveys 2026`

  - 16 Oct 2023, Ming Jin, et al.

  - [[Official Code - awesome-timeseries-spatiotemporal-lm-llm](https://github.com/qingsongedu/awesome-timeseries-spatiotemporal-lm-llm)]

- [UniTime: A Language-Empowered Unified Model for Cross-Domain Time Series Forecasting](https://arxiv.org/abs/2310.09751) `WWW 2024`

  - 15 Oct 2023, Xu Liu, et al.

  - [[Official Code - UniTime](https://github.com/liuxu77/unitime)]

- [A decoder-only foundation model for time-series forecasting](https://arxiv.org/abs/2310.10688) `ICML 2024`

  - 14 Oct 2023, Abhimanyu Das, et al.

  - [[Official Code - timesfm](https://github.com/google-research/timesfm)]

- [Lag-Llama: Towards Foundation Models for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2310.08278)

  - 12 Oct 2023, Kashif Rasul, et al.

  - [[Official Code - lag-llama](https://github.com/time-series-foundation-models/lag-llama)]

- [Counterfactual Explanations for Time Series Forecasting](https://arxiv.org/abs/2310.08137) `ICDM 2023`

  - 12 Oct 2023, Zhendong Wang, et al.

  - [[Official Code - counterfactual-explanations-for-forecasting](https://github.com/zhendong3wang/counterfactual-explanations-for-forecasting)]

- [ProbTS: Benchmarking Point and Distributional Forecasting across Diverse Prediction Horizons](https://arxiv.org/abs/2310.07446) `NeurIPS 2024`

  - 11 Oct 2023, Jiawen Zhang, et al.

  - [[Official Code - ProbTS](https://github.com/microsoft/probts)]

- [Large Language Models Are Zero-Shot Time Series Forecasters](https://arxiv.org/abs/2310.07820) `NeurIPS 2023`

  - 11 Oct 2023, Nate Gruver, et al.

  - [[Official Code - llmtime](https://github.com/ngruver/llmtime)]

- [iTransformer: Inverted Transformers Are Effective for Time Series Forecasting](https://arxiv.org/abs/2310.06625) `ICLR 2024`

  - 10 Oct 2023, Yong Liu, et al.

  - [[Official Code - iTransformer](https://github.com/thuml/iTransformer)]

- [TEMPO: Prompt-based Generative Pre-trained Transformer for Time Series Forecasting](https://arxiv.org/abs/2310.04948) `ICLR 2024`

  - 08 Oct 2023, Defu Cao, et al.

  - [[Official Code - TEMPO](https://github.com/dc-research/tempo)]

- [Pushing the Limits of Pre-training for Time Series Forecasting in the CloudOps Domain](https://arxiv.org/abs/2310.05063)

  - 08 Oct 2023, Gerald Woo, et al.

  - [[Official Code - pretrain-time-series-cloudops](https://github.com/salesforceairesearch/pretrain-time-series-cloudops)]

- [T-Rep: Representation Learning for Time Series using Time-Embeddings](https://arxiv.org/abs/2310.04486) `ICLR 2024`

  - 06 Oct 2023, Archibald Fraikin, et al.

  - [[Official Code - T-Rep](https://github.com/let-it-care/t-rep)]

- [TimeGPT-1](https://arxiv.org/abs/2310.03589)

  - 05 Oct 2023, Azul Garza, et al.

  - [[Official Code - nixtla](https://github.com/Nixtla/nixtla)]

- [Generative Modeling of Regular and Irregular Time Series Data via Koopman VAEs](https://arxiv.org/abs/2310.02619) `ICLR 2024`

  - 04 Oct 2023, Ilan Naiman, et al.

- [Time-LLM: Time Series Forecasting by Reprogramming Large Language Models](https://arxiv.org/abs/2310.01728) `ICLR 2024`

  - 03 Oct 2023, Ming Jin, et al.

  - [[Official Code - Time-LLM](https://github.com/kimmeen/time-llm)]

- [Modality-aware Transformer for Financial Time series Forecasting](https://arxiv.org/abs/2310.01232)

  - 02 Oct 2023, Hajar Emami, et al.

- [PatchMixer: A Patch-Mixing Architecture for Long-Term Time Series Forecasting](https://arxiv.org/abs/2310.00655) `IJCAI 2024 Workshop`

  - 01 Oct 2023, Zeying Gong, et al.

  - [[Official Code - PatchMixer](https://github.com/Zeying-Gong/PatchMixer)]

- [OneNet: Enhancing Time Series Forecasting Models under Concept Drift by Online Ensembling](https://arxiv.org/abs/2309.12659) `NeurIPS 2023`

  - 22 Sep 2023, Yi-Fan Zhang, et al.

  - [[Official Code - OneNet](https://github.com/yfzhang114/onenet)]

- [WFTNet: Exploiting Global and Local Periodicity in Long-term Time Series Forecasting](https://arxiv.org/abs/2309.11319) `ICASSP 2024`

  - 20 Sep 2023, Peiyuan Liu, et al.

  - [[Official Code - WFTNet](https://github.com/Hank0626/WFTNet)]

- [Fully-Connected Spatial-Temporal Graph for Multivariate Time-Series Data](https://arxiv.org/abs/2309.05305) `AAAI 2024`

  - 11 Sep 2023, Yucheng Wang, et al.

  - [[Official Code - FCSTGNN](https://github.com/Frank-Wang-oss/FCSTGNN)]

- [BayOTIDE: Bayesian Online Multivariate Time series Imputation with functional decomposition](https://arxiv.org/abs/2308.14906) `ICML 2024`

  - 28 Aug 2023, Shikai Fang, et al.

  - [[Official Code - BayOTIDE](https://github.com/xuangu-fang/bayotide)]

- [SimpleTS: An Efficient and Universal Model Selection Framework for Time Series Forecasting](https://dl.acm.org/doi/10.14778/3611540.3611561) `VLDB 2023`

  - 28 Aug 2023, Yuanyuan Yao, et al.

- [PAITS: Pretraining and Augmentation for Irregularly-Sampled Time Series](https://arxiv.org/abs/2308.13703)

  - 25 Aug 2023, Nicasia Beebe-Wang, et al.

  - [[Official Code - irregular timeseries pretraining](https://github.com/google-research/google-research/tree/master/irregular_timeseries_pretraining)]

- [TFDNet: Time-Frequency Enhanced Decomposed Network for Long-term Time Series Forecasting](https://arxiv.org/abs/2308.13386) `Pattern Recognition 2025`

  - 25 Aug 2023, Yuxiao Luo, et al.

  - [[Official Code - TFDNet](https://github.com/YuxiaoLuo0013/TFDNet)]

- [Easy attention: A simple attention mechanism for temporal predictions with transformers](https://arxiv.org/abs/2308.12874)

  - 24 Aug 2023, Marcial Sanchis-Agudo, et al.

- [Multi-scale Transformer Pyramid Networks for Multivariate Time Series Forecasting](https://arxiv.org/abs/2308.11946) `IEEE Access 2024`

  - 23 Aug 2023, Yifan Zhang, et al.

- [SegRNN: Segment Recurrent Neural Network for Long-Term Time Series Forecasting](https://arxiv.org/abs/2308.11200) `IEEE IoT Journal 2026`

  - 22 Aug 2023, Shengsheng Lin, et al.

  - [[Official Code - SegRNN](https://github.com/lss-1138/SegRNN)]

- [Self-Supervised Learning for Time Series: Contrastive or Generative?](https://arxiv.org/abs/2403.09809) `IJCAI 2023 Workshop`

  - 19 Aug 2023, Ziyu Liu, et al.

  - [[Official Code - SSL_Comparison](https://github.com/dl4mhealth/ssl_comparison)]

- [LLM4TS: Aligning Pre-Trained LLMs as Data-Efficient Time-Series Forecasters](https://arxiv.org/abs/2308.08469) `TIST 2025`

  - 16 Aug 2023, Ching Chang, et al.

- [TEST: Text Prototype Aligned Embedding to Activate LLM's Ability for Time Series](https://arxiv.org/abs/2308.08241) `ICLR 2024`

  - 16 Aug 2023, Chenxi Sun, et al.

  - [[Official Code - TEST](https://github.com/scxsunchenxi/test)]

- [PETformer: Long-term Time Series Forecasting via Placeholder-enhanced Transformer](https://arxiv.org/abs/2308.04791) `TETCI 2025`

  - 09 Aug 2023, Shengsheng Lin, et al.

- [DSformer: A Double Sampling Transformer for Multivariate Time Series Long-term Prediction](https://arxiv.org/abs/2308.03274) `CIKM 2023`

  - 07 Aug 2023, Chengqing Yu, et al.

- [Hierarchical Proxy Modeling for Improved HPO in Time Series Forecasting](https://dl.acm.org/doi/abs/10.1145/3580305.3599378) `KDD 2023`

  - 06 Aug 2023, Arindam Jati, et al.

- [Unsupervised Representation Learning for Time Series: A Review](https://arxiv.org/abs/2308.01578)

  - 03 Aug 2023, Qianwen Meng, et al.

  - [[Official Code - ULTS](https://github.com/mqwfrog/ULTS)]

- [Enhancing Representation Learning for Periodic Time Series with Floss: A Frequency Domain Regularization Approach](https://arxiv.org/abs/2308.01011)

  - 02 Aug 2023, Chunwei Yang, et al.

  - [[Official Code - Floss](https://github.com/agustdd/floss)]

- [Automatic Feature Engineering for Time Series Classification: Evaluation and Discussion](https://arxiv.org/abs/2308.01071) `IJCNN 2023`

  - 02 Aug 2023, Aurélien Renault, et al.

  - [[Official Code - Automatic-Feature-Engineering-for-TSC](https://github.com/aurelien-renault/Automatic-Feature-Engineering-for-TSC)]

- [DeepTSF: Codeless machine learning operations for time series forecasting](https://arxiv.org/abs/2308.00709) `SoftwareX 2024`

  - 28 Jul 2023, Sotiris Pelekis, et al.

  - [[Official Code - DeepTSF](https://github.com/I-NERGY/DeepTSF)]

- [TimeGNN: Temporal Dynamic Graph Learning for Time Series Forecasting](https://arxiv.org/abs/2307.14680) `Complex Networks 2023`

  - 27 Jul 2023, Nancy Xu, et al.

  - [[Official Code - Time-GNN](https://github.com/xun468/Time-GNN)]

- [TransFusion: Generating Long, High Fidelity Time Series using Diffusion Models with Transformers](https://arxiv.org/abs/2307.12667) `Machine Learning with Applications 2025`

  - 24 Jul 2023, Md Fahim Sikder, et al.

  - [[Official Code - TransFusion](https://github.com/fahim-sikder/TransFusion)]

- [Look Ahead: Improving the Accuracy of Time-Series Forecasting by Previewing Future Time Features](https://dl.acm.org/doi/abs/10.1145/3539618.3592013) `SIGIR 2023`

  - 23 Jul 2023, Seonmin Kim, et al.

  - [[Official Code - Look Ahead](https://github.com/sunsunmin/Look_Ahead)]

- [Context Consistency Regularization for Label Sparsity in Time Series](https://openreview.net/forum?id=EvGOdASdHi) `ICML 2023`

  - 23 Jul 2023, Yooju Shin, et al.

  - [[Official Code - CrossMatch](https://github.com/kaist-dmlab/CrossMatch)]

- [Prototype-oriented unsupervised anomaly detection for multivariate time series](https://openreview.net/forum?id=3vO4lS6PuF) `ICML 2023`

  - 23 Jul 2023, Yuxin Li, et al.

  - [[Official Code - PUAD](https://github.com/BoChenGroup/PUAD)]

- [Sequential Multi-Dimensional Self-Supervised Learning for Clinical Time Series](https://openreview.net/forum?id=WhRLdsDTBD) `ICML 2023`

  - 23 Jul 2023, Aniruddh Raghu, et al.

  - [[Official Code - SMD-SSL](https://github.com/aniruddhraghu/smd-ssl)]

- [Predict, Refine, Synthesize: Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting](https://arxiv.org/abs/2307.11494) `NeurIPS 2023`

  - 21 Jul 2023, Marcel Kollovieh, et al.

  - [[Official Code - unconditional-time-series-diffusion](https://github.com/amazon-science/unconditional-time-series-diffusion)]

- [TimeTuner: Diagnosing Time Representations for Time-Series Forecasting with Counterfactual Explanations](https://arxiv.org/abs/2307.09916) `IEEE VIS 2023`

  - 19 Jul 2023, Jianing Hao, et al.

  - [[Official Code - TimeTuner](https://github.com/catherinehao/timetuner)]

- [GBT: Two-stage transformer framework for non-stationary time series forecasting](https://arxiv.org/abs/2307.08302) `Neural Networks 2023`

  - 17 Jul 2023, Li Shen, et al.

  - [[Official Code - GBT-Neural_Networks_2023](https://github.com/OrigamiSL/GBT-Neural_Networks_2023)]

- [Sequential Monte Carlo Learning for Time Series Structure Discovery](https://arxiv.org/abs/2307.09607) `ICML 2023`

  - 13 Jul 2023, Feras A. Saad, et al.

  - [[Official Code - AutoGP.jl](https://github.com/probsys/AutoGP.jl)]

- [A Survey on Graph Neural Networks for Time Series: Forecasting, Classification, Imputation, and Anomaly Detection](https://arxiv.org/abs/2307.03759) `TPAMI 2024`

  - 07 Jul 2023, Ming Jin, et al.

  - [[Official Code - Awesome-GNN4TS](https://github.com/kimmeen/awesome-gnn4ts)]

- [GEANN: Scalable Graph Augmentations for Multi-Horizon Time Series Forecasting](https://arxiv.org/abs/2307.03595)

  - 07 Jul 2023, Sitan Yang, et al.

- [FITS: Modeling Time Series with 10k Parameters](https://arxiv.org/abs/2307.03756) `ICLR 2024`

  - 06 Jul 2023, Zhijian Xu, et al.

  - [[Official Code - FITS](https://github.com/vewoxic/fits)]

- [SageFormer: Series-Aware Framework for Long-term Multivariate Time Series Forecasting](https://arxiv.org/abs/2307.01616) `IEEE IoT Journal 2024`

  - 04 Jul 2023, Zhenwei Zhang, et al.

- [ImDiffusion: Imputed Diffusion Models for Multivariate Time Series Anomaly Detection](https://arxiv.org/abs/2307.00754) `VLDB 2024`

  - 03 Jul 2023, Yuhang Chen, et al.

  - [[Official Code - IMDiffusion](https://github.com/17000cyh/imdiffusion)]

- [Precursor-of-Anomaly Detection for Irregular Time Series](https://arxiv.org/abs/2306.15489) `KDD 2023`

  - 27 Jun 2023, SheoYon Jhin, et al.

  - [[Official Code - PAD](https://github.com/sheoyon-jhin/PAD)]

- [Anomaly Detection with Score Distribution Discrimination](https://arxiv.org/abs/2306.14403) `KDD 2023`

  - 26 Jun 2023, Minqi Jiang, et al.

  - [[Official Code - Overlap](https://github.com/Minqi824/Overlap)]

- [Temporal Data Meets LLM -- Explainable Financial Time Series Forecasting](https://arxiv.org/abs/2306.11025) `EMNLP 2023 Industry Track`

  - 19 Jun 2023, Xinli Yu, et al.

- [DCdetector: Dual Attention Contrastive Representation Learning for Time Series Anomaly Detection](https://arxiv.org/abs/2306.10347) `KDD 2023`

  - 17 Jun 2023, Yiyuan Yang, et al.

  - [[Official Code - KDD2023-DCdetector](https://github.com/DAMO-DI-ML/KDD2023-DCdetector)]

- [Self-Supervised Learning for Time Series Analysis: Taxonomy, Progress, and Prospects](https://arxiv.org/abs/2306.10125) `TPAMI 2024`

  - 16 Jun 2023, Kexin Zhang, et al.

  - [[Official Code - Awesome-SSL4TS](https://github.com/qingsongedu/Awesome-SSL4TS)]

- [MultiWave: Multiresolution Deep Architectures through Wavelet Decomposition for Multivariate Time Series Prediction](https://arxiv.org/abs/2306.10164) `CHIL 2023`

  - 16 Jun 2023, Iman Deznabi, et al.

  - [[Official Code - MultiWave](https://github.com/information-fusion-lab-umass/multiwave)]

- [TSMixer: Lightweight MLP-Mixer Model for Multivariate Time Series Forecasting](https://arxiv.org/abs/2306.09364) `KDD 2023`

  - 14 Jun 2023, Vijay Ekambaram, et al.

  - [[Official Code - tsfm](https://github.com/ibm/tsfm)]

- [GCformer: An Efficient Framework for Accurate and Scalable Long-Term Multivariate Time Series Forecasting](https://arxiv.org/abs/2306.08325) `CIKM 2023`

  - 14 Jun 2023, YanJun Zhao, et al.

  - [[Official Code - GCformer](https://github.com/Yanjun-Zhao/GCformer)]

- [Correlated Time Series Self-Supervised Representation Learning via Spatiotemporal Bootstrapping](https://arxiv.org/abs/2306.06994) `CASE 2023`

  - 12 Jun 2023, Luxuan Wang, et al.

- [Time Series Continuous Modeling for Imputation and Forecasting with Implicit Neural Representations](https://arxiv.org/abs/2306.05880) `TMLR 2024`

  - 09 Jun 2023, Etienne Le Naour, et al.

- [Self-Interpretable Time Series Prediction with Counterfactual Explanations](https://arxiv.org/abs/2306.06024) `ICML 2023`

  - 09 Jun 2023, Jingquan Yan, et al.

- [Feature Programming for Multivariate Time Series Prediction](https://arxiv.org/abs/2306.06252) `ICML 2023`

  - 09 Jun 2023, Alex Reneau, et al.

  - [[Official Code - FeatureProgramming](https://github.com/SirAlex900/FeatureProgramming)]

- [Non-autoregressive Conditional Diffusion Models for Time Series Prediction](https://arxiv.org/abs/2306.05043) `ICML 2023`

  - 08 Jun 2023, Lifeng Shen, et al.

- [Encoding Time-Series Explanations through Self-Supervised Model Behavior Consistency](https://arxiv.org/abs/2306.02109) `NeurIPS 2023`

  - 03 Jun 2023, Owen Queen, et al.

- [DYffusion: A Dynamics-informed Diffusion Model for Spatiotemporal Forecasting](https://arxiv.org/abs/2306.01984) `NeurIPS 2023`

  - 03 Jun 2023, Salva Rühling Cachay, et al.

  - [[Official Code - DYffusion](https://github.com/Rose-STL-Lab/dyffusion)]

- [Improving day-ahead Solar Irradiance Time Series Forecasting by Leveraging Spatio-Temporal Context](https://arxiv.org/abs/2306.01112) `NeurIPS 2023`

  - 01 Jun 2023, Oussama Boussif, et al.

  - [[Official Code - CrossViVit](https://github.com/gitbooo/CrossViVit)]

- [An End-to-End Time Series Model for Simultaneous Imputation and Forecast](https://arxiv.org/abs/2306.00778)

  - 01 Jun 2023, Trang H. Tran, et al.

- [Koopa: Learning Non-stationary Time Series Dynamics with Koopman Predictors](https://arxiv.org/abs/2305.18803) `NeurIPS 2023`

  - 30 May 2023, Yong Liu, et al.

  - [[Official Code - Koopa](https://github.com/thuml/Koopa)]

- [Client: Cross-variable Linear Integrated Enhanced Transformer for Multivariate Long-Term Time Series Forecasting](https://arxiv.org/abs/2305.18838) `AI Open 2025`

  - 30 May 2023, Jiaxin Gao, et al.

  - [[Official Code - Client](https://github.com/daxin007/client)]

- [Learning Perturbations to Explain Time Series Predictions](https://arxiv.org/abs/2305.18840) `ICML 2023`

  - 30 May 2023, Joseph Enguehard.

  - [[Official Code - time_interpret](https://github.com/josephenguehard/time_interpret)]

- [TLNets: Transformation Learning Networks for long-range time-series prediction](https://arxiv.org/abs/2305.15770)

  - 25 May 2023, Wei Wang, et al.

- [A Joint Time-frequency Domain Transformer for Multivariate Time Series Forecasting](https://arxiv.org/abs/2305.14649) `Neural Networks 2024`

  - 24 May 2023, Yushu Chen, et al.

  - [[Official Code - JTFT](https://github.com/rationalspark/jtft)]

- [Deep Functional Factor Models: Forecasting High-Dimensional Functional Time Series via Bayesian Nonparametric Factorization](https://arxiv.org/abs/2305.14543) `ICML 2024`

  - 23 May 2023, Yirui Liu, et al.

  - [[Official Code - df2m](https://github.com/yiruiliu110/df2m)]

- [Disentangling Structured Components: Towards Adaptive, Interpretable and Scalable Time Series Forecasting](https://arxiv.org/abs/2305.13036) `TKDE 2024`

  - 22 May 2023, Jinliang Deng, et al.

  - [[Official Code - SCNN](https://github.com/KDDtest/SCNN)]

- [Forecasting Irregularly Sampled Time Series using Graphs](https://arxiv.org/abs/2305.12932) `AAAI 2024`

  - 22 May 2023, Vijaya Krishna Yalavarthi, et al.

  - [[Official Code - GraFITi](https://github.com/yalavarthivk/GraFITi)]

- [CARD: Channel Aligned Robust Blend Transformer for Time Series Forecasting](https://arxiv.org/abs/2305.12095) `ICLR 2024`

  - 20 May 2023, Wang Xue, et al.

  - [[Official Code - CARD](https://github.com/wxie9/card)]

- [Revisiting Long-term Time Series Forecasting: An Investigation on Linear Mapping](https://arxiv.org/abs/2305.10721) `Academia AI and Applications 2026`

  - 18 May 2023, Zhe Li, et al.

  - [[Official Code - RTSF](https://github.com/plumprc/rtsf)]

- [Towards Expressive Spectral-Temporal Graph Neural Networks for Time Series Forecasting](https://arxiv.org/abs/2305.06587) `TPAMI 2025`

  - 11 May 2023, Ming Jin, et al.

- [IVP-VAE: Modeling EHR Time Series with Initial Value Problem Solvers](https://arxiv.org/abs/2305.06741) `AAAI 2024`

  - 11 May 2023, Jingge Xiao, et al.

  - [[Official Code - ivpvae](https://github.com/jingge326/ivpvae)]

- [CUTS+: High-dimensional Causal Discovery from Irregular Time-series](https://arxiv.org/abs/2305.05890) `AAAI 2024`

  - 10 May 2023, Yuxiao Cheng, et al.

  - [[Official Code - UNN](https://github.com/jarrycyx/unn)]

- [Causal Discovery from Subsampled Time Series with Proxy Variables](https://arxiv.org/abs/2305.05276) `NeurIPS 2023`

  - 09 May 2023, Mingzhou Liu, et al.

  - [[Official Code - proxy_causal_discovery](https://github.com/lmz123321/proxy_causal_discovery)]

- [Mlinear: Rethink the Linear Model for Time-series Forecasting](https://arxiv.org/abs/2305.04800)

  - 08 May 2023, Wei Li, et al.

- [Diffusion Models for Time Series Applications: A Survey](https://arxiv.org/abs/2305.00624)

  - 01 May 2023, Lequan Lin, et al.

- [Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting](https://openreview.net/forum?id=vSVLM2j9eie) `ICLR 2023`

  - 01 May 2023, Yunhao Zhang, Junchi Yan

  - [[Official Code - Crossformer](https://github.com/Thinklab-SJTU/Crossformer)]

- [MICN: Multi-scale Local and Global Context Modeling for Long-term Series Forecasting](https://openreview.net/forum?id=zt53IDUR1U) `ICLR 2023`

  - 01 May 2023, Huiqiang Wang, et al.

  - [[Official Code - MICN](https://github.com/wanghq21/MICN)]

- [Deep learning models for price forecasting of financial time series: A review of recent advancements: 2020-2022](https://arxiv.org/abs/2305.04811) `WIREs DMKD 2023`

  - 21 Apr 2023, Cheng Zhang, et al.

- [Long-term Forecasting with TiDE: Time-series Dense Encoder](https://arxiv.org/abs/2304.08424) `TMLR 2023`

  - 17 Apr 2023, Abhimanyu Das, et al.

  - [[Official Code - google-research - tide](https://github.com/google-research/google-research/tree/master/tide)] [[Unofficial Implementation - TiDE](https://github.com/lich99/TiDE)]

- [Financial Time Series Forecasting using CNN and Transformer](https://arxiv.org/abs/2304.04912) `AAAI 2023 Bridge`

  - 11 Apr 2023, Zhen Zeng, et al.

- [The Capacity and Robustness Trade-off: Revisiting the Channel Independent Strategy for Multivariate Time Series Forecasting](https://arxiv.org/abs/2304.05206) `TKDE 2024`

  - 11 Apr 2023, Lu Han, et al.

  - [[Official Code](https://github.com/hanlu-nju/channel_independent_mtsf)]

- [Ensemble Modeling for Time Series Forecasting: an Adaptive Robust Optimization Approach](https://arxiv.org/abs/2304.04308) `NeurIPS 2026`

  - 09 Apr 2023, Léonard Boussioux, et al.

- [Handling Concept Drift in Global Time Series Forecasting](https://arxiv.org/abs/2304.01512)

  - 04 Apr 2023, Ziyi Liu, et al.

  - [[Official Code](https://github.com/Neal-Liu-Ziyi/Concept_Drift_Handling)]

- [OneShotSTL: One-Shot Seasonal-Trend Decomposition For Online Time Series Anomaly Detection And Forecasting](https://arxiv.org/abs/2304.01506) `VLDB 2023`

  - 04 Apr 2023, Xiao He, et al.

  - [[Official Code - OneShotSTL](https://github.com/xiao-he/oneshotstl)]

- [Simple Contrastive Representation Learning for Time Series Forecasting](https://arxiv.org/abs/2303.18205) `ICASSP 2024`

  - 31 Mar 2023, Xiaochen Zheng, et al.

  - [[Official Code - SimTS_Representation_Learning](https://github.com/xingyu617/SimTS_Representation_Learning)]

- [UniTS: A Universal Time Series Analysis Framework Powered by Self-Supervised Representation Learning](https://arxiv.org/abs/2303.13804) `SIGMOD 2024 Companion`

  - 24 Mar 2023, Zhiyu Liang, et al.

  - [[Official Code](https://github.com/LceOmlet/UniTS)]

- [Towards Diverse and Coherent Augmentation for Time-Series Forecasting](https://arxiv.org/abs/2303.14254) `ICASSP 2023`

  - 24 Mar 2023, Xiyuan Zhang, et al.

- [Conformal Prediction for Time Series with Modern Hopfield Networks](https://arxiv.org/abs/2303.12783) `NeurIPS 2023`

  - 22 Mar 2023, Andreas Auer, et al.

  - [[Official Code - HopCPT](https://github.com/ml-jku/hopcpt)]

- [Style Miner: Find Significant and Stable Explanatory Factors in Time Series with Constrained Reinforcement Learning](https://arxiv.org/abs/2303.11716) `ICONIP 2024`

  - 21 Mar 2023, Dapeng Li, et al.

- [Late Meta-learning Fusion Using Representation Learning for Time Series Forecasting](https://arxiv.org/abs/2303.11000) `FUSION 2023`

  - 20 Mar 2023, Terence L van Zyl.

  - [[Official Code](https://github.com/Pieter-Cawood/FFORMA-ESRNN)]

- [Discovering Predictable Latent Factors for Time Series Forecasting](https://arxiv.org/abs/2303.10426) `TKDE 2024`

  - 18 Mar 2023, Jingyi Hou, et al.

  - [[Official Code - discover_PLF](https://github.com/houjingyi-ustb/discover_plf)]

- [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://arxiv.org/abs/2303.06053) `TMLR 2023`

  - 10 Mar 2023, Si-An Chen, et al.

  - [[Official Code - tsmixer](https://github.com/google-research/google-research/tree/master/tsmixer)]

- [PHILNet: A novel efficient approach for time series forecasting using deep learning](https://www.sciencedirect.com/science/article/pii/S0020025523003183) `Information Sciences 2023`

  - 08 Mar 2023, M.J. Jiménez-Navarro, et al.

  - [[Official Code - PHILNet](https://github.com/manjimnav/PHILNet)]

- [Time Series Forecasting with Transformer Models and Application to Asset Management](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4375798)

  - 07 Mar 2023, Edmond Lezmi and Jiali Xu.

- [Your time series is worth a binary image: machine vision assisted deep framework for time series forecasting](https://arxiv.org/abs/2302.14390)

  - 28 Feb 2023, Luoxiao Yang, et al.

- [One Fits All:Power General Time Series Analysis by Pretrained LM](https://arxiv.org/abs/2302.11939) `NeurIPS 2023`

  - 23 Feb 2023, Tian Zhou, et al.

  - [[Official Code - NeurIPS2023-One-Fits-All](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All)]

- [LightCTS: A Lightweight Framework for Correlated Time Series Forecasting](https://arxiv.org/abs/2302.11974) `SIGMOD 2023`

  - 23 Feb 2023, Zhichen Lai, et al.

  - [[Official Code - lightcts](https://github.com/ai4cts/lightcts)]

- [Dish-TS: A General Paradigm for Alleviating Distribution Shift in Time Series Forecasting](https://arxiv.org/abs/2302.14829) `AAAI 2023`

  - 22 Feb 2023, Wei Fan, et al.

  - [[Official Code](https://github.com/weifantt/dish-ts)]

- [FormerTime: Hierarchical Multi-Scale Representations for Multivariate Time Series Classification](https://arxiv.org/abs/2302.09818) `WWW 2023`

  - 20 Feb 2023, Mingyue Cheng, et al.

  - [[Official Code](https://github.com/Mingyue-Cheng/FormerTime)]

- [FrAug: Frequency Domain Augmentation for Time Series Forecasting](https://arxiv.org/abs/2302.09292)

  - 18 Feb 2023, Muxi Chen, et al.

- [Improved Online Conformal Prediction via Strongly Adaptive Online Learning](https://arxiv.org/abs/2302.07869) `ICML 2023`

  - 15 Feb 2023, Aadyot Bhatnagar, et al.

  - [[Official Code](https://github.com/salesforce/online_conformal)]

- [SLOTH: Structured Learning and Task-based Optimization for Time Series Forecasting on Hierarchies](https://arxiv.org/abs/2302.05650) `AAAI 2023`

  - 11 Feb 2023, Fan Zhou, et al.

- [MTS-Mixers: Multivariate Time Series Forecasting via Factorized Temporal and Channel Mixing](https://arxiv.org/abs/2302.04501) `IJCNN 2025`

  - 09 Feb 2023, Zhe Li, et al.

  - [[Official Code - MTS-Mixers](https://github.com/plumprc/MTS-Mixers)]

- [InParformer: Evolutionary Decomposition Transformers with Interactive Parallel Attention for Long-Term Time Series Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/25845) `AAAI 2023`

  - 07 Feb 2023, Haizhou Cao, et al.

- [PrimeNet: Pre-Training for Irregular Multivariate Time Series](https://ojs.aaai.org/index.php/AAAI/article/view/25876) `AAAI 2023`

  - 07 Feb 2023, Ranak Roy Chowdhury, et al.

  - [[Official Code](https://github.com/ranakroychowdhury/PrimeNet)]

- [Domain Adaptation for Time Series Under Feature and Label Shifts](https://arxiv.org/abs/2302.03133) `ICML 2023`

  - 06 Feb 2023, Huan He, et al.

  - [[Official Code - Raincoat](https://github.com/mims-harvard/raincoat)]

- [SimMTM: A Simple Pre-Training Framework for Masked Time-Series Modeling](https://arxiv.org/abs/2302.00861) `NeurIPS 2023`

  - 02 Feb 2023, Jiaxiang Dong, et al.

  - [[Official Code - SimMTM](https://github.com/thuml/simmtm)]

- [Learning Informative Representation for Fairness-aware Multivariate Time-series Forecasting: A Group-based Perspective](https://arxiv.org/abs/2301.11535) `TKDE 2024`

  - 27 Jan 2023, Hui He, et al.

- [Neural Continuous-Discrete State Space Models for Irregularly-Sampled Time Series](https://arxiv.org/abs/2301.11308) `ICML 2023`

  - 26 Jan 2023, Abdul Fatir Ansari, et al.

  - [[Official Code - NCDSSM](https://github.com/clear-nus/NCDSSM)]

- [Multi-view Kernel PCA for Time series Forecasting](https://arxiv.org/abs/2301.09811) `Neurocomputing 2023`

  - 24 Jan 2023, Arun Pandey, et al.

- [Towards Long-Term Time-Series Forecasting: Feature, Pattern, and Distribution](https://arxiv.org/abs/2301.02068) `ICDE 2023`

  - 05 Jan 2023, Yan Li, et al.

  - [[Official Code](https://github.com/PaddlePaddle/PaddleSpatial/tree/main/research/Conformer)]

- [Infomaxformer: Maximum Entropy Transformer for Long Time-Series Forecasting Problem](https://arxiv.org/abs/2301.01772)

  - 04 Jan 2023, Peiwang Tang, et al.

- [Neural SDEs for Conditional Time Series Generation and the Signature-Wasserstein-1 metric](https://arxiv.org/abs/2301.01315)

  - 03 Jan 2023, Pere Díaz Lozano, et al.

  - [[Official Code](https://github.com/pere98diaz/neural-sdes-for-conditional-time-series-generation-and-the-signature-wasserstein-1-metric)]

### 2022

- [End-to-End Modeling Hierarchical Time Series Using Autoregressive Transformer and Conditional Normalizing Flow based Reconciliation](https://arxiv.org/abs/2212.13706) `ICDM 2022 Workshop`

  - 28 Dec 2022, Shiyu Wang, et al.

  - [[Official Code](https://github.com/philipperemy/n-beats)]

- [Dynamic Sparse Network for Time Series Classification: Learning What to "see"](https://arxiv.org/abs/2212.09840) `NeurIPS 2022`

  - 19 Dec 2022, Qiao Xiao, et al.

  - [[Official Code](https://github.com/qiaoxiao7282/dsn)]

- [Contextually Enhanced ES-dRNN with Dynamic Attention for Short-Term Load Forecasting](https://arxiv.org/abs/2212.09030) `Neural Networks 2024`

  - 18 Dec 2022, Slawek Smyl, et al.

  - [[Official Code](https://github.com/slaweks17/es-adrnn-with-context)]

- [Uniform Sequence Better: Time Interval Aware Data Augmentation for Sequential Recommendation](https://arxiv.org/abs/2212.08262) `AAAI 2023`

  - 16 Dec 2022, Yizhou Dang, et al.

  - [[Official Code](https://github.com/kinggugu/ticoserec)]

- [Temporal Saliency Detection Towards Explainable Transformer-based Timeseries Forecasting](https://arxiv.org/abs/2212.07771) `ECAI 2023 Workshop`

  - 15 Dec 2022, Nghia Duong-Trung, et al.

  - [[Official Code](https://github.com/duongtrung/time-series-temporal-saliency-patterns)]

- [First De-Trend then Attend: Rethinking Attention for Time-Series Forecasting](https://arxiv.org/abs/2212.08151) `NeurIPS 2022 Workshop`

  - 15 Dec 2022, Xiyuan Zhang, et al.

  - [[Code](https://github.com/xiyuanzh/gluonts/tree/tdformer/src/gluonts/nursery/TDformer)]

- [Improving Text-based Early Prediction by Distillation from Privileged Time-Series Text](https://arxiv.org/abs/2301.10887) `ALTA 2022`

  - 14 Dec 2022, Jinghui Liu, et al.

- [Sequential Predictive Conformal Inference for Time Series](https://arxiv.org/abs/2212.03463) `ICML 2023`

  - 07 Dec 2022, Chen Xu, et al.

  - [[Official Code - SPCI-code](https://github.com/hamrel-cxu/SPCI-code)]

- [A K-variate Time Series Is Worth K Words: Evolution of the Vanilla Transformer Architecture for Long-term Multivariate Time Series Forecasting](https://arxiv.org/abs/2212.02789)

  - 06 Dec 2022, Zanwei Zhou, et al.

- [Contrastive Domain Adaptation for Time-Series via Temporal Mixup](https://arxiv.org/abs/2212.01555) `IEEE TAI 2024`

  - 03 Dec 2022, Emadeldeen Eldele, et al.

  - [[Official Code - CoTMix](https://github.com/emadeldeen24/cotmix)]

- [MHCCL: Masked Hierarchical Cluster-Wise Contrastive Learning for Multivariate Time Series](https://arxiv.org/abs/2212.01141) `AAAI 2023`

  - 02 Dec 2022, Qianwen Meng, et al.

  - [[Official Code](https://github.com/mqwfrog/mhccl)]

- [FECAM: Frequency Enhanced Channel Attention Mechanism for Time Series Forecasting](https://arxiv.org/abs/2212.01209) `Advanced Engineering Informatics 2023`

  - 02 Dec 2022, Maowei Jiang, et al.

  - [[Official Code](https://github.com/zero-coder/fecam)]

- [Correlation recurrent units: A novel neural architecture for improving the predictive performance of time-series data](https://arxiv.org/abs/2211.16653) `TPAMI 2023`

  - 30 Nov 2022, Sunghyun Sim, et al.

- [AirFormer: Predicting Nationwide Air Quality in China with Transformers](https://arxiv.org/abs/2211.15979) `AAAI 2023`

  - 29 Nov 2022, Yuxuan Liang, et al.

  - [[Official Code](https://github.com/yoshall/airformer)]

- [Learning Latent Seasonal-Trend Representations for Time Series Forecasting](https://nips.cc/Conferences/2022/Schedule?showEvent=55179) `NeurIPS 2022`

  - 28 Nov 2022, Zhiyuan Wang, et al.

  - [[Official Code](https://github.com/zhycs/LaST)]

- [Generative Time Series Forecasting with Diffusion, Denoise, and Disentanglement](https://arxiv.org/abs/2301.03028) `NeurIPS 2022`

  - 28 Nov 2022, Yan Li, et al.

  - [[Official Code](https://github.com/PaddlePaddle/PaddleSpatial/tree/main/research/D3VAE)]

- [Multivariate Time-Series Forecasting with Temporal Polynomial Graph Neural Networks](https://openreview.net/forum?id=pMumil2EJh) `NeurIPS 2022`

  - 28 Nov 2022, Yijing Liu, et al.

- [Time-Conditioned Dances with Simplicial Complexes: Zigzag Filtration Curve based Supra-Hodge Convolution Networks for Time-series Forecasting](https://openreview.net/forum?id=2Ln-TWxVtf) `NeurIPS 2022`

  - 28 Nov 2022, Yuzhou Chen, et al.

- [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730) `ICLR 2023`

  - 27 Nov 2022, Yuqi Nie, et al.

  - [[Official Code](https://github.com/yuqinie98/PatchTST)]

- [A Comprehensive Survey of Regression Based Loss Functions for Time Series Forecasting](https://arxiv.org/abs/2211.02989) `ICDMAI 2024`

  - 05 Nov 2022, Aryan Jadon, et al.

  - [[Official Code](https://github.com/aryan-jadon/regression-loss-functions-in-time-series-forecasting-tensorflow)]

- [Modeling Temporal Data as Continuous Functions with Stochastic Process Diffusion](https://arxiv.org/abs/2211.02590) `ICML 2023`

  - 04 Nov 2022, Marin Biloš, et al.

- [TILDE-Q: A Transformation Invariant Loss Function for Time-Series Forecasting](https://arxiv.org/abs/2210.15050)

  - 26 Oct 2022, Hyunwook Lee, et al.

- [WaveBound: Dynamic Error Bounds for Stable Time Series Forecasting](https://arxiv.org/abs/2210.14303) `NeurIPS 2022`

  - 25 Oct 2022, Youngin Cho, et al.

  - [[Official Code](https://github.com/choyi0521/WaveBound)]

- [Temporal and Heterogeneous Graph Neural Network for Financial Time Series Prediction](https://arxiv.org/abs/2305.08740) `CIKM 2022`

  - 17 Oct 2022, Sheng Xiang, et al.

  - [[Official Code - THGNN](https://github.com/TongjiFinLab/THGNN)]

- [Koopman Neural Forecaster for Time Series with Temporal Distribution Shifts](https://arxiv.org/abs/2210.03675) `ICLR 2023`

  - 07 Oct 2022, Rui Wang, et al.

  - [[Official Code](https://github.com/google-research/google-research/tree/master/KNF)]

- [TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis](https://arxiv.org/abs/2210.02186) `ICLR 2023`

  - 05 Oct 2022, Haixu Wu, et al.

  - [[Official Code](https://github.com/thuml/timesnet)]

- [Retrieval Based Time Series Forecasting](https://arxiv.org/abs/2209.13525) `CIKM 2022 Workshop`

  - 27 Sep 2022, Baoyu Jing, et al.

- [FDNet: Focal Decomposed Network for Efficient, Robust and Practical Time Series Forecasting](https://openreview.net/forum?id=WXjBX7uz7lO) `Knowledge-Based Systems 2023`

  - 22 Sep 2022, Li Shen, et al.

  - [[Official Code](https://github.com/OrigamiSL/FDNet)]

- [PromptCast: A New Prompt-based Learning Paradigm for Time Series Forecasting](https://arxiv.org/abs/2210.08964) `TKDE 2024`

  - 20 Sep 2022, Hao Xue, et al.

  - [[Official Code - PISA](https://github.com/haounsw/pisa)]

- [Out-of-Distribution Representation Learning for Time Series Classification](https://arxiv.org/abs/2209.07027) `ICLR 2023`

  - 15 Sep 2022, Wang Lu, et al.

  - [[Official Code](https://github.com/microsoft/robustlearn/tree/main/diversify)]

- [Statistical, machine learning and deep learning forecasting methods: Comparisons and ways forward](https://www.tandfonline.com/doi/full/10.1080/01605682.2022.2118629) `JORS 2022`

  - 05 Sep 2022, Spyros Makridakis, et al.

- [Diffusion-based Time Series Imputation and Forecasting with Structured State Space Models](https://arxiv.org/abs/2208.09399) `TMLR 2023`

  - 19 Aug 2022, Juan Miguel Lopez Alcaraz, et al.

  - [[Official Code - SSSD](https://github.com/AI4HealthUOL/SSSD)]

- [Expressing Multivariate Time Series as Graphs with Time Series Attention Transformer](https://arxiv.org/abs/2208.09300) `IJCAI 2022 Workshop`

  - 19 Aug 2022, William T. Ng, et al.

  - [[Official Code](https://github.com/radiantresearch/tsat)]

- [Pre-training Enhanced Spatial-temporal Graph Neural Network for Multivariate Time Series Forecasting](https://dl.acm.org/doi/10.1145/3534678.3539396) `KDD 2022`

  - 14 Aug 2022, Zezhi Shao, et al.

  - [[Official Code](https://github.com/zezhishao/STEP)]

- [Spatial-Temporal Identity: A Simple yet Effective Baseline for Multivariate Time Series Forecasting](https://arxiv.org/abs/2208.05233) `CIKM 2022`

  - 10 Aug 2022, Zezhi Shao, et al.

  - [[Official Code](https://github.com/zezhishao/stid)]

- [Respecting Time Series Properties Makes Deep Time Series Forecasting Perfect](https://arxiv.org/abs/2207.10941)

  - 22 Jul 2022, Li Shen, et al.

  - [[Official Code](https://github.com/OrigamiSL/RTNet2022)]

- [Robust Multivariate Time-Series Forecasting: Adversarial Attacks and Defense Mechanisms](https://arxiv.org/abs/2207.09572) `ICLR 2023`

  - 19 Jul 2022, Linbo Liu, et al.

  - [[Official Code - gluonts](https://github.com/awslabs/gluonts)]

- [Formal Algorithms for Transformers](https://arxiv.org/abs/2207.09238)

  - 19 Jul 2022, Mary Phuong, Marcus Hutter

- [DSTAGNN: Dynamic Spatial-Temporal Aware Graph Neural Network for Traffic Flow Forecasting](https://proceedings.mlr.press/v162/lan22a.html) `ICML 2022`

  - 17 Jul 2022, Shiyong Lan, et al.

  - [[Official Code](https://github.com/SYLan2019/DSTAGNN)]

- [Learning of Cluster-based Feature Importance for Electronic Health Record Time-series](https://proceedings.mlr.press/v162/aguiar22a.html) `ICML 2022`

  - 17 Jul 2022, Henrique Aguiar, et al.

  - [[Official Code](https://github.com/hrna-ox/camelot-icml)]

- [Mitigating Data Redundancy to Revitalize Transformer-based Long-Term Time Series Forecasting System](https://arxiv.org/abs/2207.07827) `TIST 2026`

  - 16 Jul 2022, Mingjie Li, et al.

  - [[Official Code - CLMFormer](https://github.com/mlii0117/CLMFormer)]

- [Learning Deep Time-index Models for Time Series Forecasting](https://arxiv.org/abs/2207.06046) `ICML 2023`

  - 13 Jul 2022, Gerald Woo, et al.

  - [[Official Code - DeepTime](https://github.com/salesforce/deeptime)]

- [Volatility Based Kernels and Moving Average Means for Accurate Forecasting with Gaussian Processes](https://arxiv.org/abs/2207.06544) `ICML 2022`

  - 13 Jul 2022, Gregory Benton, et al.

  - [[Official Code](https://github.com/g-benton/Volt)]

- [Less Is More: Fast Multivariate Time Series Forecasting with Light Sampling-oriented MLP Structures](https://arxiv.org/abs/2207.01186)

  - 04 Jul 2022, Tianping Zhang, et al.

- [Learning the Evolutionary and Multi-scale Graph Structure for Multivariate Time Series Forecasting](https://arxiv.org/abs/2206.13816) `KDD 2022`

  - 28 Jun 2022, Junchen Ye, et al

  - [[Official Code - ESG](https://github.com/liuzh-19/esg)]

- [Utilizing Expert Features for Contrastive Learning of Time-Series Representations](https://arxiv.org/abs/2206.11517) `ICML 2022`

  - 23 Jun 2022, Manuel Nonnenmacher, et al.

  - [[Official Code](https://github.com/boschresearch/expclr)]

- [Self-Supervised Contrastive Pre-Training For Time Series via Time-Frequency Consistency](https://arxiv.org/abs/2206.08496) `NeurIPS 2022`

  - 17 Jun 2022, Xiang Zhang, et al.

  - [[Official Code](https://github.com/mims-harvard/tfc-pretraining)]

- [Closed-Form Diffeomorphic Transformations for Time Series Alignment](https://arxiv.org/abs/2206.08107) `ICML 2022`

  - 16 Jun 2022, Iñigo Martinez, et al.

  - [[Official Code](https://github.com/imartinezl/difw)]

- [Contrastive Learning for Unsupervised Domain Adaptation of Time Series](https://arxiv.org/abs/2206.06243) `ICLR 2023`

  - 13 Jun 2022, Yilmazcan Ozyurt, et al.

  - [[Official Code](https://github.com/oezyurty/cluda)]

- [Scaleformer: Iterative Multi-scale Refining Transformers for Time Series Forecasting](https://arxiv.org/abs/2206.04038) `ICLR 2023`

  - 08 Jun 2022, Amin Shabani, et al.

  - [[Official Code](https://github.com/Scaleformer/Scaleformer)]

- [SOM-CPC: Unsupervised Contrastive Learning with Self-Organizing Maps for Structured Representations of High-Rate Time Series](https://arxiv.org/abs/2205.15875) `ICML 2023`

  - 31 May 2022, Iris A.M. Huijben, et al.

  - [[Official Code - SOM-CPC](https://github.com/iamhuijben/som-cpc)]

- [Non-stationary Transformers: Exploring the Stationarity in Time Series Forecasting](https://arxiv.org/abs/2205.14415) `NeurIPS 2022`

  - 28 May 2022, Yong Liu, et al.

  - [[Official Code - Nonstationary_Transformers](https://github.com/thuml/Nonstationary_Transformers)]

- [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504) `AAAI 2023`

  - 26 May 2022, Ailing Zeng, et al.

  - [[Official Code - LTSF-Linear](https://github.com/cure-lab/LTSF-Linear)]

- [FiLM: Frequency improved Legendre Memory Model for Long-term Time Series Forecasting](https://arxiv.org/abs/2205.08897) `NeurIPS 2022`

  - 18 May 2022, Tian Zhou, et al.

  - [[Official Code](https://github.com/tianzhou2011/FiLM/)]

- [Efficient Automated Deep Learning for Time Series Forecasting](https://arxiv.org/abs/2205.05511)

  - 11 May 2022, Difan Deng, et al.

  - [[Official Code](https://github.com/automl/Auto-PyTorch)]

- [Triformer: Triangular, Variable-Specific Attentions for Long Sequence Multivariate Time Series Forecasting--Full Version](https://arxiv.org/abs/2204.13767) `IJCAI 2022`

  - 28 Apr 2022, Razvan-Gabriel Cirstea, et al.

- [EXIT: Extrapolation and Interpolation-based Neural Controlled Differential Equations for Time-series Classification and Forecasting](https://dl.acm.org/doi/abs/10.1145/3485447.3512030) `WWW 2022`

  - 25 Apr 2022, Sheo Yon Jhin, et al.

  - [[Official Code](https://github.com/sheoyon-jhin/EXIT)]

- [Multi-Granularity Residual Learning with Confidence Estimation for Time Series Prediction](https://dl.acm.org/doi/abs/10.1145/3485447.3512056) `WWW 2022`

  - 25 Apr 2022, Min Hou, et al.

- [RETE: Retrieval-Enhanced Temporal Event Forecasting on Unified Query Product Evolutionary Graph](https://dl.acm.org/doi/abs/10.1145/3485447.3511974) `WWW 2022`

  - 25 Apr 2022, Ruijie Wang, et al.

  - [[Official Code](https://github.com/DiMarzioBian/RETE_TheWebConf)]

- [Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift](https://openreview.net/forum?id=cGDAkQo1C0p) `ICLR 2022`

  - 25 Apr 2022, Taesung Kim, et al.

  - [[Official Code - RevIN](https://github.com/ts-kim/RevIN)]

- [Pyraformer: Low-Complexity Pyramidal Attention for Long-Range Time Series Modeling and Forecasting](https://openreview.net/forum?id=0EXmFzUn5I) `ICLR 2022`

  - 25 Apr 2022, Shizhan Liu, et al.

  - [[Code](https://github.com/alipay/Pyraformer)]

- [A data filling methodology for time series based on CNN and (Bi)LSTM neural networks](https://arxiv.org/abs/2204.09994) `IEEE Access 2024`

  - 21 Apr 2022, Kostas Tzoumpas, et al.

- [ADATIME: A Benchmarking Suite for Domain Adaptation on Time Series Data](https://arxiv.org/abs/2203.08321) `TKDD 2023`

  - 15 Mar 2022, Mohamed Ragab, et al.

  - [[Official Code](https://github.com/emadeldeen24/AdaTime)]

- [DEPTS: Deep Expansion Learning for Periodic Time Series Forecasting](https://arxiv.org/abs/2203.07681) `ICLR 2022`

  - 15 Mar 2022, Wei Fan, et al.

  - [[Official Code](https://github.com/weifantt/depts)]

- [Preformer: Predictive Transformer with Multi-Scale Segment-wise Correlations for Long-Term Time Series Forecasting](https://arxiv.org/abs/2202.11356) `ICASSP 2023`

  - 23 Feb 2022, Dazhao Du, et al.

  - [[Code](https://github.com/ddz16/Preformer)]

- [CATN: Cross Attentive Tree-Aware Network for Multivariate Time Series Forecasting](https://ojs.aaai.org/index.php/AAAI/article/view/20320) `AAAI 2022`

  - 22 Feb 2022, Hui He, et al.

- [FourCastNet: A Global Data-driven High-resolution Weather Model using Adaptive Fourier Neural Operators](https://arxiv.org/abs/2202.11214)

  - 22 Feb 2022, Jaideep Pathak, et al.

  - [[Official Code - FourCastNet](https://github.com/NVlabs/FourCastNet)]

- [ST-GSP: Spatial-Temporal Global Semantic Representation Learning for Urban Flow Prediction](https://dl.acm.org/doi/10.1145/3488560.3498444) `WSDM 2022`

  - 21 Feb 2022, Liang Zhao, et al.

  - [[Official Code](https://github.com/k51/STGSP)]

- [SAITS: Self-Attention-based Imputation for Time Series](https://arxiv.org/abs/2202.08516) `Expert Systems with Applications 2023`

  - 17 Feb 2022, Wenjie Du, et al.

  - [[Official Code - SAITS](https://github.com/WenjieDu/SAITS)]

- [Transformers in Time Series: A Survey](https://arxiv.org/abs/2202.07125) `IJCAI 2023`

  - 15 Feb 2022, Qingsong Wen, et al.

  - [[Official Code](https://github.com/qingsongedu/time-series-transformers-review)]

- [Adaptive Conformal Predictions for Time Series](https://arxiv.org/abs/2202.07282) `ICML 2022`

  - 15 Feb 2022, Margaux Zaffran, et al.

  - [[Official Code](https://github.com/mzaffran/adaptiveconformalpredictionstimeseries)]

- [TACTiS: Transformer-Attentional Copulas for Time Series](https://arxiv.org/abs/2202.03528) `ICML 2022`

  - 07 Feb 2022, Alexandre Drouin, et al.

  - [[Official Code - TACTiS](https://github.com/ServiceNow/tactis)]

- [Blending gradient boosted trees and neural networks for point and probabilistic forecasting of hierarchical time series](https://arxiv.org/abs/2310.13029) `IJF 2022`

  - 05 Feb 2022, Ioannis Nasios, et al.

  - [[Official Code - M5_Uncertainty_3rd_place](https://github.com/IoannisNasios/M5_Uncertainty_3rd_place)]

- [ETSformer: Exponential Smoothing Transformers for Time-series Forecasting](https://arxiv.org/abs/2202.01381)

  - 03 Feb 2022, Gerald Woo, et al.

  - [[Official Code - ETSformer](https://github.com/salesforce/ETSformer)]

- [CoST: Contrastive Learning of Disentangled Seasonal-Trend Representations for Time Series Forecasting](https://arxiv.org/abs/2202.01575) `ICLR 2022`

  - 03 Feb 2022, Gerald Woo, et al.

  - [[Official Code - CoST](https://github.com/salesforce/CoST)]

- [N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting](https://arxiv.org/abs/2201.12886) `AAAI 2023`

  - 30 Jan 2022, Cristian Challu, et al.

  - [[Official Code - n-hits](https://github.com/cchallu/n-hits)]

- [FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting](https://arxiv.org/abs/2201.12740) `ICML 2022`

  - 30 Jan 2022, Tian Zhou, et al.

  - [[Official Code - FEDformer](https://github.com/MAZiqing/FEDformer)]

- [Multi-Scale Adaptive Graph Neural Network for Multivariate Time Series Forecasting](https://arxiv.org/abs/2201.04828) `TKDE 2023`

  - 13 Jan 2022, Ling Chen, et al.

  - [[Official Code - MAGNN](https://github.com/shangzongjiang/magnn)]

### 2021

- [AutoCTS: Automated Correlated Time Series Forecasting -- Extended Version](https://arxiv.org/abs/2112.11174) `VLDB 2022`

  - 21 Dec 2021, Xinle Wu, et al.

  - [[Official Code - AutoCTS](https://github.com/decisionintelligence/AutoCTS)]

- [A Comparative Study of Detecting Anomalies in Time Series Data Using LSTM and TCN Models](https://arxiv.org/abs/2112.09293) `IEEE BigData 2021`

  - 17 Dec 2021, Saroj Gopali, et al.

- [TLogic: Temporal Logical Rules for Explainable Link Forecasting on Temporal Knowledge Graphs](https://arxiv.org/abs/2112.08025) `AAAI 2022`

  - 15 Dec 2021, Yushan Liu, et al.

  - [[Official Code - TLogic](https://github.com/liu-yushan/tlogic)]

- [Parameter Efficient Deep Probabilistic Forecasting](https://arxiv.org/abs/2112.02905) `IJF 2023`

  - 06 Dec 2021, Olivier Sprangers, et al.

  - [[Official Code - PEDPF](https://github.com/elephaint/pedpf)]

- [NeuralProphet: Explainable Forecasting at Scale](https://arxiv.org/abs/2111.15397)

  - 29 Nov 2021, Oskar Triebe, et al.

  - [[Official Code - NeuralProphet](https://github.com/ourownstory/neural_prophet)]

- [Modeling Irregular Time Series with Continuous Recurrent Units](https://arxiv.org/abs/2111.11344) `ICML 2022`

  - 22 Nov 2021, Mona Schirmer, et al.

  - [[Official Code - Continuous-Recurrent-Units](https://github.com/boschresearch/continuous-recurrent-units)]

- [Transferable Time-Series Forecasting under Causal Conditional Shift](https://arxiv.org/abs/2111.03422) `TPAMI 2024`

  - 05 Nov 2021, Zijian Li, et al.

  - [[Official Code - GCA](https://github.com/dmirlab-group/gca)]

- [Reconstructing Nonlinear Dynamical Systems from Multi-Modal Time Series](https://arxiv.org/abs/2111.02922) `ICML 2022`

  - 04 Nov 2021, Daniel Kramer, et al.

  - [[Official Code - mmPLRNN](https://github.com/durstewitzlab/mmplrnn)]

- [ClaSP - Time Series Segmentation](https://dl.acm.org/doi/abs/10.1145/3459637.3482240) `CIKM 2021`

  - 01 Nov 2021, Patrick Schäfer, et al.

  - [[Official Code](https://github.com/ermshaua/time-series-segmentation-benchmark)]

- [HIST: A Graph-based Framework for Stock Trend Forecasting via Mining Concept-Oriented Shared Information](https://arxiv.org/abs/2110.13716)

  - 26 Oct 2021, Wentao Xu, et al.

  - [[Official Code](https://github.com/wentao-xu/hist)]

- [Yformer: U-Net Inspired Transformer Architecture for Far Horizon Time Series Forecasting](https://arxiv.org/abs/2110.08255) `ECML PKDD 2022`

  - 13 Oct 2021, Kiran Madhusudhanan, et al.

  - [[Official Code](https://github.com/18kiran12/Yformer-Time-Series-Forecasting)]

- [Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy](https://arxiv.org/abs/2110.02642) `ICLR 2022`

  - 06 Oct 2021, Jiehui Xu, et al.

  - [[Official Code - Anomaly-Transformer](https://github.com/thuml/Anomaly-Transformer)]

- [CALDA: Improving Multi-Source Time Series Domain Adaptation with Contrastive Adversarial Learning](https://arxiv.org/abs/2109.14778) `TPAMI 2023`

  - 30 Sep 2021, Garrett Wilson, et al.

  - [[Official Code](https://github.com/floft/calda)]

- [Long-Range Transformers for Dynamic Spatiotemporal Forecasting](https://arxiv.org/abs/2109.12218)

  - 24 Sep 2021, Jake Grigsby, et al

  - [[Official Code - spacetimeformer](https://github.com/qdata/spacetimeformer)]

- [DeepAID: Interpreting and Improving Deep Learning-based Anomaly Detection in Security Applications](https://arxiv.org/abs/2109.11495) `CCS 2021`

  - 23 Sep 2021, Dongqi Han, et al.

  - [[Official Code](https://github.com/dongtsi/deepaid)]

- [CAMul: Calibrated and Accurate Multi-view Time-Series Forecasting](https://arxiv.org/abs/2109.07438) `WWW 2022`

  - 15 Sep 2021, Harshavardhan Kamarthi, et al.

  - [[Official Code](https://github.com/adityalab/camul)]

- [Spatio-Temporal Recurrent Networks for Event-Based Optical Flow Estimation](https://arxiv.org/abs/2109.04871) `AAAI 2022`

  - 10 Sep 2021, Ziluo Ding, et al.

  - [[Official Code](https://github.com/ruizhao26/ste-flownet)]

- [TCCT: Tightly-Coupled Convolutional Transformer on Time Series Forecasting](https://arxiv.org/abs/2108.12784) `Neurocomputing 2022`

  - 29 Aug 2021, Li Shen, Yangzhu Wang

  - [[Official Code](https://github.com/OrigamiSL/TCCT2021-Neurocomputing-)]

- [Machine learning in the Chinese stock market](https://www.sciencedirect.com/science/article/pii/S0304405X21003743?via%3Dihu) `Journal of Financial Economics 2022`

  - 27 Aug 2021, Markus Leippold, et al.

- [Practical Approach to Asynchronous Multivariate Time Series Anomaly Detection and Localization](https://dl.acm.org/doi/10.1145/3447548.3467174) `KDD 2021`

  - 14 Aug 2021, Ahmed Abdulaal, et al.

  - [[Official Code](https://github.com/eBay/RANSynCoders)]

- [AdaRNN: Adaptive Learning and Forecasting of Time Series](https://arxiv.org/abs/2108.04443) `CIKM 2021`

  - 10 Aug 2021, Yuntao Du, et al.

  - [[Official Code](https://github.com/jindongwang/transferlearning)]

- [Temporal Dependencies in Feature Importance for Time Series Predictions](https://arxiv.org/abs/2107.14317) `ICLR 2023`

  - 29 Jul 2021, Kin Kwan Leung, et al.

  - [[Official Code - WinIT](https://github.com/layer6ai-labs/WinIT)]

- [CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation](https://arxiv.org/abs/2107.03502) `NeurIPS 2021`

  - 07 Jul 2021, Yusuke Tashiro, et al.

  - [[Official Code - CSDI](https://github.com/ermongroup/csdi)]

- [Spatiotemporal information conversion machine for time-series prediction](https://arxiv.org/abs/2107.01353) `Fundamental Research 2024`

  - 03 Jul 2021, Hao Peng, et al.

  - [[Official Code - STICM](https://github.com/mahp-scut/sticm)]

- [Time-Series Representation Learning via Temporal and Contextual Contrasting](https://arxiv.org/abs/2106.14112) `IJCAI 2021`

  - 26 Jun 2021, Emadeldeen Eldele, et al.

  - [[Official Code](https://github.com/emadeldeen24/TS-TCC)]

- [Autoformer: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting](https://arxiv.org/abs/2106.13008) `NeurIPS 2021`

  - 24 Jun 2021, Haixu Wu, et al.

  - [[Code](https://github.com/thuml/Autoformer)]

- [TS2Vec: Towards Universal Representation of Time Series](https://arxiv.org/abs/2106.10466) `AAAI 2022`

  - 19 Jun 2021, Zhihan Yue, et al.

  - [[Code](https://github.com/yuezhihan/ts2vec)]

- [ScoreGrad: Multivariate Probabilistic Time Series Forecasting with Continuous Energy-based Generative Models](https://arxiv.org/abs/2106.10121)

  - 18 Jun 2021, Tijin Yan, et al.

  - [[Official Code](https://github.com/yantijin/ScoreGradPred)]

- [SCINet: Time Series Modeling and Forecasting with Sample Convolution and Interaction](https://arxiv.org/abs/2106.09305) `NeurIPS 2022`

  - 17 Jun 2021, Minhao Liu, et al

  - [[Official Code - SCINet](https://github.com/cure-lab/SCINet)]

- [Voice2Series: Reprogramming Acoustic Models for Time Series Classification](https://arxiv.org/abs/2106.09296) `ICML 2021`

  - 17 Jun 2021, Chao-Han Huck Yang, et al.

  - [[Official Code](https://github.com/huckiyang/Voice2Series-Reprogramming)]

- [Unsupervised Representation Learning for Time Series with Temporal Neighborhood Coding](https://arxiv.org/abs/2106.00750) `ICLR 2021`

  - 01 Jun 2021, Sana Tonekaboni, et al.

  - [[Official Code](https://github.com/sanatonek/TNC_representation_learning)]

- [Z-GCNETs: Time Zigzags at Graph Convolutional Networks for Time Series Forecasting](https://arxiv.org/abs/2105.04100) `ICML 2021`

  - 10 May 2021, Yuzhou Chen, et al.

  - [[Official Code](https://github.com/Z-GCNETs/Z-GCNETs)]

- [Neural basis expansion analysis with exogenous variables: Forecasting electricity prices with NBEATSx](https://arxiv.org/abs/2104.05522) `IJF 2023`

  - 12 Apr 2021, Kin G. Olivares, et al.

  - [[Code](https://github.com/cchallu/nbeatsx)]

- [An Experimental Review on Deep Learning Architectures for Time Series Forecasting](https://arxiv.org/abs/2103.12057) `International Journal of Neural Systems 2021`

  - 22 Mar 2021, Pedro Lara-Benítez, et al.

  - [[Official Code - TimeSeriesForecasting-DeepLearning](https://github.com/pedrolarben/TimeSeriesForecasting-DeepLearning)]

- [FluxEV: A Fast and Effective Unsupervised Framework for Time-Series Anomaly Detection](https://dl.acm.org/doi/10.1145/3437963.3441823) `WSDM 2021`

  - 08 Mar 2021, Jia Li, et al.

  - [[Official Code](https://github.com/jlidw/FluxEV)]

- [Perceiver: General Perception with Iterative Attention](https://arxiv.org/abs/2103.03206) `ICML 2021`

  - 04 Mar 2021, Andrew Jaegle, et al.

  - [[Official Code](https://github.com/deepmind/deepmind-research/tree/master/perceiver)] [[Community Code](https://github.com/lucidrains/perceiver-pytorch)]

- [Dynamic Gaussian Mixture based Deep Generative Model For Robust Forecasting on Sparse Multivariate Time Series](https://arxiv.org/abs/2103.02164) `AAAI 2021`

  - 03 Mar 2021, Yinjun Wu, et al.

  - [[Official Code](https://github.com/thuwuyinjun/DGM2)]

- [Domain Adaptation for Time Series Forecasting via Attention Sharing](https://arxiv.org/abs/2102.06828) `ICML 2022`

  - 13 Feb 2021, Xiaoyong Jin, et al.

  - [[Official Code](https://github.com/DMIRLAB-Group/SASA)]

- [Synergetic Learning of Heterogeneous Temporal Sequences for Multi-Horizon Probabilistic Forecasting](https://arxiv.org/abs/2102.00431) `AAAI 2021`

  - 31 Jan 2021, Longyuan Li, et al.

  - [[Official Code](https://github.com/longyuanli/VSMHN)]

- [Adjusting for Autocorrelated Errors in Neural Networks for Time Series](https://arxiv.org/abs/2101.12578) `NeurIPS 2021`

  - 28 Jan 2021, Fan-Keng Sun, et al.

  - [[Official Code](https://github.com/Daikon-Sun/AdjustAutocorrelation)]

- [Autoregressive Denoising Diffusion Models for Multivariate Probabilistic Time Series Forecasting](https://arxiv.org/abs/2101.12072) `ICML 2021`

  - 28 Jan 2021, Kashif Rasul, et al.

  - [[Official Code - pytorch-ts](https://github.com/zalandoresearch/pytorch-ts)]

- [Long Horizon Forecasting With Temporal Point Processes](https://arxiv.org/abs/2101.02815) `WSDM 2021`

  - 08 Jan 2021, Prathamesh Deshpande, et al.

  - [[Official Code](https://github.com/pratham16cse/DualTPP)]

- [Do We Really Need Deep Learning Models for Time Series Forecasting?](https://arxiv.org/abs/2101.02118)

  - 06 Jan 2021, Shereen Elsayed, et al.

  - [[Code](https://github.com/Daniela-Shereen/GBRT-for-TSF)]

- [Conditional Local Convolution for Spatio-temporal Meteorological Forecasting](https://arxiv.org/abs/2101.01000) `AAAI 2022`

  - 04 Jan 2021, Haitao Lin, et al.

  - [[Official Code](https://github.com/BIRD-TAO/CLCRN)]

### 2020

- [Informer: Beyond Efficient Transformer for Long Sequence Time-Series Forecasting](https://arxiv.org/abs/2012.07436) `AAAI 2021`

  - 14 Dec 2020, Haoyi Zhou, et al.

  - [[Code](https://github.com/zhouhaoyi/Informer2020)]

- [Spectral Temporal Graph Neural Network for Multivariate Time-series Forecasting](https://arxiv.org/abs/2103.07719) `NeurIPS 2020`

  - 06 Dec 2020, Defu Cao, et al.

  - [[Official Code](https://github.com/microsoft/StemGNN)]

- [TimeSHAP: Explaining Recurrent Models through Sequence Perturbations](https://arxiv.org/abs/2012.00073) `KDD 2021`

  - 30 Nov 2020, João Bento, et al.

  - [[Official Code](https://github.com/feedzai/timeshap)]

- [Conformal prediction for time series](https://arxiv.org/abs/2010.09107) `TPAMI 2023`

  - 18 Oct 2020, Chen Xu, et al.

  - [[Official Code - EnbPI](https://github.com/hamrel-cxu/EnbPI)]

- [A Transformer-based Framework for Multivariate Time Series Representation Learning](https://arxiv.org/abs/2010.02803) `KDD 2021`

  - 06 Oct 2020, George Zerveas, et al.

  - [[Code](https://github.com/gzerveas/mvts_transformer)]

- [Deep Switching Auto-Regressive Factorization:Application to Time Series Forecasting](https://arxiv.org/abs/2009.05135) `AAAI 2021`

  - 10 Sep 2020, Amirreza Farnoosh, et al.

  - [[Official Code](https://github.com/ostadabbas/DSARF)]

- [Deep Learning for Anomaly Detection: A Review](https://arxiv.org/abs/2007.02500) `ACM Computing Surveys 2021`

  - 06 Jul 2020, Guansong Pang, et al.

- [On Multivariate Singular Spectrum Analysis: Tensor and Matrix Variants](https://arxiv.org/abs/2006.13448) `Operations Research 2026`

  - 24 Jun 2020, Anish Agarwal, et al.

  - [[Official Code - mSSA](https://github.com/AbdullahO/mSSA)]

- [Connecting the Dots: Multivariate Time Series Forecasting with Graph Neural Networks](https://arxiv.org/abs/2005.11650) `KDD 2020`

  - 24 May 2020, Zonghan Wu, et al.

  - [[Official Code - MTGNN](https://github.com/nnzhan/MTGNN)]

- [Time Series Data Augmentation for Deep Learning: A Survey](https://arxiv.org/abs/2002.12478) `IJCAI 2021`

  - 27 Feb 2020, Qingsong Wen, et al.

- [Deep Transformer Models for Time Series Forecasting: The Influenza Prevalence Case](https://arxiv.org/abs/2001.08317)

  - 23 Jan 2020, Neo Wu, et al.

### 2019

- [Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting](https://arxiv.org/abs/1912.09363) `IJF 2021`

  - 19 Dec 2019, Bryan Lim, et al.

  - [[Code](https://github.com/mattsherar/Temporal_Fusion_Transform)]

- [Towards Better Forecasting by Fusing Near and Distant Future Visions](https://arxiv.org/abs/1912.05122) `AAAI 2020`

  - 11 Dec 2019, Jiezhu Cheng, et al.

  - [[Official Code - MLCNN-Multivariate-Time-Series](https://github.com/smallGum/MLCNN-Multivariate-Time-Series)]

- [Financial Time Series Forecasting with Deep Learning : A Systematic Literature Review: 2005-2019](https://arxiv.org/abs/1911.13288) `Applied Soft Computing 2020`

  - 29 Nov 2019, Omer Berat Sezer, et al.

- [DSANet: Dual Self-Attention Network for Multivariate Time Series Forecasting](https://dl.acm.org/doi/10.1145/3357384.3358132) `CIKM 2019`

  - 03 Nov 2019, Siteng Huang, et al.

  - [[Official Code](https://github.com/bighuang624/DSANet)]

- [Time-Series Aware Precision and Recall for Anomaly Detection: Considering Variety of Detection Result and Addressing Ambiguous Labeling](https://dl.acm.org/doi/abs/10.1145/3357384.3358118) `CIKM 2019`

  - 03 Nov 2019, Won-Seok Hwang, et al.

  - [[Official Code](https://github.com/saurf4ng/eTaPR)]

- [High-Dimensional Multivariate Forecasting with Low-Rank Gaussian Copula Processes](https://arxiv.org/abs/1910.03002) `NeurIPS 2019`

  - 07 Oct 2019, David Salinas, et al.

  - [[Code](https://github.com/awslabs/gluon-ts/tree/v0.17.0/src/gluonts/mx/model/gpvar)]

- [Shape and Time Distortion Loss for Training Deep Time Series Forecasting Models](https://arxiv.org/abs/1909.09020) `NeurIPS 2019`

  - 19 Sep 2019, Vincent Le Guen, et al.

  - [[Official Code](https://github.com/vincent-leguen/DILATE)]

- [InceptionTime: Finding AlexNet for Time Series Classification](https://arxiv.org/abs/1909.04939) `DMKD 2020`

  - 11 Sep 2019, Hassan Ismail Fawaz, et al.

  - [[Official Code](https://github.com/hfawaz/InceptionTime)]

- [Time2Vec: Learning a Vector Representation of Time](https://arxiv.org/abs/1907.05321)

  - 11 Jul 2019, Seyed Mehran Kazemi, et al.

  - [[Code](https://github.com/ojus1/Time2Vec-PyTorch)]

- [Latent ODEs for Irregularly-Sampled Time Series](https://arxiv.org/abs/1907.03907) `NeurIPS 2019`

  - 08 Jul 2019, Yulia Rubanova, et al.

  - [[Official Code - latent_ode](https://github.com/YuliaRubanova/latent_ode)]

- [Enhancing the Locality and Breaking the Memory Bottleneck of Transformer on Time Series Forecasting](https://arxiv.org/abs/1907.00235) `NeurIPS 2019`

  - 29 Jun 2019, Shiyang Li, et al.

  - [[Code](https://github.com/mlpotter/Transformer_Time_Series)] [[Community Code](https://github.com/ghsama/ConvTransformerTimeSeries)]

- [Probabilistic Forecasting with Temporal Convolutional Neural Network](https://arxiv.org/abs/1906.04397) `Neurocomputing 2020`

  - 11 Jun 2019, Yitian Chen, et al.

  - [[Official Code - deepTCN](https://github.com/oneday88/deepTCN)]

- [N-BEATS: Neural basis expansion analysis for interpretable time series forecasting](https://arxiv.org/abs/1905.10437) `ICLR 2020`

  - 24 May 2019, Boris N. Oreshkin, et al.

  - [[Code](https://github.com/ElementAI/N-BEATS)]

- [Time-Series Event Prediction with Evolutionary State Graph](https://arxiv.org/abs/1905.05006) `WSDM 2021`

  - 10 May 2019, Wenjie Hu, et al.

  - [[Official Code](https://github.com/VachelHU/EvoNet)]

- [Deep Adaptive Input Normalization for Time Series Forecasting](https://arxiv.org/abs/1902.07892) `TNNLS 2020`

  - 21 Feb 2019, Nikolaos Passalis, et al.

  - [[Official Code](https://github.com/passalis/dain)]

- [Unsupervised Scalable Representation Learning for Multivariate Time Series](https://arxiv.org/abs/1901.10738) `NeurIPS 2019`

  - 30 Jan 2019, Jean-Yves Franceschi, et al.

  - [[Official Code](https://github.com/White-Link/UnsupervisedScalableRepresentationLearningTimeSeries)]

- [Causal Discovery with Attention-Based Convolutional Neural Networks](https://www.mdpi.com/2504-4990/1/1/19) `Machine Learning and Knowledge Extraction 2019`

  - 07 Jan 2019, Meike Nauta, et al.

  - [[Official Code](https://github.com/M-Nauta/TCDF)]

### 2018

- [RobustSTL: A Robust Seasonal-Trend Decomposition Algorithm for Long Time Series](https://arxiv.org/abs/1812.01767) `AAAI 2019`

  - 05 Dec 2018, Qingsong Wen, et al.

  - [[Code](https://github.com/LeeDoYup/RobustSTL)]

- [Deep learning for time series classification: a review](https://arxiv.org/abs/1809.04356) `DMKD 2019`

  - 12 Sep 2018, Hassan Ismail Fawaz, et al.

  - [[Official Code](https://github.com/hfawaz/dl-4-tsc)]

- [BRITS: Bidirectional Recurrent Imputation for Time Series](https://arxiv.org/abs/1805.10572) `NeurIPS 2018`

  - 27 May 2018, Wei Cao, et al.

  - [[Official Code](https://github.com/caow13/BRITS)]

- [Universal features of price formation in financial markets: perspectives from Deep Learning](https://arxiv.org/abs/1803.06917) `Quantitative Finance 2019`

  - 19 Mar 2018, Justin Sirignano, et al.

- [An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling](https://arxiv.org/abs/1803.01271)

  - 04 Mar 2018, Shaojie Bai, et al.

  - [[Official Code - TCN](https://github.com/locuslab/TCN)]

### 2017

- [Graph Attention Networks](https://arxiv.org/abs/1710.10903) `ICLR 2018`

  - 30 Oct 2017, Petar Veličković, et al.

  - [[Code](https://github.com/PetarV-/GAT)]

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) `NeurIPS 2017`

  - 12 Jun 2017, Ashish Vaswani, et al.

  - [[Code](https://github.com/huggingface/transformers)]

- [Deep Learning for Precipitation Nowcasting: A Benchmark and A New Model](https://arxiv.org/abs/1706.03458) `NeurIPS 2017`

  - 12 Jun 2017, Xingjian Shi, et al.

- [DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks](https://arxiv.org/abs/1704.04110) `IJF 2020`

  - 13 Apr 2017, David Salinas, et al.

  - [[Code](https://github.com/jdb78/pytorch-forecasting)]

- [Modeling Long- and Short-Term Temporal Patterns with Deep Neural Networks](https://arxiv.org/abs/1703.07015) `SIGIR 2018`

  - 21 Mar 2017, Guokun Lai, et al.

  - [[Official Code - LSTNet](https://github.com/laiguokun/LSTNet)]

<!-- PAPERS_END -->

## Blogs

- [Kolmogorov-Arnold Networks (KANs) for Time Series Forecasting](https://www.datasciencewithmarco.com/blog/kolmogorov-arnold-networks-kans-for-time-series-forecasting)

- [The Annotated Transformer](http://nlp.seas.harvard.edu/annotated-transformer/)

- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)

- [Time-Series Forecasting: Deep Learning vs Statistics — Who Wins?](https://towardsdatascience.com/time-series-forecasting-deep-learning-vs-statistics-who-wins-c568389d02df)

## Competitions

- [GoDaddy - Microbusiness Density Forecasting | Kaggle](https://www.kaggle.com/competitions/godaddy-microbusiness-density-forecasting/)

- [JPX Tokyo Stock Exchange Prediction | Kaggle](https://www.kaggle.com/competitions/jpx-tokyo-stock-exchange-prediction)

- [M Forecasting Competitions](https://github.com/Mcompetitions)

- [Ubiquant Market Prediction | Kaggle](https://www.kaggle.com/competitions/ubiquant-market-prediction)

## Courses

- [Learn Time Series | Kaggle](https://www.kaggle.com/learn/time-series)

- [CS25: Transformers United](https://web.stanford.edu/class/cs25/)

## Libraries

- [aeon](https://github.com/aeon-toolkit/aeon)

  - `aeon` is an open-source toolkit for learning from time series.

- [arch](https://github.com/bashtage/arch)

  - Autoregressive Conditional Heteroskedasticity (ARCH) and other tools for financial econometrics, written in Python (with Cython and/or Numba used to improve performance)

- [AutoGP.jl](https://github.com/probsys/AutoGP.jl)

  - A Julia package for learning the covariance structure of Gaussian process time series models.

- [AutoTS](https://github.com/winedarksea/AutoTS)

  - `AutoTS` is a time series package for Python designed for rapidly deploying high-accuracy forecasts at scale.
- [BasicTS](https://github.com/zezhishao/BasicTS/tree/master)

  - `BasicTS` (**Basic** **T**ime **S**eries) is a PyTorch-based benchmark and toolbox for **time series forecasting** (TSF).

- [Beibo](https://github.com/ssantoshp/Beibo)

  - `Beibo` is a Python library that uses several AI prediction models to predict stocks returns over a defined period of time.

- [catch22](https://github.com/DynamicsAndNeuralSystems/catch22)

  - `catch22` is a collection of 22 time-series features coded in C that can be run from Python, R, Matlab, and Julia, licensed under the GNU GPL v3 license (or later). The catch22 features are a high-performing subset of the over 7000 features in hctsa.

- [Cesium](https://cesium-ml.org/)

  - `Cesium` is an end-to-end machine learning platform for time-series, from calculation of features to model-building to predictions.

- [Darts](https://unit8co.github.io/darts/)

  - `Darts` is a Python library for easy manipulation and forecasting of time series.

- [DeepEcho](https://github.com/sdv-dev/DeepEcho)

  - `DeepEcho` is a Synthetic Data Generation Python library for mixed-type, multivariate time series.

- [DeepOD](https://github.com/xuhongzuo/DeepOD)

  - `DeepOD` is an open-source Python framework for deep learning-based anomaly detection on tabular and time-series data.

- [FATS](https://isadoranun.github.io/tsfeat/)

  - `FATS` (Feature Analysis for Time Series) is a Python library for feature extraction from time series data.

- [Featuretools](https://featuretools.alteryx.com/en/stable/index.html)

  - `Featuretools` is a framework to perform automated feature engineering. It excels at transforming temporal and relational datasets into feature matrices for machine learning.

- [Flow Forecast](https://flow-forecast.atlassian.net/wiki/spaces/FF/overview)

  - `Flow Forecast` is a deep learning PyTorch library for time series forecasting, classification, and anomaly detection.

- [functime](https://github.com/functime-org/functime)

  - `functime` is a powerful Python library for production-ready global forecasting and time-series feature extraction on large panel datasets.

- [GluonTS](https://ts.gluon.ai/stable/)

  - `GluonTS` is a Python package for probabilistic time series modeling, focusing on deep learning based models.

- [Greykite](https://linkedin.github.io/greykite/)

  - The `Greykite` library provides flexible, intuitive and fast forecasts through its flagship algorithm, Silverkite.

- [HyperTS](https://github.com/DataCanvasIO/HyperTS)

  - A Full-Pipeline Automated Time Series (AutoTS) Analysis Toolkit.

- [ImputeGAP](https://github.com/eXascaleInfolab/ImputeGAP)

  - `ImputeGAP` is a comprehensive Python library for imputation of missing values in time series data.

- [Kats](https://facebookresearch.github.io/Kats/)

  - `Kats` is a toolkit to analyze time series data, a lightweight, easy-to-use, and generalizable framework to perform time series analysis.

- [Luminaire](https://github.com/zillow/luminaire)

  - `Luminaire` is a python package that provides ML-driven solutions for monitoring time series data.

- [MAPIE](https://github.com/scikit-learn-contrib/MAPIE)

  - A scikit-learn-compatible module for estimating prediction intervals.

- [Merlion](https://github.com/salesforce/Merlion)

  - `Merlion` is a Python library for time series intelligence. It provides an end-to-end machine learning framework that includes loading and transforming data, building and training models, post-processing model outputs, and evaluating model performance.

- [mlforecast](https://github.com/Nixtla/mlforecast)

  - `mlforecast` is a framework to perform time series forecasting using machine learning models, with the option to scale to massive amounts of data using remote clusters.

- [MM-TSFlib](https://github.com/AdityaLab/MM-TSFlib)

  - `MM-TSFlib` is an open-source library for multimodal time-series forecasting based on [Time-MMD](https://github.com/AdityaLab/Time-MMD/) dataset.

- [NeuralForecast](https://github.com/Nixtla/neuralforecast)

  - `NeuralForecast` is a Python library for time series forecasting with deep learning models.

- [NeuralProphet](https://github.com/ourownstory/neural_prophet)

  - `NeuralProphet` is an easy to learn framework for interpretable time series forecasting. NeuralProphet is built on PyTorch and combines Neural Network and traditional time-series algorithms, inspired by [Facebook Prophet](https://github.com/facebook/prophet) and [AR-Net](https://github.com/ourownstory/AR-Net).

- [Nolds](https://pypi.org/project/nolds/)

  - `Nolds` is a small numpy-based library that provides an implementation and a learning resource for nonlinear measures for dynamical systems based on one-dimensional time series.

- [Orbit](https://github.com/uber/orbit)

  - `Orbit` is a Python package for Bayesian time series forecasting and inference.

- [PaddleTS](https://github.com/PaddlePaddle/PaddleTS)

  - PaddlePaddle-based Time Series Modeling in Python.

- [Pandas TA](https://pypi.org/project/pandas-ta/)

  - Pandas Technical Analysis (`Pandas TA`) is an easy to use library that leverages the Pandas package with more than 130 Indicators and Utility functions and more than 60 TA Lib Candlestick Patterns.

- [pmdarima](https://github.com/alkaline-ml/pmdarima)

  - A statistical library designed to fill the void in Python's time series analysis capabilities, including the equivalent of R's auto.arima function.

- [Prophet](https://facebook.github.io/prophet/)

  - `Prophet` is a forecasting procedure implemented in R and Python. It is fast and provides completely automated forecasts that can be tuned by hand by data scientists and analysts.

- [Puncc](https://github.com/deel-ai/puncc)

  - `Puncc` is a python library for predictive uncertainty quantification using conformal prediction.

- [PyBATS](https://github.com/lavinei/pybats)

  - `PyBATS` is a package for Bayesian time series modeling and forecasting.

- [PyDaddy](https://github.com/tee-lab/PyDaddy)

  - A Python package to discover stochastic differential equations from time series data.

- [PyDMD: Python Dynamic Mode Decomposition](https://github.com/mathLab/PyDMD)

  - `PyDMD` is a Python package that uses Dynamic Mode Decomposition for a data-driven model simplification based on spatiotemporal coherent structures.

- [pyFTS](https://github.com/PYFTS/pyFTS)

  - An open source library for Fuzzy Time Series in Python.

- [PyPOTS](https://github.com/WenjieDu/PyPOTS)

  - A Python Toolbox for Data Mining on Partially-Observed Time Series.

- [Python Outlier Detection (PyOD)](https://github.com/yzhao062/pyod)

  - `PyOD` is a comprehensive and scalable Python library for outlier detection (anomaly detection)

- [PyTorch Forecasting](https://pytorch-forecasting.readthedocs.io/en/stable/)

  - `PyTorch Forecasting` is a PyTorch-based package for forecasting time series with state-of-the-art network architectures.

- [PyTorchTS](https://github.com/zalandoresearch/pytorch-ts)

  - `PyTorchTS` is a [PyTorch](https://github.com/pytorch/pytorch) Probabilistic Time Series forecasting framework which provides state of the art PyTorch time series models by utilizing [GluonTS](https://github.com/awslabs/gluon-ts) as its back-end API and for loading, transforming and back-testing time series data sets.

- [pytrendseries](https://github.com/rafa-rod/pytrendseries)

  - `pytrendseries` is a Python library for detection of trends in time series like: stock prices, monthly sales, daily temperature of a city and so on.

- [pyts](https://pyts.readthedocs.io/en/stable/)

  - `pyts` is a Python package dedicated to time series classification.

- [Qlib](https://github.com/microsoft/qlib)

  - `Qlib` is an AI-oriented quantitative investment platform, which aims to realize the potential, empower the research, and create the value of AI technologies in quantitative investment.

- [RQAlpha](https://github.com/ricequant/rqalpha)

  - A extendable, replaceable Python algorithmic backtest & trading framework supporting multiple securities.

- [Scalecast](https://github.com/mikekeith52/scalecast)

  - The pratictioner's forecasting library. Including automated model selection, model optimization, pipelines, visualization, and reporting.

- [sequitur](https://github.com/shobrook/sequitur)

  - `sequitur` is a library that lets you create and train an autoencoder for sequential data in just two lines of code.

- [skforecast](https://github.com/JoaquinAmatRodrigo/skforecast/)

  - `Skforecast` is a Python library that eases using scikit-learn regressors as single and multi-step forecasters. It also works with any regressor compatible with the scikit-learn API (LightGBM, XGBoost, CatBoost, ...).

- [sktime](https://www.sktime.net/)

  - `sktime` is a library for time series analysis in Python. It provides a unified interface for multiple time series learning tasks.

- [StatsForecast](https://github.com/Nixtla/statsforecast)

  - `StatsForecast` offers a collection of popular univariate time series forecasting models optimized for high performance and scalability.

- [stumpy](https://github.com/TDAmeritrade/stumpy)

  - `STUMPY` is a powerful and scalable Python library for modern time series analysis.

- [tempdisagg](https://pypi.org/project/tempdisagg/)

  - `tempdisagg` is a production-ready Python library for temporal disaggregation of time series — transforming low-frequency data into high-frequency estimates while preserving consistency.

- [TFTS](https://github.com/LongxingTan/Time-series-prediction)

  - `TFTS` (TensorFlow Time Series) is an easy-to-use python package for time series, supporting the classical and SOTA deep learning methods in TensorFlow or Keras.

- [tft-torch](https://github.com/PlaytikaOSS/tft-torch)

  - `tft-torch` is a Python library that implements ["Temporal Fusion Transformers for Interpretable Multi-horizon Time Series Forecasting"](https://arxiv.org/abs/1912.09363) using pytorch framework.

- [TimeEval](https://github.com/HPI-Information-Systems/TimeEval)

  - `TimeEval` is an evaluation tool for time series anomaly detection algorithms.

- [Time Interpret (tint)](https://github.com/josephenguehard/time_interpret)

  - This library expands the [Captum library](https://captum.ai/) with a specific focus on time-series.

- [TimeNet](https://github.com/OpenTSLM/TimeNet)

  - `TimeNet` is an open-source data standard and infrastructure that converts heterogeneous time series datasets into one unified format, so they can be mixed for training temporal foundation models across tasks ([paper](https://arxiv.org/abs/2610.04407)).

- [Time Series Library (TSlib)](https://github.com/thuml/Time-Series-Library)

  - `TSlib` is an open-source library for deep learning researchers, especially deep time series analysis.

- [TODS](https://github.com/datamllab/tods)

  - `TODS` is a full-stack automated machine learning system for outlier detection on multivariate time-series data.

- [transdim](https://github.com/xinychen/transdim)

  - Machine learning for transportation data imputation and prediction.

- [tsai](https://github.com/timeseriesAI/tsai)

  - `tsai` is an open-source deep learning package built on top of Pytorch & fastai focused on state-of-the-art techniques for time series tasks like classification, regression, forecasting, imputation...

- [tsam](https://github.com/FZJ-IEK3-VSA/tsam)

  - `tsam` is a python package which uses different machine learning algorithms for the aggregation of time series.

- [tsaug](https://github.com/arundo/tsaug)

  - `tsaug` is a Python package for time series augmentation.

- [TSDB](https://github.com/WenjieDu/TSDB)

  - A Python Toolbox to Ease Loading Open-Source Time-Series Datasets.

- [tsfeatures](https://github.com/Nixtla/tsfeatures)

  - Calculates various features from time series data. Python implementation of the R package [*tsfeatures*](https://github.com/robjhyndman/tsfeatures).

- [TSFEL](https://github.com/fraunhoferportugal/tsfel)

  - Time Series Feature Extraction Library (TSFEL for short) is a Python package for feature extraction on time series data.

- [tsfresh](https://github.com/blue-yonder/tsfresh)

  - `tsfresh` provides systematic time-series feature extraction by combining established algorithms from statistics, time-series analysis, signal processing, and nonlinear dynamics with a robust feature selection algorithm.

- [tslearn](https://github.com/tslearn-team/tslearn)

  -  `tslearn` is a Python package that provides machine learning tools for the analysis of time series.

- [tspiral](https://github.com/cerlymarco/tspiral)

  - A python package for time series forecasting with scikit-learn estimators.

## Datasets

Public data, in alphabetical order within each group. Each number comes from the paper, the repository or the dataset card, as of December 2026. For code that loads many of these datasets, see [Libraries](#Libraries).

### Pretraining corpora

Large collections released to pretrain foundation models.

- [Chronos datasets](https://huggingface.co/datasets/autogluon/chronos_datasets)

  - `Chronos datasets` are the datasets used to train and evaluate the Chronos models, in one format. [Paper](https://arxiv.org/abs/2403.07815)

- [GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)

  - `GiftEvalPretrain` has 71 univariate and 17 multivariate datasets with 4.5 million series and 230 billion points, and does not overlap with the GIFT-Eval test data. [Paper](https://arxiv.org/abs/2410.10393)

- [LOTSA](https://huggingface.co/datasets/Salesforce/lotsa_data)

  - `LOTSA` is the Large-scale Open Time Series Archive, with more than 27 billion observations in nine domains, collected to pretrain Moirai. [Paper](https://arxiv.org/abs/2402.02592)

- [Time Series Pile](https://huggingface.co/datasets/AutonLab/Timeseries-PILE)

  - `Time Series Pile` gathers 13 million series with 1.23 billion timestamps in 13 domains from public archives, and was used to pretrain MOMENT. [Paper](https://arxiv.org/abs/2402.03885)

- [Time-300B](https://huggingface.co/datasets/Maple728/Time-300B)

  - `Time-300B` has more than 300 billion time points in nine domains, and was used to pretrain Time-MoE. [Paper](https://arxiv.org/abs/2409.16040)

- [UTSD](https://huggingface.co/datasets/thuml/UTSD)

  - `UTSD` is the Unified Time Series Dataset, with up to 1 billion time points in seven domains, released in four volumes, and was used to pretrain Timer. [Paper](https://arxiv.org/abs/2402.02368)

### Forecasting datasets

- [ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)

  - `ElectricityLoadDiagrams20112014` records the electricity use of 370 clients every 15 minutes from 2011 to 2014, and is the source of the Electricity dataset in long-term forecasting benchmarks.

- [ETDataset](https://github.com/zhouhaoyi/ETDataset)

  - `ETDataset` (ETT) has two years of load and oil temperature readings from two electricity transformers in China, at 15-minute and hourly steps.

- [LargeST](https://github.com/liuxu77/LargeST)

  - `LargeST` has traffic flow from 8,600 sensors in California from 2017 to 2021, with metadata for every sensor. [Paper](https://arxiv.org/abs/2306.08259)

- [Monash Time Series Forecasting Repository](https://forecastingdata.org/)

  - `Monash Time Series Forecasting Repository` has 30 datasets from varied domains, or 58 counting the versions with different frequencies and missing values, and the results of baseline methods on them. [Paper](https://arxiv.org/abs/2105.06643)

- [Open Source Asset Pricing](https://www.openassetpricing.com/)

  - `Open Source Asset Pricing` provides test asset returns and signals replicated from the academic asset pricing literature.

- [Subseasonal Climate Forecasting](https://www.microsoft.com/en-us/research/project/subseasonal-climate-forecasting/)

  - `Subseasonal Climate Forecasting` is a Microsoft Research project on forecasting temperature and precipitation two to six weeks ahead, with the SubseasonalRodeo and SubseasonalClimateUSA datasets.

- [Time-MMD](https://github.com/AdityaLab/Time-MMD)

  - `Time-MMD` pairs numerical series with text from reports and web search in nine domains. [Paper](https://arxiv.org/abs/2406.08627)

- [TSLib datasets](https://huggingface.co/datasets/thuml/Time-Series-Library)

  - `TSLib datasets` are the datasets of Time-Series-Library in one place: ETT, Electricity, Traffic, Weather, Exchange, ILI and M4 for forecasting, and the sets it uses for classification and anomaly detection.

### Classification, anomaly detection and irregular data

- [ADBenchmarks](https://github.com/mala-lab/ADBenchmarks-anomaly-detection-datasets)

  - `ADBenchmarks` (formerly ADRepository) collects real-world datasets used for anomaly detection in the literature, with a section on time series.

- [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/)

  - `PhysioNet Challenge 2012` has records of 12,000 stays in intensive care, with up to 42 variables recorded at regular or irregular intervals during the first 48 hours.

- [UCR Time Series Classification Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/)

  - `UCR Time Series Classification Archive` has 128 univariate classification datasets.

- [UEA & UCR Time Series Classification Repository](https://www.timeseriesclassification.com/)

  - `UEA & UCR Time Series Classification Repository` hosts the 128 univariate UCR datasets, the 30 multivariate UEA datasets and a regression archive, with reference results.

## Books

- [Forecasting: Principles and Practice (3rd ed)](https://otexts.com/fpp3/)

  - *Rob J Hyndman and George Athanasopoulos, 2021*

  - This textbook is intended to provide a comprehensive introduction to forecasting methods and to present enough information about each method for readers to be able to use them sensibly.

## Repositories

- [awesome-time-series](https://github.com/cuge1995/awesome-time-series)

  - List of state of the art papers, code, and other resources focus on time series forecasting.

- [awesome_time_series_in_python](https://github.com/MaxBenChrist/awesome_time_series_in_python)

  - This curated list contains python packages for time series analysis.

- [DL4Stock](https://github.com/jwwthu/DL4Stock)

  - This is the repository for the collection of deep learning in stock market prediction.

- [pytorch-transformer-ts](https://github.com/kashif/pytorch-transformer-ts)

  - Repository of Transformer based PyTorch Time Series Models.

- [Transfer learning for Time Series Forecasting](https://github.com/Nixtla/transfer-learning-time-series)

  - Transfer Learning for Time Series Forecasting.

- [Transformers for Time Series](https://github.com/maxjcohen/transformer)

  - Implementation of Transformer model (originally from [Attention is All You Need](https://arxiv.org/abs/1706.03762)) applied to Time Series (Powered by [PyTorch](https://pytorch.org/)).

## Tutorials

- [Deep Learning and Machine Learning for Stock Predictions](https://github.com/LastAncientOne/Deep-Learning-Machine-Learning-Stock)

  - This is for learning, studying, researching, and analyzing stock in deep learning (DL) and machine learning (ML).

- [Feature Engineering for Time Series Forecasting](https://github.com/trainindata/feature-engineering-for-time-series-forecasting)

  - Create lag, window and seasonal features, perform imputation, variable encoding, extract features from datetime, remove outliers, and more.

- [Stock-Prediction-Models](https://github.com/huseinzol05/Stock-Prediction-Models)

  - Gathers machine learning and deep learning models for Stock forecasting, included trading bots and simulations.

- [time-series-forecasting-with-python](https://github.com/jiwidi/time-series-forecasting-with-python)

  - A use-case focused tutorial for time series forecasting with python.

## Contributing

Suggestions and corrections are welcome. Open an issue with the "Suggest a paper" or "Suggest a resource" form, or send a pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) for the scope and the entry format.

## License

The list is licensed under [CC BY 4.0](LICENSE): you may share and adapt it as long as you give credit and link back to this repository. The code in `scripts/` and `tests/` is licensed under the [MIT License](LICENSE-CODE).

## ⭐ Star History

<a href="https://star-history.dera.page/#DaoSword/Time-Series-Forecasting-and-Deep-Learning&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://star-history.dera.page/svg?repos=DaoSword/Time-Series-Forecasting-and-Deep-Learning&type=Date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://star-history.dera.page/svg?repos=DaoSword/Time-Series-Forecasting-and-Deep-Learning&type=Date" />
    <img alt="Star History Chart" src="https://star-history.dera.page/svg?repos=DaoSword/Time-Series-Forecasting-and-Deep-Learning&type=Date" />
  </picture>
</a>
