# OELP Financial Sentiment Forecasting

Entity-Aware Probabilistic Representations for Leakage-Safe Financial Forecasting in Indian Equity Markets

Author: Parv Patel & Dev Mittal
Advisor: Dr. Abhinandan S P

This repository contains a complete end-to-end financial NLP and forecasting pipeline for entity-aware sentiment analysis, temporal sentiment aggregation, and leakage-safe stock return forecasting on Indian equity markets.

The project combines transformer-based aspect-aware sentiment modeling with downstream market prediction under strict chronological evaluation protocols.

---

## Key Features

- Entity-aware DeBERTa-v3 sentiment classification
- Aspect-Based Sentiment Analysis (ABSA)
- Probabilistic sentiment feature extraction
- Temporal sentiment aggregation
- Leakage-safe forecasting experiments
- Bootstrap statistical significance testing
- Multi-horizon stock return forecasting

---

## Architecture Overview

```text
Raw Financial Headlines
        |
        v
Entity Extraction + Flattening
        |
        v
[TARGET]-Aware Preprocessing
        |
        v
Entity-Aware DeBERTa-v3 Encoder
        |
        +------------------------------+
        |                              |
        v                              v
CLS Pooling                   Entity Mean Pooling
        |                              |
        +--------------+---------------+
                       |
                       v
               Projection Head
                       |
                       v
          Probabilistic Sentiment Features
                       |
                       v
          Temporal Aggregation Pipeline
                       |
                       v
      Forecasting Models (ML + DL)
                       |
                       v
     Bootstrap Statistical Evaluation
```

---

## Core Methodology

### Entity-Aware Sentiment Modeling

Each financial headline is converted into entity-specific training samples.

Example:

```text
[TARGET] HDFC [/TARGET] reports strong quarterly earnings
```

This preserves target-specific sentiment information in multi-entity headlines.

---

### Temporal Aggregation

Single financial headlines are noisy.

The repository constructs causally shifted rolling sentiment features to capture persistent sentiment regimes.

Rolling sentiment mean:

```math
\bar{s}^{(k)}_{e,t} = \frac{1}{k} \sum_{j=1}^{k} s_{e,t-j}
```

---

### Leakage-Safe Forecasting

The repository explicitly prevents:

- temporal leakage
- look-ahead bias
- train-test contamination
- future-aware rolling windows
- PCA leakage

Chronological splits:

```text
Train: <= 2023-12-31
Validation: 2024
Test: > 2024-12-31
```

---

## Forecasting Models

| Model | Type |
|---|---|
| Ridge Regression | Linear |
| Logistic Regression | Linear |
| Random Forest | Tree Ensemble |
| XGBoost | Gradient Boosting |
| LightGBM | Gradient Boosting |
| PyTorch MLP | Neural Network |

---

## Installation

### Clone Repository

```bash
git clone https://github.com/<username>/OELP_Financial_Sentiment_Forecasting.git

cd OELP_Financial_Sentiment_Forecasting
```

### Create Environment

```bash
python -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Training

### Train DeBERTa-v3

```bash
python scripts/train_deberta.py
```

### Run Forecasting Experiments

```bash
python scripts/run_forecast_experiments.py
```

### Run Bootstrap Significance Testing

```bash
python scripts/run_significance_tests.py
```

---

## Experimental Results

### Sentiment Classification

| Metric | Value |
|---|---|
| Accuracy | 92.51% |
| Macro F1 | 92.43% |
| Test Instances | 25,757 |

### Forecasting Results

| Configuration | Model | Horizon | ROC-AUC |
|---|---|---|---|
| Full | LightGBM | H5 | 0.5195 |
| Full | XGBoost | H2 | 0.5186 |
| Temporal | XGBoost | H1 | 0.5180 |

---

## Repository Structure

```text
OELP_Regression/
│
├── configs/
├── models/
├── forecasting/
├── sentiment/
├── scripts/
├── outputs/
├── plots/
├── logs/
├── requirements.txt
└── README.md
```

---

## Statistical Evaluation

The repository uses:

- bootstrap confidence intervals
- ROC-AUC significance testing
- Pearson correlation testing
- Bonferroni correction
- leakage-safe evaluation protocols

Bootstrap resampling:

```text
B = 2000
```

---

## Research Contributions

This repository contributes:

1. Leakage-safe financial forecasting pipeline
2. Entity-aware probabilistic sentiment modeling
3. Temporal aggregation framework
4. Forecasting-grade financial panel construction
5. Statistical significance benchmarking
6. Correlation-structure-based leakage diagnostics

---

## Citation

```bibtex
@misc{oelp_financial_forecasting,
  title={Entity-Aware Probabilistic Representations for Leakage-Safe Financial Forecasting in Indian Equity Markets},
  author={Parv Patel and Dev Mittal and Abhinandan S P},
  year={2026},
  note={OELP Research Project, IIT Palakkad}
}
```

---

## License

MIT License

---

## Acknowledgements

This work was conducted as part of the OELP research program at IIT Palakkad.
