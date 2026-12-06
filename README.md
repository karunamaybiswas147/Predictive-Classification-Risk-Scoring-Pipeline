# Predictive Classification & Risk Scoring Pipeline

An end-to-end supervised classification and density-based anomaly detection pipeline for imbalanced credit and transaction risk scoring, built with Python, Scikit-learn, Pandas, and NumPy, with an interactive offline HTML5 dashboard verified by Playwright.

---

## Why This Project Exists

In credit underwriting and fraud monitoring, high-risk events are rare (8.23% of records in this benchmark, an 11.15:1 negative-to-positive ratio). A naive classifier that predicts "low risk" for every record gets 91.8% accuracy while missing 100% of actual defaults. At the same time, purely supervised models can struggle on novel, out-of-distribution profiles that sit far from normal applicant clusters.

This pipeline solves both problems:
1. It pairs supervised classifiers (**Logistic Regression** and **Decision Trees**) with an **Inductive DBSCAN** anomaly transformer so models can use local density signals without data leakage.
2. It uses **Precision-Recall AUC (`pr_auc`)** for model selection and **Out-of-Fold (OOF) threshold tuning** for decision making, rather than relying on accuracy or a hardcoded `0.50` probability cutoff.

---

## End-to-End Pipeline Architecture

```mermaid
flowchart TD
    A["Raw Tabular Data<br/>(3,000 rows, 10 features, 8.23% high-risk, ~2% missing)"] --> B["Stratified 80/20 Split<br/>(2,400 train / 600 holdout)"]
    B --> C["5-Fold StratifiedKFold CV<br/>+ GridSearchCV (scoring = PR-AUC)"]

    subgraph CV["Leakage-Free Pipeline (Fit Inside Each Fold Only)"]
        D["ColumnTransformer<br/>Numeric: Median Impute + StandardScaler<br/>Categorical: Mode Impute + OneHotEncoder"] --> E{"Uses DBSCAN?"}
        E -- "Yes" --> F["InductiveDBSCANTransformer<br/>Appends dbscan_anomaly_flag<br/>and dbscan_norm_distance"]
        E -- "No" --> G["Classifier<br/>(LogisticRegression / DecisionTree)"]
        F --> G
    end

    C --> CV
    CV --> H["OOF Probability Collection<br/>(cross_val_predict across 5 folds)"]
    H --> I["OOF Threshold Sweep (0.05 to 0.95)<br/>Select cutoff maximizing F1"]
    I --> J["Freeze Champion Bundle<br/>(champion_bundle.joblib)"]
    J --> K["Single Holdout Evaluation (600 rows)<br/>ROC-AUC, PR-AUC, F1, Confusion Matrix"]
    J --> L["Batch / CLI Inference Scoring<br/>(risk_score, risk_tier, anomaly flag)"]
    K --> M["Diagnostic Plots + Interactive HTML5 Report<br/>(Verified via Playwright)"]
```

---

## Core Concepts Explained

### 1. Why Accuracy Fails on Imbalanced Data
With 91.77% negative cases and 8.23% positive cases, accuracy rewards ignoring the minority class. Instead, this pipeline evaluates:
- **PR-AUC (`average_precision`)**: Primary selection metric in `GridSearchCV`; focuses directly on the precision/recall trade-off for the rare positive class.
- **ROC-AUC**: Measures ranking quality across all thresholds.
- **F1-Score & Confusion Matrix**: Balances false alarms (false positives) against missed defaults (false negatives) at the chosen operating threshold.
- **Brier Score**: Measures probability calibration quality.

### 2. Inductive DBSCAN Inside Cross-Validation
Standard `sklearn.cluster.DBSCAN` is transductive: it only exposes `fit_predict()` and has no `.transform()` method, so it cannot score unseen validation folds or new inference rows.

`InductiveDBSCANTransformer` (`src/risk_pipeline/features/dbscan_transformer.py`) wraps `DBSCAN` as a Scikit-learn `BaseEstimator` + `TransformerMixin`:

```mermaid
flowchart LR
    subgraph Fit["fit(X_train_scaled)"]
        F1["Run DBSCAN(eps=2.35, min_samples=10)"] --> F2["Extract Core Samples<br/>(db.core_sample_indices_)"]
        F2 --> F3["Build NearestNeighbors(n_neighbors=1)<br/>Index on Core Samples"]
    end

    subgraph Transform["transform(X_unseen_scaled)"]
        T1["Query Nearest Training Core Sample"] --> T2["Compute Euclidean Distance d"]
        T2 --> T3["dbscan_anomaly_flag = (d > eps)<br/>dbscan_norm_distance = d / eps"]
    end

    Fit --> Transform
```

Because core-sample indexing happens strictly inside each `Pipeline` fold, validation and holdout records never leak into cluster formation.

### 3. Out-of-Fold (OOF) Threshold Optimization
When training with `class_weight="balanced"`, predicted probabilities shift upward, making the default `0.50` cutoff overly aggressive (flagging too many low-risk applicants). Tuning the threshold on the holdout set would leak test labels, so the pipeline:
1. Collects out-of-fold probabilities across the 5 training folds via `cross_val_predict`.
2. Sweeps thresholds from `0.05` to `0.95` (91 steps) to find the cutoff that maximizes OOF F1-score.
3. Freezes that threshold into `champion_bundle.joblib` and evaluates it once on the 600-row holdout set.

### 4. Operational Risk Tiering
At inference time (`src/risk_pipeline/inference/scorer.py`), each scored record receives a `risk_probability`, a 0–100 `risk_score`, a binary `predicted_risk` decision, DBSCAN diagnostics, and an operational `risk_tier` (`Low`, `Medium`, `High`, or `Critical`) derived monotonically from the tuned threshold.

---

## Observed Results & Outputs

### Model Benchmark (Holdout Set: 600 Records)
From `configs/pipeline_config.yaml` (`random_state: 42`, `minority_ratio: 0.08`, `anomaly_ratio: 0.04`):

| Model | CV PR-AUC | CV ROC-AUC | Optimal Threshold | Holdout F1 | Precision | Recall | Holdout ROC-AUC | Holdout PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 0.5085 | 0.8686 | 0.73 | 0.5287 | 0.6053 | 0.4694 | 0.8882 | 0.5330 |
| **Logistic Regression + DBSCAN** *(Champion)* | **0.5123** | **0.8693** | **0.69** | **0.5684** | **0.5870** | **0.5510** | **0.8874** | **0.5321** |
| Decision Tree (Baseline) | 0.4133 | 0.7960 | 0.36 | 0.4810 | 0.6333 | 0.3878 | 0.8179 | 0.4434 |
| Decision Tree + DBSCAN | 0.4130 | 0.7843 | 0.87 | 0.5333 | 0.5854 | 0.4898 | 0.8161 | 0.4941 |

Key takeaways from `artifacts/evaluation_summary.json`:
- **Threshold tuning impact**: On the champion model, moving from the default `0.50` cutoff to the OOF-tuned `0.69` cutoff raises Holdout F1 from **0.4142** to **0.5684** and Precision from **0.2917** to **0.5870**, reducing false positives from **85** down to **19** (TN=532, FP=19, FN=22, TP=27).
- **Unsupervised DBSCAN signal**: On the holdout split, rows flagged as DBSCAN anomalies (3.50% of records) have a **66.67%** high-risk rate compared to **6.04%** for inliers (**8.16x risk enrichment**).
- **Top feature drivers**: `num_late_payments` (+0.8944), `loan_amount` (-0.7954), `credit_utilization` (+0.6167), `debt_to_income` (+0.5409), `account_age_months` (-0.4600), and `employment_status_unemployed` (+0.3998).

### Diagnostic Plots

| ROC Curves | Precision-Recall Curves |
| :---: | :---: |
| ![ROC Curves](risk%20scoring%20pipeline%20code/artifacts/plots/roc_curves.png) | ![PR Curves](risk%20scoring%20pipeline%20code/artifacts/plots/pr_curves.png) |

| Threshold Trade-off | DBSCAN k-Distance & Confusion Matrix |
| :---: | :---: |
| ![Threshold Trade-off](risk%20scoring%20pipeline%20code/artifacts/plots/threshold_tradeoff.png) | ![DBSCAN and Confusion Matrix](risk%20scoring%20pipeline%20code/artifacts/plots/dbscan_k_distance_and_confusion.png) |

### Sample CLI Inference Output
Running `risk_pipeline.cli score` on `data/sample_inference.csv` produces `artifacts/cli_scored_sample.csv`:

| annual_income | debt_to_income | credit_utilization | num_late_payments | employment_status | risk_probability | risk_score | predicted_risk | risk_tier | dbscan_anomaly_flag | dbscan_norm_distance |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 95000 | 0.14 | 0.18 | 0 | full_time | 0.0949 | 9.49 | 0 | Low | False | 0.4294 |
| 52000 | 0.48 | 0.62 | 2 | part_time | 0.8296 | 82.96 | 1 | High | False | 0.5265 |
| 38000 | 0.92 | 0.96 | 9 | unemployed | 0.9962 | 99.62 | 1 | Critical | False | 0.3754 |

### Interactive Dashboard (Playwright Screenshots)

Captured from `artifacts/report/risk_pipeline_report.html` (and served at `/` via `risk_pipeline.server`) in headless Chromium using Playwright:

| Dashboard Overview & KPIs | Diagnostics & Scored Records |
| :---: | :---: |
| ![Dashboard Overview](docs/screenshots/dashboard_hero.png) | ![Dashboard Details](docs/screenshots/dashboard_details.png) |

<details>
<summary>View Full-Page Dashboard Screenshot</summary>

![Full Dashboard](docs/screenshots/dashboard_full.png)

</details>

### Test Suite Output
```text
============================= test session starts =============================
10 passed in 23.64s
```
Covers data generation & stratification, preprocessing with missing/unseen categories, Inductive DBSCAN pipeline cloning & outlier flagging, risk tiering, end-to-end training/artifact generation, and Playwright Chromium verification of `artifacts/report/risk_pipeline_report.html`.

---

## Project Structure

```text
risk scoring pipeline code/
├── configs/
│   └── pipeline_config.yaml          # Dataset, split, DBSCAN, CV, and threshold settings
├── data/
│   └── sample_inference.csv          # Sample records for CLI batch scoring
├── src/risk_pipeline/
│   ├── cli.py                        # CLI entrypoints: `train` and `score`
│   ├── config.py                     # YAML configuration loader and dataclasses
│   ├── data/
│   │   ├── generator.py              # Synthetic imbalanced credit/fraud dataset generator
│   │   ├── loader.py                 # Stratified train/holdout loader (synthetic or CSV)
│   │   └── validator.py              # Schema and target validation
│   ├── features/
│   │   ├── preprocessor.py           # ColumnTransformer (imputation, scaling, OHE)
│   │   └── dbscan_transformer.py     # InductiveDBSCANTransformer
│   ├── models/
│   │   ├── dbscan_analyzer.py        # k-distance & anomaly enrichment diagnostics
│   │   └── trainer.py                # GridSearchCV, StratifiedKFold, OOF threshold tuning
│   ├── evaluation/
│   │   ├── metrics.py                # Holdout metrics, confusion matrix, feature drivers
│   │   └── plots.py                  # ROC, PR, threshold tradeoff, and k-distance plots
│   ├── inference/
│   │   └── scorer.py                 # Bundle serialization and batch scoring
│   └── reporting/
│       └── html_dashboard.py         # Self-contained offline HTML5 report generator
├── tests/                            # Unit, integration, and Playwright E2E tests (10 tests)
├── artifacts/                        # Saved model bundle, plots, evaluation JSON, HTML report
├── pyproject.toml
├── requirements.txt
└── setup_and_run.ps1                 # One-shot Windows setup, train, score, and test script
```

---

## Quick Start

From inside `risk scoring pipeline code/`:

### Option 1: One-Shot Setup, Train, Score & Test (Windows PowerShell)
```powershell
.\setup_and_run.ps1
```

### Option 2: Manual CLI Commands
```powershell
# Train & evaluate all 4 candidate models
.\.venv\Scripts\python.exe -m risk_pipeline.cli train --config configs/pipeline_config.yaml

# Score new records with the saved champion bundle
.\.venv\Scripts\python.exe -m risk_pipeline.cli score `
  --bundle artifacts/models/champion_bundle.joblib `
  --input-csv data/sample_inference.csv `
  --output-csv artifacts/cli_scored_sample.csv

# Run unit, integration, and Playwright E2E tests
.\.venv\Scripts\python.exe -m pytest -v
```
