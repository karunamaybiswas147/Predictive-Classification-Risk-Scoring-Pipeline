# Predictive Classification & Risk Scoring Pipeline

An end-to-end supervised machine learning and density-based anomaly detection pipeline built with **Python, Scikit-learn, Pandas, and NumPy**, verified with **Playwright** browser tests.

## Key Features
- **Supervised & Unsupervised Modeling**: Benchmarks Logistic Regression and Decision Trees (with and without inductive DBSCAN anomaly features).
- **Leakage-Free Preprocessing & Validation**: Stratified train/holdout split, `ColumnTransformer` (imputation, one-hot encoding, `StandardScaler`/`RobustScaler`), and `StratifiedKFold` + `GridSearchCV`.
- **Inductive DBSCAN Transformer**: Wraps `DBSCAN` core samples with nearest-neighbor $\varepsilon$-distance scoring so anomaly flags work cleanly inside cross-validation and real-time inference.
- **Imbalanced Dataset Evaluation**: Optimizes decision thresholds via out-of-fold Precision-Recall trade-offs and evaluates F1-score, AUC-ROC, PR-AUC, and confusion matrices.
- **Interactive HTML Dashboard & Playwright Skill**: Generates diagnostic Matplotlib charts plus an interactive offline HTML5 dashboard verified with headless Chromium via `.agents/skills/playwright`.

## Quick Start

```powershell
# Run full setup, training, inference sample, Playwright verification, and pytest suite
.\setup_and_run.ps1
```

Or run individual CLI commands inside `.venv`:

```powershell
.\.venv\Scripts\python.exe -m risk_pipeline.cli train --config configs/pipeline_config.yaml
.\.venv\Scripts\python.exe -m risk_pipeline.cli score --bundle artifacts/models/champion_bundle.joblib --input-csv data/sample_inference.csv
.\.venv\Scripts\python.exe .agents\skills\playwright\scripts\verify_report.py --artifacts-dir artifacts
.\.venv\Scripts\python.exe -m pytest -v
```
