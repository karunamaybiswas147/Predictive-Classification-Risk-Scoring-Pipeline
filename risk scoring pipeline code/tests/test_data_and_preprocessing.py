"""Unit tests for data generation, schema validation, splitting, and preprocessing."""

from __future__ import annotations

import numpy as np

from risk_pipeline.config import PipelineConfig
from risk_pipeline.data import generate_imbalanced_risk_dataset, load_and_split, validate_dataset
from risk_pipeline.features import build_preprocessor


def test_synthetic_dataset_imbalance_and_schema() -> None:
    df = generate_imbalanced_risk_dataset(
        n_samples=1000,
        minority_ratio=0.10,
        anomaly_ratio=0.05,
        missing_rate=0.03,
        random_state=42,
    )
    summary = validate_dataset(df, target_column="is_high_risk")
    assert summary.n_rows == 1000
    assert summary.n_features == 10
    assert 0.06 <= summary.positive_rate <= 0.14
    assert len(summary.missing_counts) > 0


def test_load_and_split_preserves_stratification() -> None:
    cfg = PipelineConfig()
    loaded = load_and_split(cfg)

    train_rate = float(loaded.y_train.mean())
    test_rate = float(loaded.y_test.mean())
    assert abs(train_rate - test_rate) < 0.015
    assert len(loaded.X_train) + len(loaded.X_test) == loaded.summary.n_rows


def test_preprocessor_handles_missing_and_unseen_categories() -> None:
    df = generate_imbalanced_risk_dataset(n_samples=300, missing_rate=0.05, random_state=7)
    summary = validate_dataset(df, "is_high_risk")
    X = df.drop(columns=["is_high_risk"])

    prep = build_preprocessor(summary.numeric_columns, summary.categorical_columns, scaler_type="standard")
    X_train_t = prep.fit_transform(X.iloc[:200])
    assert not np.isnan(X_train_t).any()

    # Introduce unseen category and missing value at inference time
    X_unseen = X.iloc[200:].copy()
    X_unseen.iloc[0, X_unseen.columns.get_loc("employment_status")] = "contractor_unseen"
    X_unseen.iloc[1, X_unseen.columns.get_loc("annual_income")] = np.nan

    X_test_t = prep.transform(X_unseen)
    assert X_test_t.shape[1] == X_train_t.shape[1]
    assert not np.isnan(X_test_t).any()
