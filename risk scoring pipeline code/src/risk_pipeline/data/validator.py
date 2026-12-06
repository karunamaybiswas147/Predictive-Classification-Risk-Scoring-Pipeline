"""Schema and data quality validation for tabular risk datasets."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DatasetSummary:
    n_rows: int
    n_features: int
    target_column: str
    positive_count: int
    negative_count: int
    positive_rate: float
    imbalance_ratio: float
    numeric_columns: list[str]
    categorical_columns: list[str]
    missing_counts: dict[str, int]


def validate_dataset(df: pd.DataFrame, target_column: str) -> DatasetSummary:
    """Validate tabular schema, binary target integrity, and compute EDA summary."""
    if df.empty:
        raise ValueError("Input dataset is empty.")
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in columns: {list(df.columns)}")
    if df[target_column].isna().any():
        raise ValueError(f"Target column '{target_column}' contains missing values.")

    unique_targets = set(df[target_column].unique().tolist())
    if not unique_targets.issubset({0, 1}) or len(unique_targets) < 2:
        raise ValueError(
            f"Target column '{target_column}' must contain binary values {{0, 1}}, got {sorted(unique_targets)}"
        )

    feature_df = df.drop(columns=[target_column])
    if feature_df.shape[1] == 0:
        raise ValueError("Dataset must contain at least one feature column.")

    all_null_cols = [col for col in feature_df.columns if feature_df[col].isna().all()]
    if all_null_cols:
        raise ValueError(f"All-null feature columns are not allowed: {all_null_cols}")

    numeric_columns = feature_df.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [c for c in feature_df.columns if c not in numeric_columns]

    positive_count = int((df[target_column] == 1).sum())
    negative_count = int((df[target_column] == 0).sum())
    if positive_count < 5 or negative_count < 5:
        raise ValueError(
            f"Insufficient samples per class for stratified CV (pos={positive_count}, neg={negative_count})."
        )

    positive_rate = float(positive_count / len(df))
    imbalance_ratio = float(negative_count / positive_count)
    missing_counts = {col: int(cnt) for col, cnt in feature_df.isna().sum().items() if cnt > 0}

    return DatasetSummary(
        n_rows=int(len(df)),
        n_features=int(feature_df.shape[1]),
        target_column=target_column,
        positive_count=positive_count,
        negative_count=negative_count,
        positive_rate=positive_rate,
        imbalance_ratio=imbalance_ratio,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        missing_counts=missing_counts,
    )
