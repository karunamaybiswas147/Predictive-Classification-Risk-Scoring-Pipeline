"""Dataset loading and stratified train/holdout-test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from risk_pipeline.config import PipelineConfig
from risk_pipeline.data.generator import generate_imbalanced_risk_dataset
from risk_pipeline.data.validator import DatasetSummary, validate_dataset


@dataclass
class LoadedDataset:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    summary: DatasetSummary


def load_and_split(config: PipelineConfig) -> LoadedDataset:
    """Load configured dataset, validate schema, and create stratified holdout split."""
    ds_cfg = config.dataset

    if ds_cfg.source == "synthetic_credit_risk":
        df = generate_imbalanced_risk_dataset(
            n_samples=ds_cfg.n_samples,
            minority_ratio=ds_cfg.minority_ratio,
            anomaly_ratio=ds_cfg.anomaly_ratio,
            missing_rate=ds_cfg.missing_rate,
            target_column=ds_cfg.target_column,
            random_state=config.project.random_state,
        )
    elif ds_cfg.source == "csv":
        csv_path = Path(ds_cfg.csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV dataset not found: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        raise ValueError(f"Unsupported dataset source: {ds_cfg.source}")

    summary = validate_dataset(df, ds_cfg.target_column)
    X = df.drop(columns=[ds_cfg.target_column])
    y = df[ds_cfg.target_column].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.split.test_size,
        stratify=y,
        random_state=config.project.random_state,
    )

    return LoadedDataset(
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        summary=summary,
    )
