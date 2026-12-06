"""Configuration schemas and YAML loader for the risk scoring pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    name: str = "Predictive Classification & Risk Scoring Pipeline"
    random_state: int = 42
    artifacts_dir: Path = Path("artifacts")


@dataclass(frozen=True)
class DatasetConfig:
    source: Literal["synthetic_credit_risk", "csv"] = "synthetic_credit_risk"
    csv_path: str = ""
    target_column: str = "is_high_risk"
    n_samples: int = 3000
    minority_ratio: float = 0.08
    anomaly_ratio: float = 0.04
    missing_rate: float = 0.02


@dataclass(frozen=True)
class SplitConfig:
    test_size: float = 0.20


@dataclass(frozen=True)
class PreprocessingConfig:
    scaler: Literal["standard", "robust"] = "standard"


@dataclass(frozen=True)
class DBSCANConfig:
    eps: float = 2.35
    min_samples: int = 10
    eps_candidates: list[float] = field(default_factory=lambda: [1.8, 2.1, 2.35, 2.7, 3.1])
    min_samples_candidates: list[int] = field(default_factory=lambda: [6, 10, 14])


@dataclass(frozen=True)
class TrainingConfig:
    cv_folds: int = 5
    primary_metric: Literal["f1", "roc_auc", "pr_auc"] = "f1"
    n_jobs: int = -1


@dataclass(frozen=True)
class EvaluationConfig:
    threshold_min: float = 0.05
    threshold_max: float = 0.95
    threshold_steps: int = 91


@dataclass(frozen=True)
class PipelineConfig:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    dbscan: DBSCANConfig = field(default_factory=DBSCANConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def load_config(config_path: Path | str) -> PipelineConfig:
    """Load and validate pipeline configuration from a YAML file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    proj_raw = raw.get("project", {})
    ds_raw = raw.get("dataset", {})
    split_raw = raw.get("split", {})
    prep_raw = raw.get("preprocessing", {})
    db_raw = raw.get("dbscan", {})
    train_raw = raw.get("training", {})
    eval_raw = raw.get("evaluation", {})

    cfg = PipelineConfig(
        project=ProjectConfig(
            name=proj_raw.get("name", ProjectConfig.name),
            random_state=int(proj_raw.get("random_state", ProjectConfig.random_state)),
            artifacts_dir=Path(proj_raw.get("artifacts_dir", "artifacts")),
        ),
        dataset=DatasetConfig(
            source=ds_raw.get("source", DatasetConfig.source),
            csv_path=str(ds_raw.get("csv_path", "")),
            target_column=str(ds_raw.get("target_column", DatasetConfig.target_column)),
            n_samples=int(ds_raw.get("n_samples", DatasetConfig.n_samples)),
            minority_ratio=float(ds_raw.get("minority_ratio", DatasetConfig.minority_ratio)),
            anomaly_ratio=float(ds_raw.get("anomaly_ratio", DatasetConfig.anomaly_ratio)),
            missing_rate=float(ds_raw.get("missing_rate", DatasetConfig.missing_rate)),
        ),
        split=SplitConfig(
            test_size=float(split_raw.get("test_size", SplitConfig.test_size)),
        ),
        preprocessing=PreprocessingConfig(
            scaler=prep_raw.get("scaler", PreprocessingConfig.scaler),
        ),
        dbscan=DBSCANConfig(
            eps=float(db_raw.get("eps", DBSCANConfig.eps)),
            min_samples=int(db_raw.get("min_samples", DBSCANConfig.min_samples)),
            eps_candidates=[float(x) for x in db_raw.get("eps_candidates", [1.8, 2.1, 2.35, 2.7, 3.1])],
            min_samples_candidates=[int(x) for x in db_raw.get("min_samples_candidates", [6, 10, 14])],
        ),
        training=TrainingConfig(
            cv_folds=int(train_raw.get("cv_folds", TrainingConfig.cv_folds)),
            primary_metric=train_raw.get("primary_metric", TrainingConfig.primary_metric),
            n_jobs=int(train_raw.get("n_jobs", TrainingConfig.n_jobs)),
        ),
        evaluation=EvaluationConfig(
            threshold_min=float(eval_raw.get("threshold_min", EvaluationConfig.threshold_min)),
            threshold_max=float(eval_raw.get("threshold_max", EvaluationConfig.threshold_max)),
            threshold_steps=int(eval_raw.get("threshold_steps", EvaluationConfig.threshold_steps)),
        ),
    )
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: PipelineConfig) -> None:
    if cfg.dataset.source not in {"synthetic_credit_risk", "csv"}:
        raise ValueError(f"Unsupported dataset source: {cfg.dataset.source}")
    if cfg.dataset.source == "csv" and not cfg.dataset.csv_path:
        raise ValueError("dataset.csv_path must be provided when dataset.source == 'csv'")
    if not (0.05 <= cfg.split.test_size <= 0.50):
        raise ValueError(f"split.test_size must be in [0.05, 0.50], got {cfg.split.test_size}")
    if cfg.preprocessing.scaler not in {"standard", "robust"}:
        raise ValueError(f"Unsupported scaler: {cfg.preprocessing.scaler}")
    if cfg.training.cv_folds < 2:
        raise ValueError(f"training.cv_folds must be >= 2, got {cfg.training.cv_folds}")
    if cfg.training.primary_metric not in {"f1", "roc_auc", "pr_auc"}:
        raise ValueError(f"Unsupported primary_metric: {cfg.training.primary_metric}")
    if cfg.dbscan.eps <= 0 or cfg.dbscan.min_samples < 2:
        raise ValueError("dbscan.eps must be > 0 and dbscan.min_samples >= 2")
