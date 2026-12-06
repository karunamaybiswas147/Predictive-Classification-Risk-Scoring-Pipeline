"""Integration test for the full training, CV tuning, evaluation, and artifact pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from risk_pipeline.cli import run_training_pipeline
from risk_pipeline.config import (
    DatasetConfig,
    DBSCANConfig,
    EvaluationConfig,
    PipelineConfig,
    PreprocessingConfig,
    ProjectConfig,
    SplitConfig,
    TrainingConfig,
)


def test_end_to_end_pipeline_and_artifacts(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        project=ProjectConfig(name="Test Risk Pipeline", random_state=42, artifacts_dir=tmp_path),
        dataset=DatasetConfig(
            source="synthetic_credit_risk",
            n_samples=600,
            minority_ratio=0.10,
            anomaly_ratio=0.05,
            missing_rate=0.02,
        ),
        split=SplitConfig(test_size=0.20),
        preprocessing=PreprocessingConfig(scaler="standard"),
        dbscan=DBSCANConfig(
            eps=2.3,
            min_samples=8,
            eps_candidates=[2.0, 2.3],
            min_samples_candidates=[6, 8],
        ),
        training=TrainingConfig(cv_folds=3, primary_metric="f1", n_jobs=1),
        evaluation=EvaluationConfig(threshold_min=0.10, threshold_max=0.90, threshold_steps=17),
    )

    payload = run_training_pipeline(cfg)

    assert len(payload["models"]) == 4
    champ_entry = next(m for m in payload["models"] if m["is_champion"])
    hm = champ_entry["holdout_metrics_tuned"]
    assert 0.0 < hm["f1"] <= 1.0
    assert hm["roc_auc"] > 0.70
    assert hm["pr_auc"] > 0.25

    assert (tmp_path / "models" / "champion_bundle.joblib").exists()
    assert (tmp_path / "evaluation_summary.json").exists()
    assert (tmp_path / "sample_scored_output.csv").exists()
    assert (tmp_path / "report" / "risk_pipeline_report.html").exists()
    for plot_file in [
        "roc_curves.png",
        "pr_curves.png",
        "threshold_tradeoff.png",
        "dbscan_k_distance_and_confusion.png",
    ]:
        assert (tmp_path / "plots" / plot_file).stat().st_size > 0

    summary_loaded = json.loads((tmp_path / "evaluation_summary.json").read_text(encoding="utf-8"))
    assert summary_loaded["champion"] == payload["champion"]
