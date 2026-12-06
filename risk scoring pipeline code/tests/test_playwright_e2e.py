"""End-to-end Playwright browser verification tests for the Risk Scoring HTML dashboard."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from risk_pipeline.cli import run_training_pipeline
from risk_pipeline.config import (
    DatasetConfig,
    DBSCANConfig,
    EvaluationConfig,
    PipelineConfig,
    ProjectConfig,
    TrainingConfig,
)


def _load_verify_dashboard():
    script_path = Path(__file__).resolve().parents[1] / ".agents" / "skills" / "playwright" / "scripts" / "verify_report.py"
    spec = importlib.util.spec_from_file_location("verify_report", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify_dashboard


def test_dashboard_renders_cleanly_in_playwright(tmp_path: Path) -> None:
    verify_dashboard = _load_verify_dashboard()

    # Reuse existing trained artifacts if present, otherwise run a fast training pass in tmp_path
    default_artifacts = Path(__file__).resolve().parents[1] / "artifacts"
    default_html = default_artifacts / "report" / "risk_pipeline_report.html"

    if default_html.exists():
        target_dir = default_artifacts
        screenshot_path = default_artifacts / "report" / "playwright_e2e_test.png"
    else:
        cfg = PipelineConfig(
            project=ProjectConfig(name="Playwright E2E Pipeline", random_state=42, artifacts_dir=tmp_path),
            dataset=DatasetConfig(n_samples=450, minority_ratio=0.10, anomaly_ratio=0.05),
            dbscan=DBSCANConfig(eps=2.3, min_samples=8, eps_candidates=[2.0, 2.3], min_samples_candidates=[6, 8]),
            training=TrainingConfig(cv_folds=3, primary_metric="f1", n_jobs=1),
            evaluation=EvaluationConfig(threshold_min=0.10, threshold_max=0.90, threshold_steps=17),
        )
        run_training_pipeline(cfg)
        target_dir = tmp_path
        screenshot_path = tmp_path / "report" / "playwright_e2e_test.png"

    result = verify_dashboard(target_dir, screenshot_path=screenshot_path)

    assert result["status"] == "passed", f"Playwright verification failed: {result}"
    assert result["console_errors"] == []
    assert result["page_errors"] == []
    assert result["failed_requests"] == []
    assert result["broken_images"] == []
    assert result["images_loaded"] == 4
    assert result["kpi_cards"] >= 6
    assert result["leaderboard_rows"] == 4
    assert result["sample_rows"]["total"] > 0
    assert result["sample_rows"]["anomaly_only"] > 0
    assert screenshot_path.exists() and screenshot_path.stat().st_size > 0
