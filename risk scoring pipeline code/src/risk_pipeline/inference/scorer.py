"""Model bundle persistence and batch/single-record risk scoring."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from risk_pipeline.features.dbscan_transformer import InductiveDBSCANTransformer


@dataclass
class RiskModelBundle:
    champion_name: str
    champion_pipeline: Pipeline
    optimal_threshold: float
    feature_columns: list[str]
    target_column: str
    dbscan_preprocessor: ColumnTransformer
    dbscan_model: InductiveDBSCANTransformer


def assign_risk_tier(probability: float, optimal_threshold: float) -> str:
    """Map calibrated risk probability into actionable risk bands."""
    high_cutoff = float(np.clip(optimal_threshold, 0.15, 0.85))
    critical_cutoff = min(0.95, max(0.75, high_cutoff + 0.15))
    medium_cutoff = max(0.05, high_cutoff * 0.50)

    if probability >= critical_cutoff:
        return "Critical"
    if probability >= high_cutoff:
        return "High"
    if probability >= medium_cutoff:
        return "Medium"
    return "Low"


def save_bundle(bundle: RiskModelBundle, path: Path) -> Path:
    """Serialize trained pipeline, optimal threshold, and inductive DBSCAN detector."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: Path | str) -> RiskModelBundle:
    """Load serialized RiskModelBundle from disk."""
    bundle_path = Path(path)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at: {bundle_path}")
    return joblib.load(bundle_path)


def score_dataframe(bundle: RiskModelBundle, df: pd.DataFrame) -> pd.DataFrame:
    """Score tabular records with risk probabilities, risk tiers, and DBSCAN anomaly flags."""
    missing_cols = [c for c in bundle.feature_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input data is missing required feature columns: {missing_cols}")

    X = df[bundle.feature_columns].copy()
    probs = bundle.champion_pipeline.predict_proba(X)[:, 1]

    # Compute DBSCAN anomaly score consistently
    if "dbscan" in bundle.champion_pipeline.named_steps:
        X_scaled = bundle.champion_pipeline.named_steps["prep"].transform(X)
        db_scores = bundle.champion_pipeline.named_steps["dbscan"].score_samples(X_scaled)
    else:
        X_scaled = bundle.dbscan_preprocessor.transform(X)
        db_scores = bundle.dbscan_model.score_samples(X_scaled)

    predicted_risk = (probs >= bundle.optimal_threshold).astype(int)
    risk_score = np.round(probs * 100.0, 2)
    risk_tiers = [assign_risk_tier(float(p), bundle.optimal_threshold) for p in probs]

    result = X.copy()
    result["risk_probability"] = np.round(probs, 4)
    result["risk_score"] = risk_score
    result["predicted_risk"] = predicted_risk
    result["risk_tier"] = risk_tiers
    result["dbscan_anomaly_flag"] = db_scores["is_anomaly"] > 0.5
    result["dbscan_norm_distance"] = np.round(db_scores["norm_distance"], 4)
    return result
