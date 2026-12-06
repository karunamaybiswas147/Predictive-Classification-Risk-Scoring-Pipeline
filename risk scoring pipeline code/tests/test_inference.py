"""Unit tests for risk scoring inference and tier mapping."""

from __future__ import annotations

import pandas as pd
import pytest

from risk_pipeline.data import generate_imbalanced_risk_dataset, validate_dataset
from risk_pipeline.features import InductiveDBSCANTransformer, build_preprocessor
from risk_pipeline.inference.scorer import RiskModelBundle, assign_risk_tier, score_dataframe
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def test_assign_risk_tier_monotonic() -> None:
    tau = 0.45
    assert assign_risk_tier(0.05, tau) == "Low"
    assert assign_risk_tier(0.30, tau) == "Medium"
    assert assign_risk_tier(0.50, tau) == "High"
    assert assign_risk_tier(0.90, tau) == "Critical"


def test_score_dataframe_outputs_expected_columns_and_validates_schema() -> None:
    df = generate_imbalanced_risk_dataset(n_samples=300, random_state=11)
    summary = validate_dataset(df, "is_high_risk")
    X = df.drop(columns=["is_high_risk"])
    y = df["is_high_risk"]

    prep = build_preprocessor(summary.numeric_columns, summary.categorical_columns)
    pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=500, class_weight="balanced"))])
    pipe.fit(X, y)

    db_prep = build_preprocessor(summary.numeric_columns, summary.categorical_columns)
    X_scaled = db_prep.fit_transform(X)
    db_model = InductiveDBSCANTransformer(eps=2.2, min_samples=8).fit(X_scaled)

    bundle = RiskModelBundle(
        champion_name="Test LR",
        champion_pipeline=pipe,
        optimal_threshold=0.5,
        feature_columns=list(X.columns),
        target_column="is_high_risk",
        dbscan_preprocessor=db_prep,
        dbscan_model=db_model,
    )

    scored = score_dataframe(bundle, X.head(10))
    assert len(scored) == 10
    assert set(["risk_probability", "risk_score", "predicted_risk", "risk_tier", "dbscan_anomaly_flag"]).issubset(
        scored.columns
    )
    assert ((scored["risk_score"] >= 0.0) & (scored["risk_score"] <= 100.0)).all()
    assert scored["dbscan_anomaly_flag"].dtype == bool

    with pytest.raises(ValueError, match="missing required feature columns"):
        score_dataframe(bundle, pd.DataFrame({"annual_income": [50000]}))
