"""Unit tests for the InductiveDBSCANTransformer."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from risk_pipeline.features import InductiveDBSCANTransformer


def test_inductive_dbscan_clone_and_pipeline_compatibility() -> None:
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 0.5, size=(120, 4))
    y_train = np.array([0] * 100 + [1] * 20)

    pipe = Pipeline(
        steps=[
            ("dbscan", InductiveDBSCANTransformer(eps=1.5, min_samples=5, append_features=True)),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    cloned = clone(pipe)
    cloned.fit(X_train, y_train)
    probs = cloned.predict_proba(X_train[:10])[:, 1]
    assert probs.shape == (10,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_inductive_dbscan_flags_far_outliers() -> None:
    rng = np.random.default_rng(123)
    inliers = rng.normal(0.0, 0.25, size=(80, 2))
    db = InductiveDBSCANTransformer(eps=0.8, min_samples=5, append_features=True)
    db.fit(inliers)

    probe = np.array([[0.05, -0.05], [12.0, 12.0]])
    scores = db.score_samples(probe)
    assert scores["is_anomaly"][0] == 0.0
    assert scores["is_anomaly"][1] == 1.0
    assert scores["assigned_cluster"][1] == -1

    transformed = db.transform(probe)
    assert transformed.shape == (2, 4)
    names = db.get_feature_names_out(["f0", "f1"]).tolist()
    assert names == ["f0", "f1", "dbscan_anomaly_flag", "dbscan_norm_distance"]


def test_inductive_dbscan_handles_zero_core_samples_gracefully() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 1.0, size=(20, 3))
    db = InductiveDBSCANTransformer(eps=1e-6, min_samples=15)
    db.fit(X)
    assert len(db.core_samples_) == 0

    scores = db.score_samples(X[:5])
    assert np.all(scores["is_anomaly"] == 1.0)
    assert np.all(scores["assigned_cluster"] == -1)
