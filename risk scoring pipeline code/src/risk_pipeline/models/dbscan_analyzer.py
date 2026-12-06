"""Unsupervised DBSCAN density clustering and anomaly diagnostics on training data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from risk_pipeline.config import PipelineConfig
from risk_pipeline.features.dbscan_transformer import InductiveDBSCANTransformer


@dataclass
class DBSCANAnalysisResult:
    grid_summary: list[dict[str, Any]]
    k_distances_sorted: list[float]
    suggested_eps_p95: float
    configured_eps: float
    configured_min_samples: int
    train_summary: dict[str, Any]
    test_summary: dict[str, Any]
    inductive_model: InductiveDBSCANTransformer


def analyze_dbscan_on_training_data(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: PipelineConfig,
) -> DBSCANAnalysisResult:
    """Fit preprocessor strictly on training split, run DBSCAN sweep, and score anomalies."""
    prep_fitted = clone(preprocessor)
    X_train_scaled = prep_fitted.fit_transform(X_train)
    X_test_scaled = prep_fitted.transform(X_test)

    y_train_arr = y_train.to_numpy(dtype=int)
    y_test_arr = y_test.to_numpy(dtype=int)
    base_pos_rate = float(np.mean(y_train_arr))

    # k-distance curve for elbow inspection (using configured min_samples)
    k = min(config.dbscan.min_samples, len(X_train_scaled))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X_train_scaled)
    distances, _ = nn.kneighbors(X_train_scaled)
    k_dist = np.sort(distances[:, -1])
    suggested_eps_p95 = float(np.percentile(k_dist, 95))

    grid_summary: list[dict[str, Any]] = []
    for eps in config.dbscan.eps_candidates:
        for min_samples in config.dbscan.min_samples_candidates:
            db = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean")
            labels = db.fit_predict(X_train_scaled)
            noise_mask = labels == -1
            non_noise_mask = ~noise_mask
            unique_clusters = set(labels.tolist()) - {-1}

            sil: float | None = None
            if len(unique_clusters) >= 2 and int(np.sum(non_noise_mask)) >= 3:
                sil = float(silhouette_score(X_train_scaled[non_noise_mask], labels[non_noise_mask]))

            noise_count = int(np.sum(noise_mask))
            noise_ratio = float(noise_count / len(labels))
            risk_in_noise = float(np.mean(y_train_arr[noise_mask])) if noise_count > 0 else 0.0
            risk_in_clusters = (
                float(np.mean(y_train_arr[non_noise_mask])) if int(np.sum(non_noise_mask)) > 0 else 0.0
            )
            enrichment = float(risk_in_noise / max(base_pos_rate, 1e-9)) if noise_count > 0 else 0.0

            grid_summary.append(
                {
                    "eps": float(eps),
                    "min_samples": int(min_samples),
                    "n_clusters": int(len(unique_clusters)),
                    "noise_count": noise_count,
                    "noise_ratio": round(noise_ratio, 4),
                    "silhouette_non_noise": round(sil, 4) if sil is not None else None,
                    "risk_rate_in_noise": round(risk_in_noise, 4),
                    "risk_rate_in_clusters": round(risk_in_clusters, 4),
                    "anomaly_risk_enrichment": round(enrichment, 2),
                }
            )

    # Fit configured inductive DBSCAN strictly on training data
    inductive = InductiveDBSCANTransformer(
        eps=config.dbscan.eps,
        min_samples=config.dbscan.min_samples,
        append_features=True,
    )
    inductive.fit(X_train_scaled)

    train_scores = inductive.score_samples(X_train_scaled)
    test_scores = inductive.score_samples(X_test_scaled)

    train_anom_mask = train_scores["is_anomaly"] > 0.5
    test_anom_mask = test_scores["is_anomaly"] > 0.5

    train_summary = _build_split_anomaly_summary(
        labels=inductive.train_labels_,
        anom_mask=train_anom_mask,
        y=y_train_arr,
        n_clusters=inductive.n_clusters_,
    )
    test_summary = _build_split_anomaly_summary(
        labels=test_scores["assigned_cluster"],
        anom_mask=test_anom_mask,
        y=y_test_arr,
        n_clusters=inductive.n_clusters_,
    )

    return DBSCANAnalysisResult(
        grid_summary=grid_summary,
        k_distances_sorted=[round(float(x), 4) for x in k_dist.tolist()],
        suggested_eps_p95=round(suggested_eps_p95, 4),
        configured_eps=config.dbscan.eps,
        configured_min_samples=config.dbscan.min_samples,
        train_summary=train_summary,
        test_summary=test_summary,
        inductive_model=inductive,
    )


def _build_split_anomaly_summary(
    labels: np.ndarray,
    anom_mask: np.ndarray,
    y: np.ndarray,
    n_clusters: int,
) -> dict[str, Any]:
    anom_count = int(np.sum(anom_mask))
    total = int(len(y))
    pos_rate = float(np.mean(y))
    risk_in_anom = float(np.mean(y[anom_mask])) if anom_count > 0 else 0.0
    risk_in_norm = float(np.mean(y[~anom_mask])) if anom_count < total else 0.0
    pos_total = int(np.sum(y == 1))
    anom_recall_of_risk = float(np.sum(y[anom_mask] == 1) / max(pos_total, 1))
    return {
        "n_samples": total,
        "n_clusters": int(n_clusters),
        "anomaly_count": anom_count,
        "anomaly_ratio": round(float(anom_count / max(total, 1)), 4),
        "baseline_risk_rate": round(pos_rate, 4),
        "risk_rate_in_anomalies": round(risk_in_anom, 4),
        "risk_rate_in_inliers": round(risk_in_norm, 4),
        "anomaly_risk_enrichment": round(risk_in_anom / max(pos_rate, 1e-9), 2) if anom_count > 0 else 0.0,
        "unsupervised_risk_capture_rate": round(anom_recall_of_risk, 4),
    }
