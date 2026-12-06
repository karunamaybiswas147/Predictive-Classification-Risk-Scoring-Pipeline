"""Inductive DBSCAN Scikit-learn transformer for leakage-free anomaly detection."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_is_fitted


class InductiveDBSCANTransformer(BaseEstimator, TransformerMixin):
    """Wrap DBSCAN so it can fit on training folds and score unseen data without leakage.

    During ``fit``, DBSCAN identifies core samples and cluster labels on scaled training data.
    During ``transform``, unseen samples are scored by Euclidean/configured distance to the
    nearest training core sample: samples farther than ``eps`` from all core samples are
    flagged as density anomalies (``is_anomaly = 1.0``).
    """

    def __init__(
        self,
        eps: float = 2.35,
        min_samples: int = 10,
        metric: str = "euclidean",
        append_features: bool = True,
    ) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        self.append_features = append_features

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> InductiveDBSCANTransformer:
        """Fit DBSCAN on scaled training features and index core samples."""
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("Input X must be a non-empty 2D array.")

        self.n_features_in_ = int(X_arr.shape[1])
        db = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric=self.metric)
        labels = db.fit_predict(X_arr)

        core_idx = db.core_sample_indices_
        self.core_samples_ = X_arr[core_idx] if len(core_idx) > 0 else np.empty((0, X_arr.shape[1]))
        self.core_labels_ = labels[core_idx] if len(core_idx) > 0 else np.empty((0,), dtype=int)
        self.train_labels_ = labels
        self.train_noise_ratio_ = float(np.mean(labels == -1))
        self.n_clusters_ = int(len(set(labels.tolist()) - {-1}))

        if len(self.core_samples_) > 0:
            self._nn = NearestNeighbors(n_neighbors=1, metric=self.metric)
            self._nn.fit(self.core_samples_)
        else:
            self._nn = None

        return self

    def score_samples(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Compute core-sample distance, anomaly flag, and assigned cluster for rows in X."""
        check_is_fitted(self, ["core_samples_", "core_labels_", "n_features_in_"])
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected 2D array with {self.n_features_in_} features, got shape {X_arr.shape}.")

        if self._nn is None or len(self.core_samples_) == 0:
            distances = np.full(X_arr.shape[0], fill_value=float(self.eps) * 2.0, dtype=float)
            is_anomaly = np.ones(X_arr.shape[0], dtype=float)
            assigned_cluster = np.full(X_arr.shape[0], fill_value=-1, dtype=int)
        else:
            dists, indices = self._nn.kneighbors(X_arr, n_neighbors=1)
            distances = dists[:, 0]
            nearest_clusters = self.core_labels_[indices[:, 0]]
            is_anomaly = (distances > self.eps).astype(float)
            assigned_cluster = np.where(is_anomaly > 0.5, -1, nearest_clusters)

        norm_distance = distances / max(float(self.eps), 1e-9)
        return {
            "nearest_core_distance": distances,
            "norm_distance": norm_distance,
            "is_anomaly": is_anomaly,
            "assigned_cluster": assigned_cluster,
        }

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return original features optionally augmented with DBSCAN anomaly features."""
        X_arr = np.asarray(X, dtype=float)
        scores = self.score_samples(X_arr)
        anomaly_cols = np.column_stack([scores["is_anomaly"], scores["norm_distance"]])
        if self.append_features:
            return np.hstack([X_arr, anomaly_cols])
        return anomaly_cols

    def get_feature_names_out(self, input_features: list[str] | np.ndarray | None = None) -> np.ndarray:
        """Return output feature names compatible with Scikit-learn pipelines."""
        check_is_fitted(self, ["n_features_in_"])
        extra = ["dbscan_anomaly_flag", "dbscan_norm_distance"]
        if not self.append_features:
            return np.asarray(extra, dtype=object)

        if input_features is None:
            base = [f"x{i}" for i in range(self.n_features_in_)]
        else:
            base = list(input_features)
        return np.asarray(base + extra, dtype=object)
