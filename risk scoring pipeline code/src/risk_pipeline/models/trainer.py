"""Supervised ML training, stratified k-fold CV, hyperparameter tuning, and OOF threshold tuning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from risk_pipeline.config import PipelineConfig
from risk_pipeline.features.dbscan_transformer import InductiveDBSCANTransformer


SCORING_METRICS: dict[str, Any] = {
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
}


@dataclass
class CandidateResult:
    name: str
    family: str
    uses_dbscan: bool
    best_params: dict[str, Any]
    cv_metrics: dict[str, float]
    oof_probabilities: np.ndarray
    oof_optimal_threshold: float
    oof_optimal_f1: float
    fitted_pipeline: Pipeline


@dataclass
class TrainingOutput:
    candidates: list[CandidateResult]
    champion: CandidateResult
    primary_metric: str
    cv_folds: int


def _optimize_threshold_from_oof(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    t_min: float,
    t_max: float,
    t_steps: int,
) -> tuple[float, float]:
    """Select threshold maximizing F1 on training out-of-fold probabilities."""
    thresholds = np.linspace(t_min, t_max, t_steps)
    best_thresh = 0.5
    best_f1 = -1.0
    best_prec = -1.0

    for tau in thresholds:
        preds = (y_prob >= tau).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        prec = float(precision_score(y_true, preds, zero_division=0))
        # Tie-break toward higher precision / closer to 0.5
        if score > best_f1 + 1e-12 or (abs(score - best_f1) <= 1e-12 and prec > best_prec):
            best_f1 = score
            best_prec = prec
            best_thresh = float(round(tau, 4))

    return best_thresh, round(best_f1, 4)


def _build_candidate_specs(
    preprocessor: ColumnTransformer,
    config: PipelineConfig,
) -> list[dict[str, Any]]:
    seed = config.project.random_state
    eps_default = config.dbscan.eps
    min_samples_default = config.dbscan.min_samples

    return [
        {
            "name": "Logistic Regression (Baseline)",
            "family": "LogisticRegression",
            "uses_dbscan": False,
            "pipeline": Pipeline(
                steps=[
                    ("prep", clone(preprocessor)),
                    ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
                ]
            ),
            "param_grid": {
                "clf__C": [0.05, 0.25, 1.0, 4.0],
                "clf__class_weight": ["balanced", None],
            },
        },
        {
            "name": "Logistic Regression + DBSCAN",
            "family": "LogisticRegression",
            "uses_dbscan": True,
            "pipeline": Pipeline(
                steps=[
                    ("prep", clone(preprocessor)),
                    (
                        "dbscan",
                        InductiveDBSCANTransformer(
                            eps=eps_default,
                            min_samples=min_samples_default,
                            append_features=True,
                        ),
                    ),
                    ("clf", LogisticRegression(max_iter=2000, random_state=seed)),
                ]
            ),
            "param_grid": {
                "dbscan__eps": [round(eps_default * 0.85, 2), eps_default, round(eps_default * 1.2, 2)],
                "clf__C": [0.05, 0.25, 1.0, 4.0],
                "clf__class_weight": ["balanced", None],
            },
        },
        {
            "name": "Decision Tree (Baseline)",
            "family": "DecisionTree",
            "uses_dbscan": False,
            "pipeline": Pipeline(
                steps=[
                    ("prep", clone(preprocessor)),
                    ("clf", DecisionTreeClassifier(random_state=seed)),
                ]
            ),
            "param_grid": {
                "clf__max_depth": [3, 5, 8, 12],
                "clf__min_samples_leaf": [5, 15, 30],
                "clf__criterion": ["gini", "entropy"],
                "clf__class_weight": ["balanced", None],
            },
        },
        {
            "name": "Decision Tree + DBSCAN",
            "family": "DecisionTree",
            "uses_dbscan": True,
            "pipeline": Pipeline(
                steps=[
                    ("prep", clone(preprocessor)),
                    (
                        "dbscan",
                        InductiveDBSCANTransformer(
                            eps=eps_default,
                            min_samples=min_samples_default,
                            append_features=True,
                        ),
                    ),
                    ("clf", DecisionTreeClassifier(random_state=seed)),
                ]
            ),
            "param_grid": {
                "dbscan__eps": [round(eps_default * 0.85, 2), eps_default, round(eps_default * 1.2, 2)],
                "clf__max_depth": [3, 5, 8, 12],
                "clf__min_samples_leaf": [5, 15, 30],
                "clf__class_weight": ["balanced", None],
            },
        },
    ]


def train_and_select_models(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: PipelineConfig,
) -> TrainingOutput:
    """Run Stratified K-Fold GridSearchCV across candidate pipelines and tune OOF thresholds."""
    skf = StratifiedKFold(
        n_splits=config.training.cv_folds,
        shuffle=True,
        random_state=config.project.random_state,
    )
    primary_metric = config.training.primary_metric
    y_train_arr = y_train.to_numpy(dtype=int)

    candidates: list[CandidateResult] = []
    for spec in _build_candidate_specs(preprocessor, config):
        grid = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["param_grid"],
            scoring=SCORING_METRICS,
            refit=primary_metric,
            cv=skf,
            n_jobs=config.training.n_jobs,
            return_train_score=False,
        )
        grid.fit(X_train, y_train_arr)

        best_idx = int(grid.best_index_)
        cv_metrics: dict[str, float] = {}
        for metric_name in SCORING_METRICS:
            cv_metrics[f"cv_{metric_name}_mean"] = round(
                float(grid.cv_results_[f"mean_test_{metric_name}"][best_idx]), 4
            )
            cv_metrics[f"cv_{metric_name}_std"] = round(
                float(grid.cv_results_[f"std_test_{metric_name}"][best_idx]), 4
            )

        best_pipe = grid.best_estimator_
        oof_probs = cross_val_predict(
            clone(best_pipe),
            X_train,
            y_train_arr,
            cv=skf,
            method="predict_proba",
            n_jobs=config.training.n_jobs,
        )[:, 1]

        opt_thresh, opt_f1 = _optimize_threshold_from_oof(
            y_true=y_train_arr,
            y_prob=oof_probs,
            t_min=config.evaluation.threshold_min,
            t_max=config.evaluation.threshold_max,
            t_steps=config.evaluation.threshold_steps,
        )

        # Also record OOF precision/recall at tuned threshold
        oof_preds = (oof_probs >= opt_thresh).astype(int)
        cv_metrics["oof_tuned_precision"] = round(float(precision_score(y_train_arr, oof_preds, zero_division=0)), 4)
        cv_metrics["oof_tuned_recall"] = round(float(recall_score(y_train_arr, oof_preds, zero_division=0)), 4)
        cv_metrics["oof_tuned_f1"] = opt_f1

        candidates.append(
            CandidateResult(
                name=spec["name"],
                family=spec["family"],
                uses_dbscan=bool(spec["uses_dbscan"]),
                best_params=dict(grid.best_params_),
                cv_metrics=cv_metrics,
                oof_probabilities=oof_probs,
                oof_optimal_threshold=opt_thresh,
                oof_optimal_f1=opt_f1,
                fitted_pipeline=best_pipe,
            )
        )

    champion = max(
        candidates,
        key=lambda c: (c.cv_metrics[f"cv_{primary_metric}_mean"], c.cv_metrics["cv_pr_auc_mean"]),
    )

    return TrainingOutput(
        candidates=candidates,
        champion=champion,
        primary_metric=primary_metric,
        cv_folds=config.training.cv_folds,
    )
