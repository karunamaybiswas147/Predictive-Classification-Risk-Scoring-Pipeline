"""Imbalanced classification metrics, threshold sweeps, and model explainability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from risk_pipeline.config import PipelineConfig
from risk_pipeline.models.trainer import CandidateResult, TrainingOutput


@dataclass
class ModelHoldoutResult:
    name: str
    family: str
    uses_dbscan: bool
    is_champion: bool
    best_params: dict[str, Any]
    cv_metrics: dict[str, float]
    optimal_threshold: float
    holdout_metrics_tuned: dict[str, Any]
    holdout_metrics_default: dict[str, Any]
    roc_curve_data: dict[str, list[float]]
    pr_curve_data: dict[str, list[float]]
    y_prob_test: np.ndarray


@dataclass
class EvaluationReport:
    models: list[ModelHoldoutResult]
    champion_name: str
    threshold_sweep: list[dict[str, float]]
    feature_drivers: list[dict[str, Any]]


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / max(tn + fp, 1))
    return {
        "threshold": round(float(threshold), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "flagged_rate": round(float(np.mean(y_pred)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _extract_feature_drivers(candidate: CandidateResult, top_k: int = 12) -> list[dict[str, Any]]:
    pipe = candidate.fitted_pipeline
    prep = pipe.named_steps["prep"]
    feature_names = list(prep.get_feature_names_out())
    if "dbscan" in pipe.named_steps:
        feature_names = list(pipe.named_steps["dbscan"].get_feature_names_out(feature_names))

    clf = pipe.named_steps["clf"]
    drivers: list[dict[str, Any]] = []
    if hasattr(clf, "coef_"):
        coefs = clf.coef_[0]
        for fname, coef in zip(feature_names, coefs):
            drivers.append(
                {
                    "feature": str(fname),
                    "importance": round(float(abs(coef)), 4),
                    "signed_weight": round(float(coef), 4),
                    "direction": "increases_risk" if coef >= 0 else "decreases_risk",
                }
            )
    elif hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        for fname, imp in zip(feature_names, importances):
            drivers.append(
                {
                    "feature": str(fname),
                    "importance": round(float(imp), 4),
                    "signed_weight": round(float(imp), 4),
                    "direction": "tree_split_importance",
                }
            )

    drivers.sort(key=lambda d: d["importance"], reverse=True)
    return drivers[:top_k]


def evaluate_models(
    training_output: TrainingOutput,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: PipelineConfig,
) -> EvaluationReport:
    """Evaluate all tuned models on untouched holdout test data and compute trade-off curves."""
    y_test_arr = y_test.to_numpy(dtype=int)
    model_results: list[ModelHoldoutResult] = []
    champion_result: ModelHoldoutResult | None = None

    for cand in training_output.candidates:
        y_prob = cand.fitted_pipeline.predict_proba(X_test)[:, 1]
        is_champ = cand.name == training_output.champion.name

        metrics_tuned = _compute_classification_metrics(
            y_test_arr, y_prob, threshold=cand.oof_optimal_threshold
        )
        metrics_default = _compute_classification_metrics(y_test_arr, y_prob, threshold=0.50)

        fpr, tpr, _ = roc_curve(y_test_arr, y_prob)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test_arr, y_prob)

        res = ModelHoldoutResult(
            name=cand.name,
            family=cand.family,
            uses_dbscan=cand.uses_dbscan,
            is_champion=is_champ,
            best_params={str(k): v for k, v in cand.best_params.items()},
            cv_metrics=cand.cv_metrics,
            optimal_threshold=cand.oof_optimal_threshold,
            holdout_metrics_tuned=metrics_tuned,
            holdout_metrics_default=metrics_default,
            roc_curve_data={
                "fpr": [round(float(x), 4) for x in fpr.tolist()],
                "tpr": [round(float(x), 4) for x in tpr.tolist()],
            },
            pr_curve_data={
                "precision": [round(float(x), 4) for x in prec_curve.tolist()],
                "recall": [round(float(x), 4) for x in rec_curve.tolist()],
            },
            y_prob_test=y_prob,
        )
        model_results.append(res)
        if is_champ:
            champion_result = res

    assert champion_result is not None

    thresholds = np.linspace(
        config.evaluation.threshold_min,
        config.evaluation.threshold_max,
        config.evaluation.threshold_steps,
    )
    sweep: list[dict[str, float]] = []
    for tau in thresholds:
        m = _compute_classification_metrics(y_test_arr, champion_result.y_prob_test, float(tau))
        sweep.append(
            {
                "threshold": m["threshold"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "flagged_rate": m["flagged_rate"],
            }
        )

    drivers = _extract_feature_drivers(training_output.champion)

    return EvaluationReport(
        models=model_results,
        champion_name=training_output.champion.name,
        threshold_sweep=sweep,
        feature_drivers=drivers,
    )
