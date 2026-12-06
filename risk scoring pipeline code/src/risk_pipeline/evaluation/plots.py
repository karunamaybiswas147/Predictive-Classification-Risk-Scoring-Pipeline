"""Matplotlib diagnostic visualization generators for model evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from risk_pipeline.evaluation.metrics import EvaluationReport
from risk_pipeline.models.dbscan_analyzer import DBSCANAnalysisResult


_COLORS = ["#1d4ed8", "#0f766e", "#d97706", "#9333ea"]


def generate_diagnostic_plots(
    eval_report: EvaluationReport,
    dbscan_result: DBSCANAnalysisResult,
    positive_rate: float,
    plots_dir: Path,
) -> dict[str, Path]:
    """Generate ROC, Precision-Recall, Threshold Trade-off, and DBSCAN/CM plots."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    # 1. ROC Curves
    roc_path = plots_dir / "roc_curves.png"
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    for idx, m in enumerate(eval_report.models):
        auc_val = m.holdout_metrics_tuned["roc_auc"]
        lw = 2.6 if m.is_champion else 1.8
        ls = "-" if m.is_champion else "--"
        label = f"{m.name} (AUC = {auc_val:.3f})" + (" [Champion]" if m.is_champion else "")
        ax.plot(
            m.roc_curve_data["fpr"],
            m.roc_curve_data["tpr"],
            color=_COLORS[idx % len(_COLORS)],
            linewidth=lw,
            linestyle=ls,
            label=label,
        )
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle=":", linewidth=1.3, label="Random Baseline")
    ax.set_title("Holdout ROC Curves Across Tuned Models", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.savefig(roc_path, bbox_inches="tight")
    plt.close(fig)
    generated["roc_curves"] = roc_path

    # 2. Precision-Recall Curves
    pr_path = plots_dir / "pr_curves.png"
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    for idx, m in enumerate(eval_report.models):
        pr_auc = m.holdout_metrics_tuned["pr_auc"]
        lw = 2.6 if m.is_champion else 1.8
        ls = "-" if m.is_champion else "--"
        label = f"{m.name} (PR-AUC = {pr_auc:.3f})" + (" [Champion]" if m.is_champion else "")
        ax.plot(
            m.pr_curve_data["recall"],
            m.pr_curve_data["precision"],
            color=_COLORS[idx % len(_COLORS)],
            linewidth=lw,
            linestyle=ls,
            label=label,
        )
    ax.axhline(
        y=positive_rate,
        color="#94a3b8",
        linestyle=":",
        linewidth=1.3,
        label=f"Positive Prevalence ({positive_rate:.2%})",
    )
    ax.set_title("Holdout Precision-Recall Curves (Imbalanced Dataset)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.savefig(pr_path, bbox_inches="tight")
    plt.close(fig)
    generated["pr_curves"] = pr_path

    # 3. Champion Threshold Trade-off Curve
    champ = next(m for m in eval_report.models if m.is_champion)
    thresh_path = plots_dir / "threshold_tradeoff.png"
    taus = [row["threshold"] for row in eval_report.threshold_sweep]
    precs = [row["precision"] for row in eval_report.threshold_sweep]
    recs = [row["recall"] for row in eval_report.threshold_sweep]
    f1s = [row["f1"] for row in eval_report.threshold_sweep]

    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    ax.plot(taus, precs, label="Precision", color="#1d4ed8", linewidth=2.2)
    ax.plot(taus, recs, label="Recall", color="#0f766e", linewidth=2.2)
    ax.plot(taus, f1s, label="F1-Score", color="#d97706", linewidth=2.5)
    ax.axvline(
        x=champ.optimal_threshold,
        color="#dc2626",
        linestyle="--",
        linewidth=1.8,
        label=f"OOF Optimal Threshold (tau* = {champ.optimal_threshold:.2f})",
    )
    ax.set_title(f"Precision-Recall-F1 Trade-off — {champ.name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Decision Threshold (tau)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8.8)
    fig.savefig(thresh_path, bbox_inches="tight")
    plt.close(fig)
    generated["threshold_tradeoff"] = thresh_path

    # 4. DBSCAN k-Distance Elbow + Champion Confusion Matrix
    db_cm_path = plots_dir / "dbscan_k_distance_and_confusion.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=150)

    k_dists = np.asarray(dbscan_result.k_distances_sorted, dtype=float)
    ax1.plot(np.arange(len(k_dists)), k_dists, color="#1d4ed8", linewidth=2.0)
    ax1.axhline(
        y=dbscan_result.configured_eps,
        color="#dc2626",
        linestyle="--",
        linewidth=1.6,
        label=f"Configured eps = {dbscan_result.configured_eps:.2f}",
    )
    ax1.axhline(
        y=dbscan_result.suggested_eps_p95,
        color="#0f766e",
        linestyle=":",
        linewidth=1.6,
        label=f"95th pct k-dist = {dbscan_result.suggested_eps_p95:.2f}",
    )
    ax1.set_title(
        f"DBSCAN k-Distance Curve (k={dbscan_result.configured_min_samples})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Training Samples (Sorted)")
    ax1.set_ylabel("Euclidean Distance to k-th Neighbor")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5)

    cm_dict = champ.holdout_metrics_tuned["confusion_matrix"]
    cm_matrix = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    im = ax2.imshow(cm_matrix, cmap="Blues")
    ax2.set_xticks([0, 1], labels=["Pred Normal (0)", "Pred Risk (1)"])
    ax2.set_yticks([0, 1], labels=["Actual Normal (0)", "Actual Risk (1)"])
    ax2.set_title(
        f"Champion Confusion Matrix (tau* = {champ.optimal_threshold:.2f})",
        fontsize=11,
        fontweight="bold",
    )
    thresh_val = cm_matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            val = cm_matrix[i, j]
            color = "white" if val > thresh_val else "#0f172a"
            ax2.text(j, i, f"{val}", ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(db_cm_path, bbox_inches="tight")
    plt.close(fig)
    generated["dbscan_and_confusion"] = db_cm_path

    return generated
