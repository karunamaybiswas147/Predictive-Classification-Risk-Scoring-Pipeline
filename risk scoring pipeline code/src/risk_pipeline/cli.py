"""Command-line interface for training, evaluating, and scoring risk models."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.base import clone

from risk_pipeline.config import PipelineConfig, load_config
from risk_pipeline.data import load_and_split
from risk_pipeline.evaluation import evaluate_models, generate_diagnostic_plots
from risk_pipeline.features import build_preprocessor
from risk_pipeline.inference.scorer import RiskModelBundle, load_bundle, save_bundle, score_dataframe
from risk_pipeline.models import analyze_dbscan_on_training_data, train_and_select_models
from risk_pipeline.reporting import generate_html_dashboard


def run_training_pipeline(config: PipelineConfig) -> dict[str, Any]:
    """Execute full end-to-end training, DBSCAN diagnostics, evaluation, and reporting."""
    artifacts_dir = config.project.artifacts_dir
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_and_split(config)
    summary = loaded.summary

    preprocessor = build_preprocessor(
        numeric_columns=summary.numeric_columns,
        categorical_columns=summary.categorical_columns,
        scaler_type=config.preprocessing.scaler,
    )

    dbscan_result = analyze_dbscan_on_training_data(
        preprocessor=preprocessor,
        X_train=loaded.X_train,
        y_train=loaded.y_train,
        X_test=loaded.X_test,
        y_test=loaded.y_test,
        config=config,
    )

    training_output = train_and_select_models(
        preprocessor=preprocessor,
        X_train=loaded.X_train,
        y_train=loaded.y_train,
        config=config,
    )

    eval_report = evaluate_models(
        training_output=training_output,
        X_test=loaded.X_test,
        y_test=loaded.y_test,
        config=config,
    )

    # Fit standalone preprocessor copy on X_train so bundle always supports DBSCAN scoring
    db_prep_fitted = clone(preprocessor)
    db_prep_fitted.fit(loaded.X_train)

    champion_cand = training_output.champion
    bundle = RiskModelBundle(
        champion_name=champion_cand.name,
        champion_pipeline=champion_cand.fitted_pipeline,
        optimal_threshold=champion_cand.oof_optimal_threshold,
        feature_columns=list(loaded.X_train.columns),
        target_column=summary.target_column,
        dbscan_preprocessor=db_prep_fitted,
        dbscan_model=dbscan_result.inductive_model,
    )
    bundle_path = save_bundle(bundle, artifacts_dir / "models" / "champion_bundle.joblib")

    # Score holdout test records for sample output & dashboard
    scored_test = score_dataframe(bundle, loaded.X_test)
    scored_test["actual_risk"] = loaded.y_test.to_numpy(dtype=int)
    scored_csv_path = artifacts_dir / "sample_scored_output.csv"
    scored_test.to_csv(scored_csv_path, index=False)

    plot_paths = generate_diagnostic_plots(
        eval_report=eval_report,
        dbscan_result=dbscan_result,
        positive_rate=summary.positive_rate,
        plots_dir=artifacts_dir / "plots",
    )

    dashboard_path = generate_html_dashboard(
        dataset_summary=summary,
        eval_report=eval_report,
        dbscan_result=dbscan_result,
        sample_scored_df=scored_test,
        output_path=artifacts_dir / "report" / "risk_pipeline_report.html",
    )

    summary_payload: dict[str, Any] = {
        "project": config.project.name,
        "dataset": asdict(summary),
        "split": {
            "train_rows": int(len(loaded.X_train)),
            "test_rows": int(len(loaded.X_test)),
            "train_positive_rate": round(float(loaded.y_train.mean()), 4),
            "test_positive_rate": round(float(loaded.y_test.mean()), 4),
        },
        "dbscan": {
            "configured_eps": dbscan_result.configured_eps,
            "configured_min_samples": dbscan_result.configured_min_samples,
            "suggested_eps_p95": dbscan_result.suggested_eps_p95,
            "train_summary": dbscan_result.train_summary,
            "test_summary": dbscan_result.test_summary,
        },
        "champion": eval_report.champion_name,
        "models": [
            {
                "name": m.name,
                "family": m.family,
                "uses_dbscan": m.uses_dbscan,
                "is_champion": m.is_champion,
                "best_params": m.best_params,
                "cv_metrics": m.cv_metrics,
                "optimal_threshold": m.optimal_threshold,
                "holdout_metrics_tuned": m.holdout_metrics_tuned,
                "holdout_metrics_default": m.holdout_metrics_default,
            }
            for m in eval_report.models
        ],
        "top_feature_drivers": eval_report.feature_drivers,
        "artifacts": {
            "model_bundle": str(bundle_path),
            "scored_csv": str(scored_csv_path),
            "dashboard_html": str(dashboard_path),
            "plots": {k: str(v) for k, v in plot_paths.items()},
        },
    }

    summary_path = artifacts_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    summary_payload["artifacts"]["evaluation_summary"] = str(summary_path)

    _print_console_summary(summary_payload, scored_test)
    return summary_payload


def _print_console_summary(payload: dict[str, Any], scored_test: pd.DataFrame) -> None:
    ds = payload["dataset"]
    print("\n" + "=" * 78)
    print(f" {payload['project']}")
    print("=" * 78)
    print(
        f"Dataset: {ds['n_rows']} rows x {ds['n_features']} features | "
        f"Positives: {ds['positive_count']} ({ds['positive_rate']:.2%}) | "
        f"Imbalance: {ds['imbalance_ratio']:.1f}:1"
    )
    print(
        f"Split: Train={payload['split']['train_rows']} ({payload['split']['train_positive_rate']:.2%}) | "
        f"Holdout Test={payload['split']['test_rows']} ({payload['split']['test_positive_rate']:.2%})"
    )
    db_test = payload["dbscan"]["test_summary"]
    print(
        f"DBSCAN (eps={payload['dbscan']['configured_eps']}, min_samples={payload['dbscan']['configured_min_samples']}): "
        f"Holdout Anomalies={db_test['anomaly_count']}/{db_test['n_samples']} "
        f"(Risk Rate={db_test['risk_rate_in_anomalies']:.2%}, Enrichment={db_test['anomaly_risk_enrichment']:.2f}x)"
    )

    print("\nModel Leaderboard (Stratified CV -> Untouched Holdout Test):")
    header = (
        f"{'Model':<32} {'CV-F1':>7} {'CV-AUC':>7} {'tau*':>6} "
        f"{'Test-F1':>8} {'Test-AUC':>9} {'PR-AUC':>8} {'Prec':>7} {'Rec':>7}"
    )
    print(header)
    print("-" * len(header))
    for m in payload["models"]:
        tag = "*" if m["is_champion"] else " "
        cv = m["cv_metrics"]
        hm = m["holdout_metrics_tuned"]
        print(
            f"{tag}{m['name']:<31} "
            f"{cv['cv_f1_mean']:>7.4f} {cv['cv_roc_auc_mean']:>7.4f} {m['optimal_threshold']:>6.2f} "
            f"{hm['f1']:>8.4f} {hm['roc_auc']:>9.4f} {hm['pr_auc']:>8.4f} "
            f"{hm['precision']:>7.4f} {hm['recall']:>7.4f}"
        )

    print(f"\nChampion Selected: {payload['champion']}")
    print("Top 5 High-Risk Holdout Predictions (Sample Output):")
    candidate_feature_cols = [
        c for c in ["annual_income", "debt_to_income", "credit_utilization"] if c in scored_test.columns
    ]
    preview_cols = candidate_feature_cols + [
        "risk_probability",
        "risk_score",
        "risk_tier",
        "dbscan_anomaly_flag",
        "predicted_risk",
        "actual_risk",
    ]
    top_risk = scored_test.sort_values("risk_probability", ascending=False).head(5)[preview_cols]
    print(top_risk.to_string(index=False))
    print("\nArtifacts saved:")
    for key, val in payload["artifacts"].items():
        print(f"  - {key}: {val}")
    print("=" * 78 + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predictive Classification & Risk Scoring Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Train, tune, evaluate, and generate reports.")
    train_p.add_argument("--config", type=Path, default=Path("configs/pipeline_config.yaml"))

    score_p = sub.add_parser("score", help="Score new records with a trained champion model bundle.")
    score_p.add_argument("--bundle", type=Path, default=Path("artifacts/models/champion_bundle.joblib"))
    score_p.add_argument("--input-csv", type=Path, default=None)
    score_p.add_argument("--input-json", type=str, default=None)
    score_p.add_argument("--output-csv", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "train":
        cfg = load_config(args.config)
        run_training_pipeline(cfg)
    elif args.command == "score":
        bundle = load_bundle(args.bundle)
        if args.input_csv is not None:
            df_in = pd.read_csv(args.input_csv)
        elif args.input_json is not None:
            raw = json.loads(args.input_json)
            rows = raw if isinstance(raw, list) else [raw]
            df_in = pd.DataFrame(rows)
        else:
            raise ValueError("Provide either --input-csv or --input-json.")

        scored = score_dataframe(bundle, df_in)
        if args.output_csv is not None:
            args.output_csv.parent.mkdir(parents=True, exist_ok=True)
            scored.to_csv(args.output_csv, index=False)
            print(f"Saved {len(scored)} scored records to {args.output_csv}")
        else:
            print(scored.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
