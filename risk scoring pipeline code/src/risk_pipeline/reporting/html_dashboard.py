"""Self-contained interactive HTML5 dashboard for risk scoring and evaluation results."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from risk_pipeline.data.validator import DatasetSummary
from risk_pipeline.evaluation.metrics import EvaluationReport
from risk_pipeline.models.dbscan_analyzer import DBSCANAnalysisResult


def _safe_json_for_script(payload: Any) -> str:
    return json.dumps(payload).replace("</", "<\\/")


def generate_html_dashboard(
    dataset_summary: DatasetSummary,
    eval_report: EvaluationReport,
    dbscan_result: DBSCANAnalysisResult,
    sample_scored_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Render an offline-safe, interactive HTML evaluation & risk scoring dashboard."""
    champ = next(m for m in eval_report.models if m.is_champion)
    cm = champ.holdout_metrics_tuned["confusion_matrix"]

    leaderboard_rows_html = []
    for m in eval_report.models:
        badge = '<span class="badge badge-champ">Champion</span>' if m.is_champion else ""
        db_tag = "Yes" if m.uses_dbscan else "No"
        hm = m.holdout_metrics_tuned
        cv = m.cv_metrics
        leaderboard_rows_html.append(
            f"""
            <tr class="{'champ-row' if m.is_champion else ''}">
              <td><strong>{html.escape(m.name)}</strong> {badge}</td>
              <td>{db_tag}</td>
              <td>{cv['cv_f1_mean']:.4f} &plusmn; {cv['cv_f1_std']:.4f}</td>
              <td>{cv['cv_roc_auc_mean']:.4f}</td>
              <td>{cv['cv_pr_auc_mean']:.4f}</td>
              <td>{m.optimal_threshold:.2f}</td>
              <td><strong>{hm['f1']:.4f}</strong></td>
              <td>{hm['roc_auc']:.4f}</td>
              <td>{hm['pr_auc']:.4f}</td>
              <td>{hm['precision']:.4f}</td>
              <td>{hm['recall']:.4f}</td>
            </tr>
            """
        )

    driver_rows_html = []
    for d in eval_report.feature_drivers[:10]:
        driver_rows_html.append(
            f"""
            <tr>
              <td><code>{html.escape(d['feature'])}</code></td>
              <td>{d['importance']:.4f}</td>
              <td>{d['signed_weight']:.4f}</td>
              <td>{html.escape(d['direction'])}</td>
            </tr>
            """
        )

    dbscan_rows_html = []
    for row in dbscan_result.grid_summary[:12]:
        sil = f"{row['silhouette_non_noise']:.4f}" if row["silhouette_non_noise"] is not None else "N/A"
        dbscan_rows_html.append(
            f"""
            <tr>
              <td>{row['eps']:.2f}</td>
              <td>{row['min_samples']}</td>
              <td>{row['n_clusters']}</td>
              <td>{row['noise_count']} ({row['noise_ratio']:.1%})</td>
              <td>{sil}</td>
              <td>{row['risk_rate_in_noise']:.1%}</td>
              <td>{row['anomaly_risk_enrichment']:.2f}x</td>
            </tr>
            """
        )

    # Prepare representative 60-row holdout preview covering anomalies, high/med risk, and low risk
    high_or_anom = sample_scored_df[
        (sample_scored_df["dbscan_anomaly_flag"]) | (sample_scored_df["predicted_risk"] == 1)
    ].head(25)
    remaining = sample_scored_df.drop(index=high_or_anom.index).head(60 - len(high_or_anom))
    preview_df = (
        pd.concat([high_or_anom, remaining])
        .sort_values("risk_probability", ascending=False)
        .reset_index(drop=True)
    )
    sample_records = []
    for idx, row in preview_df.iterrows():
        sample_records.append(
            {
                "id": int(idx + 1),
                "annual_income": None if pd.isna(row.get("annual_income")) else round(float(row["annual_income"]), 0),
                "debt_to_income": None if pd.isna(row.get("debt_to_income")) else round(float(row["debt_to_income"]), 3),
                "credit_utilization": None
                if pd.isna(row.get("credit_utilization"))
                else round(float(row["credit_utilization"]), 3),
                "num_late_payments": None
                if pd.isna(row.get("num_late_payments"))
                else int(row["num_late_payments"]),
                "risk_probability": float(row["risk_probability"]),
                "risk_score": float(row["risk_score"]),
                "predicted_risk": int(row["predicted_risk"]),
                "actual_risk": int(row["actual_risk"]) if "actual_risk" in row else None,
                "risk_tier": str(row["risk_tier"]),
                "dbscan_anomaly_flag": bool(row["dbscan_anomaly_flag"]),
                "dbscan_norm_distance": float(row["dbscan_norm_distance"]),
            }
        )

    sweep_json = _safe_json_for_script(eval_report.threshold_sweep)
    records_json = _safe_json_for_script(sample_records)
    init_threshold = champ.optimal_threshold

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Predictive Classification &amp; Risk Scoring Pipeline — Report</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --primary: #1d4ed8;
      --teal: #0f766e;
      --amber: #b45309;
      --danger: #b91c1c;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 28px 24px 48px;
    }}
    header {{
      background: linear-gradient(135deg, #0f172a, #1e3a8a);
      color: #ffffff;
      padding: 26px 28px;
      border-radius: 14px;
      margin-bottom: 24px;
    }}
    header h1 {{ margin: 0 0 6px; font-size: 1.65rem; }}
    header p {{ margin: 0; color: #cbd5e1; font-size: 0.95rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 14px;
      margin-bottom: 24px;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 18px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{ font-size: 0.78rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }}
    .kpi-value {{ font-size: 1.55rem; font-weight: 700; margin-top: 4px; color: var(--text); }}
    .kpi-sub {{ font-size: 0.82rem; color: var(--muted); margin-top: 2px; }}
    .section {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px 22px;
      margin-bottom: 22px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .section h2 {{ margin: 0 0 14px; font-size: 1.18rem; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      padding: 10px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
    }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    tr.champ-row {{ background: #eff6ff; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }}
    .badge-champ {{ background: #dbeafe; color: #1e40af; }}
    .tier-Critical {{ background: #fee2e2; color: #991b1b; }}
    .tier-High {{ background: #ffedd5; color: #9a3412; }}
    .tier-Medium {{ background: #fef3c7; color: #92400e; }}
    .tier-Low {{ background: #dcfce7; color: #166534; }}
    .anom-yes {{ background: #f3e8ff; color: #6b21a8; }}
    .plots-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 18px;
    }}
    .plot-card {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      background: #ffffff;
    }}
    .plot-card img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 6px;
    }}
    .controls-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 18px;
      align-items: center;
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 14px;
    }}
    .live-metrics {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
      gap: 12px;
      margin-top: 12px;
    }}
    .live-box {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
      gap: 20px;
    }}
    select, input[type="range"] {{ padding: 6px 8px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Predictive Classification &amp; Risk Scoring Pipeline</h1>
      <p>
        End-to-End Tabular ML Benchmark: Logistic Regression, Decision Trees &amp; Inductive DBSCAN Anomaly Detection
        &bull; Stratified {champ.cv_metrics.get('cv_f1_mean', 0):.4f} CV F1 &bull; Holdout Imbalance {dataset_summary.positive_rate:.2%} ({dataset_summary.imbalance_ratio:.1f}:1)
      </p>
    </header>

    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Champion Model</div>
        <div class="kpi-value" style="font-size:1.15rem;">{html.escape(champ.name)}</div>
        <div class="kpi-sub">Selected via Stratified CV</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Holdout F1-Score</div>
        <div class="kpi-value">{champ.holdout_metrics_tuned['f1']:.4f}</div>
        <div class="kpi-sub">At tuned tau* = {champ.optimal_threshold:.2f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Holdout AUC-ROC</div>
        <div class="kpi-value">{champ.holdout_metrics_tuned['roc_auc']:.4f}</div>
        <div class="kpi-sub">Ranking separability</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Holdout PR-AUC</div>
        <div class="kpi-value">{champ.holdout_metrics_tuned['pr_auc']:.4f}</div>
        <div class="kpi-sub">Baseline rate: {dataset_summary.positive_rate:.2%}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Precision / Recall</div>
        <div class="kpi-value">{champ.holdout_metrics_tuned['precision']:.2%} / {champ.holdout_metrics_tuned['recall']:.2%}</div>
        <div class="kpi-sub">TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">DBSCAN Anomalies (Test)</div>
        <div class="kpi-value">{dbscan_result.test_summary['anomaly_count']} / {dbscan_result.test_summary['n_samples']}</div>
        <div class="kpi-sub">Risk enrichment: {dbscan_result.test_summary['anomaly_risk_enrichment']:.2f}x</div>
      </div>
    </section>

    <section class="section">
      <h2>1. Stratified Cross-Validation &amp; Holdout Model Leaderboard</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Model Pipeline</th>
              <th>DBSCAN</th>
              <th>CV F1 (Mean &plusmn; Std)</th>
              <th>CV AUC-ROC</th>
              <th>CV PR-AUC</th>
              <th>Tuned tau*</th>
              <th>Test F1</th>
              <th>Test AUC-ROC</th>
              <th>Test PR-AUC</th>
              <th>Test Precision</th>
              <th>Test Recall</th>
            </tr>
          </thead>
          <tbody id="leaderboard-body">
            {''.join(leaderboard_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <h2>2. Interactive Precision-Recall Threshold Explorer</h2>
      <div class="controls-bar">
        <label for="threshold-slider"><strong>Decision Threshold (&tau;):</strong></label>
        <input id="threshold-slider" type="range" min="0.05" max="0.95" step="0.01" value="{init_threshold:.2f}" style="width:280px;" />
        <span>Selected &tau; = <strong id="live-threshold">{init_threshold:.2f}</strong></span>
      </div>
      <div class="live-metrics">
        <div class="live-box">
          <div class="kpi-label">Precision</div>
          <div class="kpi-value" style="font-size:1.25rem;" id="live-precision">-</div>
        </div>
        <div class="live-box">
          <div class="kpi-label">Recall</div>
          <div class="kpi-value" style="font-size:1.25rem;" id="live-recall">-</div>
        </div>
        <div class="live-box">
          <div class="kpi-label">F1-Score</div>
          <div class="kpi-value" style="font-size:1.25rem;" id="live-f1">-</div>
        </div>
        <div class="live-box">
          <div class="kpi-label">Flagged Rate</div>
          <div class="kpi-value" style="font-size:1.25rem;" id="live-flagged">-</div>
        </div>
      </div>
    </section>

    <section class="section">
      <h2>3. Diagnostic Evaluation Charts</h2>
      <div class="plots-grid">
        <div class="plot-card">
          <img src="../plots/roc_curves.png" alt="ROC Curves" />
        </div>
        <div class="plot-card">
          <img src="../plots/pr_curves.png" alt="Precision-Recall Curves" />
        </div>
        <div class="plot-card">
          <img src="../plots/threshold_tradeoff.png" alt="Threshold Trade-off" />
        </div>
        <div class="plot-card">
          <img src="../plots/dbscan_k_distance_and_confusion.png" alt="DBSCAN k-Distance and Confusion Matrix" />
        </div>
      </div>
    </section>

    <div class="two-col">
      <section class="section">
        <h2>4. Top Feature Risk Drivers ({html.escape(champ.family)})</h2>
        <table>
          <thead>
            <tr>
              <th>Feature</th>
              <th>Importance</th>
              <th>Weight</th>
              <th>Direction</th>
            </tr>
          </thead>
          <tbody>
            {''.join(driver_rows_html)}
          </tbody>
        </table>
      </section>

      <section class="section">
        <h2>5. DBSCAN Sensitivity Sweep (Train Split)</h2>
        <table>
          <thead>
            <tr>
              <th>eps</th>
              <th>min_samples</th>
              <th>Clusters</th>
              <th>Noise (%)</th>
              <th>Silhouette</th>
              <th>Risk in Noise</th>
              <th>Enrichment</th>
            </tr>
          </thead>
          <tbody>
            {''.join(dbscan_rows_html)}
          </tbody>
        </table>
      </section>
    </div>

    <section class="section">
      <h2>6. Scored Holdout Records &amp; Anomaly Alerts</h2>
      <div class="controls-bar">
        <label for="tier-filter"><strong>Risk Tier:</strong></label>
        <select id="tier-filter">
          <option value="All">All Tiers</option>
          <option value="Critical">Critical</option>
          <option value="High">High</option>
          <option value="Medium">Medium</option>
          <option value="Low">Low</option>
        </select>
        <label>
          <input id="anomaly-only" type="checkbox" />
          <strong>DBSCAN Anomalies Only</strong>
        </label>
        <span id="records-count" style="color:var(--muted); font-size:0.88rem;"></span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Income</th>
              <th>DTI</th>
              <th>Utilization</th>
              <th>Late Pmts</th>
              <th>Risk Prob</th>
              <th>Risk Score (0-100)</th>
              <th>Risk Tier</th>
              <th>Pred / Actual</th>
              <th>DBSCAN Anomaly</th>
              <th>Norm Dist</th>
            </tr>
          </thead>
          <tbody id="predictions-body"></tbody>
        </table>
      </div>
    </section>
  </div>

  <script>
    const SWEEP = {sweep_json};
    const RECORDS = {records_json};

    function updateThresholdMetrics(tauVal) {{
      const tau = parseFloat(tauVal);
      document.getElementById("live-threshold").textContent = tau.toFixed(2);
      let closest = SWEEP[0];
      let minDiff = Math.abs(SWEEP[0].threshold - tau);
      for (const row of SWEEP) {{
        const diff = Math.abs(row.threshold - tau);
        if (diff < minDiff) {{
          minDiff = diff;
          closest = row;
        }}
      }}
      document.getElementById("live-precision").textContent = (closest.precision * 100).toFixed(1) + "%";
      document.getElementById("live-recall").textContent = (closest.recall * 100).toFixed(1) + "%";
      document.getElementById("live-f1").textContent = closest.f1.toFixed(4);
      document.getElementById("live-flagged").textContent = (closest.flagged_rate * 100).toFixed(1) + "%";
    }}

    function renderPredictions() {{
      const tier = document.getElementById("tier-filter").value;
      const anomOnly = document.getElementById("anomaly-only").checked;
      const filtered = RECORDS.filter(r => {{
        if (tier !== "All" && r.risk_tier !== tier) return false;
        if (anomOnly && !r.dbscan_anomaly_flag) return false;
        return true;
      }});
      document.getElementById("records-count").textContent = `Showing ${{filtered.length}} of ${{RECORDS.length}} preview records`;
      const tbody = document.getElementById("predictions-body");
      tbody.innerHTML = filtered.map(r => `
        <tr>
          <td>${{r.id}}</td>
          <td>${{r.annual_income === null ? "N/A" : "$" + r.annual_income.toLocaleString()}}</td>
          <td>${{r.debt_to_income === null ? "N/A" : r.debt_to_income.toFixed(3)}}</td>
          <td>${{r.credit_utilization === null ? "N/A" : r.credit_utilization.toFixed(3)}}</td>
          <td>${{r.num_late_payments === null ? "N/A" : r.num_late_payments}}</td>
          <td>${{r.risk_probability.toFixed(4)}}</td>
          <td><strong>${{r.risk_score.toFixed(1)}}</strong></td>
          <td><span class="badge tier-${{r.risk_tier}}">${{r.risk_tier}}</span></td>
          <td>${{r.predicted_risk}} / ${{r.actual_risk === null ? "-" : r.actual_risk}}</td>
          <td>${{r.dbscan_anomaly_flag ? '<span class="badge anom-yes">Anomaly</span>' : 'Inlier'}}</td>
          <td>${{r.dbscan_norm_distance.toFixed(2)}}x</td>
        </tr>
      `).join("");
    }}

    const slider = document.getElementById("threshold-slider");
    slider.addEventListener("input", e => updateThresholdMetrics(e.target.value));
    document.getElementById("tier-filter").addEventListener("change", renderPredictions);
    document.getElementById("anomaly-only").addEventListener("change", renderPredictions);

    updateThresholdMetrics(slider.value);
    renderPredictions();
  </script>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
