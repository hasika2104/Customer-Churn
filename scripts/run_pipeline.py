"""End-to-end orchestrator: clean -> EDA -> train ML -> explain -> segment -> retention -> SQL -> exports -> PDF."""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import SCORED_DATA_PATH, SQLITE_DB_PATH
from src.data_cleaning.pipeline import run_cleaning_pipeline
from src.eda.charts import generate_eda_figures
from src.explainability.explainer import compute_global_explainability
from src.prediction.trainer import train_and_evaluate_models
from src.reports.exporter import generate_csv_exports, generate_executive_pdf
from src.retention.strategy import apply_risk_and_retention
from src.segmentation.clustering import run_customer_segmentation
from src.sql_analytics.db import init_and_load_database, parse_sql_library, run_select_query


def main() -> None:
    print("[1/7] Running data cleaning & quality validation pipeline...")
    cleaned_df, quality_report = run_cleaning_pipeline()
    print(
        f"      Cleaned: {cleaned_df.shape[0]:,} rows x {cleaned_df.shape[1]} cols | "
        f"Missing after cleaning: {quality_report['missing_values_after_cleaning']}"
    )

    print("[2/7] Generating EDA Matplotlib/Seaborn report figures...")
    eda_figs = generate_eda_figures(cleaned_df)
    print(f"      Saved {len(eda_figs)} EDA figures.")

    print("[3/7] Training & evaluating 4 churn prediction models (leak-free 5-fold CV)...")
    best_pipe, oof_probs, model_metrics = train_and_evaluate_models(cleaned_df)
    scored_df = cleaned_df.copy()
    scored_df["churn_probability"] = oof_probs.round(4)
    print(f"      Best model: {model_metrics['best_model_name']}")
    for m in model_metrics["models"]:
        print(
            f"        - {m['model_name']:20s} | ROC-AUC={m['roc_auc']:.3f} | "
            f"PR-AUC={m['pr_auc']:.3f} | Recall={m['recall']:.3f} | "
            f"Precision={m['precision']:.3f} | F1={m['f1_score']:.3f} | Acc={m['accuracy']:.3f}"
        )

    print("[4/7] Computing global explainability (SHAP / fallback)...")
    explain_summary = compute_global_explainability(best_pipe, cleaned_df)
    print(f"      Method: {explain_summary['method']}")
    print(f"      Top 5 features: {[x['feature'] for x in explain_summary['top_features'][:5]]}")

    print("[5/7] Running K-Means customer segmentation...")
    scored_df, seg_summary = run_customer_segmentation(scored_df, n_clusters=4)
    print(
        f"      k={seg_summary['selected_k']} | Silhouette={seg_summary['silhouette_score']:.3f} | "
        f"DB={seg_summary['davies_bouldin_index']:.3f}"
    )
    for seg in seg_summary["segments"]:
        print(
            f"        - {seg['segment_name']:30s}: {seg['count']:4d} ({seg['share_pct']:4.1f}%) | "
            f"Churn={seg['actual_churn_rate_pct']:4.1f}% | AvgCharge=${seg['avg_monthly_charges']:5.2f} | "
            f"AvgTenure={seg['avg_tenure']:4.1f}m"
        )

    print("[6/7] Applying risk categories, priority tiers & saving scored dataset + SQLite DB...")
    scored_df = apply_risk_and_retention(scored_df)
    scored_df.to_csv(SCORED_DATA_PATH, index=False)
    db_path = init_and_load_database(cleaned_df, scored_df, db_path=SQLITE_DB_PATH)
    queries = parse_sql_library()
    ok_count = 0
    for q in queries:
        res = run_select_query(q["sql"], db_path=db_path)
        assert res is not None, f"Query {q['id']} returned None"
        ok_count += 1
    print(f"      Verified {ok_count}/{len(queries)} SQL queries against {db_path.name}.")

    print("[7/7] Generating CSV exports & Executive PDF report...")
    csv_paths = generate_csv_exports(scored_df, seg_summary, model_metrics)
    pdf_path = generate_executive_pdf(scored_df, seg_summary, model_metrics, explain_summary)
    print(f"      Generated {len(csv_paths)} CSV exports and PDF: {pdf_path.name}")
    print("\nPipeline complete!")


if __name__ == "__main__":
    main()
