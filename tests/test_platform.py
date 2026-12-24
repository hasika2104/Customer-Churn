"""Automated test suite validating cleaning, KPIs, SQL, ML, segmentation, risk, and exports."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    ALL_MODELS_METRICS_PATH,
    BEST_MODEL_PATH,
    CLEANED_DATA_PATH,
    DATA_QUALITY_REPORT_PATH,
    EXPORTS_DIR,
    RAW_DATA_PATH,
    SCORED_DATA_PATH,
    SEGMENTATION_SUMMARY_PATH,
    SQLITE_DB_PATH,
)
from src.analytics.kpis import compute_kpis, compute_tenure_survival_table
from src.data_cleaning.pipeline import clean_dataset, load_raw_data, validate_cleaned_data
from src.prediction.trainer import predict_churn_probability
from src.retention.strategy import (
    apply_risk_and_retention,
    assign_risk_category,
    simulate_what_if_scenario,
    summarize_priority_tiers,
)
from src.sql_analytics.db import parse_sql_library, run_select_query


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_raw_data(RAW_DATA_PATH)


@pytest.fixture(scope="module")
def scored_df() -> pd.DataFrame:
    return pd.read_csv(SCORED_DATA_PATH)


@pytest.fixture(scope="module")
def best_model():
    return joblib.load(BEST_MODEL_PATH)


# --- 1. Data Cleaning & Validation ---
def test_raw_dataset_preserved_and_non_empty(raw_df: pd.DataFrame) -> None:
    assert raw_df.shape == (7043, 21)
    assert raw_df["customerID"].is_unique


def test_cleaning_pipeline_handles_blank_total_charges(raw_df: pd.DataFrame) -> None:
    cleaned, report = clean_dataset(raw_df)
    assert cleaned["TotalCharges"].isnull().sum() == 0
    assert pd.api.types.is_numeric_dtype(cleaned["TotalCharges"])
    assert report["invalid_total_charges_raw"]["total"] == 11
    assert report["invalid_total_charges_raw"]["with_tenure_zero"] == 11
    assert report["missing_values_after_cleaning"] == 0
    assert report["duplicate_rows_raw"] == 0
    assert validate_cleaned_data(cleaned)["all_passed"] is True
    # Ensure tenure=0 imputed rows got 0.00
    assert (cleaned.loc[cleaned["tenure"] == 0, "TotalCharges"] == 0.0).all()


def test_cleaned_csv_exists_and_matches_schema() -> None:
    assert CLEANED_DATA_PATH.exists()
    assert DATA_QUALITY_REPORT_PATH.exists()
    df = pd.read_csv(CLEANED_DATA_PATH)
    assert len(df) == 7043
    assert df.isnull().sum().sum() == 0


# --- 2. KPI Calculations & Revenue-at-Risk ---
def test_kpi_formulas_are_exact(scored_df: pd.DataFrame) -> None:
    kpis = compute_kpis(scored_df, low_threshold=0.35, high_threshold=0.65)
    assert kpis["total_customers"] == 7043
    assert kpis["active_customers"] + kpis["churned_customers"] == kpis["total_customers"]
    expected_churn_rate = round(kpis["churned_customers"] / kpis["total_customers"] * 100.0, 2)
    assert kpis["churn_rate_pct"] == expected_churn_rate
    assert round(kpis["churn_rate_pct"] + kpis["retention_rate_pct"], 2) == 100.0
    assert round(kpis["active_mrr"] + kpis["churned_mrr"], 2) == round(kpis["total_mrr"], 2)
    # Active Revenue at Risk must NOT exceed Active MRR
    assert 0 <= kpis["high_risk_revenue_at_risk"] <= kpis["active_mrr"]
    assert 0 <= kpis["expected_revenue_at_risk"] <= kpis["active_mrr"]


def test_kpi_handles_empty_dataframe() -> None:
    empty = pd.DataFrame(columns=["customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges"])
    kpis = compute_kpis(empty)
    assert kpis["total_customers"] == 0
    assert kpis["churn_rate_pct"] == 0.0
    assert kpis["expected_revenue_at_risk"] == 0.0


def test_tenure_survival_table_sums_to_total(scored_df: pd.DataFrame) -> None:
    surv = compute_tenure_survival_table(scored_df)
    assert surv["customers"].sum() == len(scored_df)
    assert ((surv["churn_rate_pct"] + surv["retention_rate_pct"]).round(1) == 100.0).all()


# --- 3. Customer Segmentation ---
def test_segmentation_quality_and_completeness(scored_df: pd.DataFrame) -> None:
    summary = json.loads(SEGMENTATION_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert summary["selected_k"] >= 3
    assert 0.1 < summary["silhouette_score"] < 1.0
    assert scored_df["segment_name"].isnull().sum() == 0
    assert scored_df["segment_name"].nunique() == summary["selected_k"]


# --- 4. Machine Learning Prediction & No Leakage ---
def test_model_metrics_and_no_accuracy_only_selection() -> None:
    metrics = json.loads(ALL_MODELS_METRICS_PATH.read_text(encoding="utf-8"))
    assert len(metrics["models"]) == 4
    names = {m["model_name"] for m in metrics["models"]}
    assert names == {"Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"}
    best = next(m for m in metrics["models"] if m["model_name"] == metrics["best_model_name"])
    assert best["roc_auc"] >= 0.80
    assert best["recall"] >= 0.70
    assert metrics["train_rows"] + metrics["test_rows"] == 7043


def test_prediction_pipeline_bounds_and_validation(best_model, scored_df: pd.DataFrame) -> None:
    sample = scored_df.head(10).copy()
    probs = predict_churn_probability(best_model, sample)
    assert len(probs) == 10
    assert np.all((probs >= 0.0) & (probs <= 1.0))


# --- 5. Risk Categorization, Retention & What-If Simulator ---
def test_risk_categorization_boundaries() -> None:
    assert assign_risk_category(0.10, 0.35, 0.65) == "Low Risk"
    assert assign_risk_category(0.35, 0.35, 0.65) == "Medium Risk"
    assert assign_risk_category(0.649, 0.35, 0.65) == "Medium Risk"
    assert assign_risk_category(0.65, 0.35, 0.65) == "High Risk"
    with pytest.raises(ValueError):
        assign_risk_category(0.5, 0.70, 0.50)


def test_priority_tiers_sum_matches_active(scored_df: pd.DataFrame) -> None:
    res = apply_risk_and_retention(scored_df, 0.35, 0.65)
    active = res[res["Churn"] == "No"]
    prio = summarize_priority_tiers(active)
    assert prio["customers"].sum() == len(active)
    assert round(prio["associated_mrr"].sum(), 1) == round(active["MonthlyCharges"].sum(), 1)


def test_what_if_simulator_returns_valid_scenario(best_model, scored_df: pd.DataFrame) -> None:
    active_hr = scored_df[(scored_df["Churn"] == "No") & (scored_df["Contract"] == "Month-to-month")].iloc[0]
    sim = simulate_what_if_scenario(
        best_model,
        active_hr,
        {"Contract": "Two year", "PaymentMethod": "Credit card (automatic)"},
    )
    assert 0.0 <= sim["before_probability"] <= 1.0
    assert 0.0 <= sim["after_probability"] <= 1.0
    assert sim["after_probability"] < sim["before_probability"]
    assert "not guarantee" in sim["disclaimer"].lower() or "does not" in sim["disclaimer"].lower() or "not" in sim["disclaimer"].lower()


# --- 6. SQL Analytics Library & Safety ---
def test_all_sql_queries_execute_cleanly() -> None:
    queries = parse_sql_library()
    assert len(queries) >= 15
    for q in queries:
        df_res = run_select_query(q["sql"], db_path=SQLITE_DB_PATH)
        assert isinstance(df_res, pd.DataFrame)
        assert len(df_res) > 0, f"Query {q['id']} returned 0 rows"


def test_sql_lab_blocks_write_statements() -> None:
    with pytest.raises(ValueError):
        run_select_query("DROP TABLE customers;", db_path=SQLITE_DB_PATH)
    with pytest.raises(ValueError):
        run_select_query("DELETE FROM customers WHERE 1=1;", db_path=SQLITE_DB_PATH)


# --- 7. Exports & PDF Report ---
def test_exports_and_pdf_exist() -> None:
    expected = [
        "high_risk_customers.csv",
        "customer_segments.csv",
        "kpi_summary.csv",
        "model_evaluation_report.csv",
        "retention_prioritization_report.csv",
        "Executive_Churn_Retention_Report.pdf",
    ]
    for fname in expected:
        fpath = EXPORTS_DIR / fname
        assert fpath.exists(), f"Missing export: {fname}"
        assert fpath.stat().st_size > 100


def test_exports_contain_valid_data_and_no_pii() -> None:
    hr = pd.read_csv(EXPORTS_DIR / "high_risk_customers.csv")
    assert len(hr) > 0
    assert {"customerID", "churn_probability", "expected_revenue_at_risk", "recommended_action"}.issubset(hr.columns)
    # Ensure no sensitive personal identifier column names leaked into exports
    forbidden_cols = {"email", "phone", "ssn", "name", "address", "dob"}
    assert forbidden_cols.isdisjoint({c.lower() for c in hr.columns})

    kpi_df = pd.read_csv(EXPORTS_DIR / "kpi_summary.csv")
    assert len(kpi_df) >= 10
    assert {"metric", "value"}.issubset(kpi_df.columns)


# --- 8. Streamlit Dashboard Smoke Test (All 9 Pages) ---
def test_all_nine_dashboard_pages_render_without_exceptions() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(BASE_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Page 1 raised exception: {at.exception}"

    nav_radio = at.sidebar.radio[0]
    for page_label in nav_radio.options:
        nav_radio.set_value(page_label)
        at.run()
        assert not at.exception, f"Page '{page_label}' raised exception: {at.exception}"
