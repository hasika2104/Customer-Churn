"""Main entry point for the Customer Churn & Retention Intelligence Platform (Streamlit)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    ALL_MODELS_METRICS_PATH,
    BEST_MODEL_PATH,
    DATA_QUALITY_REPORT_PATH,
    DEFAULT_HIGH_RISK_THRESHOLD,
    DEFAULT_LOW_RISK_THRESHOLD,
    EXPLAINABILITY_PATH,
    SCORED_DATA_PATH,
    SEGMENTATION_SUMMARY_PATH,
)
from src.retention.strategy import apply_risk_and_retention
from src.ui.pages_part1 import (
    render_churn_analytics,
    render_customer_analytics,
    render_executive_overview,
    render_high_risk_monitor,
    render_predictive_analytics,
)
from src.ui.pages_part2 import (
    render_cohort_revenue_analytics,
    render_data_quality_sql_lab,
    render_retention_strategy,
    render_what_if_simulator,
)
from src.utils.theme import inject_saas_theme

st.set_page_config(
    page_title="Customer Churn & Retention Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_scored_data() -> pd.DataFrame:
    return pd.read_csv(SCORED_DATA_PATH)


@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_model_pipeline():
    return joblib.load(BEST_MODEL_PATH)


def main() -> None:
    inject_saas_theme()

    # Check artifacts exist
    required = [
        SCORED_DATA_PATH, BEST_MODEL_PATH, ALL_MODELS_METRICS_PATH,
        SEGMENTATION_SUMMARY_PATH, EXPLAINABILITY_PATH, DATA_QUALITY_REPORT_PATH,
    ]
    missing = [str(p.name) for p in required if not p.exists()]
    if missing:
        st.error(
            f"Missing pipeline artifacts: {missing}. Run `python scripts/run_pipeline.py` first to generate data, models, and SQLite DB."
        )
        st.stop()

    raw_scored_df = load_scored_data()
    model_pipe = load_model_pipeline()
    model_metrics = load_json_artifact(str(ALL_MODELS_METRICS_PATH))
    seg_summary = load_json_artifact(str(SEGMENTATION_SUMMARY_PATH))
    explainability = load_json_artifact(str(EXPLAINABILITY_PATH))
    quality_report = load_json_artifact(str(DATA_QUALITY_REPORT_PATH))

    # Sidebar Navigation & Controls
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 4px 2px 10px 2px;">
                <div style="font-size:0.70rem;font-weight:700;letter-spacing:0.10em;color:#60A5FA;text-transform:uppercase;">Analytics Platform</div>
                <div style="font-size:1.18rem;font-weight:800;color:#FFFFFF;line-height:1.2;margin-top:2px;">Churn & Retention<br>Intelligence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        pages = [
            "1. Executive Overview",
            "2. Customer Analytics",
            "3. Churn Analytics",
            "4. Predictive Analytics",
            "5. High-Risk Monitor",
            "6. Retention Strategy",
            "7. What-If Simulator",
            "8. Cohort & Revenue",
            "9. Data Quality & SQL Lab",
        ]
        page = st.radio("Navigation", pages, label_visibility="collapsed")

        st.divider()
        st.markdown("**Global Filters**")
        contract_filter = st.multiselect(
            "Contract Type",
            options=["Month-to-month", "One year", "Two year"],
            default=["Month-to-month", "One year", "Two year"],
        )
        internet_filter = st.multiselect(
            "Internet Service",
            options=["Fiber optic", "DSL", "No"],
            default=["Fiber optic", "DSL", "No"],
        )
        payment_filter = st.multiselect(
            "Payment Method",
            options=sorted(raw_scored_df["PaymentMethod"].unique().tolist()),
            default=sorted(raw_scored_df["PaymentMethod"].unique().tolist()),
        )
        tenure_opts = ["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"]
        tenure_filter = st.multiselect("Tenure Band", options=tenure_opts, default=tenure_opts)

        st.divider()
        st.markdown("**Operational Risk Thresholds**")
        low_thr = st.slider("Low / Medium Cutoff", 0.15, 0.50, DEFAULT_LOW_RISK_THRESHOLD, 0.05)
        high_thr = st.slider("Medium / High Cutoff", 0.50, 0.85, DEFAULT_HIGH_RISK_THRESHOLD, 0.05)
        if low_thr >= high_thr:
            st.error("Low cutoff must be below High cutoff.")
            low_thr, high_thr = DEFAULT_LOW_RISK_THRESHOLD, DEFAULT_HIGH_RISK_THRESHOLD

        st.caption(f"Dataset: IBM Telco (n = {len(raw_scored_df):,})  \nModel: {model_metrics['best_model_name']}")

    # Apply global filters & dynamic operational thresholds
    mask = (
        raw_scored_df["Contract"].isin(contract_filter)
        & raw_scored_df["InternetService"].isin(internet_filter)
        & raw_scored_df["PaymentMethod"].isin(payment_filter)
        & raw_scored_df["tenure_group"].isin(tenure_filter)
    )
    filtered_df = raw_scored_df.loc[mask].copy()
    if not filtered_df.empty:
        if low_thr != DEFAULT_LOW_RISK_THRESHOLD or high_thr != DEFAULT_HIGH_RISK_THRESHOLD:
            filtered_df = apply_risk_and_retention(filtered_df, low_threshold=low_thr, high_threshold=high_thr)

    # Route pages
    if page.startswith("1."):
        render_executive_overview(filtered_df, raw_scored_df, low_thr, high_thr, model_metrics)
    elif page.startswith("2."):
        render_customer_analytics(filtered_df, seg_summary)
    elif page.startswith("3."):
        render_churn_analytics(filtered_df)
    elif page.startswith("4."):
        render_predictive_analytics(filtered_df, model_pipe, model_metrics, explainability, low_thr, high_thr)
    elif page.startswith("5."):
        render_high_risk_monitor(filtered_df, model_pipe, low_thr, high_thr)
    elif page.startswith("6."):
        render_retention_strategy(filtered_df)
    elif page.startswith("7."):
        render_what_if_simulator(filtered_df, model_pipe, low_thr, high_thr)
    elif page.startswith("8."):
        render_cohort_revenue_analytics(filtered_df, low_thr, high_thr)
    elif page.startswith("9."):
        render_data_quality_sql_lab(quality_report)


if __name__ == "__main__":
    main()
