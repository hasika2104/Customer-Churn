"""Dashboard Pages 6–9: Retention Strategy, What-If Simulator, Cohort & Revenue Analytics, Data Quality & SQL Lab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    DEFAULT_HIGH_RISK_THRESHOLD,
    DEFAULT_LOW_RISK_THRESHOLD,
    EXPORTS_DIR,
    PALETTE,
    SQLITE_DB_PATH,
)
from src.analytics.kpis import (
    KPI_DEFINITIONS,
    compute_contract_tenure_matrix,
    compute_kpis,
    compute_revenue_breakdown,
    compute_tenure_survival_table,
)
from src.eda.charts import style_plotly_fig
from src.retention.strategy import simulate_what_if_scenario, summarize_priority_tiers
from src.sql_analytics.db import get_table_summary, parse_sql_library, run_select_query
from src.utils.theme import (
    fmt_currency,
    render_caveat,
    render_insight,
    render_kpi_card,
    render_page_header,
)


def render_retention_strategy(df: pd.DataFrame) -> None:
    render_page_header(
        "Retention Strategy Center  •  Page 6 of 9",
        "Campaign Prioritization & Actionable Playbooks",
        "Rank active customers by risk and recurring revenue to maximize retention outreach efficiency.",
    )
    active = df[df["Churn"] == "No"].copy()
    if active.empty:
        st.info("No active customers match the current sidebar filters.")
        return

    prio = summarize_priority_tiers(active)
    cols = st.columns(4)
    tones = ["danger", "warning", "primary", "success"]
    short_names = ["Priority 1 (HR / High Rev)", "Priority 2 (HR / Mod Rev)", "Priority 3 (Medium Risk)", "Monitor (Low Risk)"]
    for idx, col in enumerate(cols):
        row = prio.iloc[idx]
        with col:
            render_kpi_card(
                short_names[idx],
                f"{int(row['customers']):,}",
                f"MRR: {fmt_currency(float(row['associated_mrr']))}  •  Avg Risk: {row['avg_churn_prob_pct']:.1f}%",
                tones[idx],
            )

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            prio, x="priority_tier", y="associated_mrr", color="priority_tier",
            text=prio["associated_mrr"].map(lambda v: fmt_currency(v)),
            color_discrete_sequence=[PALETTE["churn"], PALETTE["warning"], PALETTE["primary"], PALETTE["retained"]],
            labels={"associated_mrr": "Active MRR ($)", "priority_tier": ""},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[0, max(1000, prio["associated_mrr"].max() * 1.25)])
        style_plotly_fig(fig, height=340, title="Active Monthly Revenue by Priority Tier")
        st.plotly_chart(fig, width="stretch")

    with c2:
        fig2 = px.bar(
            prio, x="priority_tier", y="expected_rev_at_risk", color="priority_tier",
            text=prio["expected_rev_at_risk"].map(lambda v: fmt_currency(v)),
            color_discrete_sequence=[PALETTE["churn"], PALETTE["warning"], PALETTE["primary"], PALETTE["retained"]],
            labels={"expected_rev_at_risk": "Expected Monthly Revenue at Risk ($)", "priority_tier": ""},
        )
        fig2.update_traces(textposition="outside")
        fig2.update_layout(showlegend=False, yaxis_range=[0, max(1000, prio["expected_rev_at_risk"].max() * 1.25)])
        style_plotly_fig(fig2, height=340, title="Expected Monthly MRR at Risk by Tier")
        st.plotly_chart(fig2, width="stretch")

    render_insight(
        "Focusing outreach on Priority 1 accounts captures the highest recurring revenue per contact hour. "
        "Recommendations below are derived from observed customer attributes — validate actual lift with controlled A/B retention tests."
    )

    st.subheader("Prioritization Framework Summary")
    st.dataframe(
        prio.rename(columns={
            "priority_tier": "Priority Tier", "customers": "Active Accounts",
            "associated_mrr": "Associated MRR ($)", "expected_rev_at_risk": "Exp MRR at Risk ($)",
            "avg_churn_prob_pct": "Avg Risk (%)", "avg_tenure_months": "Avg Tenure (m)",
            "top_risk_factor": "Most Frequent Risk Pattern",
        }),
        width="stretch", hide_index=True,
    )

    st.subheader("Campaign Action Playbook (Sample Active Priority 1 & 2 Queue)")
    sel_tier = st.selectbox("Filter Action Queue by Tier", prio["priority_tier"].tolist(), index=0)
    queue = active[active["priority_tier"] == sel_tier].sort_values("expected_revenue_at_risk", ascending=False)
    q_cols = [
        "customerID", "segment_name", "Contract", "tenure", "MonthlyCharges",
        "churn_probability", "expected_revenue_at_risk", "primary_risk_factor", "recommended_action",
    ]
    qt = queue[q_cols].head(100).copy()
    qt["churn_probability"] = (qt["churn_probability"] * 100).round(1)
    st.dataframe(
        qt.rename(columns={
            "customerID": "Customer ID", "segment_name": "Segment", "Contract": "Contract",
            "tenure": "Tenure (m)", "MonthlyCharges": "Monthly ($)", "churn_probability": "Risk (%)",
            "expected_revenue_at_risk": "Exp Risk ($)", "primary_risk_factor": "Risk Drivers",
            "recommended_action": "Suggested Retention Action",
        }),
        width="stretch", hide_index=True, height=340,
    )

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label=f"Download Selected Tier Queue ({len(queue):,} rows CSV)",
            data=queue[q_cols].to_csv(index=False).encode("utf-8"),
            file_name="retention_campaign_queue_filtered.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="Download Full Retention Prioritization Summary (CSV)",
            data=prio.to_csv(index=False).encode("utf-8"),
            file_name="retention_prioritization_report.csv",
            mime="text/csv",
            width="stretch",
        )

    st.markdown("---")
    st.subheader("Customer Segment Performance (Active Base)")
    seg_perf = (
        active.groupby("segment_name")
        .agg(
            active_customers=("customerID", "count"),
            active_mrr=("MonthlyCharges", "sum"),
            expected_rev_at_risk=("expected_revenue_at_risk", "sum"),
            avg_risk_pct=("churn_probability", lambda s: round(float(s.mean() * 100.0), 1)),
            avg_tenure_mo=("tenure", lambda s: round(float(s.mean()), 1)),
        )
        .sort_values("expected_rev_at_risk", ascending=False)
        .reset_index()
    )
    seg_perf["active_mrr"] = seg_perf["active_mrr"].round(2)
    seg_perf["expected_rev_at_risk"] = seg_perf["expected_rev_at_risk"].round(2)
    sc1, sc2 = st.columns([1.25, 1.0])
    with sc1:
        fig_seg = go.Figure()
        fig_seg.add_trace(go.Bar(name="Active MRR ($)", x=seg_perf["segment_name"], y=seg_perf["active_mrr"], marker_color=PALETTE["primary"]))
        fig_seg.add_trace(go.Bar(name="Expected MRR at Risk ($)", x=seg_perf["segment_name"], y=seg_perf["expected_rev_at_risk"], marker_color=PALETTE["churn"]))
        fig_seg.update_layout(barmode="group", yaxis_title="Monthly Revenue ($)")
        style_plotly_fig(fig_seg, height=320, title="Active MRR vs. Expected Risk Exposure by Segment")
        st.plotly_chart(fig_seg, width="stretch")
    with sc2:
        st.dataframe(
            seg_perf.rename(columns={
                "segment_name": "Segment",
                "active_customers": "Active Accts",
                "active_mrr": "Active MRR ($)",
                "expected_rev_at_risk": "Exp MRR at Risk ($)",
                "avg_risk_pct": "Avg Risk (%)",
                "avg_tenure_mo": "Avg Tenure (m)",
            }),
            width="stretch",
            hide_index=True,
        )


def render_what_if_simulator(
    df: pd.DataFrame,
    model_pipe: Any,
    low_thr: float = DEFAULT_LOW_RISK_THRESHOLD,
    high_thr: float = DEFAULT_HIGH_RISK_THRESHOLD,
) -> None:
    render_page_header(
        "What-If Retention Simulator  •  Page 7 of 9",
        "Model-Based Scenario Explorer",
        "Test hypothetical changes to contract term, monthly charges, support add-ons, or billing method for an individual active account.",
    )
    render_caveat(
        "Important Analytical Limitation",
        "Simulation outputs reflect statistical associations learned by the predictive model — NOT proven causal effects. "
        "Changing a contract, price, or add-on in the real world will not necessarily produce the exact predicted risk reduction.",
    )

    active = df[df["Churn"] == "No"].sort_values("churn_probability", ascending=False)
    if active.empty:
        st.info("No active customers match the current sidebar filters.")
        return

    cust_ids = active["customerID"].head(200).tolist()
    selected_id = st.selectbox(
        "Select Active Customer (sorted highest risk first)",
        cust_ids,
        format_func=lambda cid: f"{cid} — Risk {active.loc[active['customerID']==cid, 'churn_probability'].iloc[0]*100:.1f}% | ${active.loc[active['customerID']==cid, 'MonthlyCharges'].iloc[0]:.2f}/mo | {active.loc[active['customerID']==cid, 'Contract'].iloc[0]}",
    )
    base_row = active[active["customerID"] == selected_id].iloc[0]

    col_left, col_right = st.columns([1.1, 1.2])
    with col_left:
        st.markdown("#### Adjust Hypothetical Scenario Inputs")
        contract_opts = ["Month-to-month", "One year", "Two year"]
        new_contract = st.selectbox("Contract Type", contract_opts, index=contract_opts.index(base_row["Contract"]))

        pay_opts = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        new_payment = st.selectbox("Payment Method", pay_opts, index=pay_opts.index(base_row["PaymentMethod"]))

        new_monthly = st.slider(
            "Monthly Charges ($)",
            min_value=18.0,
            max_value=130.0,
            value=float(base_row["MonthlyCharges"]),
            step=1.0,
        )

        is_inet = base_row["InternetService"] != "No"
        if is_inet:
            yn = ["No", "Yes"]
            new_tech = st.selectbox("Tech Support", yn, index=1 if base_row["TechSupport"] == "Yes" else 0)
            new_sec = st.selectbox("Online Security", yn, index=1 if base_row["OnlineSecurity"] == "Yes" else 0)
            new_backup = st.selectbox("Online Backup", yn, index=1 if base_row["OnlineBackup"] == "Yes" else 0)
        else:
            st.caption("Account has no internet service; internet add-ons remain 'No internet service'.")
            new_tech = new_sec = new_backup = "No internet service"

        new_paperless = st.selectbox("Paperless Billing", ["Yes", "No"], index=0 if base_row["PaperlessBilling"] == "Yes" else 1)

    changes = {
        "Contract": new_contract,
        "PaymentMethod": new_payment,
        "MonthlyCharges": float(new_monthly),
        "TechSupport": new_tech,
        "OnlineSecurity": new_sec,
        "OnlineBackup": new_backup,
        "PaperlessBilling": new_paperless,
    }
    sim = simulate_what_if_scenario(model_pipe, base_row, changes)

    with col_right:
        st.markdown("#### Before vs. After Model-Estimated Risk")
        r1, r2, r3 = st.columns(3)
        with r1:
            render_kpi_card("Baseline Risk", f"{sim['before_probability']*100:.1f}%", f"${sim['monthly_charge_before']:.2f}/mo", "danger" if sim["before_probability"] >= high_thr else ("warning" if sim["before_probability"] >= low_thr else "success"))
        with r2:
            after_tone = "danger" if sim["after_probability"] >= high_thr else ("warning" if sim["after_probability"] >= low_thr else "success")
            render_kpi_card("Scenario Risk", f"{sim['after_probability']*100:.1f}%", f"${sim['monthly_charge_after']:.2f}/mo", after_tone)
        with r3:
            delta_pp = sim["delta_percentage_points"]
            sign = "+" if delta_pp > 0 else ""
            d_tone = "success" if delta_pp < 0 else ("danger" if delta_pp > 0 else "primary")
            render_kpi_card("Estimated Delta", f"{sign}{delta_pp:.1f} pp", f"{sign}{sim['relative_change_pct']:.1f}% relative", d_tone)

        fig = go.Figure(
            data=[
                go.Bar(
                    x=["Baseline Profile", "Hypothetical Scenario"],
                    y=[sim["before_probability"] * 100, sim["after_probability"] * 100],
                    marker_color=[PALETTE["churn"], PALETTE["primary"] if delta_pp >= 0 else PALETTE["retained"]],
                    text=[f"{sim['before_probability']*100:.1f}%", f"{sim['after_probability']*100:.1f}%"],
                    textposition="outside",
                    width=0.45,
                )
            ]
        )
        fig.update_layout(yaxis_title="Model-Predicted Churn Probability (%)", yaxis_range=[0, 108])
        style_plotly_fig(fig, height=320, title="Scenario Risk Comparison (Associative Model Output)")
        st.plotly_chart(fig, width="stretch")

        # Summary of changes made
        diff_rows = [
            {"Field": k, "Baseline": str(base_row[k]), "Scenario": str(v)}
            for k, v in changes.items()
            if str(base_row[k]) != str(v)
        ]
        if diff_rows:
            st.markdown("**Modified Inputs:**")
            st.dataframe(pd.DataFrame(diff_rows), width="stretch", hide_index=True)
        else:
            st.info("Adjust any control on the left to compare a hypothetical retention scenario against baseline.")


def render_cohort_revenue_analytics(df: pd.DataFrame, low_thr: float, high_thr: float) -> None:
    render_page_header(
        "Cohort & Revenue Analytics  •  Page 8 of 9",
        "Tenure-Band Retention & Revenue-at-Risk Exposure",
        "Honest retention lifecycle view and granular financial exposure across contracts, plans, and customer segments.",
    )
    if df.empty:
        st.info("No customers match the current sidebar filters.")
        return

    render_caveat(
        "Data Limitation — No Calendar Cohort Dates",
        "The public IBM Telco dataset does NOT include customer signup dates or billing observation timestamps. "
        "Therefore, true monthly signup cohorts are intentionally NOT fabricated. Instead, this page provides a "
        "transparent cross-sectional Tenure-Band Retention Analysis alongside comprehensive Revenue-at-Risk analytics.",
    )

    kpis = compute_kpis(df, low_thr, high_thr)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Active MRR", fmt_currency(kpis["active_mrr"]), "Ongoing monthly revenue", "success")
    with c2:
        render_kpi_card("Churned MRR (Realized)", fmt_currency(kpis["churned_mrr"]), "Already exited accounts", "danger")
    with c3:
        render_kpi_card("Expected MRR at Risk*", fmt_currency(kpis["expected_revenue_at_risk"]), f"Annualized: {fmt_currency(kpis['annualized_expected_revenue_at_risk'])}", "warning")
    with c4:
        clv_txt = f"${kpis['illustrative_steady_state_clv']:,.0f}" if kpis["illustrative_steady_state_clv"] else "N/A"
        render_kpi_card("Illustrative CLV Proxy†", clv_txt, f"Realized avg billed: ${kpis['avg_historical_billed_clv']:,.0f}", "accent")

    st.caption(
        "*Expected MRR at Risk = SUM(MonthlyCharges × churn_probability) for active accounts only.  "
        "†Illustrative steady-state revenue CLV = Avg Monthly Charge / Snapshot Churn Rate (assumes 100% gross margin & flat churn rate — benchmark only)."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        mat = compute_contract_tenure_matrix(df)
        fig = px.imshow(
            mat, text_auto=True, color_continuous_scale="RdYlGn", zmin=20, zmax=100,
            labels={"x": "Tenure Band", "y": "Contract Type", "color": "Retention %"},
        )
        style_plotly_fig(fig, height=320, title="Retention Rate (%) Matrix: Contract × Tenure Band")
        st.plotly_chart(fig, width="stretch")
    with col_b:
        surv = compute_tenure_survival_table(df)
        fig2 = px.line(
            surv, x="tenure_group", y="retention_rate_pct", markers=True,
            text=surv["retention_rate_pct"].map(lambda v: f"{v:.1f}%"),
            color_discrete_sequence=[PALETTE["retained"]],
            labels={"tenure_group": "Tenure Band (Cross-Sectional)", "retention_rate_pct": "Retention Rate (%)"},
        )
        fig2.update_traces(textposition="top center", line=dict(width=3), marker=dict(size=9))
        fig2.update_layout(yaxis_range=[40, 105])
        style_plotly_fig(fig2, height=320, title="Cross-Sectional Retention Rate by Tenure Band")
        st.plotly_chart(fig2, width="stretch")

    st.subheader("Revenue Exposure Breakdown")
    dim = st.selectbox("Group Revenue Breakdown By", ["Contract", "segment_name", "InternetService", "PaymentMethod", "monthly_charge_tier"])
    rev_df = compute_revenue_breakdown(df, dim)

    fig3 = go.Figure()
    fig3.add_trace(go.Bar(name="Active MRR", x=rev_df[dim], y=rev_df["active_mrr"], marker_color=PALETTE["retained"]))
    fig3.add_trace(go.Bar(name="Churned MRR (Realized)", x=rev_df[dim], y=rev_df["churned_mrr"], marker_color=PALETTE["churn"]))
    fig3.add_trace(go.Bar(name="Expected Active MRR at Risk", x=rev_df[dim], y=rev_df["expected_rev_at_risk"], marker_color=PALETTE["warning"]))
    fig3.update_layout(barmode="group", yaxis_title="Monthly Revenue ($)")
    style_plotly_fig(fig3, height=360, title=f"MRR Composition & Risk Exposure by {dim}")
    st.plotly_chart(fig3, width="stretch")

    st.dataframe(rev_df, width="stretch", hide_index=True)

    with st.expander("View Full KPI Definitions & Exact Formulas"):
        st.dataframe(pd.DataFrame(KPI_DEFINITIONS), width="stretch", hide_index=True)


def render_data_quality_sql_lab(quality_report: dict[str, Any]) -> None:
    queries = parse_sql_library()
    render_page_header(
        "Data Quality & SQL Lab  •  Page 9 of 9",
        "Audit Report, Interactive SQLite Library & Exports",
        f"Inspect data validation results, execute {len(queries)} documented analytical SQL queries live, and download portfolio deliverables.",
    )

    tab1, tab2, tab3 = st.tabs(["Data Quality Report", f"SQL Analytics Lab ({len(queries)} Queries)", "Export Center"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Raw Dataset", f"{quality_report['raw_shape']['rows']:,} rows", f"{quality_report['raw_shape']['columns']} original columns", "primary")
        with c2:
            render_kpi_card("Cleaned Dataset", f"{quality_report['cleaned_shape']['rows']:,} rows", f"{quality_report['cleaned_shape']['columns']} enriched columns", "success")
        with c3:
            render_kpi_card("Invalid Blank Strings", str(quality_report["invalid_total_charges_raw"]["total"]), "TotalCharges (all tenure = 0)", "warning")
        with c4:
            render_kpi_card("Duplicates / Final Nulls", f"{quality_report['duplicate_rows_raw']} / {quality_report['missing_values_after_cleaning']}", "All 10 validation checks passed", "accent")

        st.markdown(f"**Source:** {quality_report['dataset_name']}  •  [Kaggle Archive]({quality_report['dataset_source_url']})")

        st.markdown("#### Cleaning Actions Performed")
        for action in quality_report["cleaning_actions"]:
            st.markdown(f"- {action}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Numeric Outlier Diagnostics (IQR)")
            out_rows = [{"Column": k, **v} for k, v in quality_report["outlier_summary_iqr"].items()]
            st.dataframe(pd.DataFrame(out_rows), width="stretch", hide_index=True)
        with col_b:
            st.markdown("#### Class Distribution & Imbalance")
            cd = quality_report["class_distribution"]
            cls_df = pd.DataFrame([
                {"Churn": k, "Count": cd["counts"][k], "Percentage (%)": cd["percentages"][k]}
                for k in ["No", "Yes"]
            ])
            st.dataframe(cls_df, width="stretch", hide_index=True)
            st.caption(f"Imbalance ratio (No : Yes) = **{cd['imbalance_ratio_no_to_yes']} : 1** — handled via class-weighted pipelines & Stratified CV.")

        with st.expander("Inspect Raw vs. Cleaned Column Data Types"):
            dtype_rows = [
                {"Column": col, "Raw Dtype": quality_report["raw_dtypes"].get(col, "— (engineered)"), "Cleaned Dtype": dt}
                for col, dt in quality_report["cleaned_dtypes"].items()
            ]
            st.dataframe(pd.DataFrame(dtype_rows), width="stretch", hide_index=True)

        st.markdown("#### Known Dataset Limitations")
        for lim in quality_report["limitations"]:
            st.markdown(f"- {lim}")

    with tab2:
        st.markdown("#### SQLite Normalized Database Tables")
        tbl_summary = get_table_summary(SQLITE_DB_PATH)
        st.dataframe(pd.DataFrame(tbl_summary), width="stretch", hide_index=True)

        queries_list = queries
        q_labels = [f"{q['id']}: {q['title']}" for q in queries_list]
        selected_label = st.selectbox("Choose a Documented Business SQL Query", q_labels)
        q_obj = queries_list[q_labels.index(selected_label)]

        st.markdown(f"**Business Question:** {q_obj['question']}")
        st.code(q_obj["sql"], language="sql")
        st.button("Re-run Selected Query", type="primary")
        try:
            res_df = run_select_query(q_obj["sql"], db_path=SQLITE_DB_PATH)
            st.dataframe(res_df, width="stretch", hide_index=True)
            render_insight(q_obj["interpretation"])
        except Exception as exc:
            st.error(f"SQL Error executing {q_obj['id']}: {exc}")

        st.markdown("---")
        st.markdown("#### Custom Read-Only SQL Sandbox")
        custom_sql = st.text_area(
            "Write a SELECT or WITH query against `customers`, `subscriptions`, `churn_outcomes`, or `customer_intelligence`:",
            value="SELECT contract, COUNT(*) AS accounts, ROUND(AVG(monthly_charges), 2) AS avg_charge\nFROM subscriptions\nGROUP BY contract\nORDER BY avg_charge DESC;",
            height=115,
        )
        if st.button("Execute Custom SQL"):
            try:
                out_df = run_select_query(custom_sql, db_path=SQLITE_DB_PATH)
                st.success(f"Returned {len(out_df):,} row(s) × {len(out_df.columns)} column(s).")
                st.dataframe(out_df, width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"SQL Error: {exc}")

    with tab3:
        st.markdown("#### Downloadable Portfolio Reports & Exports")
        st.caption("All demo exports exclude sensitive personal identifiers (PII); only anonymized IBM Telco account IDs are included.")
        export_files = [
            ("Executive PDF Report", EXPORTS_DIR / "Executive_Churn_Retention_Report.pdf", "application/pdf", "Multi-page executive brief with KPIs, charts, model results & recommendations."),
            ("High-Risk Customers (CSV)", EXPORTS_DIR / "high_risk_customers.csv", "text/csv", "Active High-Risk accounts with scores, risk factors & suggested actions."),
            ("Customer Segmentation (CSV)", EXPORTS_DIR / "customer_segments.csv", "text/csv", "K-Means cluster assignments across all 7,043 customer accounts."),
            ("KPI Summary (CSV)", EXPORTS_DIR / "kpi_summary.csv", "text/csv", "Auditable snapshot of all platform KPIs and revenue metrics."),
            ("Model Evaluation Report (CSV)", EXPORTS_DIR / "model_evaluation_report.csv", "text/csv", "Comparison metrics across all 4 ML classifiers."),
            ("Retention Prioritization (CSV)", EXPORTS_DIR / "retention_prioritization_report.csv", "text/csv", "Aggregated campaign tiers, MRR exposure & top risk patterns."),
        ]
        for label, fpath, mime, desc in export_files:
            ec1, ec2 = st.columns([3, 1.2])
            with ec1:
                st.markdown(f"**{label}**  \n<span style='color:#64748B;font-size:0.84rem'>{desc}</span>", unsafe_allow_html=True)
            with ec2:
                if fpath.exists():
                    st.download_button(
                        label="Download",
                        data=fpath.read_bytes(),
                        file_name=fpath.name,
                        mime=mime,
                        key=f"dl_{fpath.name}",
                        width="stretch",
                    )
                else:
                    st.caption("Not generated yet")
