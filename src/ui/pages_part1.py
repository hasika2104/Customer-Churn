"""Dashboard Pages 1–5: Executive Overview, Customer Analytics, Churn Analytics, Predictive Analytics, Risk Monitor."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import DEFAULT_HIGH_RISK_THRESHOLD, DEFAULT_LOW_RISK_THRESHOLD, PALETTE
from src.analytics.kpis import compute_kpis, compute_tenure_survival_table
from src.eda.charts import style_plotly_fig
from src.explainability.explainer import explain_single_customer
from src.prediction.trainer import predict_churn_probability
from src.utils.theme import (
    fmt_currency,
    render_caveat,
    render_insight,
    render_kpi_card,
    render_page_header,
)


def _empty_state(msg: str = "No customers match the current sidebar filters. Broaden one or more filters to view insights.") -> None:
    st.info(msg)


def render_executive_overview(
    df: pd.DataFrame,
    full_df: pd.DataFrame,
    low_thr: float,
    high_thr: float,
    model_metrics: dict[str, Any],
) -> None:
    render_page_header(
        "Executive Overview  •  Page 1 of 9",
        "Customer Churn & Retention Intelligence",
        "KPI snapshot, revenue exposure, retention progression, and segment health across your subscription base.",
    )
    if df.empty:
        _empty_state()
        return

    kpis = compute_kpis(df, low_thr, high_thr)

    # KPI Row 1
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Customers", f"{kpis['total_customers']:,}", f"{kpis['active_customers']:,} active  •  {kpis['churned_customers']:,} churned", "primary")
    with c2:
        render_kpi_card("Overall Churn Rate", f"{kpis['churn_rate_pct']:.1f}%", f"Retention Rate: {kpis['retention_rate_pct']:.1f}%", "danger")
    with c3:
        render_kpi_card("Total MRR (All Accounts)", fmt_currency(kpis["total_mrr"]), f"Active MRR: {fmt_currency(kpis['active_mrr'])}", "success")
    with c4:
        render_kpi_card("Expected MRR at Risk*", fmt_currency(kpis["expected_revenue_at_risk"]), f"Active High-Risk MRR: {fmt_currency(kpis['high_risk_revenue_at_risk'])}", "warning")

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)

    # KPI Row 2
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_kpi_card("Churned MRR (Realized)", fmt_currency(kpis["churned_mrr"]), f"{kpis['churned_mrr_share_pct']:.1f}% of total MRR", "danger")
    with c6:
        render_kpi_card("High-Risk Active Accounts", f"{kpis['high_risk_active_customers']:,}", f"Threshold: ≥ {int(high_thr*100)}% predicted prob", "warning")
    with c7:
        render_kpi_card("Avg Customer Tenure", f"{kpis['avg_tenure_months']:.1f} mo", "Cross-sectional account age", "primary")
    with c8:
        render_kpi_card("Avg Monthly Charge", f"${kpis['avg_monthly_charges']:.2f}", f"Avg total billed: ${kpis['avg_historical_billed_clv']:,.0f}", "accent")

    st.caption(
        "*Expected MRR at Risk = SUM(MonthlyCharges × predicted churn probability) across **active** customers only. "
        "It estimates potential future exposure and is strictly separated from already-churned MRR."
    )

    # Row 1 Charts
    col_l, col_r = st.columns([1.05, 1.35])
    with col_l:
        status_counts = df["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Active (Retained)", "Churned"],
                    values=status_counts.values,
                    hole=0.62,
                    marker_colors=[PALETTE["retained"], PALETTE["churn"]],
                    textinfo="label+percent",
                    hovertemplate="%{label}: %{value:,} customers (%{percent})<extra></extra>",
                )
            ]
        )
        fig.add_annotation(
            text=f"<b>{kpis['churn_rate_pct']:.1f}%</b><br>Churn",
            x=0.5, y=0.5, showarrow=False, font=dict(size=18, color=PALETTE["slate_900"]),
        )
        style_plotly_fig(fig, height=340, title="Customer Retention vs. Churn Split")
        st.plotly_chart(fig, width="stretch")

    with col_r:
        surv = compute_tenure_survival_table(df)
        fig2 = go.Figure()
        fig2.add_trace(
            go.Bar(
                x=surv["tenure_group"], y=surv["customers"],
                name="Customers", marker_color=PALETTE["primary_light"],
                yaxis="y", hovertemplate="Band: %{x}<br>Customers: %{y:,}<extra></extra>",
            )
        )
        fig2.add_trace(
            go.Scatter(
                x=surv["tenure_group"], y=surv["churn_rate_pct"],
                name="Churn Rate (%)", mode="lines+markers",
                line=dict(color=PALETTE["churn"], width=3), marker=dict(size=8),
                yaxis="y2", hovertemplate="Band: %{x}<br>Churn Rate: %{y:.1f}%<extra></extra>",
            )
        )
        style_plotly_fig(fig2, height=340, title="Customer Volume & Churn Rate by Tenure Band")
        fig2.update_layout(
            yaxis=dict(title="Customers", showgrid=False),
            yaxis2=dict(title="Churn Rate (%)", overlaying="y", side="right", showgrid=True, range=[0, max(55, surv["churn_rate_pct"].max() * 1.2)]),
        )
        st.plotly_chart(fig2, width="stretch")

    render_insight(
        f"Across the current selection, churn is highest in the earliest tenure band (0–12 months) and declines steadily as tenure lengthens. "
        f"Best ML model ({model_metrics['best_model_name']}) flags {kpis['high_risk_active_customers']:,} active accounts above the "
        f"{int(high_thr*100)}% operational risk threshold."
    )

    # Row 2 Charts
    col_a, col_b = st.columns(2)
    with col_a:
        c_grp = (
            df.groupby("Contract")
            .agg(customers=("customerID", "count"), churn_rate=("churn_flag", "mean"), churned_mrr=("MonthlyCharges", lambda s: s[df.loc[s.index, "Churn"] == "Yes"].sum()))
            .reset_index()
        )
        c_grp["churn_rate_pct"] = (c_grp["churn_rate"] * 100).round(1)
        fig3 = px.bar(
            c_grp, x="Contract", y="churn_rate_pct", color="Contract",
            text=c_grp["churn_rate_pct"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={"Month-to-month": PALETTE["churn"], "One year": PALETTE["warning"], "Two year": PALETTE["retained"]},
            category_orders={"Contract": ["Month-to-month", "One year", "Two year"]},
        )
        fig3.update_traces(textposition="outside")
        fig3.update_layout(showlegend=False, yaxis_title="Churn Rate (%)", yaxis_range=[0, max(50, c_grp["churn_rate_pct"].max() * 1.22)])
        style_plotly_fig(fig3, height=320, title="Churn Rate by Contract Type")
        st.plotly_chart(fig3, width="stretch")

    with col_b:
        seg_grp = (
            df.groupby("segment_name")
            .agg(
                customers=("customerID", "count"),
                mrr=("MonthlyCharges", "sum"),
                churn_rate_pct=("churn_flag", lambda s: round(float(s.mean() * 100), 1)),
            )
            .sort_values("mrr", ascending=True)
            .reset_index()
        )
        fig4 = px.bar(
            seg_grp, y="segment_name", x="mrr", orientation="h",
            color="churn_rate_pct", color_continuous_scale=["#059669", "#F59E0B", "#DC2626"],
            text=seg_grp["mrr"].map(lambda v: f"${v/1000:.0f}k"),
            labels={"mrr": "Monthly Recurring Revenue ($)", "segment_name": "", "churn_rate_pct": "Churn %"},
        )
        fig4.update_traces(textposition="outside")
        fig4.update_layout(xaxis_range=[0, seg_grp["mrr"].max() * 1.22])
        style_plotly_fig(fig4, height=320, title="MRR by Customer Segment (Colored by Churn %)")
        st.plotly_chart(fig4, width="stretch")

    with st.expander("View Executive Business Questions Quick Guide"):
        st.markdown(
            """
            - **Why are customers leaving?** Elevated churn associates strongly with month-to-month contracts, short tenure (0–12m), fiber optic high-bill tiers, lack of tech support/security add-ons, and electronic check payments.
            - **How much revenue is exposed?** Realized churned MRR is tracked separately from active **Expected MRR at Risk** on both Executive Overview and Cohort & Revenue Analytics.
            - **Where should retention focus?** Prioritize active *High Risk + High Revenue* accounts (see Page 6: Retention Strategy Center).
            - **Does the dataset support true calendar cohorts?** No — signup dates are absent from the IBM Telco dataset; tenure-band snapshots are used instead (zero fabricated dates).
            """
        )


def render_customer_analytics(df: pd.DataFrame, seg_summary: dict[str, Any]) -> None:
    render_page_header(
        "Customer Analytics  •  Page 2 of 9",
        "Demographics, Subscriptions & Customer Segmentation",
        "Understand who subscribes, how long they stay, what services they adopt, and validated K-Means customer segments.",
    )
    if df.empty:
        _empty_state()
        return

    render_caveat(
        "Demographic Scope Note",
        "Exact customer age is not present in the IBM Telco dataset. Age analysis uses the binary SeniorCitizen flag (Senior vs. Non-Senior).",
    )

    tab1, tab2, tab3 = st.tabs(["Demographics & Tenure", "Services & Payments", "Customer Segmentation (K-Means)"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x="tenure", nbins=24, color="Contract", barmode="stack",
                               color_discrete_map={"Month-to-month": PALETTE["churn"], "One year": PALETTE["warning"], "Two year": PALETTE["retained"]},
                               labels={"tenure": "Tenure (Months)", "count": "Customers"})
            style_plotly_fig(fig, height=340, title="Tenure Distribution by Contract Type")
            st.plotly_chart(fig, width="stretch")
        with c2:
            demo_rows = []
            for col, label in [("gender", "Gender"), ("senior_citizen_label", "Age Group"), ("Partner", "Partner"), ("Dependents", "Dependents")]:
                g = df.groupby(col)["customerID"].count().reset_index(name="count")
                g["dimension"] = label
                g = g.rename(columns={col: "group"})
                demo_rows.append(g)
            demo_df = pd.concat(demo_rows, ignore_index=True)
            fig2 = px.bar(demo_df, x="dimension", y="count", color="group", barmode="group", text_auto=True,
                          labels={"dimension": "", "count": "Customers"})
            style_plotly_fig(fig2, height=340, title="Customer Demographic Profile")
            st.plotly_chart(fig2, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            ct = df["Contract"].value_counts().reset_index()
            ct.columns = ["Contract", "Customers"]
            fig3 = px.pie(ct, names="Contract", values="Customers", hole=0.52,
                          color="Contract", color_discrete_map={"Month-to-month": PALETTE["churn"], "One year": PALETTE["warning"], "Two year": PALETTE["retained"]})
            style_plotly_fig(fig3, height=310, title="Contract Type Mix")
            st.plotly_chart(fig3, width="stretch")
        with c4:
            fig4 = px.histogram(df, x="MonthlyCharges", nbins=28, color_discrete_sequence=[PALETTE["primary"]],
                                labels={"MonthlyCharges": "Monthly Charges ($)"})
            style_plotly_fig(fig4, height=310, title="Monthly Charges Distribution")
            st.plotly_chart(fig4, width="stretch")

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            svc_cols = ["PhoneService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
            adoption = [{"Service": s, "Adopted %": round(float((df[s] == "Yes").mean() * 100), 1), "Count": int((df[s] == "Yes").sum())} for s in svc_cols]
            adf = pd.DataFrame(adoption).sort_values("Adopted %", ascending=True)
            fig = px.bar(adf, y="Service", x="Adopted %", orientation="h", text=adf["Adopted %"].map(lambda v: f"{v:.1f}%"),
                         color_discrete_sequence=[PALETTE["primary"]])
            fig.update_traces(textposition="outside")
            fig.update_layout(xaxis_range=[0, 108])
            style_plotly_fig(fig, height=350, title="Service & Add-On Adoption Rate")
            st.plotly_chart(fig, width="stretch")
        with c2:
            pm = df.groupby("PaymentMethod").agg(customers=("customerID", "count"), avg_charge=("MonthlyCharges", "mean")).reset_index()
            fig2 = px.bar(pm.sort_values("customers", ascending=True), y="PaymentMethod", x="customers", orientation="h",
                          text_auto=True, color="avg_charge", color_continuous_scale="Blues",
                          labels={"customers": "Customers", "PaymentMethod": "", "avg_charge": "Avg Charge ($)"})
            style_plotly_fig(fig2, height=350, title="Payment Method Mix & Average Monthly Bill")
            st.plotly_chart(fig2, width="stretch")

        inet_df = df.groupby("InternetService").agg(customers=("customerID", "count"), avg_charge=("MonthlyCharges", "mean"), mrr=("MonthlyCharges", "sum")).reset_index()
        st.dataframe(inet_df.rename(columns={"InternetService": "Internet Service", "customers": "Customers", "avg_charge": "Avg Charge ($)", "mrr": "Total MRR ($)"}), width="stretch", hide_index=True)

    with tab3:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Algorithm", "K-Means", "StandardScaler normalized", "primary")
        with m2:
            render_kpi_card("Clusters (k)", str(seg_summary["selected_k"]), "Selected by quality balance", "accent")
        with m3:
            render_kpi_card("Silhouette Score", f"{seg_summary['silhouette_score']:.3f}", "Cluster separation (>0.25 fair)", "success")
        with m4:
            render_kpi_card("Davies-Bouldin", f"{seg_summary['davies_bouldin_index']:.3f}", "Lower indicates tighter clusters", "warning")

        st.markdown(f"**Feature Selection Rationale:** {seg_summary['feature_selection_rationale']}")

        c1, c2 = st.columns([1.4, 1.0])
        with c1:
            sample_n = min(1500, len(df))
            sc_df = df.sample(n=sample_n, random_state=42)
            fig = px.scatter(
                sc_df, x="tenure", y="MonthlyCharges", color="segment_name",
                hover_data=["customerID", "Contract", "churn_probability", "num_addon_services"],
                opacity=0.65,
                color_discrete_sequence=[PALETTE["churn"], PALETTE["warning"], PALETTE["primary"], PALETTE["retained"]],
                labels={"tenure": "Tenure (Months)", "MonthlyCharges": "Monthly Charges ($)", "segment_name": "Segment"},
            )
            style_plotly_fig(fig, height=380, title=f"Customer Segments Scatter (sample n={sample_n:,})")
            st.plotly_chart(fig, width="stretch")
        with c2:
            diag_df = pd.DataFrame(seg_summary["k_diagnostics"])
            fig_sil = go.Figure()
            fig_sil.add_trace(go.Scatter(x=diag_df["k"], y=diag_df["silhouette_score"], mode="lines+markers",
                                         name="Silhouette Score", line=dict(color=PALETTE["primary"], width=2.5), marker=dict(size=9)))
            style_plotly_fig(fig_sil, height=380, title="Cluster Validation: Silhouette by k")
            fig_sil.update_layout(xaxis=dict(title="Number of Clusters (k)", dtick=1), yaxis=dict(title="Silhouette Score"))
            st.plotly_chart(fig_sil, width="stretch")

        seg_table = pd.DataFrame(seg_summary["segments"])[
            ["segment_name", "count", "share_pct", "avg_tenure", "avg_monthly_charges", "avg_addon_services", "actual_churn_rate_pct", "avg_churn_probability", "total_mrr", "description"]
        ].copy()
        seg_table["avg_churn_probability"] = (seg_table["avg_churn_probability"] * 100).round(1)
        st.dataframe(
            seg_table.rename(columns={
                "segment_name": "Segment", "count": "Customers", "share_pct": "Share %",
                "avg_tenure": "Avg Tenure (m)", "avg_monthly_charges": "Avg Charge ($)",
                "avg_addon_services": "Avg Add-Ons", "actual_churn_rate_pct": "Actual Churn %",
                "avg_churn_probability": "Avg Pred Risk %", "total_mrr": "Total MRR ($)",
                "description": "Observed Profile & Implication",
            }),
            width="stretch", hide_index=True,
        )


def render_churn_analytics(df: pd.DataFrame) -> None:
    render_page_header(
        "Churn Analytics  •  Page 3 of 9",
        "Churn Drivers, Pricing Sensitivity & Service Comparisons",
        "Explore which contracts, payment methods, service bundles, and billing tiers show the strongest churn associations.",
    )
    if df.empty:
        _empty_state()
        return

    render_caveat(
        "Correlation vs. Causation",
        "Charts on this page display historical statistical associations observed in the snapshot dataset — not proven causal effects.",
    )

    c1, c2 = st.columns(2)
    with c1:
        ct = df.groupby("Contract")["churn_flag"].mean().mul(100).reindex(["Month-to-month", "One year", "Two year"]).reset_index()
        fig = px.bar(ct, x="Contract", y="churn_flag", color="Contract",
                     text=ct["churn_flag"].map(lambda v: f"{v:.1f}%"),
                     color_discrete_map={"Month-to-month": PALETTE["churn"], "One year": PALETTE["warning"], "Two year": PALETTE["retained"]},
                     labels={"churn_flag": "Churn Rate (%)"})
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, yaxis_range=[0, max(50, ct["churn_flag"].max() * 1.25)])
        style_plotly_fig(fig, height=330, title="Churn Rate by Contract Type")
        st.plotly_chart(fig, width="stretch")

    with c2:
        pm = df.groupby("PaymentMethod")["churn_flag"].mean().mul(100).sort_values(ascending=True).reset_index()
        pm["color"] = np.where(pm["PaymentMethod"] == "Electronic check", "High", "Other")
        fig2 = px.bar(pm, y="PaymentMethod", x="churn_flag", orientation="h", color="color",
                      text=pm["churn_flag"].map(lambda v: f"{v:.1f}%"),
                      color_discrete_map={"High": PALETTE["churn"], "Other": PALETTE["primary"]},
                      labels={"churn_flag": "Churn Rate (%)", "PaymentMethod": ""})
        fig2.update_traces(textposition="outside")
        fig2.update_layout(showlegend=False, xaxis_range=[0, max(50, pm["churn_flag"].max() * 1.25)])
        style_plotly_fig(fig2, height=330, title="Churn Rate by Payment Method")
        st.plotly_chart(fig2, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        fig3 = px.box(df, x="Contract", y="MonthlyCharges", color="Churn",
                      category_orders={"Contract": ["Month-to-month", "One year", "Two year"]},
                      color_discrete_map={"No": PALETTE["retained"], "Yes": PALETTE["churn"]},
                      labels={"MonthlyCharges": "Monthly Charges ($)"})
        style_plotly_fig(fig3, height=340, title="Monthly Charges by Contract & Churn Status")
        st.plotly_chart(fig3, width="stretch")
    with c4:
        fig4 = px.histogram(df, x="MonthlyCharges", color="Churn", barmode="overlay", nbins=26, opacity=0.58,
                            color_discrete_map={"No": PALETTE["retained"], "Yes": PALETTE["churn"]},
                            labels={"MonthlyCharges": "Monthly Charges ($)"})
        style_plotly_fig(fig4, height=340, title="Churn Overlay Across Monthly Charges")
        st.plotly_chart(fig4, width="stretch")

    c5, c6 = st.columns(2)
    with c5:
        inet = df.groupby(["InternetService", "TechSupport"])["churn_flag"].mean().mul(100).reset_index()
        fig5 = px.bar(inet, x="InternetService", y="churn_flag", color="TechSupport", barmode="group",
                      text=inet["churn_flag"].map(lambda v: f"{v:.1f}%"),
                      labels={"churn_flag": "Churn Rate (%)", "InternetService": "Internet Service"})
        fig5.update_traces(textposition="outside")
        fig5.update_layout(yaxis_range=[0, max(55, inet["churn_flag"].max() * 1.24)])
        style_plotly_fig(fig5, height=350, title="Churn by Internet Service & Tech Support")
        st.plotly_chart(fig5, width="stretch")
    with c6:
        corr_cols = [
            "churn_flag", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
            "num_addon_services", "has_security_or_support", "is_month_to_month",
            "is_electronic_check", "auto_pay_flag",
        ]
        corr = df[corr_cols].corr().round(2)
        fig6 = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        style_plotly_fig(fig6, height=350, title="Correlation Heatmap (Numeric & Indicator Features)")
        st.plotly_chart(fig6, width="stretch")

    render_insight(
        "Month-to-month contracts, electronic check billing, Fiber optic service, and missing Tech Support / Online Security consistently "
        "exhibit the highest churn rates across the customer base. Bundle depth (number of add-on services) and longer tenure move strongly opposite to churn."
    )


def render_predictive_analytics(
    df: pd.DataFrame,
    model_pipe: Any,
    model_metrics: dict[str, Any],
    explainability: dict[str, Any],
    low_thr: float = DEFAULT_LOW_RISK_THRESHOLD,
    high_thr: float = DEFAULT_HIGH_RISK_THRESHOLD,
) -> None:
    render_page_header(
        "Predictive Analytics  •  Page 4 of 9",
        "ML Model Benchmarking, Explainability & Individual Scoring",
        "Leak-free 5-fold stratified cross-validation comparing 4 classifiers, ROC/PR curves, SHAP attributions, and live predictions.",
    )

    best_name = model_metrics["best_model_name"]
    best_m = next(m for m in model_metrics["models"] if m["model_name"] == best_name)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Selected Model", best_name.replace(" ", "\n"), f"{model_metrics['cv_folds']}-fold Stratified CV", "primary")
    with c2:
        render_kpi_card("ROC-AUC (Test)", f"{best_m['roc_auc']:.3f}", f"CV Mean: {best_m['cv_roc_auc_mean']:.3f}", "success")
    with c3:
        render_kpi_card("Recall (Test)", f"{best_m['recall']:.3f}", "Churners captured", "danger")
    with c4:
        render_kpi_card("Precision (Test)", f"{best_m['precision']:.3f}", "Flagged accuracy", "warning")
    with c5:
        render_kpi_card("PR-AUC / F1", f"{best_m['pr_auc']:.3f}", f"F1-Score: {best_m['f1_score']:.3f}", "accent")

    render_insight(model_metrics["selection_rationale"].replace("**", ""))

    # Model Comparison Table
    comp_rows = [
        {
            "Model": f"{'★ ' if m['model_name'] == best_name else ''}{m['model_name']}",
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
            "Recall": m["recall"],
            "Precision": m["precision"],
            "F1-Score": m["f1_score"],
            "Accuracy": m["accuracy"],
            "CV ROC-AUC": f"{m['cv_roc_auc_mean']:.3f} ± {m['cv_roc_auc_std']:.3f}",
            "Composite Score": m["selection_score"],
        }
        for m in model_metrics["models"]
    ]
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    # Confusion Matrix + ROC + PR
    col1, col2, col3 = st.columns(3)
    with col1:
        cm = np.array(best_m["confusion_matrix"])
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale="Blues",
            x=["Pred: Active", "Pred: Churn"], y=["Actual: Active", "Actual: Churn"],
        )
        fig_cm.update_layout(coloraxis_showscale=False)
        style_plotly_fig(fig_cm, height=320, title=f"Confusion Matrix ({best_name})")
        st.plotly_chart(fig_cm, width="stretch")

    with col2:
        fig_roc = go.Figure()
        colors = [PALETTE["primary"], PALETTE["warning"], PALETTE["teal"], PALETTE["accent"]]
        for i, m in enumerate(model_metrics["models"]):
            fig_roc.add_trace(
                go.Scatter(
                    x=m["roc_curve"]["fpr"], y=m["roc_curve"]["tpr"],
                    mode="lines", name=f"{m['model_name']} ({m['roc_auc']:.3f})",
                    line=dict(color=colors[i % len(colors)], width=2.8 if m["model_name"] == best_name else 1.5),
                )
            )
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#94A3B8", dash="dash", width=1)))
        style_plotly_fig(fig_roc, height=320, title="ROC Curves (Held-Out Test Set)")
        fig_roc.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", legend=dict(font=dict(size=9), y=0.02, x=0.98, xanchor="right", yanchor="bottom"))
        st.plotly_chart(fig_roc, width="stretch")

    with col3:
        fig_pr = go.Figure()
        for i, m in enumerate(model_metrics["models"]):
            fig_pr.add_trace(
                go.Scatter(
                    x=m["pr_curve"]["recall"], y=m["pr_curve"]["precision"],
                    mode="lines", name=f"{m['model_name']} ({m['pr_auc']:.3f})",
                    line=dict(color=colors[i % len(colors)], width=2.8 if m["model_name"] == best_name else 1.5),
                )
            )
        style_plotly_fig(fig_pr, height=320, title="Precision-Recall Curves")
        fig_pr.update_layout(xaxis_title="Recall", yaxis_title="Precision", legend=dict(font=dict(size=9), y=0.02, x=0.02, xanchor="left", yanchor="bottom"))
        st.plotly_chart(fig_pr, width="stretch")

    st.markdown("---")
    st.subheader(f"Global Feature Importance ({explainability['method']})")
    render_caveat("Predictive vs. Causal Importance", explainability["note"])

    top_imp = pd.DataFrame(explainability["top_features"][:15]).iloc[::-1]
    fig_imp = px.bar(
        top_imp, y="feature", x="importance", orientation="h", color="effect_label",
        color_discrete_map={
            "Increases predicted churn risk": PALETTE["churn"],
            "Decreases predicted churn risk": PALETTE["retained"],
            "Context-dependent / mixed effect": PALETTE["primary"],
        },
        labels={"importance": "Mean |Attribution / Importance|", "feature": "", "effect_label": "Direction"},
    )
    style_plotly_fig(fig_imp, height=430, title="Top 15 Most Influential Churn Predictors")
    st.plotly_chart(fig_imp, width="stretch")

    st.markdown("---")
    st.subheader("Live Individual Customer Prediction")
    with st.form("individual_predict_form"):
        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
        with fc2:
            tenure = st.slider("Tenure (Months)", 0, 72, 6)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        with fc3:
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            monthly = st.number_input("Monthly Charges ($)", min_value=15.0, max_value=150.0, value=89.5, step=0.5)
        with fc4:
            sec = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            bkp = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            prot = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            stv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            smv = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        submitted = st.form_submit_button("Predict Churn Probability", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multi if phone == "Yes" else "No phone service",
            "InternetService": internet,
            "OnlineSecurity": sec if internet != "No" else "No internet service",
            "OnlineBackup": bkp if internet != "No" else "No internet service",
            "DeviceProtection": prot if internet != "No" else "No internet service",
            "TechSupport": tech if internet != "No" else "No internet service",
            "StreamingTV": stv if internet != "No" else "No internet service",
            "StreamingMovies": smv if internet != "No" else "No internet service",
            "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": round(monthly * tenure, 2),
        }])
        prob = float(predict_churn_probability(model_pipe, row)[0])
        lbl = "High Risk" if prob >= high_thr else ("Medium Risk" if prob >= low_thr else "Low Risk")
        tone = "danger" if lbl == "High Risk" else ("warning" if lbl == "Medium Risk" else "success")
        rc1, rc2 = st.columns([1, 2])
        with rc1:
            render_kpi_card("Predicted Churn Risk", f"{prob * 100:.1f}%", f"Operational Tier: {lbl} (≥{int(high_thr*100)}% High)", tone)
        with rc2:
            exp_df = explain_single_customer(model_pipe, row, top_n=7).iloc[::-1]
            fig_e = px.bar(
                exp_df, y="feature", x="contribution", orientation="h", color="direction",
                color_discrete_map={"Increases Risk": PALETTE["churn"], "Reduces Risk": PALETTE["retained"]},
                labels={"contribution": "Model Attribution (+ Risk / − Retain)", "feature": ""},
            )
            style_plotly_fig(fig_e, height=260, title="Top Drivers for This Prediction")
            st.plotly_chart(fig_e, width="stretch")


def render_high_risk_monitor(
    df: pd.DataFrame,
    model_pipe: Any,
    low_thr: float,
    high_thr: float,
) -> None:
    render_page_header(
        "Customer Churn Risk Monitor  •  Page 5 of 9",
        "High-Risk Active Customer Surveillance",
        "Filter active subscribers by operational risk tier, inspect individual model explanations, and export targeted lists.",
    )
    if df.empty:
        _empty_state()
        return

    render_caveat(
        "Operational Risk Thresholds",
        f"Risk categories use configurable operational cutoffs (Low < {int(low_thr*100)}%, Medium {int(low_thr*100)}–{int(high_thr*100)-1}%, High ≥ {int(high_thr*100)}%). "
        "They represent prioritized screening thresholds — not guaranteed churn outcomes.",
    )

    active = df[df["Churn"] == "No"].copy()
    if active.empty:
        _empty_state("No active (non-churned) customers match your current global sidebar filters.")
        return

    k1, k2, k3, k4 = st.columns(4)
    hr = active[active["risk_category"] == "High Risk"]
    mr = active[active["risk_category"] == "Medium Risk"]
    lr = active[active["risk_category"] == "Low Risk"]
    with k1:
        render_kpi_card("High-Risk Active", f"{len(hr):,}", f"{len(hr)/len(active)*100:.1f}% of active base", "danger")
    with k2:
        render_kpi_card("Medium-Risk Active", f"{len(mr):,}", f"{len(mr)/len(active)*100:.1f}% of active base", "warning")
    with k3:
        render_kpi_card("Low-Risk Active", f"{len(lr):,}", f"{len(lr)/len(active)*100:.1f}% of active base", "success")
    with k4:
        render_kpi_card("High-Risk Monthly MRR", fmt_currency(float(hr["MonthlyCharges"].sum())), f"Expected MRR at Risk: {fmt_currency(float(active['expected_revenue_at_risk'].sum()))}", "accent")

    # Local monitor filters
    fc1, fc2, fc3 = st.columns([1.2, 1.2, 1.4])
    with fc1:
        sel_risk = st.multiselect("Risk Category", ["High Risk", "Medium Risk", "Low Risk"], default=["High Risk", "Medium Risk"])
    with fc2:
        sort_by = st.selectbox("Sort By", ["Expected Revenue at Risk", "Predicted Churn Probability", "Monthly Charges", "Tenure (Lowest First)"])
    with fc3:
        search_id = st.text_input("Search Customer ID", placeholder="e.g. 7590-VHVEG").strip()

    view = active.copy()
    if sel_risk:
        view = view[view["risk_category"].isin(sel_risk)]
    if search_id:
        view = view[view["customerID"].str.contains(search_id, case=False, na=False)]

    if sort_by == "Expected Revenue at Risk":
        view = view.sort_values("expected_revenue_at_risk", ascending=False)
    elif sort_by == "Predicted Churn Probability":
        view = view.sort_values("churn_probability", ascending=False)
    elif sort_by == "Monthly Charges":
        view = view.sort_values("MonthlyCharges", ascending=False)
    else:
        view = view.sort_values("tenure", ascending=True)

    display_cols = [
        "customerID", "tenure", "Contract", "InternetService", "PaymentMethod",
        "MonthlyCharges", "churn_probability", "risk_category", "expected_revenue_at_risk",
        "primary_risk_factor",
    ]
    tbl = view[display_cols].head(250).copy()
    tbl["churn_probability"] = (tbl["churn_probability"] * 100).round(1)
    st.dataframe(
        tbl.rename(columns={
            "customerID": "Customer ID", "tenure": "Tenure (m)", "Contract": "Contract",
            "InternetService": "Internet", "PaymentMethod": "Payment Method",
            "MonthlyCharges": "Monthly ($)", "churn_probability": "Risk Prob (%)",
            "risk_category": "Risk Category", "expected_revenue_at_risk": "Exp MRR at Risk ($)",
            "primary_risk_factor": "Main Contributing Factors",
        }),
        width="stretch", hide_index=True, height=370,
    )
    st.caption(f"Showing top {min(len(view), 250):,} of {len(view):,} matching active accounts. Use CSV export below for the full filtered list.")

    csv_bytes = view[display_cols + ["segment_name", "priority_tier", "recommended_action"]].to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download Filtered Risk List ({len(view):,} rows CSV)",
        data=csv_bytes,
        file_name="filtered_risk_monitor_customers.csv",
        mime="text/csv",
    )

    if not view.empty:
        st.markdown("---")
        st.subheader("Individual Customer Risk Explanation")
        pick_id = st.selectbox("Select Customer ID to Inspect", view["customerID"].head(100).tolist())
        crow = view[view["customerID"] == pick_id].iloc[[0]]
        ci = crow.iloc[0]
        d1, d2 = st.columns([1.0, 1.6])
        with d1:
            st.markdown(
                f"""
                **Customer ID:** `{ci['customerID']}`  
                **Segment:** {ci['segment_name']}  
                **Contract:** {ci['Contract']}  
                **Tenure:** {int(ci['tenure'])} months  
                **Monthly Charges:** ${ci['MonthlyCharges']:.2f}  
                **Predicted Risk:** **{ci['churn_probability']*100:.1f}%** ({ci['risk_category']})  
                **Expected MRR at Risk:** ${ci['expected_revenue_at_risk']:.2f}  
                **Suggested Action:** {ci['recommended_action']}
                """
            )
        with d2:
            exp_df = explain_single_customer(model_pipe, crow, top_n=8).iloc[::-1]
            fig_exp = px.bar(
                exp_df, y="feature", x="contribution", orientation="h", color="direction",
                color_discrete_map={"Increases Risk": PALETTE["churn"], "Reduces Risk": PALETTE["retained"]},
                labels={"contribution": "Model Attribution (+ Risk / − Retain)", "feature": ""},
            )
            style_plotly_fig(fig_exp, height=280, title=f"Risk Contribution Breakdown — {pick_id}")
            st.plotly_chart(fig_exp, width="stretch")
