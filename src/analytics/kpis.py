"""Business KPI calculation engine with explicit, auditable formulas."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config.settings import DEFAULT_HIGH_RISK_THRESHOLD, DEFAULT_LOW_RISK_THRESHOLD


KPI_DEFINITIONS: list[dict[str, str]] = [
    {
        "kpi": "Total Customers",
        "formula": "COUNT(customerID)",
        "note": "All accounts present in the selected scope/filter.",
    },
    {
        "kpi": "Active Customers",
        "formula": "COUNT(customerID WHERE Churn = 'No')",
        "note": "Current non-churned subscribers.",
    },
    {
        "kpi": "Churned Customers",
        "formula": "COUNT(customerID WHERE Churn = 'Yes')",
        "note": "Subscribers who exited during the observed snapshot window.",
    },
    {
        "kpi": "Overall Churn Rate (%)",
        "formula": "(Churned Customers / Total Customers) × 100",
        "note": "Share of customers who churned (snapshot rate, not annualized).",
    },
    {
        "kpi": "Retention Rate (%)",
        "formula": "100 − Churn Rate (%)",
        "note": "Share of customers remaining active.",
    },
    {
        "kpi": "Average Customer Tenure (mo)",
        "formula": "MEAN(tenure)",
        "note": "Average months elapsed since account inception.",
    },
    {
        "kpi": "Average Monthly Charges ($)",
        "formula": "MEAN(MonthlyCharges)",
        "note": "Average recurring monthly invoice amount per customer (ARPU proxy).",
    },
    {
        "kpi": "Total Monthly Recurring Revenue (MRR)",
        "formula": "SUM(MonthlyCharges)",
        "note": "Total billed monthly run-rate across all accounts in scope; Active MRR excludes churned accounts.",
    },
    {
        "kpi": "Revenue Associated with Churned Customers",
        "formula": "SUM(MonthlyCharges WHERE Churn = 'Yes')",
        "note": "Observed monthly billing associated with accounts that have already churned (actual historical exposure).",
    },
    {
        "kpi": "High-Risk Revenue at Risk (Active)",
        "formula": "SUM(MonthlyCharges WHERE Churn = 'No' AND churn_probability >= high_threshold)",
        "note": "Active MRR held by customers flagged High Risk (potential future exposure, NOT realized loss).",
    },
    {
        "kpi": "Expected Monthly Revenue at Risk (Active)",
        "formula": "SUM(MonthlyCharges × churn_probability WHERE Churn = 'No')",
        "note": "Probability-weighted monthly exposure among active accounts. Distinct from already-churned revenue.",
    },
    {
        "kpi": "Simple Illustrative CLV Estimate",
        "formula": "(Active Avg Monthly Charges × Avg Tenure) OR ARPU / Snapshot Churn Rate",
        "note": "Historical realized spend proxy = MEAN(TotalCharges). Steady-state formula (ARPU / Churn Rate) assumes constant gross margin (100% revenue basis) and flat churn rate; shown as an illustrative benchmark only.",
    },
]


def compute_kpis(
    df: pd.DataFrame,
    low_threshold: float = DEFAULT_LOW_RISK_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_RISK_THRESHOLD,
) -> dict[str, Any]:
    """Compute core business KPIs and revenue exposure metrics safely for any filtered slice."""
    if df.empty:
        return {
            "total_customers": 0,
            "active_customers": 0,
            "churned_customers": 0,
            "churn_rate_pct": 0.0,
            "retention_rate_pct": 0.0,
            "avg_tenure_months": 0.0,
            "avg_monthly_charges": 0.0,
            "total_mrr": 0.0,
            "active_mrr": 0.0,
            "churned_mrr": 0.0,
            "total_cumulative_billed": 0.0,
            "avg_historical_billed_clv": 0.0,
            "illustrative_steady_state_clv": None,
            "high_risk_active_customers": 0,
            "high_risk_revenue_at_risk": 0.0,
            "expected_revenue_at_risk": 0.0,
            "annualized_expected_revenue_at_risk": 0.0,
            "medium_risk_active_customers": 0,
            "low_risk_active_customers": 0,
        }

    total_customers = int(len(df))
    churn_mask = df["Churn"] == "Yes"
    active_mask = ~churn_mask

    churned_customers = int(churn_mask.sum())
    active_customers = int(active_mask.sum())

    churn_rate = churned_customers / total_customers
    retention_rate = 1.0 - churn_rate

    avg_tenure = float(df["tenure"].mean())
    avg_monthly = float(df["MonthlyCharges"].mean())
    total_mrr = float(df["MonthlyCharges"].sum())
    active_mrr = float(df.loc[active_mask, "MonthlyCharges"].sum())
    churned_mrr = float(df.loc[churn_mask, "MonthlyCharges"].sum())
    total_billed = float(df["TotalCharges"].sum())
    avg_hist_clv = float(df["TotalCharges"].mean())

    # Revenue-based steady-state CLV proxy ONLY when churn rate > 0
    # Gross margin is unknown in this dataset, so clearly labeled as gross revenue proxy.
    steady_state_clv = round(avg_monthly / churn_rate, 2) if churn_rate > 0 else None

    result: dict[str, Any] = {
        "total_customers": total_customers,
        "active_customers": active_customers,
        "churned_customers": churned_customers,
        "churn_rate_pct": round(churn_rate * 100.0, 2),
        "retention_rate_pct": round(retention_rate * 100.0, 2),
        "avg_tenure_months": round(avg_tenure, 1),
        "avg_monthly_charges": round(avg_monthly, 2),
        "total_mrr": round(total_mrr, 2),
        "active_mrr": round(active_mrr, 2),
        "churned_mrr": round(churned_mrr, 2),
        "churned_mrr_share_pct": round((churned_mrr / total_mrr * 100.0) if total_mrr > 0 else 0.0, 2),
        "total_cumulative_billed": round(total_billed, 2),
        "avg_historical_billed_clv": round(avg_hist_clv, 2),
        "illustrative_steady_state_clv": steady_state_clv,
        "high_risk_active_customers": 0,
        "high_risk_revenue_at_risk": 0.0,
        "expected_revenue_at_risk": 0.0,
        "annualized_expected_revenue_at_risk": 0.0,
        "medium_risk_active_customers": 0,
        "low_risk_active_customers": 0,
    }

    if "churn_probability" in df.columns:
        active_df = df.loc[active_mask]
        probs = active_df["churn_probability"].astype(float)
        charges = active_df["MonthlyCharges"].astype(float)

        high_mask = probs >= high_threshold
        med_mask = (probs >= low_threshold) & (probs < high_threshold)
        low_mask = probs < low_threshold

        expected_rar = float((charges * probs).sum())
        result.update(
            {
                "high_risk_active_customers": int(high_mask.sum()),
                "medium_risk_active_customers": int(med_mask.sum()),
                "low_risk_active_customers": int(low_mask.sum()),
                "high_risk_revenue_at_risk": round(float(charges.loc[high_mask].sum()), 2),
                "expected_revenue_at_risk": round(expected_rar, 2),
                "annualized_expected_revenue_at_risk": round(expected_rar * 12.0, 2),
                "avg_active_churn_prob_pct": round(float(probs.mean() * 100.0), 2) if len(active_df) else 0.0,
            }
        )

    return result


def compute_tenure_survival_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-sectional retention & churn breakdown by tenure band (not calendar cohorts)."""
    order = ["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"]
    grouped = (
        df.groupby("tenure_group", observed=False)
        .agg(
            customers=("customerID", "count"),
            churned=("churn_flag", "sum"),
            active=("churn_flag", lambda s: int((s == 0).sum())),
            churn_rate_pct=("churn_flag", lambda s: round(float(s.mean() * 100.0), 2)),
            mrr=("MonthlyCharges", "sum"),
            avg_monthly_charges=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )
    grouped["retention_rate_pct"] = (100.0 - grouped["churn_rate_pct"]).round(2)
    grouped["order_idx"] = grouped["tenure_group"].map({k: i for i, k in enumerate(order)})
    grouped = grouped.sort_values("order_idx").drop(columns=["order_idx"]).reset_index(drop=True)
    grouped["mrr"] = grouped["mrr"].round(2)
    grouped["avg_monthly_charges"] = grouped["avg_monthly_charges"].round(2)
    return grouped


def compute_contract_tenure_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Compute retention rate matrix across Contract Type x Tenure Band (cross-sectional)."""
    order = ["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"]
    pivot = df.pivot_table(
        index="Contract",
        columns="tenure_group",
        values="churn_flag",
        aggfunc=lambda s: round((1.0 - float(s.mean())) * 100.0, 1),
    )
    cols = [c for c in order if c in pivot.columns]
    row_order = [r for r in ["Month-to-month", "One year", "Two year"] if r in pivot.index]
    return pivot.reindex(index=row_order, columns=cols)


def compute_revenue_breakdown(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute total, active, churned, and at-risk MRR grouped by any dimension."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()
    agg_df = (
        df.groupby(group_col, observed=False)
        .apply(
            lambda g: pd.Series(
                {
                    "customers": int(len(g)),
                    "active_customers": int((g["Churn"] == "No").sum()),
                    "churned_customers": int((g["Churn"] == "Yes").sum()),
                    "churn_rate_pct": round(float((g["Churn"] == "Yes").mean() * 100.0), 2),
                    "total_mrr": round(float(g["MonthlyCharges"].sum()), 2),
                    "active_mrr": round(float(g.loc[g["Churn"] == "No", "MonthlyCharges"].sum()), 2),
                    "churned_mrr": round(float(g.loc[g["Churn"] == "Yes", "MonthlyCharges"].sum()), 2),
                    "expected_rev_at_risk": round(
                        float(
                            (
                                g.loc[g["Churn"] == "No", "MonthlyCharges"]
                                * g.loc[g["Churn"] == "No", "churn_probability"]
                            ).sum()
                        ),
                        2,
                    )
                    if "churn_probability" in g.columns
                    else 0.0,
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )
    return agg_df.sort_values("total_mrr", ascending=False).reset_index(drop=True)
