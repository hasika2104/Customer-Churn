"""Retention risk categorization, campaign prioritization, and what-if scenario simulator."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config.settings import DEFAULT_HIGH_RISK_THRESHOLD, DEFAULT_LOW_RISK_THRESHOLD
from src.explainability.explainer import summarize_risk_factors
from src.prediction.trainer import predict_churn_probability


def assign_risk_category(
    probability: float,
    low_threshold: float = DEFAULT_LOW_RISK_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_RISK_THRESHOLD,
) -> str:
    """Assign an operational risk label from predicted churn probability."""
    if low_threshold >= high_threshold:
        raise ValueError("low_threshold must be strictly less than high_threshold.")
    if probability >= high_threshold:
        return "High Risk"
    if probability >= low_threshold:
        return "Medium Risk"
    return "Low Risk"


def assign_priority_tier(risk_category: str, monthly_charges: float, high_rev_cutoff: float) -> str:
    """Prioritize retention outreach combining risk tier and monthly recurring revenue."""
    if risk_category == "High Risk" and monthly_charges >= high_rev_cutoff:
        return "Priority 1: High Risk / High Revenue"
    if risk_category == "High Risk":
        return "Priority 2: High Risk / Moderate Revenue"
    if risk_category == "Medium Risk":
        return "Priority 3: Medium Risk"
    return "Monitor: Low Risk"


def recommend_retention_action(row: pd.Series) -> str:
    """Generate a grounded, non-prescriptive retention recommendation based on observed attributes."""
    risk = str(row.get("risk_category", "Low Risk"))
    if risk == "Low Risk":
        return "Maintain periodic satisfaction check-ins and loyalty recognition."

    actions: list[str] = []
    if row["Contract"] == "Month-to-month":
        actions.append("offer a 1-year contract review with loyalty incentive")
    if row["InternetService"] != "No" and (row["OnlineSecurity"] == "No" or row["TechSupport"] == "No"):
        actions.append("bundle Tech Support / Online Security check-in")
    if row["PaymentMethod"] == "Electronic check":
        actions.append("invite customer to opt into automatic card/bank billing")
    if float(row["MonthlyCharges"]) >= 80.0:
        actions.append("conduct a pricing/plan fit review")
    if int(row["tenure"]) <= 12:
        actions.append("schedule proactive new-customer onboarding follow-up")

    if not actions:
        return "Conduct account health outreach to confirm service satisfaction."

    selected = actions[:2]
    text = " & ".join(selected)
    return text[0].upper() + text[1:] + "."


def apply_risk_and_retention(
    df: pd.DataFrame,
    low_threshold: float = DEFAULT_LOW_RISK_THRESHOLD,
    high_threshold: float = DEFAULT_HIGH_RISK_THRESHOLD,
    high_rev_quantile: float = 0.60,
) -> pd.DataFrame:
    """Attach risk categories, expected revenue at risk, priority tiers, factors, and actions."""
    if low_threshold >= high_threshold:
        raise ValueError("low_threshold must be strictly less than high_threshold.")

    out = df.copy()
    if "churn_probability" not in out.columns:
        raise ValueError("DataFrame must contain `churn_probability` column.")

    high_rev_cutoff = float(out["MonthlyCharges"].quantile(high_rev_quantile))

    out["risk_category"] = out["churn_probability"].apply(
        lambda p: assign_risk_category(float(p), low_threshold, high_threshold)
    )
    out["priority_tier"] = [
        assign_priority_tier(rc, float(mc), high_rev_cutoff)
        for rc, mc in zip(out["risk_category"], out["MonthlyCharges"])
    ]
    out["expected_revenue_at_risk"] = (out["MonthlyCharges"] * out["churn_probability"]).round(2)
    out["primary_risk_factor"] = out.apply(summarize_risk_factors, axis=1)
    out["recommended_action"] = out.apply(recommend_retention_action, axis=1)
    out.attrs["high_rev_cutoff"] = round(high_rev_cutoff, 2)
    return out


def summarize_priority_tiers(scored_active_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize customer counts, MRR exposure, and top risk factors per priority tier."""
    order = [
        "Priority 1: High Risk / High Revenue",
        "Priority 2: High Risk / Moderate Revenue",
        "Priority 3: Medium Risk",
        "Monitor: Low Risk",
    ]
    rows = []
    for tier in order:
        sub = scored_active_df[scored_active_df["priority_tier"] == tier]
        if sub.empty:
            rows.append(
                {
                    "priority_tier": tier,
                    "customers": 0,
                    "associated_mrr": 0.0,
                    "expected_rev_at_risk": 0.0,
                    "avg_churn_prob_pct": 0.0,
                    "avg_tenure_months": 0.0,
                    "top_risk_factor": "—",
                }
            )
            continue
        top_factor = sub["primary_risk_factor"].mode().iloc[0] if not sub["primary_risk_factor"].empty else "—"
        rows.append(
            {
                "priority_tier": tier,
                "customers": int(len(sub)),
                "associated_mrr": round(float(sub["MonthlyCharges"].sum()), 2),
                "expected_rev_at_risk": round(float(sub["expected_revenue_at_risk"].sum()), 2),
                "avg_churn_prob_pct": round(float(sub["churn_probability"].mean() * 100.0), 1),
                "avg_tenure_months": round(float(sub["tenure"].mean()), 1),
                "top_risk_factor": str(top_factor),
            }
        )
    return pd.DataFrame(rows)


def simulate_what_if_scenario(
    model_pipe: Pipeline,
    base_customer: pd.Series | dict[str, Any],
    changes: dict[str, Any],
) -> dict[str, Any]:
    """Compare baseline vs. hypothetical scenario churn probability using the trained model.

    IMPORTANT: Output represents a model-based associative scenario, NOT a proven causal effect.
    """
    base_df = pd.DataFrame([dict(base_customer)])
    scenario_df = base_df.copy()

    for key, val in changes.items():
        if key in scenario_df.columns:
            scenario_df.loc[:, key] = val

    # Recompute derived features affected by editable fields
    addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    for target in (base_df, scenario_df):
        target["num_addon_services"] = sum((target[c] == "Yes").astype(int) for c in addons)
        target["has_security_or_support"] = (
            (target["OnlineSecurity"] == "Yes") | (target["TechSupport"] == "Yes")
        ).astype(int)
        target["has_streaming"] = (
            (target["StreamingTV"] == "Yes") | (target["StreamingMovies"] == "Yes")
        ).astype(int)
        target["is_electronic_check"] = (target["PaymentMethod"] == "Electronic check").astype(int)
        target["auto_pay_flag"] = target["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False).astype(int)
        target["is_month_to_month"] = (target["Contract"] == "Month-to-month").astype(int)
        target["avg_monthly_spend"] = np.where(
            target["tenure"] > 0,
            target["TotalCharges"] / target["tenure"],
            target["MonthlyCharges"],
        )

    before_prob = float(predict_churn_probability(model_pipe, base_df)[0])
    after_prob = float(predict_churn_probability(model_pipe, scenario_df)[0])
    delta = after_prob - before_prob

    return {
        "before_probability": round(before_prob, 4),
        "after_probability": round(after_prob, 4),
        "delta_probability": round(delta, 4),
        "delta_percentage_points": round(delta * 100.0, 2),
        "relative_change_pct": round((delta / before_prob * 100.0) if before_prob > 0 else 0.0, 1),
        "monthly_charge_before": round(float(base_df["MonthlyCharges"].iloc[0]), 2),
        "monthly_charge_after": round(float(scenario_df["MonthlyCharges"].iloc[0]), 2),
        "disclaimer": (
            "Model-based scenario estimate only. Observed statistical associations do not guarantee "
            "that changing a contract, price, or service add-on will causally prevent churn."
        ),
    }
