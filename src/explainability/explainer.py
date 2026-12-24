"""Model Explainability module using SHAP (with exact linear/tree fallback) and plain-English labels."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config.settings import EXPLAINABILITY_PATH, FIGURES_DIR, PALETTE
from src.prediction.trainer import prepare_feature_frame


def clean_feature_label(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into business-friendly labels."""
    name = raw_name.replace("num__", "").replace("cat__", "")
    replacements = {
        "tenure": "Tenure (months)",
        "MonthlyCharges": "Monthly Charges ($)",
        "TotalCharges": "Total Charges ($)",
        "SeniorCitizen": "Senior Citizen",
        "num_addon_services": "Number of Add-On Services",
        "has_security_or_support": "Has Security or Tech Support",
        "has_streaming": "Has Streaming Bundle",
        "is_electronic_check": "Pays via Electronic Check",
        "auto_pay_flag": "Automatic Payment Enabled",
        "is_month_to_month": "Month-to-Month Contract",
        "avg_monthly_spend": "Avg Monthly Spend ($)",
    }
    if name in replacements:
        return replacements[name]
    if "_" in name:
        prefix, val = name.split("_", 1)
        return f"{prefix}: {val}"
    return name


def compute_global_explainability(
    model_pipe: Pipeline,
    df: pd.DataFrame,
    out_path: Path = EXPLAINABILITY_PATH,
    fig_dir: Path = FIGURES_DIR,
    sample_size: int = 500,
) -> dict[str, Any]:
    """Compute global feature importance using SHAP when practical, else exact coefficients/importances."""
    X_raw = prepare_feature_frame(df)
    sample = X_raw.sample(n=min(sample_size, len(X_raw)), random_state=42)

    pre = model_pipe.named_steps["preprocessor"]
    clf = model_pipe.named_steps["clf"]
    feature_names = [clean_feature_label(f) for f in pre.get_feature_names_out()]
    X_trans = pre.transform(sample)

    method_used = "Model-specific feature importance"
    mean_abs_values = np.zeros(len(feature_names))
    signed_direction = np.zeros(len(feature_names))

    # Try SHAP first for faithful additive attributions
    shap_ok = False
    try:
        import shap  # type: ignore

        if hasattr(clf, "coef_"):
            background = shap.sample(X_trans, min(100, len(X_trans)), random_state=42)
            explainer = shap.LinearExplainer(clf, background)
            sv = explainer.shap_values(X_trans)
            if isinstance(sv, list):
                sv = sv[1]
            mean_abs_values = np.abs(sv).mean(axis=0)
            # Correlation between feature value & SHAP gives risk direction (+ increases churn risk)
            for i in range(sv.shape[1]):
                if np.std(X_trans[:, i]) > 1e-9 and np.std(sv[:, i]) > 1e-9:
                    signed_direction[i] = float(np.corrcoef(X_trans[:, i], sv[:, i])[0, 1])
            method_used = "SHAP LinearExplainer (exact additive log-odds attributions)"
            shap_ok = True
        elif hasattr(clf, "feature_importances_"):
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_trans)
            if isinstance(sv, list):
                sv = sv[1]
            elif getattr(sv, "ndim", 2) == 3:
                sv = sv[:, :, 1]
            mean_abs_values = np.abs(sv).mean(axis=0)
            for i in range(sv.shape[1]):
                if np.std(X_trans[:, i]) > 1e-9 and np.std(sv[:, i]) > 1e-9:
                    signed_direction[i] = float(np.corrcoef(X_trans[:, i], sv[:, i])[0, 1])
            method_used = "SHAP TreeExplainer (mean |SHAP value|)"
            shap_ok = True
    except Exception:
        shap_ok = False

    if not shap_ok:
        if hasattr(clf, "coef_"):
            coefs = clf.coef_.ravel()
            mean_abs_values = np.abs(coefs)
            signed_direction = np.sign(coefs)
            method_used = "Standardized Logistic Regression Coefficients (|β|)"
        elif hasattr(clf, "feature_importances_"):
            mean_abs_values = clf.feature_importances_
            method_used = "Tree-Based Gini/Gain Feature Importance"

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": mean_abs_values,
            "direction_corr": signed_direction,
        }
    ).sort_values("importance", ascending=False)

    top_items = []
    for _, row in importance_df.head(20).iterrows():
        d = float(row["direction_corr"])
        if d > 0.15:
            effect = "Increases predicted churn risk"
        elif d < -0.15:
            effect = "Decreases predicted churn risk"
        else:
            effect = "Context-dependent / mixed effect"
        top_items.append(
            {
                "feature": str(row["feature"]),
                "importance": round(float(row["importance"]), 4),
                "direction": round(d, 3),
                "effect_label": effect,
            }
        )

    payload = {
        "method": method_used,
        "sample_size": int(len(sample)),
        "note": (
            "Feature importance reflects predictive association used by the model — "
            "it does NOT prove causal impact."
        ),
        "top_features": top_items,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Save global importance plot
    fig_dir.mkdir(parents=True, exist_ok=True)
    top15 = importance_df.head(15).iloc[::-1]
    colors = [
        PALETTE["churn"] if d > 0.15 else (PALETTE["retained"] if d < -0.15 else PALETTE["primary"])
        for d in top15["direction_corr"]
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.barh(top15["feature"], top15["importance"], color=colors, height=0.66)
    ax.set_title(f"Top 15 Churn Predictors — {method_used.split(' (')[0]}", pad=12)
    ax.set_xlabel("Mean Absolute Contribution / Importance")
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(color=PALETTE["churn"], label="Higher value → Higher churn risk"),
        Patch(color=PALETTE["retained"], label="Higher value → Lower churn risk"),
        Patch(color=PALETTE["primary"], label="Mixed / context-dependent"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "10_feature_importance.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return payload


def explain_single_customer(model_pipe: Pipeline, customer_row: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Explain an individual customer's predicted churn risk in plain business terms."""
    X_raw = prepare_feature_frame(customer_row.iloc[[0]])
    pre = model_pipe.named_steps["preprocessor"]
    clf = model_pipe.named_steps["clf"]
    feature_names = [clean_feature_label(f) for f in pre.get_feature_names_out()]
    X_trans = pre.transform(X_raw)

    contribs = np.zeros(len(feature_names))
    if hasattr(clf, "coef_"):
        # For linear models, contribution to log-odds = coef_i * x_i (centered on standardized features)
        contribs = clf.coef_.ravel() * X_trans[0]
    else:
        try:
            import shap  # type: ignore
            explainer = shap.TreeExplainer(clf)
            sv = explainer.shap_values(X_trans)
            if isinstance(sv, list):
                sv = sv[1]
            elif getattr(sv, "ndim", 2) == 3:
                sv = sv[:, :, 1]
            contribs = sv[0]
        except Exception:
            contribs = clf.feature_importances_ * (X_trans[0] != 0).astype(float)

    rows = pd.DataFrame(
        {
            "feature": feature_names,
            "contribution": np.round(contribs, 4),
            "abs_contribution": np.abs(contribs),
            "value_encoded": np.round(X_trans[0], 3),
        }
    )
    rows = rows[rows["abs_contribution"] > 1e-4].sort_values("abs_contribution", ascending=False).head(top_n)
    rows["direction"] = np.where(rows["contribution"] >= 0, "Increases Risk", "Reduces Risk")
    return rows.drop(columns=["abs_contribution"]).reset_index(drop=True)


def summarize_risk_factors(row: pd.Series) -> str:
    """Return a concise, human-readable list of top observed risk drivers for a customer row."""
    factors: list[str] = []
    if row["Contract"] == "Month-to-month":
        factors.append("Month-to-month contract")
    if int(row["tenure"]) <= 12:
        factors.append(f"Short tenure ({int(row['tenure'])}m)")
    if row["PaymentMethod"] == "Electronic check":
        factors.append("Electronic check billing")
    if row["InternetService"] == "Fiber optic":
        factors.append("Fiber optic plan")
    if row["OnlineSecurity"] == "No" and row["InternetService"] != "No":
        factors.append("No Online Security")
    if row["TechSupport"] == "No" and row["InternetService"] != "No":
        factors.append("No Tech Support")
    if float(row["MonthlyCharges"]) >= 80.0:
        factors.append(f"High monthly charge (${float(row['MonthlyCharges']):.0f})")
    if not factors:
        return "Stable profile — no major risk flags"
    return "; ".join(factors[:3])
