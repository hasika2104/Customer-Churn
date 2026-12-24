"""Customer Segmentation using scaled K-Means clustering with Silhouette & Elbow diagnostics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from config.settings import (
    FIGURES_DIR,
    PALETTE,
    RANDOM_STATE,
    SEGMENTATION_MODEL_PATH,
    SEGMENTATION_SUMMARY_PATH,
)

SEGMENTATION_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_addon_services",
    "churn_probability",
]


def _derive_segment_name(profile: dict[str, float], medians: dict[str, float], used_names: set[str]) -> tuple[str, str]:
    """Assign a data-driven segment label & description from observed centroid characteristics."""
    tenure = profile["avg_tenure"]
    monthly = profile["avg_monthly_charges"]
    risk = profile["avg_churn_probability"]
    addons = profile["avg_addon_services"]

    if risk >= 0.45 and tenure <= medians["tenure"]:
        base_name = "At-Risk Newcomers"
        desc = "Short-tenure accounts with elevated predicted churn risk and high early-exit sensitivity."
    elif risk >= 0.45:
        base_name = "High-Risk Value Accounts"
        desc = "Elevated churn probability paired with above-average monthly billing; prime retention target."
    elif tenure >= 48.0 and monthly >= medians["MonthlyCharges"] and addons >= medians["num_addon_services"]:
        base_name = "High-Value Loyalists"
        desc = "Long-tenured, multi-service subscribers generating strong recurring revenue with low churn."
    elif tenure >= medians["tenure"] and monthly >= medians["MonthlyCharges"]:
        base_name = "Mid-Tenure Core Subscribers"
        desc = "Established, higher-spend accounts with moderate churn exposure; candidates for loyalty and bundle retention."
    elif tenure >= medians["tenure"] and monthly < medians["MonthlyCharges"]:
        base_name = "Steady Budget Subscribers"
        desc = "Established, lower-monthly-spend accounts (often DSL or phone-only) with durable retention."
    elif monthly < medians["MonthlyCharges"] and tenure < medians["tenure"]:
        base_name = "Price-Sensitive Starters"
        desc = "Newer, lower-charge subscribers with modest add-on adoption."
    elif tenure < medians["tenure"] and risk < 0.45:
        base_name = "Developing Mid-Tier Accounts"
        desc = "Newer subscribers with moderate churn risk and room for onboarding & bundle growth."
    else:
        base_name = "Core Established Subscribers"
        desc = "Balanced tenure and billing with moderate-to-low churn exposure."

    name = base_name
    suffix = 2
    while name in used_names:
        name = f"{base_name} ({suffix})"
        suffix += 1
    used_names.add(name)
    return name, desc


def evaluate_k_range(X_scaled: np.ndarray, k_values: range = range(3, 7)) -> list[dict[str, Any]]:
    """Evaluate inertia, Silhouette score, and Davies-Bouldin index across candidate cluster counts."""
    diagnostics: list[dict[str, Any]] = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=15)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        diagnostics.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
                "davies_bouldin_index": round(db, 4),
            }
        )
    return diagnostics


def run_customer_segmentation(
    df: pd.DataFrame,
    n_clusters: int | None = 4,
    model_path: Path = SEGMENTATION_MODEL_PATH,
    summary_path: Path = SEGMENTATION_SUMMARY_PATH,
    fig_dir: Path = FIGURES_DIR,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit scaled K-Means clustering, evaluate cluster quality, and label customer segments."""
    missing = [c for c in SEGMENTATION_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required features for segmentation: {missing}")

    work = df.copy()
    X = work[SEGMENTATION_FEATURES].astype(float).values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    diagnostics = evaluate_k_range(X_scaled, k_values=range(3, 7))
    if n_clusters is None:
        best_entry = max(diagnostics, key=lambda d: d["silhouette_score"])
        chosen_k = best_entry["k"]
    else:
        chosen_k = int(n_clusters)

    kmeans = KMeans(n_clusters=chosen_k, random_state=RANDOM_STATE, n_init=20)
    raw_labels = kmeans.fit_predict(X_scaled)
    sil_score = float(silhouette_score(X_scaled, raw_labels))
    db_index = float(davies_bouldin_score(X_scaled, raw_labels))

    work["segment_id"] = raw_labels.astype(int)

    medians = {col: float(work[col].median()) for col in SEGMENTATION_FEATURES}

    # Build profiles ordered by average churn probability descending for deterministic naming
    cluster_rows = []
    for cid in sorted(work["segment_id"].unique()):
        sub = work[work["segment_id"] == cid]
        cluster_rows.append(
            {
                "segment_id": int(cid),
                "count": int(len(sub)),
                "share_pct": round(len(sub) / len(work) * 100.0, 2),
                "avg_tenure": round(float(sub["tenure"].mean()), 1),
                "avg_monthly_charges": round(float(sub["MonthlyCharges"].mean()), 2),
                "avg_total_charges": round(float(sub["TotalCharges"].mean()), 2),
                "avg_addon_services": round(float(sub["num_addon_services"].mean()), 2),
                "avg_churn_probability": round(float(sub["churn_probability"].mean()), 4),
                "actual_churn_rate_pct": round(float(sub["churn_flag"].mean() * 100.0), 2),
                "total_mrr": round(float(sub["MonthlyCharges"].sum()), 2),
                "active_mrr": round(float(sub.loc[sub["Churn"] == "No", "MonthlyCharges"].sum()), 2),
                "month_to_month_pct": round(float((sub["Contract"] == "Month-to-month").mean() * 100.0), 1),
            }
        )

    cluster_rows.sort(key=lambda r: (r["avg_churn_probability"], r["avg_monthly_charges"]), reverse=True)
    used_names: set[str] = set()
    id_to_name: dict[int, str] = {}
    id_to_desc: dict[int, str] = {}

    for row in cluster_rows:
        name, desc = _derive_segment_name(row, medians, used_names)
        row["segment_name"] = name
        row["description"] = desc
        id_to_name[row["segment_id"]] = name
        id_to_desc[row["segment_id"]] = desc

    work["segment_name"] = work["segment_id"].map(id_to_name)
    work["segment_description"] = work["segment_id"].map(id_to_desc)

    # Save clustering artifact
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"scaler": scaler, "kmeans": kmeans, "features": SEGMENTATION_FEATURES, "id_to_name": id_to_name},
        model_path,
    )

    summary = {
        "algorithm": "K-Means (StandardScaler normalized)",
        "selected_k": chosen_k,
        "features_used": SEGMENTATION_FEATURES,
        "feature_selection_rationale": (
            "Features capture lifecycle stage (tenure), current billing intensity (MonthlyCharges), "
            "cumulative relationship value (TotalCharges), bundle stickiness (num_addon_services), "
            "and model-estimated attrition risk (churn_probability). "
            "All features are z-score standardized so no single scale dominates Euclidean distance."
        ),
        "silhouette_score": round(sil_score, 4),
        "davies_bouldin_index": round(db_index, 4),
        "inertia": round(float(kmeans.inertia_), 2),
        "k_diagnostics": diagnostics,
        "segments": cluster_rows,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Save diagnostic figure
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))

    ks = [d["k"] for d in diagnostics]
    sils = [d["silhouette_score"] for d in diagnostics]
    axes[0].plot(ks, sils, marker="o", linewidth=2.2, color=PALETTE["primary"])
    axes[0].axvline(chosen_k, color=PALETTE["churn"], linestyle="--", linewidth=1.2, label=f"Selected k={chosen_k}")
    axes[0].set_title("K-Means Cluster Quality (Silhouette Score)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Silhouette Score (higher is better)")
    axes[0].legend()

    seg_colors = [PALETTE["churn"], PALETTE["warning"], PALETTE["primary"], PALETTE["retained"], PALETTE["accent"], PALETTE["teal"]]
    for idx, row in enumerate(cluster_rows):
        sub = work[work["segment_id"] == row["segment_id"]]
        axes[1].scatter(
            sub["tenure"],
            sub["MonthlyCharges"],
            s=16,
            alpha=0.45,
            color=seg_colors[idx % len(seg_colors)],
            label=row["segment_name"],
        )
    axes[1].set_title("Customer Segments: Tenure vs. Monthly Charges")
    axes[1].set_xlabel("Tenure (Months)")
    axes[1].set_ylabel("Monthly Charges ($)")
    axes[1].legend(fontsize=8, loc="best", frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "07_customer_segmentation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return work, summary
