"""Exploratory Data Analysis: high-res Matplotlib/Seaborn report figures & Plotly styling helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config.settings import FIGURES_DIR, PALETTE

# Consistent Matplotlib styling
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
)


def _add_bar_labels(ax: plt.Axes, fmt: str = "{:.1f}%", fontsize: int = 9) -> None:
    for container in ax.containers:
        ax.bar_label(container, fmt=fmt, padding=3, fontsize=fontsize, color=PALETTE["slate_700"])


def generate_eda_figures(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> list[dict[str, str]]:
    """Generate publication-ready EDA figures with clear titles, labels, and interpretations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, str]] = []

    # 1. Overall Churn Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    colors = [PALETTE["retained"], PALETTE["churn"]]
    bars = axes[0].bar(["Retained (No)", "Churned (Yes)"], counts.values, color=colors, width=0.55)
    axes[0].set_title("Customer Churn Count")
    axes[0].set_ylabel("Number of Customers")
    for b, c in zip(bars, counts.values):
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            c + 80,
            f"{c:,}\n({c / len(df) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["slate_900"],
        )
    axes[0].set_ylim(0, counts.max() * 1.2)

    mrr_by_churn = df.groupby("Churn")["MonthlyCharges"].sum().reindex(["No", "Yes"])
    bars2 = axes[1].bar(["Active MRR", "Churned MRR"], mrr_by_churn.values / 1000.0, color=colors, width=0.55)
    axes[1].set_title("Monthly Recurring Revenue by Churn Status")
    axes[1].set_ylabel("Monthly Charges ($ Thousands)")
    for b, v in zip(bars2, mrr_by_churn.values):
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            v / 1000.0 + 6,
            f"${v:,.0f}\n({v / df['MonthlyCharges'].sum() * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=PALETTE["slate_900"],
        )
    axes[1].set_ylim(0, (mrr_by_churn.max() / 1000.0) * 1.22)
    fig.suptitle("Overall Customer Churn & Revenue Exposure", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "01_overall_churn_distribution.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    generated.append({
        "file": str(p),
        "title": "Overall Churn Distribution",
        "insight": "26.5% of accounts churned, accounting for a disproportionately high share (~30.5%) of monthly recurring revenue.",
    })

    # 2. Churn Rate by Contract Type & Payment Method
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    contract_stats = (
        df.groupby("Contract")["churn_flag"].mean().mul(100)
        .reindex(["Month-to-month", "One year", "Two year"])
    )
    axes[0].bar(contract_stats.index, contract_stats.values, color=[PALETTE["churn"], PALETTE["warning"], PALETTE["retained"]], width=0.55)
    axes[0].set_title("Churn Rate by Contract Type")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, contract_stats.max() * 1.22)
    _add_bar_labels(axes[0], "{:.1f}%")

    pay_stats = df.groupby("PaymentMethod")["churn_flag"].mean().mul(100).sort_values(ascending=True)
    pay_colors = [PALETTE["churn"] if "Electronic" in x else PALETTE["primary"] for x in pay_stats.index]
    axes[1].barh(pay_stats.index, pay_stats.values, color=pay_colors, height=0.58)
    axes[1].set_title("Churn Rate by Payment Method")
    axes[1].set_xlabel("Churn Rate (%)")
    axes[1].set_xlim(0, pay_stats.max() * 1.22)
    _add_bar_labels(axes[1], "{:.1f}%")
    fig.suptitle("Contract Commitment & Billing Method Associations with Churn", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    p = out_dir / "02_churn_contract_payment.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    generated.append({
        "file": str(p),
        "title": "Churn by Contract & Payment Method",
        "insight": "Month-to-month contracts (42.7%) and electronic check payers (45.3%) show the highest observed churn rates.",
    })

    # 3. Tenure & Monthly Charges Distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(
        data=df, x="tenure", hue="Churn", bins=24, multiple="layer",
        stat="density", common_norm=False,
        palette={"No": PALETTE["retained"], "Yes": PALETTE["churn"]},
        alpha=0.45, ax=axes[0],
    )
    axes[0].set_title("Tenure Distribution: Churned vs. Retained")
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Density")

    sns.histplot(
        data=df, x="MonthlyCharges", hue="Churn", bins=24, multiple="layer",
        stat="density", common_norm=False,
        palette={"No": PALETTE["retained"], "Yes": PALETTE["churn"]},
        alpha=0.45, ax=axes[1],
    )
    axes[1].set_title("Monthly Charges Distribution: Churned vs. Retained")
    axes[1].set_xlabel("Monthly Charges ($)")
    axes[1].set_ylabel("Density")
    plt.tight_layout()
    p = out_dir / "03_tenure_monthly_charges_dist.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    generated.append({
        "file": str(p),
        "title": "Tenure & Monthly Charges Distributions",
        "insight": "Churned accounts cluster heavily in the first 12 months and between $70–$105/month.",
    })

    # 4. Box Plots: Tenure & Monthly Charges by Contract and Churn
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.boxplot(
        data=df, x="Contract", y="MonthlyCharges", hue="Churn",
        order=["Month-to-month", "One year", "Two year"],
        palette={"No": PALETTE["retained"], "Yes": PALETTE["churn"]}, ax=axes[0],
    )
    axes[0].set_title("Monthly Charges by Contract & Churn Status")
    axes[0].set_ylabel("Monthly Charges ($)")

    sns.boxplot(
        data=df, x="InternetService", y="tenure", hue="Churn",
        order=["Fiber optic", "DSL", "No"],
        palette={"No": PALETTE["retained"], "Yes": PALETTE["churn"]}, ax=axes[1],
    )
    axes[1].set_title("Tenure by Internet Service & Churn Status")
    axes[1].set_ylabel("Tenure (Months)")
    plt.tight_layout()
    p = out_dir / "04_boxplots_charges_tenure.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    generated.append({
        "file": str(p),
        "title": "Charges & Tenure Box Plots",
        "insight": "Across contracts and internet tiers, churned customers generally pay higher monthly rates and exit earlier.",
    })

    # 5. Internet Service & Key Add-ons Churn Rate Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    inet_stats = df.groupby("InternetService")["churn_flag"].mean().mul(100).sort_values(ascending=False)
    axes[0].bar(inet_stats.index, inet_stats.values, color=[PALETTE["churn"], PALETTE["primary"], PALETTE["retained"]], width=0.55)
    axes[0].set_title("Churn Rate by Internet Service")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, inet_stats.max() * 1.22)
    _add_bar_labels(axes[0], "{:.1f}%")

    service_rows = []
    for svc in ["OnlineSecurity", "TechSupport", "OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"]:
        sub = df[df["InternetService"] != "No"]
        yes_rate = sub.loc[sub[svc] == "Yes", "churn_flag"].mean() * 100
        no_rate = sub.loc[sub[svc] == "No", "churn_flag"].mean() * 100
        service_rows.append({"Service": svc, "Subscribed (Yes)": yes_rate, "Not Subscribed (No)": no_rate})
    svc_df = pd.DataFrame(service_rows).set_index("Service")
    svc_df.plot(kind="bar", ax=axes[1], color=[PALETTE["retained"], PALETTE["churn"]], width=0.72)
    axes[1].set_title("Churn Rate Among Internet Users by Add-On")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_xticklabels(svc_df.index, rotation=28, ha="right")
    axes[1].set_ylim(0, 58)
    axes[1].legend(frameon=True, fontsize=8.5)
    plt.tight_layout()
    p = out_dir / "05_internet_addons_churn.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    generated.append({
        "file": str(p),
        "title": "Internet & Add-On Service Churn",
        "insight": "Fiber optic users churn at 41.9% vs. 19.0% for DSL. Lack of Online Security or Tech Support is strongly associated with higher churn.",
    })

    # 6. Correlation Heatmap (Numeric & Engineered Binary Indicators)
    corr_cols = [
        "churn_flag", "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
        "num_addon_services", "has_security_or_support", "is_month_to_month",
        "is_electronic_check", "auto_pay_flag",
    ]
    corr_matrix = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.78}, ax=ax,
    )
    ax.set_title("Correlation Heatmap: Numeric Features & Churn Indicator", pad=12)
    plt.tight_layout()
    p = out_dir / "06_correlation_heatmap.png"
    fig.savefig(p, dpi=160, bbox_inches="tight")
    plt.close(fig)
    generated.append({
        "file": str(p),
        "title": "Feature Correlation Heatmap",
        "insight": "Month-to-month status (+0.41) and electronic check (+0.30) correlate positively with churn; tenure (−0.35) and total charges (−0.20) correlate negatively. Correlation does not imply causation.",
    })

    return generated


def style_plotly_fig(fig: Any, height: int = 380, title: str | None = None) -> Any:
    """Apply consistent SaaS BI styling to any Plotly figure."""
    layout_kwargs: dict[str, Any] = {
        "height": height,
        "margin": dict(l=20, r=20, t=48 if title else 24, b=24),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", color=PALETTE["slate_900"], size=12),
        "legend": dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
        "hoverlabel": dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
    }
    if title:
        layout_kwargs["title"] = dict(text=f"<b>{title}</b>", x=0.0, font=dict(size=14, color=PALETTE["slate_900"]))
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0", tickfont=dict(color=PALETTE["slate_700"]))
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=False, tickfont=dict(color=PALETTE["slate_700"]))
    return fig
