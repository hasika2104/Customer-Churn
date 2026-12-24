"""CSV export helpers and executive PDF report generator (ReportLab)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import EXPORTS_DIR, FIGURES_DIR
from src.analytics.kpis import compute_kpis
from src.retention.strategy import summarize_priority_tiers


def generate_csv_exports(
    scored_df: pd.DataFrame,
    seg_summary: dict[str, Any],
    model_metrics: dict[str, Any],
    out_dir: Path = EXPORTS_DIR,
) -> dict[str, Path]:
    """Generate clean, non-sensitive portfolio-safe CSV exports for download."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    active_df = scored_df[scored_df["Churn"] == "No"].copy()

    # 1. High-risk active customers
    hr_cols = [
        "customerID", "tenure", "Contract", "InternetService", "PaymentMethod",
        "MonthlyCharges", "TotalCharges", "segment_name", "churn_probability",
        "risk_category", "priority_tier", "expected_revenue_at_risk",
        "primary_risk_factor", "recommended_action",
    ]
    hr_df = active_df[active_df["risk_category"] == "High Risk"][hr_cols].sort_values(
        "expected_revenue_at_risk", ascending=False
    )
    p_hr = out_dir / "high_risk_customers.csv"
    hr_df.to_csv(p_hr, index=False)
    paths["high_risk_customers"] = p_hr

    # 2. Customer segmentation summary & assignments
    seg_df = scored_df[
        ["customerID", "segment_id", "segment_name", "tenure", "Contract", "MonthlyCharges", "TotalCharges", "Churn", "churn_probability"]
    ]
    p_seg = out_dir / "customer_segments.csv"
    seg_df.to_csv(p_seg, index=False)
    paths["customer_segments"] = p_seg

    # 3. KPI summary
    kpis = compute_kpis(scored_df)
    kpi_rows = [{"metric": k, "value": v} for k, v in kpis.items()]
    p_kpi = out_dir / "kpi_summary.csv"
    pd.DataFrame(kpi_rows).to_csv(p_kpi, index=False)
    paths["kpi_summary"] = p_kpi

    # 4. Model evaluation report
    eval_rows = [
        {
            "model_name": m["model_name"],
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "cv_roc_auc_mean": m["cv_roc_auc_mean"],
            "cv_roc_auc_std": m["cv_roc_auc_std"],
            "selection_score": m["selection_score"],
            "selected": m["model_name"] == model_metrics["best_model_name"],
        }
        for m in model_metrics["models"]
    ]
    p_mod = out_dir / "model_evaluation_report.csv"
    pd.DataFrame(eval_rows).to_csv(p_mod, index=False)
    paths["model_evaluation"] = p_mod

    # 5. Retention prioritization report
    prio_df = summarize_priority_tiers(active_df)
    p_prio = out_dir / "retention_prioritization_report.csv"
    prio_df.to_csv(p_prio, index=False)
    paths["retention_prioritization"] = p_prio

    return paths


def generate_executive_pdf(
    scored_df: pd.DataFrame,
    seg_summary: dict[str, Any],
    model_metrics: dict[str, Any],
    explainability: dict[str, Any],
    out_path: Path | None = None,
    fig_dir: Path = FIGURES_DIR,
) -> Path:
    """Create a polished Executive Summary PDF report using ReportLab."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    if out_path is None:
        out_path = EXPORTS_DIR / "Executive_Churn_Retention_Report.pdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "DocSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        textColor=colors.HexColor("#1E40AF"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    disclaimer_style = ParagraphStyle(
        "Disc",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#64748B"),
        spaceBefore=4,
    )

    kpis = compute_kpis(scored_df)
    active_df = scored_df[scored_df["Churn"] == "No"]
    prio_df = summarize_priority_tiers(active_df)

    story: list[Any] = []
    story.append(Paragraph("Customer Churn &amp; Retention Intelligence Platform", title_style))
    story.append(
        Paragraph(
            f"Executive Analytics Summary  |  IBM Telco Customer Churn Dataset (n = {kpis['total_customers']:,})  |  Generated {datetime.now().strftime('%B %d, %Y')}",
            subtitle_style,
        )
    )

    # KPI Table
    story.append(Paragraph("1. Executive KPI Snapshot", h2_style))
    kpi_data = [
        ["Metric", "Value", "Metric", "Value"],
        ["Total Customers", f"{kpis['total_customers']:,}", "Total MRR (All Accounts)", f"${kpis['total_mrr']:,.2f}"],
        ["Active Customers", f"{kpis['active_customers']:,}", "Active MRR", f"${kpis['active_mrr']:,.2f}"],
        ["Churned Customers", f"{kpis['churned_customers']:,}", "Churned MRR (Realized)", f"${kpis['churned_mrr']:,.2f}"],
        ["Overall Churn Rate", f"{kpis['churn_rate_pct']:.2f}%", "High-Risk Active MRR", f"${kpis['high_risk_revenue_at_risk']:,.2f}"],
        ["Retention Rate", f"{kpis['retention_rate_pct']:.2f}%", "Expected MRR at Risk*", f"${kpis['expected_revenue_at_risk']:,.2f}"],
        ["Avg Tenure", f"{kpis['avg_tenure_months']:.1f} mo", "Avg Monthly Charge", f"${kpis['avg_monthly_charges']:.2f}"],
    ]
    tbl = Table(kpi_data, colWidths=[1.85 * inch, 1.35 * inch, 1.95 * inch, 1.45 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E40AF")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(tbl)
    story.append(
        Paragraph(
            "*Expected Monthly Revenue at Risk = SUM(MonthlyCharges × predicted churn probability) over active accounts only. "
            "It represents potential future exposure and is distinct from already-churned MRR.",
            disclaimer_style,
        )
    )

    # Key Findings (computed dynamically from scored_df)
    story.append(Paragraph("2. Key Business Findings", h2_style))
    c_rates = scored_df.groupby("Contract")["churn_flag"].mean().mul(100)
    p_rates = scored_df.groupby("PaymentMethod")["churn_flag"].mean().mul(100)
    i_rates = scored_df.groupby("InternetService")["churn_flag"].mean().mul(100)
    t_early = scored_df.loc[scored_df["tenure"] <= 12, "churn_flag"].mean() * 100
    t_late = scored_df.loc[scored_df["tenure"] > 60, "churn_flag"].mean() * 100
    findings = [
        f"Month-to-month contracts show substantially higher churn ({c_rates.get('Month-to-month', 0):.1f}%) than one-year ({c_rates.get('One year', 0):.1f}%) and two-year ({c_rates.get('Two year', 0):.1f}%) commitments.",
        f"Electronic check payers exhibit the highest observed churn ({p_rates.get('Electronic check', 0):.1f}%), well above automatic credit card ({p_rates.get('Credit card (automatic)', 0):.1f}%) and bank transfer ({p_rates.get('Bank transfer (automatic)', 0):.1f}%) payers.",
        f"Customer attrition concentrates heavily during the first 12 months ({t_early:.1f}% churn vs. {t_late:.1f}% at 61–72 months).",
        f"Fiber optic subscribers churn at higher rates ({i_rates.get('Fiber optic', 0):.1f}%) than DSL subscribers ({i_rates.get('DSL', 0):.1f}%); accounts lacking Tech Support or Online Security show elevated observed churn.",
        f"Best predictive model: {model_metrics['best_model_name']} (selected by ROC-AUC + PR-AUC + Recall + F1 composite score rather than accuracy alone).",
    ]
    for f_txt in findings:
        story.append(Paragraph(f"• {f_txt}", body_style))

    # Visual 1
    p_fig1 = fig_dir / "01_overall_churn_distribution.png"
    p_fig2 = fig_dir / "02_churn_contract_payment.png"
    if p_fig1.exists():
        story.append(Spacer(1, 8))
        story.append(Image(str(p_fig1), width=6.6 * inch, height=2.6 * inch))
    if p_fig2.exists():
        story.append(Spacer(1, 8))
        story.append(Image(str(p_fig2), width=6.9 * inch, height=2.6 * inch))

    story.append(PageBreak())

    # Model Evaluation
    story.append(Paragraph("3. Predictive Model Evaluation (Held-Out 20% Test Set)", h2_style))
    m_data = [["Model", "ROC-AUC", "PR-AUC", "Recall", "Precision", "F1", "Accuracy"]]
    for m in model_metrics["models"]:
        star = " ★" if m["model_name"] == model_metrics["best_model_name"] else ""
        m_data.append(
            [
                f"{m['model_name']}{star}",
                f"{m['roc_auc']:.3f}",
                f"{m['pr_auc']:.3f}",
                f"{m['recall']:.3f}",
                f"{m['precision']:.3f}",
                f"{m['f1_score']:.3f}",
                f"{m['accuracy']:.3f}",
            ]
        )
    mtbl = Table(m_data, colWidths=[1.85 * inch, 0.78 * inch, 0.78 * inch, 0.78 * inch, 0.82 * inch, 0.72 * inch, 0.82 * inch])
    mtbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(mtbl)
    story.append(Paragraph(f"Explainability method: {explainability.get('method', 'N/A')}. Predictive importance reflects association, not causal impact.", disclaimer_style))

    p_fig9 = fig_dir / "09_confusion_roc_pr.png"
    if p_fig9.exists():
        story.append(Spacer(1, 6))
        story.append(Image(str(p_fig9), width=6.9 * inch, height=2.1 * inch))

    # Retention Priority Table
    story.append(Paragraph("4. Retention Campaign Prioritization (Active Customers)", h2_style))
    p_data = [["Priority Tier", "Accounts", "Associated MRR", "Expected MRR at Risk", "Avg Risk"]]
    for _, r in prio_df.iterrows():
        p_data.append(
            [
                r["priority_tier"],
                f"{int(r['customers']):,}",
                f"${r['associated_mrr']:,.2f}",
                f"${r['expected_rev_at_risk']:,.2f}",
                f"{r['avg_churn_prob_pct']:.1f}%",
            ]
        )
    ptbl = Table(p_data, colWidths=[2.65 * inch, 0.8 * inch, 1.15 * inch, 1.25 * inch, 0.75 * inch])
    ptbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#059669")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.4),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(ptbl)

    # Recommendations & Limitations
    story.append(Paragraph("5. Recommended Retention Priorities & Data Limitations", h2_style))
    recs = [
        "Focus Priority 1 outreach on high-risk, high-MRR month-to-month Fiber optic accounts for plan-fit reviews and optional annual contract discussions.",
        "Improve 0–12 month onboarding touchpoints to reduce early-lifecycle friction before renewal decisions arise.",
        "Offer voluntary incentives to migrate manual electronic check customers toward automatic bank or card billing.",
        "Evaluate targeted Tech Support / Online Security bundles for unprotected internet subscribers (validate impact via A/B tests).",
    ]
    for rec in recs:
        story.append(Paragraph(f"• {rec}", body_style))

    story.append(
        Paragraph(
            "Data Limitations: The IBM Telco dataset is a public cross-sectional snapshot with no customer signup dates, "
            "calendar timestamps, exact customer age, gross margins, or product engagement logs. "
            "True calendar-month cohorts cannot be derived without fabricating dates. What-if results and recommendations "
            "are decision-support hypotheses derived from historical associations, not guaranteed causal outcomes.",
            disclaimer_style,
        )
    )

    doc.build(story)
    return out_path
