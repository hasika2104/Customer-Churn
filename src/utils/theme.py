"""Modern SaaS BI styling, KPI card components, and formatting helpers for Streamlit."""

from __future__ import annotations

import html
import streamlit as st


def inject_saas_theme() -> None:
    """Apply clean, modern SaaS analytics CSS to the Streamlit app."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        .stApp {
            background-color: #F4F7FB;
        }
        section[data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        section[data-testid="stSidebar"] .stRadio label {
            padding: 6px 10px;
            border-radius: 8px;
            transition: background 0.15s ease;
        }
        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: #1E293B;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] * {
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] hr {
            border-color: #334155 !important;
        }
        .main .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1420px;
        }
        .hero-header {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
            color: #FFFFFF;
            border-radius: 14px;
            padding: 1.25rem 1.6rem;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.10);
        }
        .hero-kicker {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93C5FD;
            margin-bottom: 0.2rem;
        }
        .hero-title {
            font-size: 1.55rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            margin: 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.88rem;
            color: #DBEAFE;
            margin-top: 0.28rem;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #2563EB;
            border-radius: 12px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-card.danger { border-top-color: #DC2626; }
        .kpi-card.warning { border-top-color: #D97706; }
        .kpi-card.success { border-top-color: #059669; }
        .kpi-card.accent { border-top-color: #7C3AED; }
        .kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.32rem;
        }
        .kpi-value {
            font-size: 1.52rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.28rem;
        }
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 1rem;
        }
        .insight-box {
            background: #EFF6FF;
            border-left: 4px solid #2563EB;
            border-radius: 6px;
            padding: 0.7rem 0.95rem;
            font-size: 0.84rem;
            color: #1E3A8A;
            margin-top: 0.35rem;
            margin-bottom: 0.9rem;
        }
        .caveat-box {
            background: #FFFBEB;
            border-left: 4px solid #D97706;
            border-radius: 6px;
            padding: 0.7rem 0.95rem;
            font-size: 0.83rem;
            color: #78350F;
            margin-bottom: 0.9rem;
        }
        .badge-high {
            background: #FEE2E2; color: #991B1B; padding: 2px 8px;
            border-radius: 999px; font-weight: 700; font-size: 0.76rem;
        }
        .badge-med {
            background: #FEF3C7; color: #92400E; padding: 2px 8px;
            border-radius: 999px; font-weight: 700; font-size: 0.76rem;
        }
        .badge-low {
            background: #D1FAE5; color: #065F46; padding: 2px 8px;
            border-radius: 999px; font-weight: 700; font-size: 0.76rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, subtitle: str) -> None:
    """Render a polished top banner for each dashboard page."""
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-kicker">{html.escape(kicker)}</div>
            <h1 class="hero-title">{html.escape(title)}</h1>
            <div class="hero-subtitle">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtext: str = "", tone: str = "primary") -> None:
    """Render a styled SaaS KPI card."""
    tone_class = tone if tone in {"danger", "warning", "success", "accent"} else ""
    st.markdown(
        f"""
        <div class="kpi-card {tone_class}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight(text: str) -> None:
    st.markdown(f'<div class="insight-box"><b>Business Insight:</b> {html.escape(text)}</div>', unsafe_allow_html=True)


def render_caveat(title: str, text: str) -> None:
    st.markdown(f'<div class="caveat-box"><b>{html.escape(title)}:</b> {html.escape(text)}</div>', unsafe_allow_html=True)


def fmt_currency(val: float) -> str:
    return f"${val:,.0f}" if abs(val) >= 1000 else f"${val:,.2f}"
