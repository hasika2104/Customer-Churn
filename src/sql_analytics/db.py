"""SQLite database builder, query library parser, and safe read-only query runner."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import QUERIES_SQL_PATH, SCHEMA_SQL_PATH, SQLITE_DB_PATH


def init_and_load_database(
    cleaned_df: pd.DataFrame,
    scored_df: pd.DataFrame | None = None,
    db_path: Path = SQLITE_DB_PATH,
    schema_path: Path = SCHEMA_SQL_PATH,
) -> Path:
    """Create normalized SQLite tables and load customer, subscription, churn, and intelligence records."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = schema_path.read_text(encoding="utf-8")

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(schema_sql)

        customers_df = pd.DataFrame(
            {
                "customer_id": cleaned_df["customerID"],
                "gender": cleaned_df["gender"],
                "senior_citizen": cleaned_df["SeniorCitizen"].astype(int),
                "senior_citizen_label": cleaned_df["senior_citizen_label"],
                "partner": cleaned_df["Partner"],
                "dependents": cleaned_df["Dependents"],
            }
        )
        customers_df.to_sql("customers", conn, if_exists="append", index=False)

        subscriptions_df = pd.DataFrame(
            {
                "customer_id": cleaned_df["customerID"],
                "tenure": cleaned_df["tenure"].astype(int),
                "tenure_group": cleaned_df["tenure_group"],
                "phone_service": cleaned_df["PhoneService"],
                "multiple_lines": cleaned_df["MultipleLines"],
                "internet_service": cleaned_df["InternetService"],
                "online_security": cleaned_df["OnlineSecurity"],
                "online_backup": cleaned_df["OnlineBackup"],
                "device_protection": cleaned_df["DeviceProtection"],
                "tech_support": cleaned_df["TechSupport"],
                "streaming_tv": cleaned_df["StreamingTV"],
                "streaming_movies": cleaned_df["StreamingMovies"],
                "contract": cleaned_df["Contract"],
                "contract_type_group": cleaned_df["contract_type_group"],
                "paperless_billing": cleaned_df["PaperlessBilling"],
                "payment_method": cleaned_df["PaymentMethod"],
                "auto_pay_flag": cleaned_df["auto_pay_flag"].astype(int),
                "is_electronic_check": cleaned_df["is_electronic_check"].astype(int),
                "is_month_to_month": cleaned_df["is_month_to_month"].astype(int),
                "num_addon_services": cleaned_df["num_addon_services"].astype(int),
                "has_security_or_support": cleaned_df["has_security_or_support"].astype(int),
                "has_streaming": cleaned_df["has_streaming"].astype(int),
                "monthly_charges": cleaned_df["MonthlyCharges"].astype(float),
                "monthly_charge_tier": cleaned_df["monthly_charge_tier"],
                "total_charges": cleaned_df["TotalCharges"].astype(float),
                "avg_monthly_spend": cleaned_df["avg_monthly_spend"].astype(float),
                "total_charges_was_missing": cleaned_df["total_charges_was_missing"].astype(int),
            }
        )
        subscriptions_df.to_sql("subscriptions", conn, if_exists="append", index=False)

        outcomes_df = pd.DataFrame(
            {
                "customer_id": cleaned_df["customerID"],
                "churn": cleaned_df["Churn"],
                "churn_flag": cleaned_df["churn_flag"].astype(int),
            }
        )
        outcomes_df.to_sql("churn_outcomes", conn, if_exists="append", index=False)

        if scored_df is not None:
            intel_df = pd.DataFrame(
                {
                    "customer_id": scored_df["customerID"],
                    "segment_id": scored_df["segment_id"].astype(int),
                    "segment_name": scored_df["segment_name"],
                    "churn_probability": scored_df["churn_probability"].astype(float),
                    "risk_category": scored_df["risk_category"],
                    "priority_tier": scored_df["priority_tier"],
                    "expected_revenue_at_risk": scored_df["expected_revenue_at_risk"].astype(float),
                    "primary_risk_factor": scored_df["primary_risk_factor"],
                    "recommended_action": scored_df["recommended_action"],
                }
            )
            intel_df.to_sql("customer_intelligence", conn, if_exists="append", index=False)

        conn.commit()
    finally:
        conn.close()

    return db_path


def parse_sql_library(queries_path: Path = QUERIES_SQL_PATH) -> list[dict[str, str]]:
    """Parse documented queries from `sql/queries.sql`."""
    content = queries_path.read_text(encoding="utf-8")
    blocks = re.split(r"(?=-- QUERY_ID:\s*Q\d+)", content)
    parsed: list[dict[str, str]] = []
    for block in blocks:
        if "-- QUERY_ID:" not in block:
            continue
        id_match = re.search(r"-- QUERY_ID:\s*(.+)", block)
        title_match = re.search(r"-- TITLE:\s*(.+)", block)
        question_match = re.search(r"-- QUESTION:\s*(.+)", block)
        interp_match = re.search(r"-- INTERPRETATION:\s*(.+)", block)

        sql_lines = [
            line for line in block.splitlines()
            if not line.strip().startswith("--")
        ]
        sql_text = "\n".join(sql_lines).strip()
        if not sql_text:
            continue
        parsed.append(
            {
                "id": id_match.group(1).strip() if id_match else "Q",
                "title": title_match.group(1).strip() if title_match else "Untitled Query",
                "question": question_match.group(1).strip() if question_match else "",
                "interpretation": interp_match.group(1).strip() if interp_match else "",
                "sql": sql_text,
            }
        )
    return parsed


def run_select_query(sql: str, db_path: Path = SQLITE_DB_PATH) -> pd.DataFrame:
    """Execute a safe read-only SELECT/WITH query against the SQLite database."""
    cleaned_sql = sql.strip().rstrip(";")
    # Strip leading comment lines for validation
    active_lines = [
        line.strip() for line in cleaned_sql.splitlines() if line.strip() and not line.strip().startswith("--")
    ]
    if not active_lines:
        raise ValueError("Query is empty.")
    first_token = active_lines[0].split()[0].upper()
    if first_token not in {"SELECT", "WITH", "PRAGMA", "EXPLAIN"}:
        raise ValueError("Only read-only SELECT / WITH / PRAGMA queries are allowed in the SQL Lab.")

    forbidden = re.compile(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|ATTACH|DETACH|VACUUM|CREATE)\b", re.IGNORECASE)
    if forbidden.search(" ".join(active_lines)):
        raise ValueError("Write or schema-modifying statements are blocked in the SQL Lab.")

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return pd.read_sql_query(cleaned_sql, conn)
    finally:
        conn.close()


def get_table_summary(db_path: Path = SQLITE_DB_PATH) -> list[dict[str, Any]]:
    """Return row counts and column counts for all user tables in SQLite."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            conn,
        )["name"].tolist()
        summary = []
        for tbl in tables:
            row_count = int(pd.read_sql_query(f'SELECT COUNT(*) AS n FROM "{tbl}"', conn)["n"].iloc[0])
            col_count = len(pd.read_sql_query(f'PRAGMA table_info("{tbl}")', conn))
            summary.append({"table": tbl, "rows": row_count, "columns": col_count})
        return summary
    finally:
        conn.close()
