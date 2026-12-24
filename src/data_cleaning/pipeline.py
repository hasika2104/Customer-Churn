"""Reusable data cleaning, validation, feature engineering, and quality-report pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.settings import (
    ADDON_SERVICE_COLS,
    CLEANED_DATA_PATH,
    DATA_QUALITY_REPORT_PATH,
    DATASET_MIRROR_URL,
    DATASET_NAME,
    DATASET_SOURCE_URL,
    EXPECTED_RAW_COLUMNS,
    RAW_DATA_PATH,
)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the untouched raw Telco churn CSV file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            f"Download it from {DATASET_SOURCE_URL} or {DATASET_MIRROR_URL}."
        )
    return pd.read_csv(path, dtype={"customerID": str, "TotalCharges": str})


def _detect_iqr_outliers(series: pd.Series) -> dict[str, Any]:
    """Compute IQR-based outlier summary for a numeric series."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {"count": 0, "lower_bound": None, "upper_bound": None, "pct": 0.0}
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = int(((clean < lower) | (clean > upper)).sum())
    return {
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "lower_bound": round(lower, 2),
        "upper_bound": round(upper, 2),
        "count": outlier_count,
        "pct": round(outlier_count / len(clean) * 100, 2),
        "min": round(float(clean.min()), 2),
        "max": round(float(clean.max()), 2),
    }


def _standardize_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Trim whitespace and normalize known categorical text values."""
    actions: list[str] = []
    obj_cols = [c for c in df.select_dtypes(include=["object", "string"]).columns if c != "customerID"]
    for col in obj_cols:
        before = df[col].astype(str).tolist()
        df[col] = df[col].astype(str).str.strip()
        after = df[col].tolist()
        if before != after:
            actions.append(f"Trimmed leading/trailing whitespace in `{col}`.")
    return df, actions


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create reproducible business and modeling features from cleaned raw columns."""
    out = df.copy()

    # Binary target & readable labels
    out["churn_flag"] = (out["Churn"] == "Yes").astype(int)
    out["senior_citizen_label"] = np.where(out["SeniorCitizen"] == 1, "Senior", "Non-Senior")

    # Tenure bands
    tenure_bins = [-1, 12, 24, 36, 48, 60, 1000]
    tenure_labels = ["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"]
    out["tenure_group"] = pd.cut(out["tenure"], bins=tenure_bins, labels=tenure_labels).astype(str)

    # Monthly charge tiers
    charge_bins = [-0.01, 35.0, 70.0, 95.0, 1000.0]
    charge_labels = ["Low (<$35)", "Mid ($35-$70)", "High ($70-$95)", "Premium (>$95)"]
    out["monthly_charge_tier"] = pd.cut(
        out["MonthlyCharges"], bins=charge_bins, labels=charge_labels
    ).astype(str)

    # Contract & payment flags
    out["is_month_to_month"] = (out["Contract"] == "Month-to-month").astype(int)
    out["contract_type_group"] = np.where(out["is_month_to_month"] == 1, "Short-Term", "Committed")
    out["auto_pay_flag"] = out["PaymentMethod"].str.contains("automatic", case=False, na=False).astype(int)
    out["is_electronic_check"] = (out["PaymentMethod"] == "Electronic check").astype(int)

    # Add-on service counts & groupings
    out["num_addon_services"] = sum((out[col] == "Yes").astype(int) for col in ADDON_SERVICE_COLS)
    out["has_security_or_support"] = (
        (out["OnlineSecurity"] == "Yes") | (out["TechSupport"] == "Yes")
    ).astype(int)
    out["has_streaming"] = (
        (out["StreamingTV"] == "Yes") | (out["StreamingMovies"] == "Yes")
    ).astype(int)

    # Average historical monthly spend (avoid division by zero for tenure=0)
    out["avg_monthly_spend"] = np.where(
        out["tenure"] > 0,
        (out["TotalCharges"] / out["tenure"]).round(2),
        out["MonthlyCharges"].round(2),
    )

    # Service-consistency indicator: internet-dependent columns match InternetService
    out["has_internet"] = (out["InternetService"] != "No").astype(int)
    out["has_phone"] = (out["PhoneService"] == "Yes").astype(int)

    return out


def validate_cleaned_data(df: pd.DataFrame) -> dict[str, Any]:
    """Run strict validation checks on the cleaned DataFrame."""
    checks: dict[str, Any] = {
        "no_nulls_in_required_cols": bool(df[EXPECTED_RAW_COLUMNS].isnull().sum().sum() == 0),
        "unique_customer_ids": bool(df["customerID"].is_unique),
        "valid_churn_values": bool(set(df["Churn"].unique()).issubset({"Yes", "No"})),
        "valid_senior_citizen_values": bool(set(df["SeniorCitizen"].unique()).issubset({0, 1})),
        "non_negative_tenure": bool((df["tenure"] >= 0).all()),
        "positive_monthly_charges": bool((df["MonthlyCharges"] > 0).all()),
        "non_negative_total_charges": bool((df["TotalCharges"] >= 0).all()),
        "total_charges_is_numeric": bool(pd.api.types.is_numeric_dtype(df["TotalCharges"])),
        "monthly_charges_is_numeric": bool(pd.api.types.is_numeric_dtype(df["MonthlyCharges"])),
        "tenure_is_integer": bool(pd.api.types.is_integer_dtype(df["tenure"])),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Data validation failed checks: {failed}")
    return {"all_passed": True, "checks": checks}


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, validate, and enrich the raw Telco churn DataFrame."""
    missing_cols = [c for c in EXPECTED_RAW_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise ValueError(f"Raw dataset missing expected columns: {missing_cols}")

    df = raw_df.copy()
    actions: list[str] = []

    raw_rows, raw_cols = df.shape
    raw_dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}
    raw_explicit_nulls = {col: int(v) for col, v in df.isnull().sum().items()}
    raw_full_dupes = int(df.duplicated().sum())
    raw_id_dupes = int(df["customerID"].duplicated().sum())

    # Detect blank strings in object columns before conversion
    blank_strings_detected: dict[str, int] = {}
    for col in df.columns:
        if df[col].dtype == object:
            blanks = int((df[col].fillna("").astype(str).str.strip() == "").sum())
            if blanks > 0:
                blank_strings_detected[col] = blanks

    # Deduplicate if any exact duplicates exist
    if raw_full_dupes > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        actions.append(f"Removed {raw_full_dupes} exact duplicate rows.")
    else:
        actions.append("Verified 0 exact duplicate rows and 0 duplicate customerIDs.")

    # Standardize categorical strings
    df["customerID"] = df["customerID"].astype(str).str.strip()
    df, std_actions = _standardize_categoricals(df)
    actions.extend(std_actions)

    # Convert numerical columns safely
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="raise").astype(int)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="raise").astype(int)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise").astype(float)

    # Handle TotalCharges blank strings / invalid values
    tc_numeric = pd.to_numeric(df["TotalCharges"].replace("", np.nan), errors="coerce")
    invalid_tc_mask = tc_numeric.isna()
    invalid_tc_count = int(invalid_tc_mask.sum())
    invalid_tc_tenure_zero = int((invalid_tc_mask & (df["tenure"] == 0)).sum())
    invalid_tc_tenure_pos = int((invalid_tc_mask & (df["tenure"] > 0)).sum())

    df["total_charges_was_missing"] = invalid_tc_mask.astype(int)

    if invalid_tc_tenure_zero > 0:
        tc_numeric.loc[invalid_tc_mask & (df["tenure"] == 0)] = 0.0
        actions.append(
            f"Converted `TotalCharges` from object to float64 and imputed {invalid_tc_tenure_zero} "
            "blank-string records where `tenure == 0` with `0.00` (new accounts prior to first billing cycle)."
        )
    if invalid_tc_tenure_pos > 0:
        fallback = df.loc[invalid_tc_mask & (df["tenure"] > 0), "MonthlyCharges"] * df.loc[
            invalid_tc_mask & (df["tenure"] > 0), "tenure"
        ]
        tc_numeric.loc[invalid_tc_mask & (df["tenure"] > 0)] = fallback
        actions.append(
            f"Imputed {invalid_tc_tenure_pos} missing `TotalCharges` records where `tenure > 0` "
            "using `MonthlyCharges * tenure`."
        )

    df["TotalCharges"] = tc_numeric.round(2).astype(float)

    # Check logical consistency for service dependencies
    phone_inconsistency = int(
        ((df["PhoneService"] == "No") & (df["MultipleLines"] != "No phone service")).sum()
    )
    internet_inconsistency = int(
        sum(
            ((df["InternetService"] == "No") & (df[c] != "No internet service")).sum()
            for c in ADDON_SERVICE_COLS
        )
    )
    if phone_inconsistency > 0:
        df.loc[df["PhoneService"] == "No", "MultipleLines"] = "No phone service"
        actions.append(f"Standardized {phone_inconsistency} inconsistent `MultipleLines` values.")
    if internet_inconsistency > 0:
        for c in ADDON_SERVICE_COLS:
            df.loc[df["InternetService"] == "No", c] = "No internet service"
        actions.append(f"Standardized {internet_inconsistency} inconsistent internet add-on values.")

    # Invalid negative value check
    invalid_numeric_counts = {
        "negative_tenure": int((df["tenure"] < 0).sum()),
        "non_positive_monthly_charges": int((df["MonthlyCharges"] <= 0).sum()),
        "negative_total_charges": int((df["TotalCharges"] < 0).sum()),
        "invalid_senior_citizen": int((~df["SeniorCitizen"].isin([0, 1])).sum()),
    }

    # Feature engineering
    df = engineer_features(df)
    actions.append(
        "Engineered 14 analytical & modeling features (churn_flag, senior_citizen_label, tenure_group, "
        "monthly_charge_tier, contract_type_group, auto_pay_flag, is_electronic_check, is_month_to_month, "
        "num_addon_services, has_security_or_support, has_streaming, avg_monthly_spend, has_internet, has_phone)."
    )

    # Validate cleaned output
    validation_result = validate_cleaned_data(df)
    actions.append("Passed all 10 automated schema, range, type, and uniqueness validation checks.")

    # Class imbalance check
    churn_counts = df["Churn"].value_counts().to_dict()
    churn_pct = {k: round(v / len(df) * 100, 2) for k, v in churn_counts.items()}

    # Outlier diagnostics (retained legitimately — high telecom charges/tenure are real accounts)
    outliers = {
        "tenure": _detect_iqr_outliers(df["tenure"]),
        "MonthlyCharges": _detect_iqr_outliers(df["MonthlyCharges"]),
        "TotalCharges": _detect_iqr_outliers(df["TotalCharges"]),
    }

    quality_report: dict[str, Any] = {
        "dataset_name": DATASET_NAME,
        "dataset_source_url": DATASET_SOURCE_URL,
        "dataset_mirror_url": DATASET_MIRROR_URL,
        "raw_shape": {"rows": raw_rows, "columns": raw_cols},
        "cleaned_shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "explicit_null_values_raw": int(sum(raw_explicit_nulls.values())),
        "explicit_null_values_by_col_raw": raw_explicit_nulls,
        "blank_strings_detected_raw": blank_strings_detected,
        "invalid_total_charges_raw": {
            "total": invalid_tc_count,
            "with_tenure_zero": invalid_tc_tenure_zero,
            "with_tenure_positive": invalid_tc_tenure_pos,
        },
        "duplicate_rows_raw": raw_full_dupes,
        "duplicate_customer_ids_raw": raw_id_dupes,
        "service_inconsistencies_fixed": {
            "phone_multiple_lines": phone_inconsistency,
            "internet_addons": internet_inconsistency,
        },
        "invalid_numeric_counts": invalid_numeric_counts,
        "missing_values_after_cleaning": int(df.isnull().sum().sum()),
        "raw_dtypes": raw_dtypes,
        "cleaned_dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "class_distribution": {
            "counts": {str(k): int(v) for k, v in churn_counts.items()},
            "percentages": {str(k): float(v) for k, v in churn_pct.items()},
            "imbalance_ratio_no_to_yes": round(churn_counts.get("No", 0) / max(churn_counts.get("Yes", 1), 1), 2),
        },
        "outlier_summary_iqr": outliers,
        "cleaning_actions": actions,
        "validation": validation_result,
        "limitations": [
            "No customer signup dates or observation timestamps are present; true calendar-month cohort analysis cannot be computed without fabricating dates.",
            "Exact customer age is unavailable; only binary SeniorCitizen (0/1) is provided.",
            "No behavioral engagement metrics (logins, support tickets, call drops, NPS) are included.",
        ],
    }

    return df, quality_report


def run_cleaning_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    cleaned_path: Path = CLEANED_DATA_PATH,
    report_path: Path = DATA_QUALITY_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the full cleaning pipeline and save cleaned CSV + quality JSON."""
    raw_df = load_raw_data(raw_path)
    cleaned_df, quality_report = clean_dataset(raw_df)

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    return cleaned_df, quality_report


if __name__ == "__main__":
    df_out, report = run_cleaning_pipeline()
    print(f"Cleaned dataset saved: {df_out.shape[0]} rows x {df_out.shape[1]} cols")
    print(f"Missing values after cleaning: {report['missing_values_after_cleaning']}")
    print(f"Churn distribution: {report['class_distribution']['percentages']}")
