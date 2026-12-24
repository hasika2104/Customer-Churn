"""Leak-free churn prediction training, cross-validation, tuning, and evaluation pipeline."""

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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config.settings import (
    ALL_MODELS_METRICS_PATH,
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    MODEL_ARTIFACTS_PATH,
    NUMERIC_FEATURES,
    PALETTE,
    RANDOM_STATE,
)

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create a leak-free preprocessing ColumnTransformer."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(steps=num_steps)

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )


def prepare_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all engineered features required by the model exist on any input row(s)."""
    out = df.copy()
    if "num_addon_services" not in out.columns:
        addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
        out["num_addon_services"] = sum((out[c] == "Yes").astype(int) for c in addons)
    if "has_security_or_support" not in out.columns:
        out["has_security_or_support"] = (
            (out["OnlineSecurity"] == "Yes") | (out["TechSupport"] == "Yes")
        ).astype(int)
    if "has_streaming" not in out.columns:
        out["has_streaming"] = (
            (out["StreamingTV"] == "Yes") | (out["StreamingMovies"] == "Yes")
        ).astype(int)
    if "is_electronic_check" not in out.columns:
        out["is_electronic_check"] = (out["PaymentMethod"] == "Electronic check").astype(int)
    if "auto_pay_flag" not in out.columns:
        out["auto_pay_flag"] = out["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False).astype(int)
    if "is_month_to_month" not in out.columns:
        out["is_month_to_month"] = (out["Contract"] == "Month-to-month").astype(int)
    if "avg_monthly_spend" not in out.columns:
        out["avg_monthly_spend"] = np.where(
            out["tenure"] > 0,
            out["TotalCharges"] / out["tenure"],
            out["MonthlyCharges"],
        )
    return out[ALL_MODEL_FEATURES]


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 4) for v in x], [round(float(v), 4) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 4) for i in idx], [round(float(y[i]), 4) for i in idx]


def _evaluate_model(
    name: str,
    pipe: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Compute cross-validation and held-out test metrics including ROC/PR curves."""
    cv_roc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    cv_recall = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="recall")

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_proba)

    fpr_ds, tpr_ds = _downsample_curve(fpr, tpr)
    rec_ds, prec_ds = _downsample_curve(rec_curve, prec_curve)

    return {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "cv_roc_auc_mean": round(float(cv_roc.mean()), 4),
        "cv_roc_auc_std": round(float(cv_roc.std()), 4),
        "cv_recall_mean": round(float(cv_recall.mean()), 4),
        "confusion_matrix": cm.tolist(),
        "roc_curve": {"fpr": fpr_ds, "tpr": tpr_ds},
        "pr_curve": {"recall": rec_ds, "precision": prec_ds},
    }


def train_and_evaluate_models(
    df: pd.DataFrame,
    best_model_path: Path = BEST_MODEL_PATH,
    metrics_path: Path = ALL_MODELS_METRICS_PATH,
    artifacts_path: Path = MODEL_ARTIFACTS_PATH,
    fig_dir: Path = FIGURES_DIR,
) -> tuple[Pipeline, np.ndarray, dict[str, Any]]:
    """Train, tune, compare 4 classifiers without leakage, and return out-of-fold probabilities."""
    X = prepare_feature_frame(df)
    y = df["churn_flag"].astype(int).values

    # Stratified split BEFORE any preprocessing to strictly prevent leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Candidate pipelines with class-imbalance awareness & targeted tuning
    model_specs: list[tuple[str, Pipeline, dict[str, list[Any]]]] = [
        (
            "Logistic Regression",
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=True)),
                    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
                ]
            ),
            {"clf__C": [0.1, 0.5, 1.0, 3.0]},
        ),
        (
            "Decision Tree",
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE)),
                ]
            ),
            {"clf__max_depth": [4, 6, 8], "clf__min_samples_leaf": [15, 30, 50]},
        ),
        (
            "Random Forest",
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    ("clf", RandomForestClassifier(n_estimators=250, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)),
                ]
            ),
            {"clf__max_depth": [6, 10, 14], "clf__min_samples_leaf": [5, 12]},
        ),
        (
            "Gradient Boosting",
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=False)),
                    ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {"clf__n_estimators": [120, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, 4]},
        ),
    ]

    results: list[dict[str, Any]] = []
    fitted_pipes: dict[str, Pipeline] = {}
    best_params_map: dict[str, dict[str, Any]] = {}

    for name, base_pipe, param_grid in model_specs:
        search = GridSearchCV(
            base_pipe,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        fitted_pipes[name] = best_pipe
        best_params_map[name] = search.best_params_

        metrics = _evaluate_model(name, best_pipe, X_train, y_train, X_test, y_test, cv)
        metrics["best_params"] = search.best_params_
        results.append(metrics)

    # Select best model using balanced business composite score emphasizing ROC-AUC, PR-AUC, Recall, and F1
    # (NOT accuracy alone, because missing churners is costly and PR-AUC rewards ranking quality on imbalanced churn)
    for r in results:
        r["selection_score"] = round(
            0.35 * r["roc_auc"] + 0.25 * r["pr_auc"] + 0.20 * r["recall"] + 0.20 * r["f1_score"], 4
        )

    best_result = max(results, key=lambda r: r["selection_score"])
    best_model_name = best_result["model_name"]
    best_pipe = fitted_pipes[best_model_name]

    # Compute out-of-fold probabilities across full dataset for unbiased customer-level risk scoring
    oof_probs = cross_val_predict(best_pipe, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

    # Save best fitted pipeline (trained on 80% stratified training set for clean test verification)
    best_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, best_model_path)

    selection_rationale = (
        f"Selected **{best_model_name}** using a business-weighted composite score "
        f"(35% ROC-AUC + 25% PR-AUC + 20% Recall + 20% F1) rather than accuracy alone. "
        f"On the held-out 20% test set, it achieved ROC-AUC={best_result['roc_auc']:.3f}, "
        f"PR-AUC={best_result['pr_auc']:.3f}, Recall={best_result['recall']:.3f}, "
        f"Precision={best_result['precision']:.3f}, and F1={best_result['f1_score']:.3f}. "
        "Ranking quality (ROC-AUC/PR-AUC) and recall are prioritized over accuracy because "
        "missing an at-risk subscriber is typically more costly than a proactive check-in, and "
        "smooth probabilities support accurate Revenue-at-Risk weighting and What-If scenarios. "
        "For customer-level dashboard scoring, 5-fold out-of-fold probabilities prevent in-sample overfitting."
    )

    metrics_payload = {
        "best_model_name": best_model_name,
        "selection_rationale": selection_rationale,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_class_rate_train_pct": round(float(y_train.mean() * 100.0), 2),
        "positive_class_rate_test_pct": round(float(y_test.mean() * 100.0), 2),
        "cv_folds": 5,
        "scoring_method_for_dashboard": "5-fold Stratified Out-of-Fold (OOF) predicted probabilities",
        "models": results,
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    artifacts_meta = {
        "best_model_name": best_model_name,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "all_features": ALL_MODEL_FEATURES,
        "feature_names_transformed": list(best_pipe.named_steps["preprocessor"].get_feature_names_out()),
        "best_params": best_params_map[best_model_name],
    }
    with open(artifacts_path, "w", encoding="utf-8") as f:
        json.dump(artifacts_meta, f, indent=2)

    # Generate diagnostic figures
    _save_model_figures(results, best_result, fig_dir)

    return best_pipe, oof_probs, metrics_payload


def _save_model_figures(results: list[dict[str, Any]], best_result: dict[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Model Comparison Bar Chart
    names = [r["model_name"] for r in results]
    metric_keys = [("ROC-AUC", "roc_auc"), ("Recall", "recall"), ("F1", "f1_score"), ("Precision", "precision"), ("Accuracy", "accuracy")]
    x = np.arange(len(names))
    w = 0.16
    colors = [PALETTE["primary"], PALETTE["churn"], PALETTE["accent"], PALETTE["warning"], PALETTE["slate_500"]]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    for i, (label, key) in enumerate(metric_keys):
        vals = [r[key] for r in results]
        ax.bar(x + (i - 2) * w, vals, width=w, label=label, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Held-Out 20% Stratified Test Set)", pad=12)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(fig_dir / "08_model_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Confusion Matrix + ROC + PR Curves
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    cm = np.array(best_result["confusion_matrix"])
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Pred: No", "Pred: Yes"])
    axes[0].set_yticklabels(["Actual: No", "Actual: Yes"])
    axes[0].set_title(f"Confusion Matrix\n({best_result['model_name']})")
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() * 0.55 else PALETTE["slate_900"]
            axes[0].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    curve_colors = [PALETTE["primary"], PALETTE["warning"], PALETTE["teal"], PALETTE["accent"]]
    for idx, r in enumerate(results):
        lw = 2.6 if r["model_name"] == best_result["model_name"] else 1.5
        axes[1].plot(
            r["roc_curve"]["fpr"], r["roc_curve"]["tpr"],
            label=f"{r['model_name']} ({r['roc_auc']:.3f})",
            color=curve_colors[idx % len(curve_colors)], linewidth=lw,
        )
        axes[2].plot(
            r["pr_curve"]["recall"], r["pr_curve"]["precision"],
            label=f"{r['model_name']} ({r['pr_auc']:.3f})",
            color=curve_colors[idx % len(curve_colors)], linewidth=lw,
        )
    axes[1].plot([0, 1], [0, 1], "--", color="#94A3B8", linewidth=1)
    axes[1].set_title("ROC Curves (AUC)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].legend(fontsize=8, loc="lower right")

    axes[2].set_title("Precision-Recall Curves (PR-AUC)")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    fig.savefig(fig_dir / "09_confusion_roc_pr.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def predict_churn_probability(model_pipe: Pipeline, input_df: pd.DataFrame) -> np.ndarray:
    """Predict churn probabilities for one or more customer records."""
    X = prepare_feature_frame(input_df)
    return model_pipe.predict_proba(X)[:, 1]
