# AI-Powered Customer Churn & Retention Intelligence Platform

An end-to-end, industry-style analytics and decision-support platform designed to help subscription-based businesses understand customer churn, monitor high-risk active accounts, evaluate financial exposure, and prioritize data-driven retention campaigns.

Built with **Python, Pandas, NumPy, SQLite, Scikit-learn, SHAP, Matplotlib, Seaborn, Plotly, ReportLab, and Streamlit**.

---

## 1. Business Problem

Subscription businesses lose recurring revenue when customers cancel unexpectedly. This platform answers 12 core business questions:

1. Why are customers leaving the company?
2. Which customer segments have the highest churn?
3. Which subscription plans experience the highest churn?
4. Does contract type influence customer retention?
5. How do monthly charges influence customer decisions?
6. Which payment methods are associated with higher churn?
7. How does customer tenure affect retention?
8. Which active customers are at high risk of leaving?
9. What factors contribute most to churn?
10. Which retention strategies should the business prioritize?
11. How much revenue is associated with customers at risk (distinct from already-churned MRR)?
12. How does retention vary across tenure bands (and what are the dataset's date limitations)?

---

## 2. Project Objectives

- Deliver an auditable, reproducible data cleaning and validation workflow.
- Provide advanced SQLite analytics with **18 documented SQL queries** (CTEs, window functions, `RANK`, `DENSE_RANK`, `NTILE`, `LAG`, `CASE`, `INNER/LEFT JOIN`).
- Calculate transparent, formula-backed business KPIs and separate **Realized Churned MRR** from **Active Revenue at Risk**.
- Segment customers using standardized K-Means clustering validated with Silhouette and Davies-Bouldin diagnostics.
- Train and compare four churn classifiers without data leakage, prioritizing **ROC-AUC, PR-AUC, Recall, and F1** over accuracy alone.
- Explain global and individual predictions with **SHAP TreeExplainer**, clearly distinguishing predictive association from causality.
- Launch a **9-page interactive Streamlit dashboard** featuring a High-Risk Monitor, What-If Retention Simulator, Retention Strategy Center, Cohort & Revenue Analytics, SQL Lab, and downloadable CSV/PDF exports.

---

## 3. Dataset Source & Description

- **Dataset:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Public Source:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Raw Mirror Used:** `https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Scale:** **7,043 customer accounts × 21 raw columns** (preserved untouched in `data/raw/`).
- **Full Field Documentation:** See [data/DATA_DICTIONARY.md](data/DATA_DICTIONARY.md).

**Target Variable:** `Churn` — **5,174 Active (`No`, 73.46%)** vs. **1,869 Churned (`Yes`, 26.54%)** (imbalance ratio `2.77 : 1`).

---

## 4. Technology Stack

| Layer | Tools |
|---|---|
| Data Processing | Python 3.13, Pandas, NumPy, SciPy |
| Database & SQL | SQLite 3 (normalized 4-table schema, 18 analytical queries) |
| Machine Learning | Scikit-learn (`Pipeline`, `ColumnTransformer`, `GridSearchCV`, `StratifiedKFold`) |
| Explainability | SHAP (`TreeExplainer`), plain-English factor summaries |
| Visualization | Plotly (interactive), Matplotlib & Seaborn (high-res static figures) |
| Dashboard | Streamlit (9-page SaaS BI interface) |
| Reporting & QA | ReportLab (Executive PDF), CSV exports, Pytest (17 automated checks incl. 9-page Streamlit `AppTest`) |

---

## 5. Project Architecture

```text
Customer churn/
├── app.py                              # 9-page Streamlit entry point
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── settings.py                     # Paths, thresholds, palette, feature lists
├── data/
│   ├── DATA_DICTIONARY.md              # Raw & engineered schema documentation
│   ├── raw/                            # Untouched IBM Telco CSV
│   └── processed/                      # Cleaned CSV, scored CSV, quality JSON, SQLite DB
├── notebooks/
│   └── 01_exploratory_analysis.ipynb   # Reproducible EDA notebook
├── sql/
│   ├── schema.sql                      # Normalized 4-table SQLite schema
│   └── queries.sql                     # 18 documented SQL analytics queries
├── src/
│   ├── data_cleaning/pipeline.py       # Cleaning, IQR outliers, validation, features
│   ├── sql_analytics/db.py             # DB loader, query parser & read-only runner
│   ├── analytics/kpis.py               # KPI engine, formulas, revenue & tenure matrices
│   ├── eda/charts.py                   # Static Matplotlib/Seaborn + Plotly theme helper
│   ├── segmentation/clustering.py      # Scaled K-Means + Silhouette/DB evaluation
│   ├── prediction/trainer.py           # Leak-free ML training, CV, ROC/PR, OOF scoring
│   ├── explainability/explainer.py     # Global SHAP & single-customer explanations
│   ├── retention/strategy.py           # Risk tiers, priority framework, What-If simulator
│   ├── reports/exporter.py             # 5 CSV exports + Executive PDF generator
│   ├── ui/pages_part1.py               # Dashboard pages 1–5
│   ├── ui/pages_part2.py               # Dashboard pages 6–9
│   └── utils/theme.py                  # SaaS CSS, KPI cards & formatting utilities
├── models/                             # Saved model pipeline, metrics, SHAP & cluster JSONs
├── reports/figures/                    # 10 publication-ready PNG charts
├── exports/                            # 5 CSV exports + Executive PDF report
├── scripts/run_pipeline.py             # End-to-end automated pipeline runner
├── tests/test_platform.py              # 17-test pytest validation suite (incl. AppTest)
└── (assets/screenshots/ — optional live captures not yet added)
```

---

## 6. Data Cleaning & Quality Audit

Pipeline: `src/data_cleaning/pipeline.py` → outputs `data/processed/telco_churn_cleaned.csv` and `data/processed/data_quality_report.json`.

- **Raw Shape:** 7,043 rows × 21 columns → **Cleaned Shape:** 7,043 rows × 36 columns (14 engineered analytical/modeling features + 1 imputation audit flag).
- **Duplicates:** 0 exact duplicate rows; 0 duplicate `customerID`s.
- **Invalid / Blank Values:** Detected **11 blank-string (`" "`) values in `TotalCharges`**, ALL belonging to new accounts with `tenure == 0` and `Churn == 'No'`. Converted `TotalCharges` to `float64` and imputed `0.00` (audited via `total_charges_was_missing`).
- **Missing Values After Cleaning:** `0`.
- **Service Consistency & Validation:** All 10 automated schema, range, type, and uniqueness checks passed.
- **Outliers:** Evaluated via IQR across `tenure`, `MonthlyCharges`, and `TotalCharges`; legitimate extreme bills/tenures retained.

---

## 7. Exploratory Data Analysis (Key Visuals)

All charts include titles, labels, readable legends, and business interpretations (`reports/figures/`):

- `01_overall_churn_distribution.png` — Customer count & MRR split by churn status
- `02_churn_contract_payment.png` — Contract commitment & payment method churn comparisons
- `03_tenure_monthly_charges_dist.png` — Density overlays comparing churned vs. retained distributions
- `04_boxplots_charges_tenure.png` — Box plots across contract & internet tiers
- `05_internet_addons_churn.png` — Fiber optic / DSL & 6 add-on service comparisons
- `06_correlation_heatmap.png` — Numeric & indicator feature correlation matrix

![Overall Churn Distribution](reports/figures/01_overall_churn_distribution.png)

![Churn by Contract and Payment Method](reports/figures/02_churn_contract_payment.png)

---

## 8. SQL Analytics Module

Database: `data/processed/churn_intelligence.db` with 4 normalized tables:
- `customers` (7,043 rows — demographics)
- `subscriptions` (7,043 rows — services, contract, billing, tenure, charges)
- `churn_outcomes` (7,043 rows — observed churn target)
- `customer_intelligence` (7,043 rows — K-Means segments, OOF churn probability, risk tier, priority tier, expected revenue at risk, recommended actions)

`sql/queries.sql` includes **18 documented queries** covering `SELECT`, `WHERE`, `GROUP BY`, `ORDER BY`, `INNER JOIN`, `LEFT JOIN`, `CASE`, CTEs, window functions (`SUM() OVER`, `LAG`), `RANK()`, `DENSE_RANK()`, and `NTILE(4)` — all verified executable and runnable live in **Page 9: Data Quality & SQL Lab** (with read-only safety validation blocking write/DDL statements).

---

## 9. Business KPI Definitions & Verified Snapshot

| KPI | Verified Value | Formula |
|---|---:|---|
| **Total Customers** | **7,043** | `COUNT(customerID)` |
| **Active Customers** | **5,174** | `COUNT WHERE Churn = 'No'` |
| **Churned Customers** | **1,869** | `COUNT WHERE Churn = 'Yes'` |
| **Overall Churn Rate** | **26.54%** | `(Churned / Total) × 100` |
| **Retention Rate** | **73.46%** | `100 − Churn Rate` |
| **Avg Customer Tenure** | **32.4 months** | `MEAN(tenure)` |
| **Avg Monthly Charges** | **$64.76** | `MEAN(MonthlyCharges)` |
| **Total MRR (All Accounts)** | **$456,116.60** | `SUM(MonthlyCharges)` |
| **Active MRR** | **$316,985.75** | `SUM(MonthlyCharges WHERE Churn = 'No')` |
| **Churned MRR (Realized)** | **$139,130.85** (30.5%) | `SUM(MonthlyCharges WHERE Churn = 'Yes')` |
| **High-Risk Active Customers** | **631** | Active accounts with `prob ≥ 0.65` |
| **High-Risk Active MRR** | **$48,391.35** | `SUM(MonthlyCharges)` over High-Risk active |
| **Expected Monthly MRR at Risk** | **$108,996.05** | `SUM(MonthlyCharges × prob)` over active |
| **Avg Historical Billed CLV** | **$2,279.73** | `MEAN(TotalCharges)` |
| **Illustrative Steady-State CLV*** | **$244.04** | `ARPU / Snapshot Churn Rate` (gross rev proxy) |

*\*Steady-state CLV assumes constant snapshot churn rate and 100% revenue basis (gross margin unavailable); shown strictly as an illustrative benchmark.*

> **Critical distinction:** Expected Monthly MRR at Risk (**$108,996.05**) measures *potential future exposure* among active accounts — it is NOT realized lost revenue (**$139,130.85** already-churned MRR).

---

## 10. Customer Segmentation (K-Means)

Features (standardized via `StandardScaler`): `tenure`, `MonthlyCharges`, `TotalCharges`, `num_addon_services`, `churn_probability`.  
Cluster validation (`k = 4`): **Silhouette Score = `0.354`**, **Davies-Bouldin Index = `1.093`**.

| Segment | Customers | Share | Avg Tenure | Avg Charge | Observed Churn |
|---|---:|---:|---:|---:|---:|
| **At-Risk Newcomers** | 2,187 | 31.1% | 7.8 mo | $67.31 | **55.6%** |
| **Mid-Tenure Core Subscribers** | 1,636 | 23.2% | 36.3 mo | $76.25 | 22.6% |
| **High-Value Loyalists** | 1,533 | 21.8% | 63.4 mo | $93.42 | 11.7% |
| **Steady Budget Subscribers** | 1,687 | 23.9% | 32.3 mo | $24.27 | **6.2%** |

![Customer Segmentation](reports/figures/07_customer_segmentation.png)

---

## 11. Churn Prediction & Model Evaluation

Leak-free stratified 80/20 split (`5,634` train / `1,409` test) with preprocessing (`ColumnTransformer`) strictly inside each `Pipeline`, tuned via 5-fold `StratifiedKFold` `GridSearchCV`. Dashboard customer scores use **5-fold out-of-fold (OOF)** probabilities to avoid in-sample overfitting.

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1-Score | Accuracy | Selected |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **Random Forest** | **0.842** | **0.653** | **0.778** | **0.537** | **0.635** | **0.763** | **★ Selected** |
| Gradient Boosting | 0.846 | 0.661 | 0.500 | 0.661 | 0.569 | 0.799 | — |
| Decision Tree | 0.833 | 0.629 | 0.786 | 0.529 | 0.632 | 0.757 | — |
| Logistic Regression | 0.841 | 0.630 | 0.783 | 0.507 | 0.616 | 0.740 | — |

**Why Random Forest instead of Gradient Boosting (which had higher Accuracy = 0.799)?**  
Missing a customer who is about to churn is far costlier than a proactive retention check-in. Using a composite score (`35% ROC-AUC + 25% PR-AUC + 20% Recall + 20% F1`), **Random Forest** achieves strong recall (**77.8%** vs. Gradient Boosting's **50.0%**), smooth probability estimates for Revenue-at-Risk weighting, and beats Decision Tree across ROC-AUC, PR-AUC, Precision, F1, and Accuracy.

![Model Comparison](reports/figures/08_model_comparison.png)

![Confusion Matrix, ROC, and PR Curves](reports/figures/09_confusion_roc_pr.png)

---

## 12. Model Explainability (SHAP)

Method: **SHAP `TreeExplainer`** (mean absolute attribution across sampled records). Redundant collinear binary flags (`is_month_to_month`, `is_electronic_check`) were excluded from modeling so attributions remain distinct and interpretable.

**Top 5 Global Predictors:**
1. `Contract: Month-to-month`
2. `Tenure (months)`
3. `OnlineSecurity: No`
4. `InternetService: Fiber optic`
5. `Contract: Two year`

> *Note: Predictive importance quantifies statistical association used by the model — it does **not** prove causal impact.*

![Global Feature Importance](reports/figures/10_feature_importance.png)

---

## 13. Retention Prioritization Framework (Active Customers)

| Priority Tier | Active Accounts | Associated MRR | Expected MRR at Risk | Avg Risk | Avg Tenure |
|---|---:|---:|---:|---:|---:|
| **Priority 1: High Risk / High Revenue** | 337 | $30,885.15 | $23,566.48 | 76.4% | 20.2 mo |
| **Priority 2: High Risk / Moderate Revenue** | 294 | $17,506.20 | $13,343.25 | 75.7% | 6.1 mo |
| **Priority 3: Medium Risk** | 1,270 | $90,174.45 | $44,154.55 | 49.2% | 28.9 mo |
| **Monitor: Low Risk** | 3,273 | $178,419.95 | $27,931.74 | 13.6% | 45.6 mo |

---

## 14. Key Business Findings

- **Contract Type:** Month-to-month churn is **42.71%** (`n=3,875`) vs. One year **11.27%** (`n=1,473`) and Two year **2.83%** (`n=1,695`).
- **Payment Method:** Electronic check churn is **45.29%** (`n=2,365`) vs. Mailed check **19.11%**, Bank transfer auto-pay **16.71%**, and Credit card auto-pay **15.24%**.
- **Internet Service:** Fiber optic churn is **41.89%** (`n=3,096`) vs. DSL **18.96%** and No internet **7.40%**.
- **Tenure Lifecycle:** Early-tenure accounts (`0–12m`) churn at **47.44%**, dropping steadily to **28.71%** (`13–24m`), **21.63%** (`25–36m`), **19.03%** (`37–48m`), **14.42%** (`49–60m`), and **6.61%** (`61–72m`).
- **Revenue Concentration:** Churned customers are 26.54% of accounts yet represent **30.50%** of total MRR (`$139,130.85`).

---

## 15. Business Recommendations (Hypotheses for Controlled Testing)

1. **Prioritize Priority 1 Outreach (337 accounts, $30.9k MRR):** Conduct plan-fit reviews and optional 1-year contract conversations for high-risk, high-MRR month-to-month Fiber optic accounts.
2. **Strengthen 0–12 Month Onboarding:** Add proactive check-ins during months 1–6 to address early billing surprises and service friction.
3. **Encourage Voluntary Auto-Pay Migration:** Offer small friction-free incentives for manual electronic check customers to switch to automatic card/bank billing.
4. **Test Protection Add-On Bundles:** Evaluate Tech Support and Online Security bundles for unprotected internet users via A/B retention pilots (do not assume causal lift without experimentation).

---

## 16. Interactive Dashboard (9 Pages)

1. **Executive Overview** — KPIs, churn/MRR split, tenure progression, segment MRR
2. **Customer Analytics** — Demographics, tenure, services, payments, K-Means segmentation
3. **Churn Analytics** — Contract, payment, charge box plots, internet × tech support, correlation heatmap
4. **Predictive Analytics** — 4-model benchmark, Confusion Matrix, ROC/PR curves, SHAP, live prediction scorer
5. **High-Risk Monitor** — Configurable risk thresholds, sortable/searchable table, individual explanations, CSV download
6. **Retention Strategy Center** — Priority 1–3 campaign queues, MRR exposure charts, segment performance breakdown, suggested actions, full & filtered CSV downloads
7. **What-If Simulator** — Interactive hypothetical scenario testing using the sidebar's configurable risk thresholds, with explicit causal disclaimer
8. **Cohort & Revenue Analytics** — Transparent date-limitation notice, cross-sectional tenure-band retention matrix, MRR exposure & CLV proxy
9. **Data Quality & SQL Lab** — Quality report, live 18-query SQLite library, custom read-only SQL sandbox, CSV/PDF export center

---

## 17. Installation & Execution

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-run the full end-to-end pipeline
python scripts/run_pipeline.py

# 4. Run automated validation tests
pytest -v

# 5. Launch the interactive Streamlit dashboard
streamlit run app.py
```

---

## 18. Automated Testing & Exports

- **Pytest Suite (`tests/test_platform.py`):** **17 / 17 tests passing** covering data cleaning, KPI exactness, empty-filter safety, K-Means quality, ML bounds/no-leakage, risk threshold boundaries, priority tier reconciliation, What-If simulator, all 18 SQL queries, SQL write-blocking safety, export existence/PII safety, and a full 9-page Streamlit `AppTest` render smoke test.
- **Generated Exports (`exports/`):**
  - `Executive_Churn_Retention_Report.pdf`
  - `high_risk_customers.csv`
  - `customer_segments.csv`
  - `kpi_summary.csv`
  - `model_evaluation_report.csv`
  - `retention_prioritization_report.csv`

---

## 19. Limitations

- **No Signup / Observation Dates:** The IBM Telco dataset is a cross-sectional snapshot. Calendar-month cohort retention heatmaps are **not** fabricated; tenure-band retention snapshots are shown instead.
- **No Exact Age:** Only binary `SeniorCitizen` (0/1) is available.
- **No Gross Margin or Engagement Logs:** CLV is shown strictly as a revenue-basis proxy, and behavioral engagement (logins, NPS, tickets) is absent.
- **Association vs. Causation:** SHAP importances, correlations, and What-If Simulator outputs reflect historical model associations — real retention interventions should be validated through A/B testing.

---

## 20. Future Improvements

- Integrate live PostgreSQL + scheduled ETL scoring pipeline (dbt / Airflow).
- Add true longitudinal cohort analysis once timestamped billing/signup logs are connected.
- Implement uplift modeling (causal ML) and A/B test tracking to measure true retention campaign ROI.
- Add probability calibration curves (Platt / isotonic) and drift monitoring (PSI) for production deployment.
