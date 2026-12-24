# Data Dictionary — IBM Telco Customer Churn Dataset

**Source:** IBM Sample Data Sets (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)  
**Public Archive:** [Kaggle — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
**Mirror Used:** [GitHub — treselle-systems/customer_churn_analysis](https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv)  
**Grain:** 1 row per customer account (`customerID`) — **7,043 rows × 21 raw columns**  
**Important Note:** This is a cross-sectional snapshot dataset. It does **not** include signup dates, billing timestamps, exact customer age, or product usage/engagement logs. Raw data is preserved untouched in `data/raw/`.

## Raw Columns

| Column | Raw Type | Cleaned Type | Description |
|---|---|---|---|
| `customerID` | `object` | `string` | Unique customer identifier (primary key). |
| `gender` | `object` | `string` | Customer gender (`Male`, `Female`). |
| `SeniorCitizen` | `int64` | `int64` | Binary indicator whether customer is a senior citizen (`1` = Yes, `0` = No). Exact age is not provided. |
| `Partner` | `object` | `string` | Whether customer has a partner (`Yes`, `No`). |
| `Dependents` | `object` | `string` | Whether customer has dependents (`Yes`, `No`). |
| `tenure` | `int64` | `int64` | Number of months the customer has stayed with the company (`0`–`72`). |
| `PhoneService` | `object` | `string` | Whether customer has phone service (`Yes`, `No`). |
| `MultipleLines` | `object` | `string` | Whether customer has multiple phone lines (`Yes`, `No`, `No phone service`). |
| `InternetService` | `object` | `string` | Internet service provider type (`DSL`, `Fiber optic`, `No`). |
| `OnlineSecurity` | `object` | `string` | Online security add-on (`Yes`, `No`, `No internet service`). |
| `OnlineBackup` | `object` | `string` | Online backup add-on (`Yes`, `No`, `No internet service`). |
| `DeviceProtection` | `object` | `string` | Device protection add-on (`Yes`, `No`, `No internet service`). |
| `TechSupport` | `object` | `string` | Technical support add-on (`Yes`, `No`, `No internet service`). |
| `StreamingTV` | `object` | `string` | Streaming TV add-on (`Yes`, `No`, `No internet service`). |
| `StreamingMovies` | `object` | `string` | Streaming movies add-on (`Yes`, `No`, `No internet service`). |
| `Contract` | `object` | `string` | Contract term (`Month-to-month`, `One year`, `Two year`). |
| `PaperlessBilling` | `object` | `string` | Whether customer uses paperless billing (`Yes`, `No`). |
| `PaymentMethod` | `object` | `string` | Billing payment method (`Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`). |
| `MonthlyCharges` | `float64` | `float64` | Current monthly recurring charge billed to the customer (USD). |
| `TotalCharges` | `object` | `float64` | Cumulative total amount billed to the customer (USD). **11 blank strings** occur for `tenure = 0` customers and are imputed to `0.00`. |
| `Churn` | `object` | `string` | Target variable: whether customer left within the last month (`Yes`, `No`). |

## Engineered Features (in `data/processed/telco_churn_cleaned.csv`)

| Column | Type | Formula / Definition | Purpose |
|---|---|---|---|
| `churn_flag` | `int64` | `1` if `Churn == "Yes"` else `0` | Binary modeling & SQL aggregation target. |
| `senior_citizen_label` | `string` | `"Senior"` if `SeniorCitizen == 1` else `"Non-Senior"` | Readable demographic label. |
| `tenure_group` | `string` | Buckets: `0-12m`, `13-24m`, `25-36m`, `37-48m`, `49-60m`, `61-72m` | Tenure band survival & EDA analysis. |
| `monthly_charge_tier` | `string` | Buckets: `Low (<$35)`, `Mid ($35-$70)`, `High ($70-$95)`, `Premium (>$95)` | Pricing sensitivity analysis. |
| `contract_type_group` | `string` | `"Short-Term"` (Month-to-month) vs `"Committed"` (1/2 Year) | Simplified retention grouping. |
| `auto_pay_flag` | `int64` | `1` if PaymentMethod contains `"automatic"` else `0` | Payment friction signal. |
| `is_electronic_check` | `int64` | `1` if `PaymentMethod == "Electronic check"` else `0` | High-churn payment indicator. |
| `is_month_to_month` | `int64` | `1` if `Contract == "Month-to-month"` else `0` | Commitment risk indicator. |
| `num_addon_services` | `int64` | Count of `"Yes"` across 6 internet add-ons | Product stickiness / bundle depth (`0`–`6`). |
| `has_security_or_support` | `int64` | `1` if `OnlineSecurity == "Yes"` or `TechSupport == "Yes"` else `0` | Protection add-on adoption. |
| `has_streaming` | `int64` | `1` if `StreamingTV == "Yes"` or `StreamingMovies == "Yes"` else `0` | Entertainment bundle adoption. |
| `avg_monthly_spend` | `float64` | `TotalCharges / tenure` when `tenure > 0`, else `MonthlyCharges` | Historical average monthly billing. |
| `has_internet` | `int64` | `1` if `InternetService != "No"` else `0` | Binary internet subscription indicator. |
| `has_phone` | `int64` | `1` if `PhoneService == "Yes"` else `0` | Binary phone subscription indicator. |
| `total_charges_was_missing` | `int64` | `1` for the 11 blank-string rows before imputation | Full data-cleaning traceability. |

*Total cleaned columns: **36** (21 raw + 1 audit flag + 14 engineered features).*
