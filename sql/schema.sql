-- Normalized SQLite Schema for Customer Churn & Retention Intelligence Platform
-- Source: IBM Telco Customer Churn Dataset (7,043 accounts)
-- Note: No calendar signup/observation dates exist in the source dataset.

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS customer_intelligence;
DROP TABLE IF EXISTS churn_outcomes;
DROP TABLE IF EXISTS subscriptions;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id          TEXT PRIMARY KEY,
    gender               TEXT NOT NULL CHECK (gender IN ('Male', 'Female')),
    senior_citizen       INTEGER NOT NULL CHECK (senior_citizen IN (0, 1)),
    senior_citizen_label TEXT NOT NULL,
    partner              TEXT NOT NULL CHECK (partner IN ('Yes', 'No')),
    dependents           TEXT NOT NULL CHECK (dependents IN ('Yes', 'No'))
);

CREATE TABLE subscriptions (
    customer_id              TEXT PRIMARY KEY,
    tenure                   INTEGER NOT NULL CHECK (tenure >= 0),
    tenure_group             TEXT NOT NULL,
    phone_service            TEXT NOT NULL,
    multiple_lines           TEXT NOT NULL,
    internet_service         TEXT NOT NULL,
    online_security          TEXT NOT NULL,
    online_backup            TEXT NOT NULL,
    device_protection        TEXT NOT NULL,
    tech_support             TEXT NOT NULL,
    streaming_tv             TEXT NOT NULL,
    streaming_movies         TEXT NOT NULL,
    contract                 TEXT NOT NULL,
    contract_type_group      TEXT NOT NULL,
    paperless_billing        TEXT NOT NULL,
    payment_method           TEXT NOT NULL,
    auto_pay_flag            INTEGER NOT NULL CHECK (auto_pay_flag IN (0, 1)),
    is_electronic_check      INTEGER NOT NULL CHECK (is_electronic_check IN (0, 1)),
    is_month_to_month        INTEGER NOT NULL CHECK (is_month_to_month IN (0, 1)),
    num_addon_services       INTEGER NOT NULL CHECK (num_addon_services >= 0),
    has_security_or_support  INTEGER NOT NULL CHECK (has_security_or_support IN (0, 1)),
    has_streaming            INTEGER NOT NULL CHECK (has_streaming IN (0, 1)),
    monthly_charges          REAL NOT NULL CHECK (monthly_charges > 0),
    monthly_charge_tier      TEXT NOT NULL,
    total_charges            REAL NOT NULL CHECK (total_charges >= 0),
    avg_monthly_spend        REAL NOT NULL CHECK (avg_monthly_spend >= 0),
    total_charges_was_missing INTEGER NOT NULL CHECK (total_charges_was_missing IN (0, 1)),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE churn_outcomes (
    customer_id  TEXT PRIMARY KEY,
    churn        TEXT NOT NULL CHECK (churn IN ('Yes', 'No')),
    churn_flag   INTEGER NOT NULL CHECK (churn_flag IN (0, 1)),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE customer_intelligence (
    customer_id             TEXT PRIMARY KEY,
    segment_id              INTEGER NOT NULL,
    segment_name            TEXT NOT NULL,
    churn_probability       REAL NOT NULL CHECK (churn_probability >= 0.0 AND churn_probability <= 1.0),
    risk_category           TEXT NOT NULL CHECK (risk_category IN ('Low Risk', 'Medium Risk', 'High Risk')),
    priority_tier           TEXT NOT NULL,
    expected_revenue_at_risk REAL NOT NULL CHECK (expected_revenue_at_risk >= 0),
    primary_risk_factor     TEXT NOT NULL,
    recommended_action      TEXT NOT NULL,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);

CREATE INDEX idx_sub_contract ON subscriptions(contract);
CREATE INDEX idx_sub_payment ON subscriptions(payment_method);
CREATE INDEX idx_sub_internet ON subscriptions(internet_service);
CREATE INDEX idx_sub_tenure_group ON subscriptions(tenure_group);
CREATE INDEX idx_churn_flag ON churn_outcomes(churn_flag);
CREATE INDEX idx_intel_risk ON customer_intelligence(risk_category);
CREATE INDEX idx_intel_segment ON customer_intelligence(segment_name);
