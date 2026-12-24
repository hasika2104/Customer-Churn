-- ============================================================================
-- Customer Churn & Retention Intelligence Platform - SQL Analytics Library
-- Dialect: SQLite 3 (compatible with standard ANSI SQL CTEs & Window Functions)
-- Note: IBM Telco dataset contains no signup/calendar dates; tenure (months)
--       is used for duration-based retention analysis.
-- ============================================================================

-- QUERY_ID: Q01
-- TITLE: Executive Churn & Revenue Snapshot
-- QUESTION: What are the total customers, active/churned counts, overall churn rate, retention rate, and MRR?
-- INTERPRETATION: Establishes the baseline KPI benchmark: 26.54% of accounts have churned, representing a major share of monthly billing exposure.
SELECT
    COUNT(*) AS total_customers,
    SUM(CASE WHEN o.churn_flag = 0 THEN 1 ELSE 0 END) AS active_customers,
    SUM(o.churn_flag) AS churned_customers,
    ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
    ROUND(100.0 * (1.0 - AVG(o.churn_flag)), 2) AS retention_rate_pct,
    ROUND(AVG(s.tenure), 1) AS avg_tenure_months,
    ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charges,
    ROUND(SUM(s.monthly_charges), 2) AS total_mrr_all_accounts,
    ROUND(SUM(CASE WHEN o.churn_flag = 0 THEN s.monthly_charges ELSE 0 END), 2) AS active_mrr,
    ROUND(SUM(CASE WHEN o.churn_flag = 1 THEN s.monthly_charges ELSE 0 END), 2) AS churned_mrr
FROM customers c
INNER JOIN subscriptions s ON c.customer_id = s.customer_id
INNER JOIN churn_outcomes o ON c.customer_id = o.customer_id;

-- QUERY_ID: Q02
-- TITLE: Churn Rate & Revenue Exposure by Contract Type
-- QUESTION: Which contract type has the highest churn rate and lost monthly revenue?
-- INTERPRETATION: Month-to-month contracts drive the vast majority of churn and churned MRR compared with one- and two-year agreements.
SELECT
    s.contract,
    COUNT(*) AS customers,
    SUM(o.churn_flag) AS churned_customers,
    ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
    ROUND(SUM(s.monthly_charges), 2) AS total_monthly_charges,
    ROUND(SUM(CASE WHEN o.churn_flag = 1 THEN s.monthly_charges ELSE 0 END), 2) AS churned_monthly_charges,
    ROUND(AVG(s.tenure), 1) AS avg_tenure_months,
    RANK() OVER (ORDER BY AVG(o.churn_flag) DESC) AS churn_rate_rank
FROM subscriptions s
INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
GROUP BY s.contract
ORDER BY churn_rate_pct DESC;

-- QUERY_ID: Q03
-- TITLE: Customer Segment Revenue & Churn Performance
-- QUESTION: Which customer segment generates the highest total revenue and which experiences the highest churn?
-- INTERPRETATION: Compares behavioral K-Means segments across customer share, monthly revenue, cumulative spend, and churn concentration.
SELECT
    ci.segment_name,
    COUNT(*) AS customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS customer_share_pct,
    ROUND(SUM(s.monthly_charges), 2) AS segment_mrr,
    ROUND(100.0 * SUM(s.monthly_charges) / SUM(SUM(s.monthly_charges)) OVER (), 2) AS mrr_share_pct,
    ROUND(SUM(s.total_charges), 2) AS cumulative_billed_revenue,
    ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
    ROUND(AVG(ci.churn_probability) * 100, 1) AS avg_predicted_risk_pct,
    DENSE_RANK() OVER (ORDER BY SUM(s.monthly_charges) DESC) AS mrr_rank
FROM customer_intelligence ci
INNER JOIN subscriptions s ON ci.customer_id = s.customer_id
INNER JOIN churn_outcomes o ON ci.customer_id = o.customer_id
GROUP BY ci.segment_name
ORDER BY segment_mrr DESC;

-- QUERY_ID: Q04
-- TITLE: Average Tenure & Billing of Churned vs. Retained Customers
-- QUESTION: What is the average tenure and monthly charge of churned customers compared to retained customers?
-- INTERPRETATION: Churned customers have substantially shorter tenure and higher average monthly charges, highlighting early-lifecycle pricing pressure.
SELECT
    o.churn,
    COUNT(*) AS customers,
    ROUND(AVG(s.tenure), 1) AS avg_tenure_months,
    MIN(s.tenure) AS min_tenure,
    MAX(s.tenure) AS max_tenure,
    ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charges,
    ROUND(AVG(s.total_charges), 2) AS avg_total_charges,
    ROUND(AVG(s.num_addon_services), 2) AS avg_addon_services
FROM subscriptions s
INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
GROUP BY o.churn
ORDER BY o.churn DESC;

-- QUERY_ID: Q05
-- TITLE: Churn Rate by Payment Method
-- QUESTION: Which payment method is associated with the highest churn rate?
-- INTERPRETATION: Electronic check accounts show significantly higher churn than automatic credit card or bank transfer payers.
SELECT
    s.payment_method,
    CASE WHEN s.auto_pay_flag = 1 THEN 'Automatic' ELSE 'Manual' END AS billing_mode,
    COUNT(*) AS customers,
    SUM(o.churn_flag) AS churned_customers,
    ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
    ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charge,
    ROUND(SUM(CASE WHEN o.churn_flag = 1 THEN s.monthly_charges ELSE 0 END), 2) AS churned_mrr,
    RANK() OVER (ORDER BY AVG(o.churn_flag) DESC) AS churn_rank
FROM subscriptions s
INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
GROUP BY s.payment_method, billing_mode
ORDER BY churn_rate_pct DESC;

-- QUERY_ID: Q06
-- TITLE: High-Charge, Short-Tenure Vulnerable Accounts
-- QUESTION: Which active customers have high monthly charges (> $80) and short tenure (<= 12 months)?
-- INTERPRETATION: Identifies newly acquired, high-value subscribers exposed to early bill shock before switching costs and loyalty take hold.
SELECT
    c.customer_id,
    s.tenure,
    s.contract,
    s.internet_service,
    s.payment_method,
    ROUND(s.monthly_charges, 2) AS monthly_charges,
    ROUND(ci.churn_probability * 100, 1) AS predicted_risk_pct,
    ci.risk_category,
    ci.priority_tier
FROM customers c
INNER JOIN subscriptions s ON c.customer_id = s.customer_id
INNER JOIN churn_outcomes o ON c.customer_id = o.customer_id
LEFT JOIN customer_intelligence ci ON c.customer_id = ci.customer_id
WHERE o.churn_flag = 0
  AND s.tenure <= 12
  AND s.monthly_charges > 80.0
ORDER BY ci.churn_probability DESC, s.monthly_charges DESC
LIMIT 25;

-- QUERY_ID: Q07
-- TITLE: Top Revenue-Generating Contract & Internet Bundles
-- QUESTION: Which combinations of contract type and internet service generate the highest revenue and best retention?
-- INTERPRETATION: Pinpoints the most profitable, durable plan combinations versus high-revenue bundles suffering elevated churn.
WITH plan_metrics AS (
    SELECT
        s.contract,
        s.internet_service,
        COUNT(*) AS customers,
        SUM(s.monthly_charges) AS mrr,
        AVG(o.churn_flag) AS churn_rate,
        AVG(s.tenure) AS avg_tenure
    FROM subscriptions s
    INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
    GROUP BY s.contract, s.internet_service
)
SELECT
    contract,
    internet_service,
    customers,
    ROUND(mrr, 2) AS total_mrr,
    ROUND(100.0 * churn_rate, 2) AS churn_rate_pct,
    ROUND(100.0 * (1.0 - churn_rate), 2) AS retention_rate_pct,
    ROUND(avg_tenure, 1) AS avg_tenure_months,
    DENSE_RANK() OVER (ORDER BY mrr DESC) AS revenue_rank
FROM plan_metrics
ORDER BY total_mrr DESC;

-- QUERY_ID: Q08
-- TITLE: Highest-Retention Customer Groups (Multi-Attribute Profile)
-- QUESTION: Which customer profiles achieve the highest retention rates (minimum 100 accounts)?
-- INTERPRETATION: Long-term commitments paired with automatic billing or non-fiber plans show the strongest observed retention stability.
SELECT
    s.contract,
    s.internet_service,
    CASE WHEN s.has_security_or_support = 1 THEN 'Has Security/Support' ELSE 'No Security/Support' END AS protection_status,
    COUNT(*) AS customers,
    ROUND(100.0 * (1.0 - AVG(o.churn_flag)), 2) AS retention_rate_pct,
    ROUND(AVG(s.tenure), 1) AS avg_tenure_months,
    ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charges
FROM subscriptions s
INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
GROUP BY s.contract, s.internet_service, protection_status
HAVING COUNT(*) >= 100
ORDER BY retention_rate_pct DESC
LIMIT 12;

-- QUERY_ID: Q09
-- TITLE: Risk Category Distribution & Share of Customer Base
-- QUESTION: What percentage of customers fall into each operational churn risk tier?
-- INTERPRETATION: Quantifies operational workload for retention teams across Low, Medium, and High risk tiers (active accounts vs. full base).
WITH risk_counts AS (
    SELECT
        ci.risk_category,
        COUNT(*) AS total_accounts,
        SUM(CASE WHEN o.churn_flag = 0 THEN 1 ELSE 0 END) AS active_accounts,
        SUM(CASE WHEN o.churn_flag = 0 THEN s.monthly_charges ELSE 0 END) AS active_mrr,
        SUM(CASE WHEN o.churn_flag = 0 THEN ci.expected_revenue_at_risk ELSE 0 END) AS expected_rev_at_risk
    FROM customer_intelligence ci
    INNER JOIN subscriptions s ON ci.customer_id = s.customer_id
    INNER JOIN churn_outcomes o ON ci.customer_id = o.customer_id
    GROUP BY ci.risk_category
)
SELECT
    risk_category,
    total_accounts,
    ROUND(100.0 * total_accounts / SUM(total_accounts) OVER (), 2) AS pct_of_all_accounts,
    active_accounts,
    ROUND(100.0 * active_accounts / NULLIF(SUM(active_accounts) OVER (), 0), 2) AS pct_of_active_accounts,
    ROUND(active_mrr, 2) AS active_monthly_revenue,
    ROUND(expected_rev_at_risk, 2) AS prob_weighted_rev_at_risk
FROM risk_counts
ORDER BY
    CASE risk_category
        WHEN 'High Risk' THEN 1
        WHEN 'Medium Risk' THEN 2
        ELSE 3
    END;

-- QUERY_ID: Q10
-- TITLE: Monthly Revenue at Risk by Priority Campaign Tier
-- QUESTION: How much active monthly recurring revenue is associated with each retention priority tier?
-- INTERPRETATION: Distinguishes active revenue at risk from already-churned revenue so teams prioritize Priority 1 outreach first.
SELECT
    ci.priority_tier,
    COUNT(*) AS active_customers,
    ROUND(SUM(s.monthly_charges), 2) AS associated_mrr,
    ROUND(SUM(ci.expected_revenue_at_risk), 2) AS expected_monthly_rev_at_risk,
    ROUND(AVG(ci.churn_probability) * 100, 1) AS avg_churn_prob_pct,
    ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charge,
    ROUND(100.0 * SUM(s.monthly_charges) / SUM(SUM(s.monthly_charges)) OVER (), 2) AS share_of_active_mrr_pct
FROM customer_intelligence ci
INNER JOIN subscriptions s ON ci.customer_id = s.customer_id
INNER JOIN churn_outcomes o ON ci.customer_id = o.customer_id
WHERE o.churn_flag = 0
GROUP BY ci.priority_tier
ORDER BY
    CASE
        WHEN ci.priority_tier LIKE 'Priority 1%' THEN 1
        WHEN ci.priority_tier LIKE 'Priority 2%' THEN 2
        WHEN ci.priority_tier LIKE 'Priority 3%' THEN 3
        ELSE 4
    END;

-- QUERY_ID: Q11
-- TITLE: Tenure-Band Retention Progression (Cross-Sectional Snapshot)
-- QUESTION: How does retention vary across customer tenure bands from 0-12 months to 61-72 months?
-- INTERPRETATION: Retention improves markedly with tenure; note this is a cross-sectional snapshot rather than a calendar-date cohort table.
WITH tenure_stats AS (
    SELECT
        s.tenure_group,
        MIN(s.tenure) AS band_start,
        COUNT(*) AS customers,
        SUM(o.churn_flag) AS churned,
        AVG(o.churn_flag) AS churn_rate,
        SUM(s.monthly_charges) AS mrr
    FROM subscriptions s
    INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
    GROUP BY s.tenure_group
)
SELECT
    tenure_group,
    customers,
    churned,
    ROUND(100.0 * churn_rate, 2) AS churn_rate_pct,
    ROUND(100.0 * (1.0 - churn_rate), 2) AS retention_rate_pct,
    ROUND(mrr, 2) AS band_mrr,
    SUM(customers) OVER (ORDER BY band_start) AS cumulative_customers,
    ROUND(100.0 * (churn_rate - LAG(churn_rate) OVER (ORDER BY band_start)), 2) AS churn_pp_change_vs_prev_band
FROM tenure_stats
ORDER BY band_start;

-- QUERY_ID: Q12
-- TITLE: Demographic Churn Comparison (Senior, Partner, Dependents)
-- QUESTION: How do churn rates compare across household composition and senior citizen status?
-- INTERPRETATION: Single non-dependent households and senior citizens exhibit noticeably higher observed churn rates.
SELECT
    c.senior_citizen_label,
    c.partner,
    c.dependents,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
    ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charges,
    ROUND(AVG(s.tenure), 1) AS avg_tenure_months
FROM customers c
INNER JOIN subscriptions s ON c.customer_id = s.customer_id
INNER JOIN churn_outcomes o ON c.customer_id = o.customer_id
GROUP BY c.senior_citizen_label, c.partner, c.dependents
ORDER BY churn_rate_pct DESC;

-- QUERY_ID: Q13
-- TITLE: Internet Service & Tech Support Churn Matrix
-- QUESTION: How does TechSupport subscription interact with InternetService type in observed churn?
-- INTERPRETATION: Among both DSL and Fiber optic subscribers, accounts lacking TechSupport show markedly higher churn rates (association, not proof of causality).
SELECT
    s.internet_service,
    s.tech_support,
    COUNT(*) AS customers,
    SUM(o.churn_flag) AS churned_customers,
    ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
    ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charge,
    ROUND(AVG(s.tenure), 1) AS avg_tenure_months
FROM subscriptions s
INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
GROUP BY s.internet_service, s.tech_support
ORDER BY s.internet_service, churn_rate_pct DESC;

-- QUERY_ID: Q14
-- TITLE: Add-On Service Bundle Depth vs. Retention
-- QUESTION: Does subscribing to more internet add-on services correlate with lower churn rates?
-- INTERPRETATION: Accounts with 4–6 add-on services display higher average tenure and lower churn than accounts with 0–1 add-ons.
SELECT
    s.num_addon_services,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
    ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charge,
    ROUND(AVG(s.tenure), 1) AS avg_tenure_months,
    ROUND(SUM(s.monthly_charges), 2) AS total_mrr
FROM subscriptions s
INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
WHERE s.internet_service <> 'No'
GROUP BY s.num_addon_services
ORDER BY s.num_addon_services;

-- QUERY_ID: Q15
-- TITLE: Monthly Charge Tier Distribution & Churn Comparison
-- QUESTION: How does churn vary across MonthlyCharges pricing tiers?
-- INTERPRETATION: Mid-to-high monthly charge tiers ($70–$95+) carry substantially greater churn than low-charge phone-only tiers (<$35).
SELECT
    s.monthly_charge_tier,
    MIN(s.monthly_charges) AS tier_min_charge,
    MAX(s.monthly_charges) AS tier_max_charge,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
    ROUND(SUM(s.monthly_charges), 2) AS tier_mrr,
    ROUND(SUM(CASE WHEN o.churn_flag = 1 THEN s.monthly_charges ELSE 0 END), 2) AS churned_mrr
FROM subscriptions s
INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
GROUP BY s.monthly_charge_tier
ORDER BY tier_min_charge;

-- QUERY_ID: Q16
-- TITLE: Top 15 Active Accounts by Expected Revenue at Risk
-- QUESTION: Which individual active customers represent the largest probability-weighted monthly revenue exposure?
-- INTERPRETATION: Gives account managers a ranked immediate outreach list ordered by expected monthly revenue at risk.
SELECT
    c.customer_id,
    s.contract,
    s.tenure,
    s.internet_service,
    s.payment_method,
    ROUND(s.monthly_charges, 2) AS monthly_charges,
    ROUND(ci.churn_probability * 100, 1) AS churn_prob_pct,
    ROUND(ci.expected_revenue_at_risk, 2) AS expected_rev_at_risk,
    ci.segment_name,
    ci.primary_risk_factor
FROM customer_intelligence ci
INNER JOIN customers c ON ci.customer_id = c.customer_id
INNER JOIN subscriptions s ON ci.customer_id = s.customer_id
INNER JOIN churn_outcomes o ON ci.customer_id = o.customer_id
WHERE o.churn_flag = 0
ORDER BY ci.expected_revenue_at_risk DESC
LIMIT 15;

-- QUERY_ID: Q17
-- TITLE: Top 3 Highest-Churn Payment Methods per Contract Type
-- QUESTION: Within each contract type, how do payment methods rank by churn rate?
-- INTERPRETATION: Uses PARTITION BY window ranking to verify whether electronic check risk persists even inside committed contracts.
WITH contract_pay AS (
    SELECT
        s.contract,
        s.payment_method,
        COUNT(*) AS customers,
        ROUND(100.0 * AVG(o.churn_flag), 2) AS churn_rate_pct,
        ROUND(AVG(s.monthly_charges), 2) AS avg_monthly_charges
    FROM subscriptions s
    INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
    GROUP BY s.contract, s.payment_method
)
SELECT
    contract,
    payment_method,
    customers,
    churn_rate_pct,
    avg_monthly_charges,
    RANK() OVER (PARTITION BY contract ORDER BY churn_rate_pct DESC) AS rank_within_contract
FROM contract_pay
ORDER BY contract, rank_within_contract;

-- QUERY_ID: Q18
-- TITLE: Pareto Concentration of Churned Monthly Revenue
-- QUESTION: What share of total churned MRR is concentrated in the top revenue quartiles of churned accounts?
-- INTERPRETATION: Demonstrates revenue concentration among churned subscribers using NTILE(4) window bucketing.
WITH churned_quartiles AS (
    SELECT
        s.customer_id,
        s.monthly_charges,
        NTILE(4) OVER (ORDER BY s.monthly_charges DESC) AS revenue_quartile
    FROM subscriptions s
    INNER JOIN churn_outcomes o ON s.customer_id = o.customer_id
    WHERE o.churn_flag = 1
)
SELECT
    'Q' || revenue_quartile || ' (Top ' || (revenue_quartile * 25) || '%)' AS spend_quartile,
    COUNT(*) AS churned_customers,
    ROUND(MIN(monthly_charges), 2) AS min_charge,
    ROUND(MAX(monthly_charges), 2) AS max_charge,
    ROUND(SUM(monthly_charges), 2) AS quartile_churned_mrr,
    ROUND(100.0 * SUM(monthly_charges) / SUM(SUM(monthly_charges)) OVER (), 2) AS pct_of_total_churned_mrr
FROM churned_quartiles
GROUP BY revenue_quartile
ORDER BY revenue_quartile;
