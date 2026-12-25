-- =============================================================================
-- Zippto Night Owl — Official 12 Business Questions (DuckDB SQL)
-- =============================================================================
-- Registered relations expected:
--   orders_economics      : data/processed/orders_economics.parquet
--   store_night_economics : data/processed/store_night_economics.parquet
--   experiment            : data/raw/experiment_assignment.csv
--   orders_raw            : data/raw/orders.csv (with created_at forced to VARCHAR)
-- =============================================================================

-- [Q1] How many delivered orders are there after cleaning (all 16 weeks)?
SELECT
    COUNT(*) AS delivered_orders
FROM orders_economics;

-- [Q2] What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.
SELECT
    ROW_NUMBER() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank,
    city,
    ROUND(SUM(net_gmv), 2) AS net_gmv
FROM orders_economics
WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00'
GROUP BY city
ORDER BY net_gmv DESC;

-- [Q3] What share of orders since launch are night orders (%)?
SELECT
    COUNT(*) AS total_post_launch_orders,
    SUM(CASE WHEN EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4 THEN 1 ELSE 0 END) AS night_orders,
    ROUND(
        AVG(CASE WHEN EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4 THEN 100.0 ELSE 0.0 END),
        2
    ) AS night_order_share_pct
FROM orders_economics
WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00';

-- [Q4] What is the average order value (GMV) of night orders and of day orders since launch?
SELECT
    CASE
        WHEN EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4 THEN 'Night'
        ELSE 'Day'
    END AS time_period,
    COUNT(*) AS delivered_orders,
    ROUND(AVG(gmv), 2) AS average_order_value
FROM orders_economics
WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00'
GROUP BY 1
ORDER BY time_period DESC;

-- [Q5] What is the on-time % (delivered within the promised minutes) for night and for day orders since launch?
SELECT
    CASE
        WHEN EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4 THEN 'Night'
        ELSE 'Day'
    END AS time_period,
    COUNT(*) AS delivered_orders,
    ROUND(AVG(CASE WHEN delivered_minutes <= promised_minutes THEN 100.0 ELSE 0.0 END), 2) AS on_time_pct
FROM orders_economics
WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00'
GROUP BY 1
ORDER BY time_period DESC;

-- [Q6] What is the contribution margin per order for night and for day orders since launch?
SELECT
    time_period,
    COUNT(*) AS delivered_orders,
    ROUND(
        (
            SUM(contribution_before_store_cost)
            - CASE
                WHEN time_period = 'Night'
                    THEN (SELECT SUM(fixed_store_cost) FROM store_night_economics)
                ELSE 0.0
              END
        ) / COUNT(*),
        2
    ) AS contribution_margin_per_order
FROM orders_economics
WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00'
GROUP BY time_period
ORDER BY time_period DESC;

-- [Q7] Which city has the most negative contribution margin per night order?
WITH city_orders AS (
    SELECT
        city,
        COUNT(*) AS night_orders,
        SUM(contribution_before_store_cost) AS pre_fixed_contribution
    FROM orders_economics
    WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00'
      AND EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4
    GROUP BY city
),
city_store_costs AS (
    SELECT
        city,
        SUM(fixed_store_cost) AS total_fixed_store_cost
    FROM store_night_economics
    GROUP BY city
)
SELECT
    o.city,
    o.night_orders,
    ROUND((o.pre_fixed_contribution - s.total_fixed_store_cost) / o.night_orders, 2) AS contribution_margin_per_night_order
FROM city_orders AS o
JOIN city_store_costs AS s
    ON o.city = s.city
ORDER BY contribution_margin_per_night_order ASC;

-- [Q8] What is the night repeat rate: of customers with at least one night order since launch, what % placed 2 or more?
WITH night_customer_counts AS (
    SELECT
        customer_id,
        COUNT(*) AS night_orders
    FROM orders_economics
    WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00'
      AND EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS repeat_night_customers,
    ROUND(AVG(CASE WHEN night_orders >= 2 THEN 100.0 ELSE 0.0 END), 2) AS night_repeat_rate_pct
FROM night_customer_counts;

-- [Q9] What is the refund rate (refunded GMV as % of GMV) for night and for day orders since launch?
SELECT
    CASE
        WHEN EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4 THEN 'Night'
        ELSE 'Day'
    END AS time_period,
    ROUND(SUM(refund_amount), 2) AS total_refunded_gmv,
    ROUND(SUM(gmv), 2) AS total_gmv,
    ROUND(SUM(refund_amount) / SUM(gmv) * 100.0, 2) AS refund_rate_pct
FROM orders_economics
WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00'
GROUP BY 1
ORDER BY time_period DESC;

-- [Q10] How many duplicate order rows did you remove?
SELECT
    COUNT(*) AS raw_rows,
    COUNT(DISTINCT order_id) AS unique_order_ids,
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_rows_removed
FROM orders_raw;

-- [Q11] How many raw rows have timestamps stamped in UTC?
SELECT
    COUNT(*) AS raw_utc_rows
FROM orders_raw
WHERE created_at LIKE '%Z';

-- [Q12] Experiment: how many night orders per assigned user did the free-delivery group and the control group place since launch, and what is the % lift?
WITH night_orders_by_user AS (
    SELECT
        customer_id,
        COUNT(*) AS night_order_count
    FROM orders_economics
    WHERE (created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00'
      AND EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4
    GROUP BY customer_id
),
all_assigned_users AS (
    SELECT
        e.customer_id,
        e.experiment_group,
        COALESCE(n.night_order_count, 0) AS night_orders
    FROM experiment AS e
    LEFT JOIN night_orders_by_user AS n
        ON e.customer_id = n.customer_id
),
group_summary AS (
    SELECT
        experiment_group,
        COUNT(*) AS assigned_users,
        SUM(night_orders) AS total_night_orders,
        AVG(night_orders) AS night_orders_per_user
    FROM all_assigned_users
    GROUP BY experiment_group
)
SELECT
    MAX(CASE WHEN experiment_group = 'free_delivery' THEN assigned_users END) AS free_delivery_users,
    MAX(CASE WHEN experiment_group = 'control' THEN assigned_users END) AS control_users,
    ROUND(MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END), 4) AS free_delivery_orders_per_user,
    ROUND(MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END), 4) AS control_orders_per_user,
    ROUND(
        (
            MAX(CASE WHEN experiment_group = 'free_delivery' THEN night_orders_per_user END)
            - MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END)
        ) / MAX(CASE WHEN experiment_group = 'control' THEN night_orders_per_user END) * 100.0,
        2
    ) AS pct_lift
FROM group_summary;
