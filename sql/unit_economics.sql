-- =============================================================================
-- Zippto Night Owl — Phase 3: Unit Economics & Profitability (DuckDB SQL)
-- =============================================================================
-- Inputs registered in DuckDB before executing:
--   orders_clean      : cleaned delivered orders (from data/processed/orders_clean.parquet)
--   stores            : store dimension table (from data/raw/stores.csv)
--   cost_rider        : 24-hour rider cost table (from data/raw/cost_rider_by_hour.csv)
--   cost_params       : 1-row table loaded dynamically from data/raw/cost_sheet.json
--   operating_dates   : complete post-launch operating calendar (order_date, post_launch_week)
--
-- Produces two primary views:
--   1. store_night_economics : complete CROSS JOIN calendar of night-enabled stores x operating dates
--   2. orders_economics      : order-level table enriched with revenue, variable & fixed store costs
-- =============================================================================

-- 1. Order-level revenue and variable costs (before fixed night-store allocation)
CREATE OR REPLACE TEMP VIEW order_variable_econ AS
SELECT
    o.*,
    (o.gmv - o.discount) AS discounted_gmv,
    (p.gross_margin_on_goods * (o.gmv - o.discount)) AS goods_margin,
    (p.gross_margin_on_goods * (o.gmv - o.discount) + o.delivery_fee) AS net_revenue,
    r.rider_cost_per_order AS rider_cost,
    p.packaging_cost_per_order AS packaging_cost,
    (r.rider_cost_per_order + p.packaging_cost_per_order) AS variable_cost,
    (
        (p.gross_margin_on_goods * (o.gmv - o.discount) + o.delivery_fee)
        - (r.rider_cost_per_order + p.packaging_cost_per_order)
    ) AS contribution_before_store_cost
FROM orders_clean AS o
LEFT JOIN cost_rider AS r
    ON o.order_hour = r.hour
CROSS JOIN cost_params AS p;

-- 2. Complete store-night calendar (night-enabled stores CROSS JOIN operating dates)
--    Using CROSS JOIN ensures zero-order nights still carry their full fixed cost.
CREATE OR REPLACE TEMP VIEW store_night_calendar AS
SELECT
    s.city,
    s.store_id,
    d.order_date,
    d.post_launch_week,
    p.night_store_cost_per_store_per_night_inr AS fixed_store_cost
FROM stores AS s
CROSS JOIN operating_dates AS d
CROSS JOIN cost_params AS p
WHERE s.night_enabled = TRUE;

-- 3. Aggregate observed post-launch night orders by (store_id, order_date)
CREATE OR REPLACE TEMP VIEW observed_store_nights AS
SELECT
    store_id,
    order_date,
    COUNT(*) AS night_order_count,
    SUM(gmv) AS total_gmv,
    SUM(discount) AS total_discount,
    SUM(delivery_fee) AS total_delivery_fee,
    SUM(net_revenue) AS total_net_revenue,
    SUM(rider_cost) AS total_rider_cost,
    SUM(packaging_cost) AS total_packaging_cost,
    SUM(variable_cost) AS total_variable_cost,
    SUM(contribution_before_store_cost) AS contribution_before_store_cost
FROM order_variable_econ
WHERE is_post_launch = TRUE
  AND is_night = TRUE
  AND night_enabled = TRUE
GROUP BY store_id, order_date;

-- 4. Store-night economics table (retains zero-order nights with unallocated_store_cost)
CREATE OR REPLACE TEMP VIEW store_night_economics AS
SELECT
    c.city,
    c.store_id,
    c.order_date,
    c.post_launch_week,
    COALESCE(n.night_order_count, 0) AS night_order_count,
    COALESCE(n.total_gmv, 0.0) AS total_gmv,
    COALESCE(n.total_discount, 0.0) AS total_discount,
    COALESCE(n.total_delivery_fee, 0.0) AS total_delivery_fee,
    COALESCE(n.total_net_revenue, 0.0) AS total_net_revenue,
    COALESCE(n.total_rider_cost, 0.0) AS total_rider_cost,
    COALESCE(n.total_packaging_cost, 0.0) AS total_packaging_cost,
    COALESCE(n.total_variable_cost, 0.0) AS total_variable_cost,
    COALESCE(n.contribution_before_store_cost, 0.0) AS contribution_before_store_cost,
    c.fixed_store_cost,
    CASE
        WHEN COALESCE(n.night_order_count, 0) > 0
            THEN c.fixed_store_cost / n.night_order_count
        ELSE 0.0
    END AS allocated_store_cost_per_order,
    CASE
        WHEN COALESCE(n.night_order_count, 0) = 0
            THEN c.fixed_store_cost
        ELSE 0.0
    END AS unallocated_store_cost,
    (COALESCE(n.contribution_before_store_cost, 0.0) - c.fixed_store_cost) AS final_contribution,
    ((COALESCE(n.contribution_before_store_cost, 0.0) - c.fixed_store_cost) > 0) AS is_profitable,
    (COALESCE(n.night_order_count, 0) = 0) AS is_zero_order_night
FROM store_night_calendar AS c
LEFT JOIN observed_store_nights AS n
    ON c.store_id = n.store_id
   AND c.order_date = n.order_date
ORDER BY c.order_date, c.city, c.store_id;

-- 5. Order-level economics table (only post-launch night orders on night-enabled stores receive store cost)
CREATE OR REPLACE TEMP VIEW orders_economics AS
SELECT
    o.*,
    CASE
        WHEN o.is_post_launch = TRUE AND o.is_night = TRUE AND o.night_enabled = TRUE
            THEN COALESCE(sn.allocated_store_cost_per_order, 0.0)
        ELSE 0.0
    END AS allocated_store_cost,
    (
        o.contribution_before_store_cost
        - CASE
            WHEN o.is_post_launch = TRUE AND o.is_night = TRUE AND o.night_enabled = TRUE
                THEN COALESCE(sn.allocated_store_cost_per_order, 0.0)
            ELSE 0.0
          END
    ) AS contribution_margin,
    (o.is_post_launch = TRUE AND o.is_night = TRUE AND o.night_enabled = FALSE) AS is_unexpected_night_store_order
FROM order_variable_econ AS o
LEFT JOIN store_night_economics AS sn
    ON o.store_id = sn.store_id
   AND o.order_date = sn.order_date
   AND o.is_post_launch = TRUE
   AND o.is_night = TRUE
   AND o.night_enabled = TRUE;
