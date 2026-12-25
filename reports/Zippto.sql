-- DuckDB | Run in the directory containing the extracted v1.1 CSV and JSON files.
-- Use a fresh connection. The setup is dataset-specific to the eight launch weeks.
CREATE TEMP TABLE raw_orders AS
SELECT * FROM read_csv('orders.csv', types={'created_at':'VARCHAR'});
CREATE TEMP TABLE unique_rows AS
SELECT DISTINCT * FROM raw_orders;
CREATE TEMP TABLE clean AS
SELECT * EXCLUDE (rn) FROM (
 SELECT *, row_number() OVER (PARTITION BY order_id ORDER BY created_at, city) rn,
 replace(created_at,'Z','')::TIMESTAMP
 + IF(ends_with(created_at,'Z'),INTERVAL 330 MINUTE,INTERVAL 0 MINUTE) AS ist
 FROM unique_rows
) WHERE rn=1 AND NOT is_test;
CREATE TEMP TABLE delivered AS
WITH refunds AS (
 SELECT replace(order_id,'-R','') AS original_id, -sum(gmv) AS refund
 FROM clean WHERE status='REFUNDED' GROUP BY 1
)
SELECT c.* EXCLUDE(city), s.city, coalesce(r.refund,0) AS refund,
 hour(ist)<4 AS night, ist::DATE AS dt,
 gross_margin_on_goods*(gmv-discount)+delivery_fee
 - rider_cost_per_order - packaging_cost_per_order AS vc
FROM clean c JOIN 'stores.csv' s USING(store_id)
LEFT JOIN refunds r ON c.order_id=r.original_id
JOIN 'cost_rider_by_hour.csv' h ON hour(c.ist)=h.hour
CROSS JOIN read_json_auto('cost_sheet.json')
WHERE c.status='DELIVERED';
CREATE TEMP TABLE post AS
SELECT * FROM delivered WHERE dt>=DATE '2026-09-28';
CREATE TEMP TABLE nights AS
SELECT s.store_id,s.city,d.dt, count(p.order_id) AS orders,
 coalesce(sum(p.vc),0)-max(night_store_cost_per_store_per_night_inr) AS cm
FROM 'stores.csv' s
CROSS JOIN generate_series(DATE '2026-09-28',DATE '2026-11-22',INTERVAL 1 DAY) d(dt)
CROSS JOIN read_json_auto('cost_sheet.json')
LEFT JOIN post p ON p.store_id=s.store_id AND p.dt=d.dt AND p.night
WHERE s.night_enabled GROUP BY 1,2,3;
-- Q1
SELECT count(*) FROM delivered;
-- Q2
SELECT city,round(sum(gmv-refund),2) AS net_gmv
FROM post GROUP BY city ORDER BY net_gmv DESC;
-- Q3
SELECT round(100*avg(night::INT),2) FROM post;
-- Q4
SELECT night,round(avg(gmv),2) FROM post GROUP BY night;
-- Q5
SELECT night,round(100*avg((delivered_minutes<=promised_minutes)::INT),2)
FROM post GROUP BY night;
-- Q6
SELECT 'Night',round(sum(cm)/sum(orders),2) FROM nights
UNION ALL SELECT 'Day',round(avg(vc),2) FROM post WHERE NOT night;
-- Q7
SELECT city,round(sum(cm)/sum(orders),2) AS per_order
FROM nights GROUP BY city ORDER BY per_order LIMIT 1;
-- Q8
WITH buyers AS (SELECT customer_id,count(*) n FROM post
 WHERE night GROUP BY customer_id)
SELECT round(100*avg((n>=2)::INT),2) FROM buyers;
-- Q9
SELECT night,round(100*sum(refund)/sum(gmv),2) FROM post GROUP BY night;
-- Q10
SELECT count(*)-count(DISTINCT order_id) FROM raw_orders;
-- Q11
SELECT count(*) FROM raw_orders WHERE ends_with(created_at,'Z');
-- Q12
WITH users AS (
 SELECT a.customer_id,a.experiment_group,count(p.order_id) n
 FROM 'experiment_assignment.csv' a
 LEFT JOIN post p ON a.customer_id=p.customer_id AND p.night
 GROUP BY 1,2
), rates AS (
 SELECT avg(n) FILTER(WHERE experiment_group='free_delivery') AS f,
 avg(n) FILTER(WHERE experiment_group='control') AS c FROM users
)
SELECT round(f,4),round(c,4),round(100*(f/c-1),2) FROM rates;
