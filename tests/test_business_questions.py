"""Automated pytest validation for the 12 official Zippto Night Owl business questions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.business_questions import (
    answer_all_business_questions,
    create_questions_duckdb_connection,
    resolve_project_root,
)


@pytest.fixture(scope="module")
def bq_result() -> dict:
    return answer_all_business_questions(save_report=False)


def test_all_12_questions_present(bq_result: dict) -> None:
    df = bq_result["answer_table"]
    assert len(df) == 12
    assert list(df["question_number"]) == list(range(1, 13))
    assert df["actual_calculated_answer"].notna().all()
    assert df["sql_query"].str.len().gt(20).all()


def test_duckdb_ist_timezone_consistency() -> None:
    """Verify DuckDB AT TIME ZONE 'Asia/Kolkata' matches pre-computed IST flags 100%."""
    con = create_questions_duckdb_connection()
    mismatches = con.execute("""
        SELECT
            SUM(CASE WHEN ((created_at_ist AT TIME ZONE 'Asia/Kolkata') >= TIMESTAMP '2026-09-28 00:00:00') != is_post_launch THEN 1 ELSE 0 END) AS launch_mismatch,
            SUM(CASE WHEN (EXTRACT(HOUR FROM (created_at_ist AT TIME ZONE 'Asia/Kolkata')) < 4) != is_night THEN 1 ELSE 0 END) AS night_mismatch
        FROM orders_economics
    """).fetchone()
    con.close()
    assert mismatches == (0, 0)


def test_sql_answers_match_independent_pandas_calculations(bq_result: dict) -> None:
    root = resolve_project_root()
    oe = pd.read_parquet(root / "data" / "processed" / "orders_economics.parquet")
    sn = pd.read_parquet(root / "data" / "processed" / "store_night_economics.parquet")
    exp = pd.read_csv(root / "data" / "raw" / "experiment_assignment.csv")
    raw_orders = pd.read_csv(root / "data" / "raw" / "orders.csv")

    raw_res = bq_result["raw_results"]
    post = oe[oe["is_post_launch"]]
    post_night = post[post["is_night"]]
    post_day = post[~post["is_night"]]

    # Q1: Delivered orders (all 16 weeks)
    assert int(raw_res[1].iloc[0]["delivered_orders"]) == len(oe)

    # Q2: Net GMV by city since launch
    py_q2 = post.groupby("city")["net_gmv"].sum().sort_values(ascending=False)
    sql_q2 = raw_res[2].set_index("city")["net_gmv"]
    assert list(sql_q2.index) == list(py_q2.index)
    assert np.allclose(sql_q2.to_numpy(), py_q2.to_numpy(), atol=0.05)

    # Q3: Night order share since launch (%)
    py_q3 = round(len(post_night) / len(post) * 100.0, 2)
    assert float(raw_res[3].iloc[0]["night_order_share_pct"]) == py_q3

    # Q4: AOV Night vs Day since launch
    sql_q4 = raw_res[4].set_index("time_period")["average_order_value"]
    assert np.isclose(sql_q4["Night"], round(post_night["gmv"].mean(), 2), atol=0.01)
    assert np.isclose(sql_q4["Day"], round(post_day["gmv"].mean(), 2), atol=0.01)

    # Q5: On-time % Night vs Day since launch
    sql_q5 = raw_res[5].set_index("time_period")["on_time_pct"]
    assert np.isclose(sql_q5["Night"], round(post_night["is_on_time"].mean() * 100.0, 2), atol=0.01)
    assert np.isclose(sql_q5["Day"], round(post_day["is_on_time"].mean() * 100.0, 2), atol=0.01)

    # Q6: Contribution margin per order Night vs Day since launch
    sql_q6 = raw_res[6].set_index("time_period")["contribution_margin_per_order"]
    py_night_cm = (post_night["contribution_before_store_cost"].sum() - sn["fixed_store_cost"].sum()) / len(post_night)
    py_day_cm = post_day["contribution_before_store_cost"].sum() / len(post_day)
    assert np.isclose(sql_q6["Night"], round(py_night_cm, 2), atol=0.01)
    assert np.isclose(sql_q6["Day"], round(py_day_cm, 2), atol=0.01)

    # Q7: City with most negative CM per night order
    city_pre = post_night.groupby("city")["contribution_before_store_cost"].sum()
    city_n = post_night.groupby("city").size()
    city_fixed = sn.groupby("city")["fixed_store_cost"].sum()
    py_q7 = ((city_pre - city_fixed) / city_n).sort_values()
    assert raw_res[7].iloc[0]["city"] == py_q7.index[0]

    # Q8: Night repeat rate (%)
    cust_counts = post_night.groupby("customer_id").size()
    py_q8 = round((cust_counts >= 2).mean() * 100.0, 2)
    assert float(raw_res[8].iloc[0]["night_repeat_rate_pct"]) == py_q8

    # Q9: Refund rate (%) Night vs Day
    sql_q9 = raw_res[9].set_index("time_period")["refund_rate_pct"]
    assert np.isclose(sql_q9["Night"], round(post_night["refund_amount"].sum() / post_night["gmv"].sum() * 100.0, 2), atol=0.01)
    assert np.isclose(sql_q9["Day"], round(post_day["refund_amount"].sum() / post_day["gmv"].sum() * 100.0, 2), atol=0.01)

    # Q10: Duplicate order rows removed
    py_q10 = len(raw_orders) - raw_orders["order_id"].nunique()
    assert int(raw_res[10].iloc[0]["duplicate_order_rows_removed"]) == py_q10

    # Q11: Raw UTC rows
    py_q11 = int(raw_orders["created_at"].str.endswith("Z").sum())
    assert int(raw_res[11].iloc[0]["raw_utc_rows"]) == py_q11

    # Q12: Experiment night orders per assigned user (all 42,000 users)
    night_counts = post_night.groupby("customer_id").size().rename("n_orders")
    merged = exp.merge(night_counts, on="customer_id", how="left").fillna({"n_orders": 0})
    grp = merged.groupby("experiment_group")["n_orders"].mean()
    py_lift = (grp["free_delivery"] - grp["control"]) / grp["control"] * 100.0
    q12_row = raw_res[12].iloc[0]
    assert np.isclose(float(q12_row["free_delivery_orders_per_user"]), grp["free_delivery"], atol=1e-4)
    assert np.isclose(float(q12_row["control_orders_per_user"]), grp["control"], atol=1e-4)
    assert np.isclose(float(q12_row["pct_lift"]), py_lift, atol=0.01)


def test_answer_table_csv_present_and_valid() -> None:
    csv_path = resolve_project_root() / "reports" / "answer_table.csv"
    if not csv_path.exists():
        pytest.skip("reports/answer_table.csv not exported yet")
    df = pd.read_csv(csv_path)
    assert len(df) == 12
    assert list(df["question_number"]) == list(range(1, 13))
