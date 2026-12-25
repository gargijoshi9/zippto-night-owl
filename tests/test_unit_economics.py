"""Automated pytest validation suite for Zippto Night Owl Phase 3 unit economics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.unit_economics import (
    LAUNCH_PERIOD_DAYS,
    build_operating_dates,
    calculate_store_breakeven,
    create_economics_duckdb_connection,
    resolve_project_root,
    run_sensitivity_scenarios,
    run_unit_economics_pipeline,
)


@pytest.fixture(scope="module")
def econ_result() -> dict:
    """Run the full DuckDB unit economics pipeline once for module tests."""
    return run_unit_economics_pipeline(save_outputs=False)


def test_net_revenue_and_packaging_formula(econ_result: dict) -> None:
    df = econ_result["orders_economics"]
    cs = econ_result["cost_sheet"]
    gm = float(cs["gross_margin_on_goods"])
    pkg = float(cs["packaging_cost_per_order"])

    expected_net_rev = gm * (df["gmv"] - df["discount"]) + df["delivery_fee"]
    assert np.allclose(df["net_revenue"].to_numpy(), expected_net_rev.to_numpy(), atol=1e-6)
    assert np.allclose(df["packaging_cost"].to_numpy(), pkg, atol=1e-6)


def test_rider_cost_mapping_all_24_hours(econ_result: dict) -> None:
    df = econ_result["orders_economics"]
    cost_rider = econ_result["cost_rider"]
    rider_map = dict(zip(cost_rider["hour"], cost_rider["rider_cost_per_order"]))

    # Cost lookup must cover all 24 hours even if Zippto has 0 orders in 04:00-05:59 IST
    assert set(cost_rider["hour"].tolist()) == set(range(24))
    assert set(df["order_hour"].unique()).issubset(set(range(24)))
    expected_cost = df["order_hour"].map(rider_map).to_numpy()
    assert np.allclose(df["rider_cost"].to_numpy(), expected_cost, atol=1e-6)

    # Verify all 24 hours map accurately through DuckDB SQL on a synthetic 24-row input
    synthetic_24h = pd.DataFrame({
        "order_id": [f"H{h:02d}" for h in range(24)],
        "store_id": ["ST1"] * 24,
        "city": ["Bengaluru"] * 24,
        "order_date": ["2026-09-28"] * 24,
        "order_hour": list(range(24)),
        "gmv": [500.0] * 24,
        "discount": [0.0] * 24,
        "delivery_fee": [15.0] * 24,
        "is_post_launch": [True] * 24,
        "is_night": [h < 4 for h in range(24)],
        "night_enabled": [True] * 24,
        "time_period": ["Night" if h < 4 else "Day" for h in range(24)],
        "rider_cost_band": ["Night" if h < 4 else ("Shoulder" if h in (4, 5, 22, 23) else "Day") for h in range(24)],
        "post_launch_week": [1] * 24,
    })
    stores_1 = pd.DataFrame({"store_id": ["ST1"], "city": ["Bengaluru"], "night_enabled": [True]})
    op_1 = pd.DataFrame({"order_date": ["2026-09-28"], "post_launch_week": [1]})
    con = create_economics_duckdb_connection(
        orders_clean=synthetic_24h,
        stores=stores_1,
        cost_rider=cost_rider,
        cost_sheet=econ_result["cost_sheet"],
        operating_dates=op_1,
    )
    mapped = con.execute("SELECT order_hour, rider_cost FROM orders_economics ORDER BY order_hour").df()
    con.close()
    assert len(mapped) == 24
    assert np.allclose(mapped["rider_cost"].to_numpy(), mapped["order_hour"].map(rider_map).to_numpy(), atol=1e-6)


def test_no_fixed_cost_for_day_or_prelaunch_orders(econ_result: dict) -> None:
    df = econ_result["orders_economics"]
    assert (df.loc[df["time_period"] == "Day", "allocated_store_cost"] == 0.0).all()
    assert (df.loc[~df["is_post_launch"], "allocated_store_cost"] == 0.0).all()


def test_order_count_preserved_after_cost_joins(econ_result: dict) -> None:
    orders_clean = pd.read_parquet(resolve_project_root() / "data" / "processed" / "orders_clean.parquet")
    orders_econ = econ_result["orders_economics"]
    assert len(orders_econ) == len(orders_clean)
    assert orders_econ["order_id"].is_unique


def test_store_night_calendar_completeness_and_fixed_cost_reconciliation(econ_result: dict) -> None:
    sn = econ_result["store_night_economics"]
    stores = econ_result["stores"]
    cs = econ_result["cost_sheet"]

    enabled_count = int(stores["night_enabled"].sum())
    cost_per_night = float(cs["night_store_cost_per_store_per_night_inr"])
    expected_store_nights = enabled_count * LAUNCH_PERIOD_DAYS
    expected_total_fixed = expected_store_nights * cost_per_night

    assert len(sn) == expected_store_nights
    assert np.isclose(sn["fixed_store_cost"].sum(), expected_total_fixed, atol=0.01)

    # Reconciliation against order-level allocated + unallocated
    df = econ_result["orders_economics"]
    order_alloc_total = float(df["allocated_store_cost"].sum())
    unalloc_total = float(sn["unallocated_store_cost"].sum())
    assert np.isclose(order_alloc_total + unalloc_total, expected_total_fixed, atol=0.05)


def test_total_official_contribution_reconciliation_sql_vs_python(econ_result: dict) -> None:
    df = econ_result["orders_economics"]
    sn = econ_result["store_night_economics"]
    tables = econ_result["tables"]

    post_night = df[df["is_post_launch"] & df["is_night"] & df["night_enabled"]]
    expected_night_total = (
        float(post_night["net_revenue"].sum())
        - float(post_night["rider_cost"].sum())
        - float(post_night["packaging_cost"].sum())
        - float(sn["fixed_store_cost"].sum())
    )

    nvd = tables["night_vs_day"].set_index("time_period")
    sql_night_total = float(nvd.loc["Night", "total_contribution"])
    assert np.isclose(sql_night_total, expected_night_total, atol=0.05)

    # Verify weighted contribution_per_order matches total / count
    sql_cpo = float(nvd.loc["Night", "contribution_per_order"])
    assert np.isclose(sql_cpo, expected_night_total / len(post_night), atol=1e-4)

    # Verify store-level sum matches network-level total
    store_sum = float(tables["store_night_summary"]["total_contribution"].sum())
    assert np.isclose(store_sum, expected_night_total, atol=0.05)


def test_synthetic_zero_order_store_night_retains_full_fixed_cost() -> None:
    """One enabled store with orders on night 1 and zero orders on night 2."""
    stores = pd.DataFrame({
        "store_id": ["ST1"],
        "city": ["Bengaluru"],
        "night_enabled": [True],
    })
    cost_rider = pd.DataFrame({
        "hour": list(range(24)),
        "rider_cost_per_order": [58.0 if h < 4 else 34.0 for h in range(24)],
    })
    cost_sheet = {
        "gross_margin_on_goods": 0.20,
        "packaging_cost_per_order": 5.0,
        "night_store_cost_per_store_per_night_inr": 2000.0,
    }
    op_dates = pd.DataFrame({
        "order_date": ["2026-09-28", "2026-09-29"],
        "post_launch_week": [1, 1],
    })
    orders = pd.DataFrame({
        "order_id": ["O1", "O2"],
        "store_id": ["ST1", "ST1"],
        "city": ["Bengaluru", "Bengaluru"],
        "order_date": ["2026-09-28", "2026-09-28"],
        "order_hour": [1, 2],
        "gmv": [500.0, 500.0],
        "discount": [0.0, 0.0],
        "delivery_fee": [20.0, 20.0],
        "is_post_launch": [True, True],
        "is_night": [True, True],
        "night_enabled": [True, True],
        "time_period": ["Night", "Night"],
        "rider_cost_band": ["Night", "Night"],
        "post_launch_week": [1, 1],
    })

    con = create_economics_duckdb_connection(
        orders_clean=orders,
        stores=stores,
        cost_rider=cost_rider,
        cost_sheet=cost_sheet,
        operating_dates=op_dates,
    )
    sn = con.execute("SELECT * FROM store_night_economics ORDER BY order_date").df()
    oe = con.execute("SELECT * FROM orders_economics").df()
    con.close()

    assert len(sn) == 2
    assert sn["fixed_store_cost"].sum() == 4000.0
    # Night 1: 2 orders, allocated 1000 each
    assert sn.loc[0, "night_order_count"] == 2
    assert sn.loc[0, "allocated_store_cost_per_order"] == 1000.0
    assert sn.loc[0, "unallocated_store_cost"] == 0.0
    assert sn.loc[0, "is_zero_order_night"] == False
    # Night 2: 0 orders, full 2000 unallocated, final_contribution = -2000
    assert sn.loc[1, "night_order_count"] == 0
    assert sn.loc[1, "unallocated_store_cost"] == 2000.0
    assert sn.loc[1, "final_contribution"] == -2000.0
    assert sn.loc[1, "is_zero_order_night"] == True
    assert oe["allocated_store_cost"].sum() == 2000.0


def test_breakeven_calculation_and_non_positive_margin_edge_case() -> None:
    sn = pd.DataFrame({
        "city": ["Bengaluru", "Bengaluru", "Mumbai", "Mumbai"],
        "store_id": ["S_POS", "S_POS", "S_NEG", "S_NEG"],
        "night_order_count": [10, 10, 5, 5],
        "contribution_before_store_cost": [500.0, 500.0, -50.0, -50.0],
        "fixed_store_cost": [2300.0, 2300.0, 2300.0, 2300.0],
        "final_contribution": [-1800.0, -1800.0, -2350.0, -2350.0],
        "is_profitable": [False, False, False, False],
    })
    be = calculate_store_breakeven(sn, fixed_cost_per_store_night=2300.0).set_index("store_id")

    # S_POS: avg pre-fixed = 1000 / 20 = 50 -> ceil(2300 / 50) = 46
    assert be.loc["S_POS", "breakeven_orders_per_night"] == math.ceil(2300.0 / 50.0)
    assert be.loc["S_POS", "demand_gap_per_night"] == 36.0
    # S_NEG: non-positive unit margin flagged, no infinite/negative threshold
    assert pd.isna(be.loc["S_NEG", "breakeven_orders_per_night"])
    assert "non-positive" in be.loc["S_NEG", "breakeven_status"]


def test_sensitivity_scenario_calculations() -> None:
    sample_night = pd.DataFrame({
        "net_revenue": [120.0] * 100,
        "rider_cost": [58.0] * 100,
        "packaging_cost": [7.0] * 100,
    })
    # Base pre-fixed = (120 - 65) * 100 = 5500; fixed = 6000 -> baseline = -500
    sc = run_sensitivity_scenarios(sample_night, total_fixed_store_cost=6000.0)
    assert len(sc) == 8
    base_row = sc.iloc[0]
    plus_25 = sc.iloc[2]
    assert np.isclose(base_row["total_contribution"], -500.0, atol=0.01)
    # +25% demand: pre-fixed = 5500 * 1.25 = 6875; fixed = 6000 -> +875
    assert np.isclose(plus_25["total_contribution"], 875.0, atol=0.01)
    assert plus_25["achieves_breakeven"] == True


def test_parquet_exports_reload_correctly() -> None:
    proc_dir = resolve_project_root() / "data" / "processed"
    oe_path = proc_dir / "orders_economics.parquet"
    sn_path = proc_dir / "store_night_economics.parquet"
    if not oe_path.exists() or not sn_path.exists():
        pytest.skip("Parquet exports not generated yet")

    oe = pd.read_parquet(oe_path)
    sn = pd.read_parquet(sn_path)
    assert oe["order_id"].is_unique
    assert str(oe["created_at_ist"].dt.tz) == "Asia/Kolkata"
    assert len(sn) == 16 * LAUNCH_PERIOD_DAYS
