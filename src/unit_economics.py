"""Reusable Unit Economics and Profitability module for Zippto Night Owl (Phase 3).

DuckDB SQL (sql/unit_economics.sql) serves as the single source of truth for core
financial calculations and store-night fixed cost allocation. Python handles
configuration validation, SQL execution, break-even calculations, sensitivity
analysis, and Parquet exports.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd


LAUNCH_START_DATE = "2026-09-28"
LAUNCH_PERIOD_DAYS = 56  # Official 8-week post-launch period (Weeks 1 to 8)


def resolve_project_root(start_path: Path | None = None) -> Path:
    """Locate repository root containing data/raw using portable relative checks."""
    current = (start_path or Path.cwd()).resolve()
    for candidate in [current, current.parent]:
        if (candidate / "data" / "raw").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate 'data/raw' from the current working directory or its parent."
    )


def load_and_validate_cost_config(
    data_raw_dir: Path | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load and validate cost_sheet.json, cost_rider_by_hour.csv, and stores.csv."""
    if data_raw_dir is None:
        data_raw_dir = resolve_project_root() / "data" / "raw"
    else:
        data_raw_dir = Path(data_raw_dir)

    with open(data_raw_dir / "cost_sheet.json", "r", encoding="utf-8") as file:
        cost_sheet = json.load(file)

    cost_rider = pd.read_csv(data_raw_dir / "cost_rider_by_hour.csv")
    stores = pd.read_csv(data_raw_dir / "stores.csv")

    # Validate cost_sheet.json rates dynamically
    gm = float(cost_sheet["gross_margin_on_goods"])
    pkg = float(cost_sheet["packaging_cost_per_order"])
    night_store_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    if not (0.0 < gm < 1.0):
        raise ValueError(f"gross_margin_on_goods must be between 0 and 1, got {gm}")
    if pkg < 0 or np.isnan(pkg):
        raise ValueError(f"packaging_cost_per_order is invalid: {pkg}")
    if night_store_cost <= 0 or np.isnan(night_store_cost):
        raise ValueError(f"night_store_cost_per_store_per_night_inr must be positive: {night_store_cost}")

    # Validate 24-hour rider cost coverage
    if len(cost_rider) != 24 or set(cost_rider["hour"].tolist()) != set(range(24)):
        raise ValueError("cost_rider_by_hour.csv must contain each hour 0..23 exactly once.")
    if cost_rider["rider_cost_per_order"].isna().any() or (cost_rider["rider_cost_per_order"] <= 0).any():
        raise ValueError("All rider_cost_per_order values must be positive and non-null.")

    # Validate night-enabled stores exist
    if int(stores["night_enabled"].sum()) <= 0:
        raise ValueError("At least one night-enabled store must exist in stores.csv.")

    return cost_sheet, cost_rider, stores


def build_operating_dates(
    start_date: str = LAUNCH_START_DATE,
    num_days: int = LAUNCH_PERIOD_DAYS,
) -> pd.DataFrame:
    """Create the complete post-launch operating date calendar with week numbers."""
    dates = pd.date_range(start=start_date, periods=num_days, freq="D")
    return pd.DataFrame({
        "order_date": dates.strftime("%Y-%m-%d"),
        "post_launch_week": ((np.arange(num_days) // 7) + 1).astype(int),
    })


def create_economics_duckdb_connection(
    orders_clean: pd.DataFrame,
    stores: pd.DataFrame,
    cost_rider: pd.DataFrame,
    cost_sheet: dict[str, Any],
    operating_dates: pd.DataFrame | None = None,
    sql_path: Path | None = None,
) -> duckdb.DuckDBPyConnection:
    """Register tables in DuckDB and execute sql/unit_economics.sql."""
    if operating_dates is None:
        operating_dates = build_operating_dates()
    if sql_path is None:
        sql_path = resolve_project_root() / "sql" / "unit_economics.sql"

    cost_params = pd.DataFrame([{
        "gross_margin_on_goods": float(cost_sheet["gross_margin_on_goods"]),
        "packaging_cost_per_order": float(cost_sheet["packaging_cost_per_order"]),
        "night_store_cost_per_store_per_night_inr": float(
            cost_sheet["night_store_cost_per_store_per_night_inr"]
        ),
    }])

    con = duckdb.connect(database=":memory:")
    con.register("orders_clean", orders_clean)
    con.register("stores", stores)
    con.register("cost_rider", cost_rider)
    con.register("cost_params", cost_params)
    con.register("operating_dates", operating_dates)

    sql_text = Path(sql_path).read_text(encoding="utf-8")
    con.execute(sql_text)
    return con


def _summarise_sql(
    con: duckdb.DuckDBPyConnection,
    group_cols: list[str],
    where_clause: str = "is_post_launch = TRUE",
    order_by: str | None = None,
    include_unallocated_store_cost: bool = False,
) -> pd.DataFrame:
    """Run a weighted profitability summary query over DuckDB views.

    When include_unallocated_store_cost is True (e.g. Night-only aggregates),
    fixed store costs are taken from store_night_economics so zero-order store-nights
    are counted exactly once.
    """
    select_groups = ", ".join(group_cols)
    group_clause = f"GROUP BY {select_groups}" if group_cols else ""
    order_clause = f"ORDER BY {order_by}" if order_by else (f"ORDER BY {select_groups}" if group_cols else "")

    if include_unallocated_store_cost and group_cols:
        join_cond = " AND ".join([f"o.{c} = sn.{c}" for c in group_cols])
        sn_select = ", ".join([f"sn.{c}" for c in group_cols])
        o_select = ", ".join([f"o.{c}" for c in group_cols])
        query = f"""
            WITH ord AS (
                SELECT
                    {o_select},
                    COUNT(*) AS delivered_orders,
                    SUM(gmv) AS total_gmv,
                    AVG(gmv) AS avg_order_value,
                    SUM(discount) AS total_discounts,
                    SUM(delivery_fee) AS total_delivery_fees,
                    SUM(net_revenue) AS total_net_revenue,
                    SUM(rider_cost) AS total_rider_cost,
                    SUM(packaging_cost) AS total_packaging_cost,
                    SUM(contribution_before_store_cost) AS contribution_before_store_cost
                FROM orders_economics AS o
                WHERE {where_clause}
                GROUP BY {o_select}
            ),
            sn AS (
                SELECT
                    {sn_select},
                    SUM(fixed_store_cost) AS total_store_cost,
                    SUM(unallocated_store_cost) AS unallocated_store_cost
                FROM store_night_economics AS sn
                GROUP BY {sn_select}
            )
            SELECT
                {', '.join([f'COALESCE(sn.{c}, ord.{c}) AS {c}' for c in group_cols])},
                COALESCE(ord.delivered_orders, 0) AS delivered_orders,
                COALESCE(ord.total_gmv, 0.0) AS total_gmv,
                COALESCE(ord.avg_order_value, 0.0) AS avg_order_value,
                COALESCE(ord.total_discounts, 0.0) AS total_discounts,
                COALESCE(ord.total_delivery_fees, 0.0) AS total_delivery_fees,
                COALESCE(ord.total_net_revenue, 0.0) AS total_net_revenue,
                COALESCE(ord.total_rider_cost, 0.0) AS total_rider_cost,
                COALESCE(ord.total_packaging_cost, 0.0) AS total_packaging_cost,
                COALESCE(sn.total_store_cost, 0.0) AS total_store_cost,
                COALESCE(sn.unallocated_store_cost, 0.0) AS unallocated_store_cost,
                (COALESCE(ord.contribution_before_store_cost, 0.0) - COALESCE(sn.total_store_cost, 0.0)) AS total_contribution,
                CASE
                    WHEN COALESCE(ord.delivered_orders, 0) > 0
                        THEN (COALESCE(ord.contribution_before_store_cost, 0.0) - COALESCE(sn.total_store_cost, 0.0)) / ord.delivered_orders
                    ELSE NULL
                END AS contribution_per_order,
                CASE
                    WHEN COALESCE(ord.total_net_revenue, 0.0) > 0
                        THEN (COALESCE(ord.contribution_before_store_cost, 0.0) - COALESCE(sn.total_store_cost, 0.0)) / ord.total_net_revenue * 100.0
                    ELSE NULL
                END AS contribution_pct_of_net_rev
            FROM sn
            FULL OUTER JOIN ord
                ON {join_cond.replace('o.', 'ord.')}
            {order_clause.replace('c.', '')}
        """
    else:
        # Still account for unallocated store cost when grouping by time_period
        unalloc_expr = (
            "(SELECT COALESCE(SUM(unallocated_store_cost), 0.0) FROM store_night_economics)"
        )
        store_expr = (
            f"SUM(allocated_store_cost) + CASE WHEN time_period = 'Night' THEN {unalloc_expr} ELSE 0.0 END"
            if "time_period" in group_cols
            else "SUM(allocated_store_cost)"
        )
        query = f"""
            SELECT
                {select_groups + ',' if select_groups else ''}
                COUNT(*) AS delivered_orders,
                SUM(gmv) AS total_gmv,
                AVG(gmv) AS avg_order_value,
                SUM(discount) AS total_discounts,
                SUM(delivery_fee) AS total_delivery_fees,
                SUM(net_revenue) AS total_net_revenue,
                SUM(rider_cost) AS total_rider_cost,
                SUM(packaging_cost) AS total_packaging_cost,
                ({store_expr}) AS total_store_cost,
                (SUM(contribution_before_store_cost) - ({store_expr})) AS total_contribution,
                (SUM(contribution_before_store_cost) - ({store_expr})) / COUNT(*) AS contribution_per_order,
                (SUM(contribution_before_store_cost) - ({store_expr})) / SUM(net_revenue) * 100.0 AS contribution_pct_of_net_rev
            FROM orders_economics
            WHERE {where_clause}
            {group_clause}
            {order_clause}
        """
    return con.execute(query).df()


def build_profitability_tables(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    """Generate all mandatory profitability summary tables (A through G) via DuckDB SQL."""
    tables = {
        # A. Post-launch Night vs Day
        "night_vs_day": _summarise_sql(
            con, ["time_period"], order_by="time_period DESC"
        ),
        # B. City-wise Night vs Day
        "city_night_vs_day": _summarise_sql(
            con, ["city", "time_period"], order_by="city, time_period DESC"
        ),
        # C. Rider cost band (Night, Shoulder, Day)
        "rider_cost_band": _summarise_sql(
            con, ["rider_cost_band"], order_by="contribution_per_order ASC"
        ),
        # D. Hour of day (0-23 IST)
        "hourly": _summarise_sql(
            con, ["order_hour"], order_by="order_hour ASC"
        ),
        # E. City and hour band
        "city_rider_band": _summarise_sql(
            con, ["city", "rider_cost_band"], order_by="city, rider_cost_band"
        ),
        # F. Individual night-enabled stores (complete store-night fixed costs)
        "store_night_summary": _summarise_sql(
            con,
            ["store_id", "city"],
            where_clause="is_post_launch = TRUE AND is_night = TRUE AND night_enabled = TRUE",
            include_unallocated_store_cost=True,
            order_by="total_contribution ASC",
        ),
        # G. Weekly night profitability across all 8 launch weeks
        "weekly_night": _summarise_sql(
            con,
            ["post_launch_week"],
            where_clause="is_post_launch = TRUE AND is_night = TRUE AND night_enabled = TRUE",
            include_unallocated_store_cost=True,
            order_by="post_launch_week ASC",
        ),
    }
    return tables


def calculate_store_breakeven(
    store_night_economics: pd.DataFrame,
    fixed_cost_per_store_night: float,
) -> pd.DataFrame:
    """Calculate break-even orders per night and demand gap for each night-enabled store.

    Flags stores with zero or negative pre-fixed contribution per order instead of
    producing misleading negative or infinite thresholds.
    """
    rows = []
    for (city, store_id), grp in store_night_economics.groupby(["city", "store_id"], sort=True):
        operating_nights = len(grp)
        total_orders = int(grp["night_order_count"].sum())
        total_pre_fixed = float(grp["contribution_before_store_cost"].sum())
        total_fixed = float(grp["fixed_store_cost"].sum())
        total_contribution = float(grp["final_contribution"].sum())
        profitable_nights = int(grp["is_profitable"].sum())

        actual_avg_orders = total_orders / operating_nights if operating_nights > 0 else 0.0
        avg_pre_fixed = total_pre_fixed / total_orders if total_orders > 0 else 0.0

        if avg_pre_fixed <= 0:
            breakeven_orders = np.nan
            demand_gap = np.nan
            req_pct_increase = np.nan
            status = "Cannot break even on volume alone (non-positive unit margin)"
        else:
            breakeven_orders = float(math.ceil(fixed_cost_per_store_night / avg_pre_fixed))
            demand_gap = breakeven_orders - actual_avg_orders
            req_pct_increase = (
                (demand_gap / actual_avg_orders * 100.0) if actual_avg_orders > 0 else np.nan
            )
            status = "Profitable" if total_contribution > 0 else "Below break-even"

        rows.append({
            "city": city,
            "store_id": store_id,
            "operating_nights": operating_nights,
            "total_night_orders": total_orders,
            "actual_avg_orders_per_night": round(actual_avg_orders, 2),
            "avg_pre_fixed_contribution": round(avg_pre_fixed, 2),
            "breakeven_orders_per_night": breakeven_orders,
            "demand_gap_per_night": round(demand_gap, 2) if not np.isnan(demand_gap) else np.nan,
            "required_demand_increase_pct": round(req_pct_increase, 2) if not np.isnan(req_pct_increase) else np.nan,
            "profitable_store_nights": profitable_nights,
            "profitable_nights_pct": round(profitable_nights / operating_nights * 100.0, 2) if operating_nights > 0 else 0.0,
            "total_fixed_cost": round(total_fixed, 2),
            "total_8wk_contribution": round(total_contribution, 2),
            "breakeven_status": status,
        })

    return pd.DataFrame(rows).sort_values("total_8wk_contribution", ascending=True).reset_index(drop=True)


def run_sensitivity_scenarios(
    post_launch_night_orders: pd.DataFrame,
    total_fixed_store_cost: float,
) -> pd.DataFrame:
    """Evaluate 8 hypothetical unit-economics scenarios for post-launch night orders.

    All demand-growth scenarios hold order mix, AOV, and per-order variable economics
    constant while keeping total fixed store cost unchanged.
    """
    base_orders = len(post_launch_night_orders)
    base_net_rev = float(post_launch_night_orders["net_revenue"].sum())
    base_rider_cost = float(post_launch_night_orders["rider_cost"].sum())
    base_pkg_cost = float(post_launch_night_orders["packaging_cost"].sum())
    base_pre_fixed = base_net_rev - base_rider_cost - base_pkg_cost
    base_total_contrib = base_pre_fixed - total_fixed_store_cost

    scenarios = [
        ("1. Actual baseline", 1.00, 1.00, 1.00, 0.0),
        ("2. +10% demand", 1.10, 1.00, 1.00, 0.0),
        ("3. +25% demand", 1.25, 1.00, 1.00, 0.0),
        ("4. +50% demand", 1.50, 1.00, 1.00, 0.0),
        ("5. -10% rider cost", 1.00, 0.90, 1.00, 0.0),
        ("6. -20% fixed store cost", 1.00, 1.00, 0.80, 0.0),
        ("7. +INR 10 delivery fee (demand held constant)", 1.00, 1.00, 1.00, 10.0),
        ("8. +25% demand & -10% rider cost", 1.25, 0.90, 1.00, 0.0),
    ]

    rows = []
    for name, demand_mult, rider_mult, fixed_mult, extra_fee in scenarios:
        est_orders = base_orders * demand_mult
        est_net_rev = (base_net_rev + extra_fee * base_orders) * demand_mult
        est_rider = base_rider_cost * rider_mult * demand_mult
        est_pkg = base_pkg_cost * demand_mult
        est_fixed = total_fixed_store_cost * fixed_mult
        est_contrib = est_net_rev - est_rider - est_pkg - est_fixed
        est_cpo = est_contrib / est_orders if est_orders > 0 else np.nan

        rows.append({
            "scenario": name,
            "expected_orders": round(est_orders, 0),
            "total_contribution": round(est_contrib, 2),
            "contribution_per_order": round(est_cpo, 2),
            "fixed_cost_per_order": round(est_fixed / est_orders, 2) if est_orders > 0 else np.nan,
            "improvement_vs_baseline": round(est_contrib - base_total_contrib, 2),
            "achieves_breakeven": est_contrib >= 0,
        })

    return pd.DataFrame(rows)


def calculate_refund_sensitivity(
    orders_economics: pd.DataFrame,
    store_night_economics: pd.DataFrame,
    gross_margin_on_goods: float,
) -> pd.DataFrame:
    """Compare official contribution margin vs alternative deducting refunds from goods-margin base."""
    post = orders_economics[orders_economics["is_post_launch"]].copy()
    post["alt_goods_margin"] = gross_margin_on_goods * (
        post["gmv"] - post["discount"] - post["refund_amount"]
    )
    post["alt_net_revenue"] = post["alt_goods_margin"] + post["delivery_fee"]
    post["alt_contribution_before_store"] = post["alt_net_revenue"] - post["variable_cost"]

    unalloc = float(store_night_economics["unallocated_store_cost"].sum())

    rows = []
    for period in ["Night", "Day"]:
        sub = post[post["time_period"] == period]
        n = len(sub)
        fixed_extra = unalloc if period == "Night" else 0.0
        off_total = float(sub["contribution_before_store_cost"].sum() - sub["allocated_store_cost"].sum()) - fixed_extra
        alt_total = float(sub["alt_contribution_before_store"].sum() - sub["allocated_store_cost"].sum()) - fixed_extra
        rows.append({
            "time_period": period,
            "delivered_orders": n,
            "total_refunds": round(float(sub["refund_amount"].sum()), 2),
            "official_total_contribution": round(off_total, 2),
            "official_contribution_per_order": round(off_total / n, 2),
            "alt_total_contribution": round(alt_total, 2),
            "alt_contribution_per_order": round(alt_total / n, 2),
            "difference_total": round(alt_total - off_total, 2),
            "difference_per_order": round((alt_total - off_total) / n, 2),
        })
    return pd.DataFrame(rows)


def run_unit_economics_pipeline(
    data_raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    save_outputs: bool = False,
) -> dict[str, Any]:
    """Execute the full Phase 3 DuckDB unit economics pipeline."""
    root = resolve_project_root()
    raw_dir = Path(data_raw_dir) if data_raw_dir else root / "data" / "raw"
    proc_dir = Path(processed_dir) if processed_dir else root / "data" / "processed"

    cost_sheet, cost_rider, stores = load_and_validate_cost_config(raw_dir)
    orders_clean = pd.read_parquet(proc_dir / "orders_clean.parquet")
    operating_dates = build_operating_dates()

    con = create_economics_duckdb_connection(
        orders_clean=orders_clean,
        stores=stores,
        cost_rider=cost_rider,
        cost_sheet=cost_sheet,
        operating_dates=operating_dates,
        sql_path=root / "sql" / "unit_economics.sql",
    )

    orders_economics = con.execute("SELECT * FROM orders_economics").df()
    store_night_economics = con.execute("SELECT * FROM store_night_economics").df()
    tables = build_profitability_tables(con)
    con.close()

    breakeven = calculate_store_breakeven(
        store_night_economics,
        fixed_cost_per_store_night=float(cost_sheet["night_store_cost_per_store_per_night_inr"]),
    )

    post_night_orders = orders_economics[
        orders_economics["is_post_launch"]
        & orders_economics["is_night"]
        & orders_economics["night_enabled"]
    ]
    total_fixed = float(store_night_economics["fixed_store_cost"].sum())
    scenarios = run_sensitivity_scenarios(post_night_orders, total_fixed)
    refund_sens = calculate_refund_sensitivity(
        orders_economics,
        store_night_economics,
        gross_margin_on_goods=float(cost_sheet["gross_margin_on_goods"]),
    )

    if save_outputs:
        proc_dir.mkdir(parents=True, exist_ok=True)
        orders_economics.to_parquet(proc_dir / "orders_economics.parquet", index=False)
        store_night_economics.to_parquet(proc_dir / "store_night_economics.parquet", index=False)

    return {
        "cost_sheet": cost_sheet,
        "cost_rider": cost_rider,
        "stores": stores,
        "orders_economics": orders_economics,
        "store_night_economics": store_night_economics,
        "tables": tables,
        "breakeven": breakeven,
        "scenarios": scenarios,
        "refund_sensitivity": refund_sens,
    }
