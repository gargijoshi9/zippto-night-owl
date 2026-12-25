"""Shared data loaders, Indian currency formatters, filter helpers, and chart styling for Streamlit."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.unit_economics import run_sensitivity_scenarios


# Design system palette
INDIGO = "#4F46E5"
EMERALD = "#059669"
CORAL = "#DC2626"
AMBER = "#D97706"
SLATE = "#475569"
LIGHT_GRID = "#E2E8F0"


def resolve_project_root() -> Path:
    current = Path.cwd().resolve()
    for candidate in [current, current.parent]:
        if (candidate / "data" / "processed").exists():
            return candidate
    raise FileNotFoundError("Could not locate 'data/processed' directory.")


def format_indian_number(value: float, decimals: int = 0) -> str:
    """Format a number using Indian comma grouping (e.g. 1,76,25,665)."""
    if pd.isna(value):
        return "—"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    formatted = f"{abs_val:.{decimals}f}"
    if "." in formatted:
        int_part, dec_part = formatted.split(".")
        dec_str = f".{dec_part}"
    else:
        int_part, dec_str = formatted, ""

    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        pairs = []
        while len(rest) > 2:
            pairs.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            pairs.append(rest)
        grouped = ",".join(reversed(pairs)) + "," + last3

    return f"{sign}{grouped}{dec_str}"


def format_inr(value: float, decimals: int = 2, compact: bool = False) -> str:
    """Format monetary values in INR using Indian numbering or Cr/L shorthand."""
    if pd.isna(value):
        return "—"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    if compact:
        if abs_val >= 1e7:
            return f"{sign}₹{abs_val / 1e7:.2f} Cr"
        if abs_val >= 1e5:
            return f"{sign}₹{abs_val / 1e5:.2f} L"
    return f"{sign}₹{format_indian_number(abs_val, decimals=decimals)}"


def format_p_value(p: float, is_deterministic: bool = False) -> str:
    """Format extremely small p-values cleanly without displaying p = 0."""
    if is_deterministic:
        return "Deterministic (no variance)"
    if pd.isna(p):
        return "—"
    if p == 0.0 or p < 1e-100:
        return "< 0.001"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.4f}"


def apply_chart_theme(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent clean styling to all Plotly charts."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=16, t=46, b=16),
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12, color="#0F172A"),
        title_font=dict(size=14, color="#0F172A"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor=LIGHT_GRID, zerolinecolor=LIGHT_GRID),
        yaxis=dict(gridcolor=LIGHT_GRID, zerolinecolor=LIGHT_GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


@st.cache_data(show_spinner=False)
def load_dashboard_data() -> dict[str, Any]:
    """Load all pre-computed processed datasets and config once per session."""
    root = resolve_project_root()
    proc = root / "data" / "processed"
    raw = root / "data" / "raw"
    reports = root / "reports"

    with open(raw / "cost_sheet.json", "r", encoding="utf-8") as f:
        cost_sheet = json.load(f)

    return {
        "orders_econ": pd.read_parquet(proc / "orders_economics.parquet"),
        "store_night_econ": pd.read_parquet(proc / "store_night_economics.parquet"),
        "cleaning_audit": pd.read_csv(proc / "cleaning_audit.csv"),
        "experiment_summary": pd.read_parquet(proc / "experiment_summary.parquet"),
        "experiment_weekly": pd.read_parquet(proc / "experiment_weekly.parquet"),
        "beh_obs": pd.read_parquet(proc / "customer_behaviour_observational.parquet"),
        "beh_causal": pd.read_parquet(proc / "customer_behaviour_causal.parquet"),
        "fc_history": pd.read_parquet(proc / "night_demand_history.parquet"),
        "fc_comparison": pd.read_parquet(proc / "forecast_model_comparison.parquet"),
        "fc_28d": pd.read_parquet(proc / "night_demand_forecast_28d.parquet"),
        "fc_weekly": pd.read_parquet(proc / "forecast_weekly_28d.parquet"),
        "fc_total": pd.read_parquet(proc / "forecast_total_28d.parquet"),
        "answer_table": pd.read_csv(reports / "answer_table.csv"),
        "stores": pd.read_csv(raw / "stores.csv"),
        "cost_rider": pd.read_csv(raw / "cost_rider_by_hour.csv"),
        "cost_sheet": cost_sheet,
    }


def apply_order_filters(
    orders_econ: pd.DataFrame,
    store_night_econ: pd.DataFrame,
    filters: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    """Filter orders_econ and determine whether full store-night fixed costs apply."""
    df = orders_econ.copy()

    if filters["launch_scope"] == "Post-launch (Weeks 9–16)":
        df = df[df["is_post_launch"]]
    elif filters["launch_scope"] == "Pre-launch (Weeks 1–8)":
        df = df[~df["is_post_launch"]]

    if filters["weeks"]:
        df = df[df["post_launch_week"].isin(filters["weeks"])]

    if filters["cities"]:
        df = df[df["city"].isin(filters["cities"])]

    if filters["time_period"] != "All":
        df = df[df["time_period"] == filters["time_period"]]

    if filters["rider_bands"]:
        df = df[df["rider_cost_band"].isin(filters["rider_bands"])]

    if filters["experiment_groups"]:
        df = df[df["experiment_group"].isin(filters["experiment_groups"])]

    if filters["stores"]:
        df = df[df["store_id"].isin(filters["stores"])]

    # Fixed store-night cost applies cleanly when filtering at store/city/week/post-launch level,
    # NOT when slicing by customer experiment group or hour band.
    sn = store_night_econ.copy()
    if filters["cities"]:
        sn = sn[sn["city"].isin(filters["cities"])]
    if filters["weeks"]:
        sn = sn[sn["post_launch_week"].isin(filters["weeks"])]
    if filters["stores"]:
        sn = sn[sn["store_id"].isin(filters["stores"])]

    can_allocate_fixed = (
        filters["launch_scope"] == "Post-launch (Weeks 9–16)"
        and not filters["experiment_groups"]
        and not filters["rider_bands"]
    )
    if filters["time_period"] == "Day":
        sn = sn.iloc[0:0]

    return df, sn, can_allocate_fixed


def run_interactive_simulation(
    post_night_orders: pd.DataFrame,
    total_fixed_cost: float,
    demand_growth_pct: float,
    rider_reduction_pct: float,
    fixed_reduction_pct: float,
    extra_delivery_fee: float,
) -> dict[str, Any]:
    """Compute live what-if simulation metrics from actual post-launch night orders."""
    base_orders = len(post_night_orders)
    base_net_rev = float(post_night_orders["net_revenue"].sum())
    base_rider = float(post_night_orders["rider_cost"].sum())
    base_pkg = float(post_night_orders["packaging_cost"].sum())
    base_contrib = base_net_rev - base_rider - base_pkg - total_fixed_cost

    d_mult = 1.0 + demand_growth_pct / 100.0
    r_mult = 1.0 - rider_reduction_pct / 100.0
    f_mult = 1.0 - fixed_reduction_pct / 100.0

    sim_orders = base_orders * d_mult
    sim_net_rev = (base_net_rev + extra_delivery_fee * base_orders) * d_mult
    sim_rider = base_rider * r_mult * d_mult
    sim_pkg = base_pkg * d_mult
    sim_fixed = total_fixed_cost * f_mult
    sim_contrib = sim_net_rev - sim_rider - sim_pkg - sim_fixed

    avg_pre_fixed_sim = (sim_net_rev - sim_rider - sim_pkg) / sim_orders if sim_orders > 0 else 0.0
    breakeven_orders_cont = (sim_fixed / avg_pre_fixed_sim) if avg_pre_fixed_sim > 0 else np.nan
    breakeven_orders_op = math.ceil(breakeven_orders_cont) if not np.isnan(breakeven_orders_cont) else np.nan
    if np.isnan(breakeven_orders_cont):
        remaining_gap = np.nan
    elif sim_contrib >= 0:
        remaining_gap = 0
    else:
        remaining_gap = max(0, math.ceil(breakeven_orders_cont - sim_orders))

    return {
        "base_orders": base_orders,
        "base_contrib": base_contrib,
        "base_cpo": base_contrib / base_orders if base_orders > 0 else 0.0,
        "sim_orders": sim_orders,
        "sim_contrib": sim_contrib,
        "sim_cpo": sim_contrib / sim_orders if sim_orders > 0 else 0.0,
        "improvement": sim_contrib - base_contrib,
        "achieves_breakeven": sim_contrib >= 0,
        "remaining_order_gap": remaining_gap,
    }
