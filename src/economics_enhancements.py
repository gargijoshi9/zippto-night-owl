"""Analytical engines for Store Strategy decisions and Break-Even Sensitivity Heatmap."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd


STRATEGY_ORDER: tuple[str, ...] = (
    "Maintain",
    "Optimise",
    "Restructure",
    "Review Operations",
)

DEFAULT_DEMAND_CHANGES: tuple[int, ...] = tuple(range(-20, 55, 5))  # -20% to +50% step 5%
DEFAULT_FEE_STEPS: tuple[int, ...] = tuple(range(0, 30, 5))  # ₹0 to ₹25 step ₹5


def build_store_strategy_table(
    store_night_econ: pd.DataFrame,
    fixed_cost_per_store_night: float,
) -> pd.DataFrame:
    """Compute store-level decision-support metrics and proposed management actions.

    Includes every eligible operating night (including zero-order nights) from
    ``store_night_econ``. Never recommends permanent store closure automatically.
    """
    columns = [
        "store_id",
        "city",
        "operating_nights",
        "total_night_orders",
        "avg_orders_per_night",
        "variable_contrib_per_order",
        "fixed_cost_per_night",
        "total_fixed_cost",
        "breakeven_orders_per_night",
        "order_gap_to_breakeven",
        "required_demand_growth_pct",
        "total_contribution",
        "recommendation",
        "explanation",
    ]
    if store_night_econ.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, Any]] = []
    for (store_id, city), grp in store_night_econ.groupby(["store_id", "city"], sort=True):
        operating_nights = int(len(grp))
        total_orders = int(grp["night_order_count"].sum())
        total_pre_fixed = float(grp["contribution_before_store_cost"].sum())
        total_fixed = float(grp["fixed_store_cost"].sum())
        total_contrib = float(grp["final_contribution"].sum())

        fixed_per_night = (
            float(fixed_cost_per_store_night)
            if fixed_cost_per_store_night > 0
            else (total_fixed / operating_nights if operating_nights > 0 else 0.0)
        )
        avg_orders = total_orders / operating_nights if operating_nights > 0 else 0.0
        var_cpo = total_pre_fixed / total_orders if total_orders > 0 else np.nan

        if total_orders <= 0 or avg_orders <= 0:
            be_orders = np.nan
            order_gap = np.nan
            req_growth_pct = np.nan
        elif np.isnan(var_cpo) or var_cpo <= 0:
            be_orders = np.nan
            order_gap = np.nan
            req_growth_pct = np.nan
        else:
            be_orders = float(math.ceil(fixed_per_night / var_cpo))
            order_gap = max(0.0, be_orders - avg_orders)
            req_growth_pct = (order_gap / avg_orders) * 100.0

        # Proposed management rules (decision-support thresholds, not statistical cutoffs)
        if total_contrib >= 0:
            recommendation = "Maintain"
            explanation = (
                f"Covers ₹{fixed_per_night:,.0f}/night fixed cost with "
                f"+₹{total_contrib:,.0f} net contribution; monitor consistency."
            )
        elif total_orders <= 0 or avg_orders <= 0:
            recommendation = "Review Operations"
            explanation = (
                "Zero delivered night orders across operating nights while incurring "
                "full fixed overhead; review store readiness and demand coverage."
            )
        elif np.isnan(var_cpo) or var_cpo <= 0:
            recommendation = "Review Operations"
            explanation = (
                f"Non-positive variable margin (₹{0.0 if np.isnan(var_cpo) else var_cpo:,.2f}/order); "
                "higher volume alone cannot cover fixed costs—review unit costs and pricing."
            )
        elif req_growth_pct <= 10.0:
            recommendation = "Optimise"
            explanation = (
                f"Needs +{order_gap:.1f} orders/night (+{req_growth_pct:.1f}%) to reach "
                f"{int(be_orders)} break-even orders/night; focus on rider efficiency and retention."
            )
        elif req_growth_pct <= 30.0:
            recommendation = "Restructure"
            explanation = (
                f"Needs +{order_gap:.1f} orders/night (+{req_growth_pct:.1f}%) to break even; "
                "evaluate shift hours, fees, and local cost structure."
            )
        else:
            recommendation = "Review Operations"
            explanation = (
                f"Needs +{order_gap:.1f} orders/night (+{req_growth_pct:.1f}%) to break even; "
                "substantial gap requires operational and commercial review before scaling."
            )

        rows.append({
            "store_id": str(store_id),
            "city": str(city),
            "operating_nights": operating_nights,
            "total_night_orders": total_orders,
            "avg_orders_per_night": avg_orders,
            "variable_contrib_per_order": var_cpo,
            "fixed_cost_per_night": fixed_per_night,
            "total_fixed_cost": total_fixed,
            "breakeven_orders_per_night": be_orders,
            "order_gap_to_breakeven": order_gap,
            "required_demand_growth_pct": req_growth_pct,
            "total_contribution": total_contrib,
            "recommendation": recommendation,
            "explanation": explanation,
        })

    return pd.DataFrame(rows, columns=columns)


def build_breakeven_heatmap_data(
    orders_df: pd.DataFrame,
    total_fixed_cost: float,
    demand_changes: Sequence[int] = DEFAULT_DEMAND_CHANGES,
    fee_steps: Sequence[int] = DEFAULT_FEE_STEPS,
) -> dict[str, Any]:
    """Build deterministic contribution matrix across demand and extra-fee scenarios.

    Uses the exact same economics as the interactive What-If Simulator:
        projected_orders = baseline_orders * (1 + demand_change / 100)
        projected_contribution = projected_orders * (baseline_var_cpo + extra_fee) - total_fixed_cost
    """
    demand_list = [int(d) for d in demand_changes]
    fee_list = [int(f) for f in fee_steps]

    baseline_orders = int(len(orders_df))
    if baseline_orders == 0:
        zeros = np.zeros((len(fee_list), len(demand_list)), dtype=float)
        return {
            "demand_changes": demand_list,
            "fee_steps": fee_list,
            "z_contrib": zeros,
            "z_orders": zeros,
            "z_cpo": zeros,
            "baseline_orders": 0,
            "baseline_var_cpo": 0.0,
            "total_fixed_cost": float(total_fixed_cost),
            "baseline_contrib": -float(total_fixed_cost),
            "baseline_cpo": 0.0,
            "min_extra_fee_breakeven": None,
            "min_demand_growth_breakeven_pct": None,
            "boundary_demand": [],
            "boundary_fee": [],
        }

    baseline_var_total = float(orders_df["contribution_before_store_cost"].sum())
    baseline_var_cpo = baseline_var_total / baseline_orders
    fixed_cost = float(total_fixed_cost)
    baseline_contrib = baseline_var_total - fixed_cost
    baseline_cpo = baseline_contrib / baseline_orders

    z_contrib = np.zeros((len(fee_list), len(demand_list)), dtype=float)
    z_orders = np.zeros((len(fee_list), len(demand_list)), dtype=float)
    z_cpo = np.zeros((len(fee_list), len(demand_list)), dtype=float)

    for i, fee in enumerate(fee_list):
        for j, d_pct in enumerate(demand_list):
            proj_orders = baseline_orders * (1.0 + d_pct / 100.0)
            proj_contrib = proj_orders * (baseline_var_cpo + float(fee)) - fixed_cost
            z_orders[i, j] = proj_orders
            z_contrib[i, j] = proj_contrib
            z_cpo[i, j] = proj_contrib / proj_orders if proj_orders > 0 else 0.0

    # Exact minimum additional fee at 0% demand change to reach break-even
    min_extra_fee = max(0.0, (fixed_cost / baseline_orders) - baseline_var_cpo)

    # Exact minimum demand growth (%) at ₹0 additional fee to reach break-even
    if baseline_var_cpo > 0:
        min_demand_growth: float | None = max(
            0.0, ((fixed_cost / (baseline_orders * baseline_var_cpo)) - 1.0) * 100.0
        )
    else:
        min_demand_growth = None

    # Exact break-even boundary curve across plotted demand range
    fee_min, fee_max = float(min(fee_list)), float(max(fee_list))
    fine_demand = np.linspace(float(min(demand_list)), float(max(demand_list)), 141)
    b_demand: list[float] = []
    b_fee: list[float] = []
    for d in fine_demand:
        proj_orders = baseline_orders * (1.0 + d / 100.0)
        if proj_orders <= 0:
            continue
        req_fee = (fixed_cost / proj_orders) - baseline_var_cpo
        if fee_min <= req_fee <= fee_max:
            b_demand.append(float(d))
            b_fee.append(float(req_fee))

    return {
        "demand_changes": demand_list,
        "fee_steps": fee_list,
        "z_contrib": z_contrib,
        "z_orders": z_orders,
        "z_cpo": z_cpo,
        "baseline_orders": baseline_orders,
        "baseline_var_cpo": baseline_var_cpo,
        "total_fixed_cost": fixed_cost,
        "baseline_contrib": baseline_contrib,
        "baseline_cpo": baseline_cpo,
        "min_extra_fee_breakeven": min_extra_fee,
        "min_demand_growth_breakeven_pct": min_demand_growth,
        "boundary_demand": b_demand,
        "boundary_fee": b_fee,
    }
