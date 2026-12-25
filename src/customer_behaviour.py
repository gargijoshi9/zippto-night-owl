"""Reusable Customer Behaviour & Cross-Period Spillover module (Part B).

Separates observational associations (Night users vs Non-night users, with
pre-launch baselines) from randomised causal experiment effects on daytime orders
and total Day + Night variable contribution per assigned user.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def resolve_project_root(start_path: Path | None = None) -> Path:
    current = (start_path or Path.cwd()).resolve()
    for candidate in [current, current.parent]:
        if (candidate / "data" / "raw").exists():
            return candidate
    raise FileNotFoundError("Could not locate 'data/raw' from current working directory.")


def analyse_customer_behaviour(save_outputs: bool = False) -> dict[str, Any]:
    """Compare night vs non-night users and test randomised experiment effects on daytime demand."""
    root = resolve_project_root()
    oe = pd.read_parquet(root / "data" / "processed" / "orders_economics.parquet")
    exp = pd.read_csv(root / "data" / "raw" / "experiment_assignment.csv")
    customers = pd.read_csv(root / "data" / "raw" / "customers.csv")

    post_night = oe[oe["is_post_launch"] & oe["is_night"]]
    night_users = set(post_night["customer_id"].unique())

    pre_day = (
        oe[(~oe["is_post_launch"]) & (~oe["is_night"])]
        .groupby("customer_id", as_index=False)
        .agg(
            pre_day_orders=("order_id", "count"),
            pre_day_gmv=("gmv", "sum"),
            pre_day_var_contrib=("contribution_before_store_cost", "sum"),
        )
    )
    post_day = (
        oe[oe["is_post_launch"] & (~oe["is_night"])]
        .groupby("customer_id", as_index=False)
        .agg(
            post_day_orders=("order_id", "count"),
            post_day_gmv=("gmv", "sum"),
            post_day_var_contrib=("contribution_before_store_cost", "sum"),
        )
    )
    post_night_u = (
        post_night.groupby("customer_id", as_index=False)
        .agg(
            post_night_orders=("order_id", "count"),
            post_night_var_contrib=("contribution_before_store_cost", "sum"),
        )
    )

    user_df = (
        exp[["customer_id", "experiment_group"]]
        .merge(customers[["customer_id", "city", "signup_date"]], on="customer_id", how="left")
        .merge(pre_day, on="customer_id", how="left")
        .merge(post_day, on="customer_id", how="left")
        .merge(post_night_u, on="customer_id", how="left")
        .fillna(0.0)
    )
    user_df["is_night_user"] = user_df["customer_id"].isin(night_users)
    user_df["day_orders_change"] = user_df["post_day_orders"] - user_df["pre_day_orders"]
    user_df["day_repeat_post"] = (user_df["post_day_orders"] >= 2).astype(float)
    user_df["total_post_var_contrib"] = (
        user_df["post_day_var_contrib"] + user_df["post_night_var_contrib"]
    )
    user_df["signup_month"] = pd.to_datetime(user_df["signup_date"]).dt.strftime("%Y-%m")

    # 1. Observational comparison: Night users vs Non-night users (with pre-launch baseline)
    obs_summary = (
        user_df.groupby("is_night_user", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            pre_day_orders_per_user=("pre_day_orders", "mean"),
            post_day_orders_per_user=("post_day_orders", "mean"),
            day_orders_change=("day_orders_change", "mean"),
            post_day_gmv_per_user=("post_day_gmv", "mean"),
            post_day_var_contrib_per_user=("post_day_var_contrib", "mean"),
            post_day_repeat_rate_pct=("day_repeat_post", lambda s: float(s.mean() * 100.0)),
        )
    )

    # Cohort summary by signup month
    cohort_summary = (
        user_df.groupby(["signup_month", "is_night_user"], as_index=False)
        .agg(
            customers=("customer_id", "count"),
            pre_day_orders=("pre_day_orders", "mean"),
            post_day_orders=("post_day_orders", "mean"),
            day_orders_change=("day_orders_change", "mean"),
        )
    )

    # 2. Randomised causal check: free_delivery vs control on daytime & total Day+Night metrics
    causal_rows = []
    for label, col in [
        ("Post-launch daytime orders / assigned user", "post_day_orders"),
        ("Daytime orders change (post - pre) / assigned user", "day_orders_change"),
        ("Post-launch daytime variable contribution / user (INR)", "post_day_var_contrib"),
        ("Total Day + Night variable contribution / user (INR)", "total_post_var_contrib"),
    ]:
        t_v = user_df.loc[user_df["experiment_group"] == "free_delivery", col].to_numpy()
        c_v = user_df.loc[user_df["experiment_group"] == "control", col].to_numpy()
        diff = float(t_v.mean() - c_v.mean())
        _, p_val = stats.ttest_ind(t_v, c_v, equal_var=False)
        causal_rows.append({
            "metric": label,
            "free_delivery": round(float(t_v.mean()), 4),
            "control": round(float(c_v.mean()), 4),
            "abs_diff": round(diff, 4),
            "p_value": float(p_val),
            "stat_sig_5pct": bool(p_val < 0.05),
        })
    causal_summary = pd.DataFrame(causal_rows)

    if save_outputs:
        proc_dir = root / "data" / "processed"
        proc_dir.mkdir(parents=True, exist_ok=True)
        obs_summary.to_parquet(proc_dir / "customer_behaviour_observational.parquet", index=False)
        causal_summary.to_parquet(proc_dir / "customer_behaviour_causal.parquet", index=False)

    return {
        "observational_summary": obs_summary,
        "cohort_summary": cohort_summary,
        "causal_summary": causal_summary,
    }
