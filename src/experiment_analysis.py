"""Reusable A/B experiment analysis module for Zippto Night Owl (Part A).

Evaluates free_delivery vs control under an intention-to-treat (ITT) framework
using all 42,000 assigned customers, customer-level bootstrap CIs, and
customer-level treatment-by-time novelty testing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_SEED = 42


def resolve_project_root(start_path: Path | None = None) -> Path:
    current = (start_path or Path.cwd()).resolve()
    for candidate in [current, current.parent]:
        if (candidate / "data" / "raw").exists():
            return candidate
    raise FileNotFoundError("Could not locate 'data/raw' from current working directory.")


def _bootstrap_diff_ci(
    treat_vals: np.ndarray,
    ctrl_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Customer-level two-sample bootstrap 95% CI for (mean_treat - mean_ctrl)."""
    rng = np.random.default_rng(seed)
    n_t = len(treat_vals)
    n_c = len(ctrl_vals)
    t_idx = rng.integers(0, n_t, size=(n_boot, n_t))
    c_idx = rng.integers(0, n_c, size=(n_boot, n_c))
    diffs = treat_vals[t_idx].mean(axis=1) - ctrl_vals[c_idx].mean(axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def _cluster_bootstrap_ratio_ci(
    df_orders: pd.DataFrame,
    value_col: str,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float]:
    """Cluster-bootstrap 95% CI (resampling customers) for conditional per-order metrics."""
    rng = np.random.default_rng(seed)
    cust_agg = (
        df_orders.groupby(["experiment_group", "customer_id"], as_index=False)
        .agg(val_sum=(value_col, "sum"), order_cnt=("order_id", "count"))
    )
    t_df = cust_agg[cust_agg["experiment_group"] == "free_delivery"]
    c_df = cust_agg[cust_agg["experiment_group"] == "control"]

    t_val, t_cnt = t_df["val_sum"].to_numpy(), t_df["order_cnt"].to_numpy()
    c_val, c_cnt = c_df["val_sum"].to_numpy(), c_df["order_cnt"].to_numpy()

    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        ti = rng.integers(0, len(t_val), size=len(t_val))
        ci = rng.integers(0, len(c_val), size=len(c_val))
        t_mean = t_val[ti].sum() / t_cnt[ti].sum()
        c_mean = c_val[ci].sum() / c_cnt[ci].sum()
        diffs[i] = t_mean - c_mean
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def check_srm_and_balance(
    orders_econ: pd.DataFrame,
    experiment: pd.DataFrame,
    customers: pd.DataFrame,
) -> dict[str, Any]:
    """Run Sample Ratio Mismatch (SRM), city balance, and pre-launch behaviour checks."""
    counts = experiment["experiment_group"].value_counts()
    n_free = int(counts.get("free_delivery", 0))
    n_ctrl = int(counts.get("control", 0))
    total = n_free + n_ctrl
    chi2_srm, p_srm = stats.chisquare([n_free, n_ctrl], [total / 2.0, total / 2.0])

    # Geographic balance
    exp_city = experiment.merge(customers[["customer_id", "city"]], on="customer_id", how="left")
    city_ct = pd.crosstab(exp_city["city"], exp_city["experiment_group"])
    chi2_city, p_city, _, _ = stats.chi2_contingency(city_ct)

    # Pre-launch historical balance (orders & GMV per assigned user before 2026-09-28)
    pre = orders_econ[~orders_econ["is_post_launch"]]
    pre_agg = (
        pre.groupby("customer_id", as_index=False)
        .agg(pre_orders=("order_id", "count"), pre_gmv=("gmv", "sum"))
    )
    pre_user = experiment.merge(pre_agg, on="customer_id", how="left").fillna(
        {"pre_orders": 0, "pre_gmv": 0.0}
    )

    balance_rows = []
    for col, label in [("pre_orders", "Pre-launch orders / user"), ("pre_gmv", "Pre-launch GMV / user")]:
        t_v = pre_user.loc[pre_user["experiment_group"] == "free_delivery", col].to_numpy()
        c_v = pre_user.loc[pre_user["experiment_group"] == "control", col].to_numpy()
        _, p_val = stats.ttest_ind(t_v, c_v, equal_var=False)
        balance_rows.append({
            "metric": label,
            "free_delivery_mean": round(float(t_v.mean()), 4),
            "control_mean": round(float(c_v.mean()), 4),
            "difference": round(float(t_v.mean() - c_v.mean()), 4),
            "p_value": round(float(p_val), 4),
        })

    return {
        "n_free_delivery": n_free,
        "n_control": n_ctrl,
        "total_assigned": total,
        "free_delivery_share": round(n_free / total * 100.0, 2),
        "srm_chi2": round(float(chi2_srm), 4),
        "srm_p_value": round(float(p_srm), 4),
        "city_chi2": round(float(chi2_city), 4),
        "city_p_value": round(float(p_city), 4),
        "city_crosstab": city_ct,
        "pre_launch_balance": pd.DataFrame(balance_rows),
    }


def check_treatment_compliance(orders_econ: pd.DataFrame) -> pd.DataFrame:
    """Verify actual delivery fee charged by group and week for post-launch night orders."""
    post_night = orders_econ[orders_econ["is_post_launch"] & orders_econ["is_night"]].copy()
    post_night["is_zero_fee"] = post_night["delivery_fee"] == 0.0
    compliance = (
        post_night.groupby(["post_launch_week", "experiment_group"], as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            avg_delivery_fee=("delivery_fee", "mean"),
            zero_fee_pct=("is_zero_fee", lambda s: float(s.mean() * 100.0)),
        )
    )
    return compliance


def compute_experiment_kpis(
    orders_econ: pd.DataFrame,
    experiment: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ITT (assigned-user) and conditional (buyer/order) experiment metrics with 95% CIs."""
    post_night = orders_econ[orders_econ["is_post_launch"] & orders_econ["is_night"]].copy()

    user_agg = (
        post_night.groupby("customer_id", as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            night_gmv=("gmv", "sum"),
            night_delivery_fee=("delivery_fee", "sum"),
            night_var_contrib=("contribution_before_store_cost", "sum"),
        )
    )
    user_itt = experiment[["customer_id", "experiment_group"]].merge(
        user_agg, on="customer_id", how="left"
    ).fillna({
        "night_orders": 0,
        "night_gmv": 0.0,
        "night_delivery_fee": 0.0,
        "night_var_contrib": 0.0,
    })
    user_itt["converted"] = (user_itt["night_orders"] > 0).astype(float)

    rows = []
    # 1. Population-level ITT metrics (all 42,000 assigned users)
    itt_specs = [
        ("Night conversion rate (%)", "converted", 100.0),
        ("Night orders per assigned user", "night_orders", 1.0),
        ("Night variable contribution per assigned user (INR)", "night_var_contrib", 1.0),
    ]
    for label, col, scale in itt_specs:
        t_v = user_itt.loc[user_itt["experiment_group"] == "free_delivery", col].to_numpy() * scale
        c_v = user_itt.loc[user_itt["experiment_group"] == "control", col].to_numpy() * scale
        diff = float(t_v.mean() - c_v.mean())
        rel_lift = (diff / float(c_v.mean()) * 100.0) if c_v.mean() != 0 else np.nan
        _, p_val = stats.ttest_ind(t_v, c_v, equal_var=False)
        ci_low, ci_high = _bootstrap_diff_ci(t_v, c_v, n_boot=n_boot, seed=seed)
        rows.append({
            "framework": "ITT (All Assigned Users)",
            "metric": label,
            "free_delivery": round(float(t_v.mean()), 4),
            "control": round(float(c_v.mean()), 4),
            "abs_diff": round(diff, 4),
            "rel_lift_pct": round(rel_lift, 2),
            "ci_95_low": round(ci_low, 4),
            "ci_95_high": round(ci_high, 4),
            "rel_ci_95_low": round(ci_low / float(c_v.mean()) * 100.0, 2) if c_v.mean() != 0 else np.nan,
            "rel_ci_95_high": round(ci_high / float(c_v.mean()) * 100.0, 2) if c_v.mean() != 0 else np.nan,
            "p_value": float(p_val),
            "is_deterministic": False,
            "stat_sig_5pct": bool(p_val < 0.05),
        })

    # 2. Conditional metrics (among active buyers / orders)
    active_users = user_itt[user_itt["night_orders"] > 0]
    t_act = active_users.loc[active_users["experiment_group"] == "free_delivery", "night_orders"].to_numpy()
    c_act = active_users.loc[active_users["experiment_group"] == "control", "night_orders"].to_numpy()
    act_diff = float(t_act.mean() - c_act.mean())
    _, act_p = stats.ttest_ind(t_act, c_act, equal_var=False)
    act_ci_l, act_ci_h = _bootstrap_diff_ci(t_act, c_act, n_boot=n_boot, seed=seed)
    rows.append({
        "framework": "Conditional (Active Night Buyers)",
        "metric": "Night orders per active buyer",
        "free_delivery": round(float(t_act.mean()), 4),
        "control": round(float(c_act.mean()), 4),
        "abs_diff": round(act_diff, 4),
        "rel_lift_pct": round(act_diff / float(c_act.mean()) * 100.0, 2),
        "ci_95_low": round(act_ci_l, 4),
        "ci_95_high": round(act_ci_h, 4),
        "rel_ci_95_low": round(act_ci_l / float(c_act.mean()) * 100.0, 2),
        "rel_ci_95_high": round(act_ci_h / float(c_act.mean()) * 100.0, 2),
        "p_value": float(act_p),
        "is_deterministic": False,
        "stat_sig_5pct": bool(act_p < 0.05),
    })

    # Conditional per-order metrics using cluster bootstrap (customer-level resampling)
    for label, col in [
        ("Average order value (GMV, INR)", "gmv"),
        ("Delivery fee per night order (INR)", "delivery_fee"),
        ("Variable contribution per night order (INR)", "contribution_before_store_cost"),
    ]:
        t_o = post_night.loc[post_night["experiment_group"] == "free_delivery", col].to_numpy()
        c_o = post_night.loc[post_night["experiment_group"] == "control", col].to_numpy()
        diff = float(t_o.mean() - c_o.mean())
        rel_lift = (diff / float(c_o.mean()) * 100.0) if c_o.mean() != 0 else np.nan
        is_det = bool(np.std(t_o) == 0 and np.std(c_o) == 0)
        if is_det:
            ci_l, ci_h = diff, diff
            p_val = np.nan
        else:
            ci_l, ci_h = _cluster_bootstrap_ratio_ci(post_night, col, n_boot=min(n_boot, 1000), seed=seed)
            se_approx = (ci_h - ci_l) / (2 * 1.95996)
            p_val = float(2 * stats.norm.sf(abs(diff / se_approx))) if se_approx > 0 else np.nan
        rows.append({
            "framework": "Conditional (Per Night Order)",
            "metric": label,
            "free_delivery": round(float(t_o.mean()), 4),
            "control": round(float(c_o.mean()), 4),
            "abs_diff": round(diff, 4),
            "rel_lift_pct": round(rel_lift, 2),
            "ci_95_low": round(ci_l, 4),
            "ci_95_high": round(ci_h, 4),
            "rel_ci_95_low": round(ci_l / float(c_o.mean()) * 100.0, 2) if c_o.mean() != 0 else np.nan,
            "rel_ci_95_high": round(ci_h / float(c_o.mean()) * 100.0, 2) if c_o.mean() != 0 else np.nan,
            "p_value": p_val,
            "is_deterministic": is_det,
            "stat_sig_5pct": True if is_det else bool(p_val < 0.05),
        })

    return pd.DataFrame(rows), user_itt


def evaluate_weekly_novelty(
    orders_econ: pd.DataFrame,
    experiment: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Measure weekly ITT effects and formally test novelty via customer-level Week 8 - Week 1 difference."""
    post_night = orders_econ[orders_econ["is_post_launch"] & orders_econ["is_night"]].copy()
    wk_counts = (
        post_night.groupby(["customer_id", "post_launch_week"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=range(1, 9), fill_value=0)
    )
    wk_user = (
        experiment[["customer_id", "experiment_group"]]
        .set_index("customer_id")
        .join(wk_counts, how="left")
        .fillna(0)
    )

    weekly_rows = []
    for w in range(1, 9):
        t_v = wk_user.loc[wk_user["experiment_group"] == "free_delivery", w].to_numpy()
        c_v = wk_user.loc[wk_user["experiment_group"] == "control", w].to_numpy()
        diff = float(t_v.mean() - c_v.mean())
        lift = diff / float(c_v.mean()) * 100.0
        _, p_val = stats.ttest_ind(t_v, c_v, equal_var=False)
        ci_l, ci_h = _bootstrap_diff_ci(t_v, c_v, n_boot=n_boot, seed=seed + w)
        weekly_rows.append({
            "post_launch_week": w,
            "free_delivery_orders_per_user": round(float(t_v.mean()), 4),
            "control_orders_per_user": round(float(c_v.mean()), 4),
            "abs_diff": round(diff, 4),
            "rel_lift_pct": round(lift, 2),
            "ci_95_low": round(ci_l, 4),
            "ci_95_high": round(ci_h, 4),
            "p_value": float(p_val),
        })

    # Formal customer-level treatment-by-time interaction test: (Week 8 - Week 1) per customer
    wk_user["delta_w8_w1"] = wk_user[8] - wk_user[1]
    t_delta = wk_user.loc[wk_user["experiment_group"] == "free_delivery", "delta_w8_w1"].to_numpy()
    c_delta = wk_user.loc[wk_user["experiment_group"] == "control", "delta_w8_w1"].to_numpy()
    did_diff = float(t_delta.mean() - c_delta.mean())
    _, did_p = stats.ttest_ind(t_delta, c_delta, equal_var=False)
    did_ci_l, did_ci_h = _bootstrap_diff_ci(t_delta, c_delta, n_boot=n_boot, seed=seed + 99)

    novelty_test = {
        "treatment_w8_minus_w1": round(float(t_delta.mean()), 4),
        "control_w8_minus_w1": round(float(c_delta.mean()), 4),
        "did_decay_effect": round(did_diff, 4),
        "ci_95_low": round(did_ci_l, 4),
        "ci_95_high": round(did_ci_h, 4),
        "p_value": float(did_p),
        "novelty_detected": bool(did_p < 0.05 and did_diff < 0),
    }
    return pd.DataFrame(weekly_rows), novelty_test


def run_experiment_analysis(save_outputs: bool = False) -> dict[str, Any]:
    """Run the full Part A experiment analysis and optionally export dashboard tables."""
    root = resolve_project_root()
    orders_econ = pd.read_parquet(root / "data" / "processed" / "orders_economics.parquet")
    experiment = pd.read_csv(root / "data" / "raw" / "experiment_assignment.csv")
    customers = pd.read_csv(root / "data" / "raw" / "customers.csv")

    srm_balance = check_srm_and_balance(orders_econ, experiment, customers)
    compliance = check_treatment_compliance(orders_econ)
    kpi_table, user_itt = compute_experiment_kpis(orders_econ, experiment)
    weekly_df, novelty_test = evaluate_weekly_novelty(orders_econ, experiment)

    # Incremental variable contribution generated/lost across the 21,098 treatment users
    n_treat = srm_balance["n_free_delivery"]
    var_row = kpi_table.loc[
        kpi_table["metric"] == "Night variable contribution per assigned user (INR)"
    ].iloc[0]
    incremental_var_total = float(var_row["abs_diff"]) * n_treat

    if save_outputs:
        proc_dir = root / "data" / "processed"
        proc_dir.mkdir(parents=True, exist_ok=True)
        kpi_table.to_parquet(proc_dir / "experiment_summary.parquet", index=False)
        weekly_df.to_parquet(proc_dir / "experiment_weekly.parquet", index=False)

    return {
        "srm_balance": srm_balance,
        "compliance": compliance,
        "kpi_table": kpi_table,
        "weekly_effects": weekly_df,
        "novelty_test": novelty_test,
        "incremental_variable_contribution_total": round(incremental_var_total, 2),
        "user_itt": user_itt,
    }
