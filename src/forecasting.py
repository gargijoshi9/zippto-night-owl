"""Reusable 4-week (28-day) Night Demand Forecasting module (Part C).

Uses a complete post-launch daily calendar (56 days), compares lightweight
explainable models via time-ordered rolling validation (no data leakage),
selects the winner by out-of-sample WAPE/MAE, and generates joint 28-day
prediction intervals via model-consistent simulated forecast paths.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing


DEFAULT_SEED = 42


def resolve_project_root(start_path: Path | None = None) -> Path:
    current = (start_path or Path.cwd()).resolve()
    for candidate in [current, current.parent]:
        if (candidate / "data" / "raw").exists():
            return candidate
    raise FileNotFoundError("Could not locate 'data/raw' from current working directory.")


def build_daily_night_series(orders_econ: pd.DataFrame) -> pd.DataFrame:
    """Aggregate post-launch night orders onto a complete 56-day daily calendar."""
    post_night = orders_econ[orders_econ["is_post_launch"] & orders_econ["is_night"]]
    cal = pd.date_range("2026-09-28", "2026-11-22", freq="D").strftime("%Y-%m-%d")
    counts = post_night.groupby("order_date").size().reindex(cal, fill_value=0)
    return pd.DataFrame({"order_date": counts.index, "night_orders": counts.values.astype(float)})


def _fit_and_predict(
    model_name: str,
    train_y: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, float, float]:
    """Fit an explainable time-series model and return (point_forecast, resid_std, alpha)."""
    if model_name == "Seasonal Naive (7d)":
        forecast = np.resize(train_y[-7:], horizon).astype(float)
        in_sample_err = train_y[7:] - train_y[:-7]
        resid_std = float(np.std(in_sample_err, ddof=1)) if len(in_sample_err) > 1 else float(np.std(train_y))
        return forecast, resid_std, 0.0

    if model_name == "Simple Exponential Smoothing":
        fit = SimpleExpSmoothing(train_y, initialization_method="estimated").fit(optimized=True)
        forecast = np.asarray(fit.forecast(horizon), dtype=float)
        resid_std = float(np.std(fit.resid, ddof=1))
        alpha = float(fit.params.get("smoothing_level", 0.2))
        return forecast, resid_std, alpha

    if model_name == "Holt Damped Trend":
        fit = Holt(train_y, damped_trend=True, initialization_method="estimated").fit(optimized=True)
        forecast = np.asarray(fit.forecast(horizon), dtype=float)
        resid_std = float(np.std(fit.resid, ddof=1))
        alpha = float(fit.params.get("smoothing_level", 0.2))
        return forecast, resid_std, alpha

    if model_name == "Holt-Winters Additive (7d)":
        fit = ExponentialSmoothing(
            train_y,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True)
        forecast = np.asarray(fit.forecast(horizon), dtype=float)
        resid_std = float(np.std(fit.resid, ddof=1))
        alpha = float(fit.params.get("smoothing_level", 0.2))
        return forecast, resid_std, alpha

    raise ValueError(f"Unknown model_name: {model_name}")


def simulate_joint_forecast_paths(
    point_fc: np.ndarray,
    resid_std: float,
    alpha: float,
    n_sim: int = 5000,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Simulate model-consistent future forecast paths to compute valid aggregate 95% PIs.

    For Simple Exponential Smoothing, future innovations update both the observation
    and the latent level: y_{t+h} = l_{t+h-1} + eps_h, l_{t+h} = l_{t+h-1} + alpha * eps_h.
    """
    rng = np.random.default_rng(seed)
    horizon = len(point_fc)
    paths = np.empty((n_sim, horizon), dtype=float)
    level_shift = np.zeros(n_sim, dtype=float)

    for h in range(horizon):
        eps = rng.normal(0.0, resid_std, size=n_sim)
        paths[:, h] = np.maximum(0.0, point_fc[h] + level_shift + eps)
        level_shift = level_shift + alpha * eps

    return paths


def evaluate_rolling_cv(
    y: np.ndarray,
    splits: tuple[int, ...] = (35, 42, 49),
    horizon: int = 7,
) -> pd.DataFrame:
    """Evaluate candidate models using time-ordered rolling origin validation."""
    models = [
        "Seasonal Naive (7d)",
        "Simple Exponential Smoothing",
        "Holt Damped Trend",
        "Holt-Winters Additive (7d)",
    ]
    rows = []
    for name in models:
        abs_errors = []
        actuals = []
        for split_idx in splits:
            train_y = y[:split_idx]
            test_y = y[split_idx : split_idx + horizon]
            pred_y, _, _ = _fit_and_predict(name, train_y, horizon=len(test_y))
            abs_errors.extend(np.abs(test_y - pred_y))
            actuals.extend(test_y)

        mae = float(np.mean(abs_errors))
        wape = float(np.sum(abs_errors) / np.sum(actuals) * 100.0)
        rows.append({
            "model": name,
            "cv_folds": len(splits),
            "mae": round(mae, 2),
            "wape_pct": round(wape, 2),
        })

    return pd.DataFrame(rows).sort_values(["wape_pct", "mae"], ascending=True).reset_index(drop=True)


def run_night_demand_forecast(
    horizon_days: int = 28,
    save_outputs: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Select the best rolling-CV model and generate a 28-day forecast with joint PIs."""
    root = resolve_project_root()
    oe = pd.read_parquet(root / "data" / "processed" / "orders_economics.parquet")
    sn = pd.read_parquet(root / "data" / "processed" / "store_night_economics.parquet")

    daily_df = build_daily_night_series(oe)
    y = daily_df["night_orders"].to_numpy(dtype=float)

    cv_table = evaluate_rolling_cv(y)
    best_model = str(cv_table.iloc[0]["model"])

    point_fc, resid_std, alpha = _fit_and_predict(best_model, y, horizon=horizon_days)
    sim_paths = simulate_joint_forecast_paths(point_fc, resid_std, alpha, n_sim=5000, seed=seed)

    daily_low = np.percentile(sim_paths, 2.5, axis=0)
    daily_high = np.percentile(sim_paths, 97.5, axis=0)

    fc_dates = pd.date_range("2026-11-23", periods=horizon_days, freq="D")
    forecast_df = pd.DataFrame({
        "order_date": fc_dates.strftime("%Y-%m-%d"),
        "forecast_week_num": ((np.arange(horizon_days) // 7) + 1).astype(int),
        "forecast_orders": np.round(point_fc, 1),
        "lower_95": np.round(daily_low, 1),
        "upper_95": np.round(daily_high, 1),
        "model": best_model,
    })

    # Expected contribution under constant observed unit economics
    post_night = oe[oe["is_post_launch"] & oe["is_night"] & oe["night_enabled"]]
    avg_pre_fixed = float(post_night["contribution_before_store_cost"].mean())
    daily_fixed_cost = float(sn["fixed_store_cost"].sum()) / len(daily_df)
    breakeven_daily_cont = daily_fixed_cost / avg_pre_fixed
    breakeven_daily_op = math.ceil(breakeven_daily_cont)

    forecast_df["expected_pre_fixed_contrib"] = (forecast_df["forecast_orders"] * avg_pre_fixed).round(2)
    forecast_df["daily_fixed_store_cost"] = round(daily_fixed_cost, 2)
    forecast_df["expected_net_contrib"] = (
        forecast_df["expected_pre_fixed_contrib"] - forecast_df["daily_fixed_store_cost"]
    ).round(2)
    forecast_df["breakeven_daily_continuous"] = round(breakeven_daily_cont, 1)
    forecast_df["breakeven_daily_operational"] = breakeven_daily_op

    # Aggregate weekly & 28-day total prediction intervals directly from joint simulated paths
    weekly_rows = []
    n_weeks = horizon_days // 7
    for w in range(n_weeks):
        s_idx, e_idx = w * 7, (w + 1) * 7
        w_paths = sim_paths[:, s_idx:e_idx].sum(axis=1)
        w_dates = fc_dates[s_idx:e_idx]
        weekly_rows.append({
            "date_range": f"{w_dates[0].strftime('%Y-%m-%d')} to {w_dates[-1].strftime('%Y-%m-%d')}",
            "forecast_orders": round(float(point_fc[s_idx:e_idx].sum()), 1),
            "lower_95": round(float(np.percentile(w_paths, 2.5)), 1),
            "upper_95": round(float(np.percentile(w_paths, 97.5)), 1),
            "expected_net_contrib": round(float(forecast_df["expected_net_contrib"].iloc[s_idx:e_idx].sum()), 2),
        })
    weekly_fc = pd.DataFrame(weekly_rows)

    total_paths = sim_paths.sum(axis=1)
    total_summary = {
        "total_forecast_orders": round(float(point_fc.sum()), 1),
        "total_lower_95": round(float(np.percentile(total_paths, 2.5)), 1),
        "total_upper_95": round(float(np.percentile(total_paths, 97.5)), 1),
        "expected_net_contrib": round(float(forecast_df["expected_net_contrib"].sum()), 2),
    }

    if save_outputs:
        proc_dir = root / "data" / "processed"
        proc_dir.mkdir(parents=True, exist_ok=True)
        daily_df.to_parquet(proc_dir / "night_demand_history.parquet", index=False)
        cv_table.to_parquet(proc_dir / "forecast_model_comparison.parquet", index=False)
        forecast_df.to_parquet(proc_dir / "night_demand_forecast_28d.parquet", index=False)
        weekly_fc.to_parquet(proc_dir / "forecast_weekly_28d.parquet", index=False)
        pd.DataFrame([total_summary]).to_parquet(proc_dir / "forecast_total_28d.parquet", index=False)

    return {
        "history": daily_df,
        "model_comparison": cv_table,
        "selected_model": best_model,
        "forecast_daily": forecast_df,
        "forecast_weekly": weekly_fc,
        "total_summary": total_summary,
        "avg_pre_fixed_per_order": round(avg_pre_fixed, 2),
        "daily_fixed_store_cost": round(daily_fixed_cost, 2),
        "breakeven_daily_continuous": round(breakeven_daily_cont, 1),
        "breakeven_daily_operational": breakeven_daily_op,
    }
