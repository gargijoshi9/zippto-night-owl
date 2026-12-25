"""Reusable 4-week (28-day) Night Demand Forecasting module (Part C).

Uses a complete post-launch daily calendar (56 days), compares lightweight
explainable models via time-ordered rolling validation (no data leakage),
selects the winner by out-of-sample WAPE/MAE, and projects 28-day demand,
prediction intervals, and expected contribution under constant unit economics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing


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


def _fit_and_predict(model_name: str, train_y: np.ndarray, horizon: int) -> tuple[np.ndarray, float]:
    """Fit an explainable time-series model and return (point_forecast, residual_std)."""
    if model_name == "Seasonal Naive (7d)":
        forecast = np.resize(train_y[-7:], horizon).astype(float)
        in_sample_err = train_y[7:] - train_y[:-7]
        resid_std = float(np.std(in_sample_err, ddof=1)) if len(in_sample_err) > 1 else float(np.std(train_y))
        return forecast, resid_std

    if model_name == "Simple Exponential Smoothing":
        fit = SimpleExpSmoothing(train_y, initialization_method="estimated").fit(optimized=True)
        forecast = np.asarray(fit.forecast(horizon), dtype=float)
        resid_std = float(np.std(fit.resid, ddof=1))
        return forecast, resid_std

    if model_name == "Holt Damped Trend":
        fit = Holt(train_y, damped_trend=True, initialization_method="estimated").fit(optimized=True)
        forecast = np.asarray(fit.forecast(horizon), dtype=float)
        resid_std = float(np.std(fit.resid, ddof=1))
        return forecast, resid_std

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
        return forecast, resid_std

    raise ValueError(f"Unknown model_name: {model_name}")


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
            pred_y, _ = _fit_and_predict(name, train_y, horizon=len(test_y))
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
) -> dict[str, Any]:
    """Select the best rolling-CV model and generate a 28-day forecast with uncertainty & economics."""
    root = resolve_project_root()
    oe = pd.read_parquet(root / "data" / "processed" / "orders_economics.parquet")
    sn = pd.read_parquet(root / "data" / "processed" / "store_night_economics.parquet")

    daily_df = build_daily_night_series(oe)
    y = daily_df["night_orders"].to_numpy(dtype=float)

    cv_table = evaluate_rolling_cv(y)
    best_model = str(cv_table.iloc[0]["model"])

    point_fc, resid_std = _fit_and_predict(best_model, y, horizon=horizon_days)
    # Expanding 95% interval for level-based models: z * sigma * sqrt(h)
    steps = np.arange(1, horizon_days + 1, dtype=float)
    margin_95 = 1.95996 * resid_std * np.sqrt(steps)

    fc_dates = pd.date_range("2026-11-23", periods=horizon_days, freq="D")
    forecast_df = pd.DataFrame({
        "order_date": fc_dates.strftime("%Y-%m-%d"),
        "forecast_week": ((np.arange(horizon_days) // 7) + 9).astype(int),  # Post-launch weeks 9-12
        "forecast_orders": np.round(point_fc, 1),
        "lower_95": np.round(np.maximum(0.0, point_fc - margin_95), 1),
        "upper_95": np.round(point_fc + margin_95, 1),
        "model": best_model,
    })

    # Expected contribution under constant observed unit economics
    post_night = oe[oe["is_post_launch"] & oe["is_night"] & oe["night_enabled"]]
    avg_pre_fixed = float(post_night["contribution_before_store_cost"].mean())
    daily_fixed_cost = float(sn["fixed_store_cost"].sum()) / len(daily_df)  # 16 * 2300 = 36,800 / day
    breakeven_daily_orders = daily_fixed_cost / avg_pre_fixed

    forecast_df["expected_pre_fixed_contrib"] = (forecast_df["forecast_orders"] * avg_pre_fixed).round(2)
    forecast_df["daily_fixed_store_cost"] = round(daily_fixed_cost, 2)
    forecast_df["expected_net_contrib"] = (
        forecast_df["expected_pre_fixed_contrib"] - forecast_df["daily_fixed_store_cost"]
    ).round(2)
    forecast_df["breakeven_daily_orders"] = round(breakeven_daily_orders, 1)

    weekly_fc = (
        forecast_df.groupby("forecast_week", as_index=False)
        .agg(
            forecast_orders=("forecast_orders", "sum"),
            lower_95=("lower_95", "sum"),
            upper_95=("upper_95", "sum"),
            expected_net_contrib=("expected_net_contrib", "sum"),
        )
    )

    if save_outputs:
        proc_dir = root / "data" / "processed"
        proc_dir.mkdir(parents=True, exist_ok=True)
        daily_df.to_parquet(proc_dir / "night_demand_history.parquet", index=False)
        cv_table.to_parquet(proc_dir / "forecast_model_comparison.parquet", index=False)
        forecast_df.to_parquet(proc_dir / "night_demand_forecast_28d.parquet", index=False)

    return {
        "history": daily_df,
        "model_comparison": cv_table,
        "selected_model": best_model,
        "forecast_daily": forecast_df,
        "forecast_weekly": weekly_fc,
        "avg_pre_fixed_per_order": round(avg_pre_fixed, 2),
        "daily_fixed_store_cost": round(daily_fixed_cost, 2),
        "breakeven_daily_orders": round(breakeven_daily_orders, 1),
    }
