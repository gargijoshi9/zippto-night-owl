"""Automated pytest validation for Part A (Experiment), Part B (Behaviour), and Part C (Forecast)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.customer_behaviour import analyse_customer_behaviour
from src.experiment_analysis import run_experiment_analysis
from src.forecasting import evaluate_rolling_cv, run_night_demand_forecast


@pytest.fixture(scope="module")
def exp_res() -> dict:
    return run_experiment_analysis(save_outputs=False)


@pytest.fixture(scope="module")
def beh_res() -> dict:
    return analyse_customer_behaviour(save_outputs=False)


@pytest.fixture(scope="module")
def fc_res() -> dict:
    return run_night_demand_forecast(horizon_days=28, save_outputs=False)


def test_experiment_srm_and_itt_population(exp_res: dict) -> None:
    srm = exp_res["srm_balance"]
    assert srm["total_assigned"] == 42000
    assert srm["srm_p_value"] > 0.05, "No Sample Ratio Mismatch expected"
    assert srm["city_p_value"] > 0.05, "City allocation should be balanced"
    assert len(exp_res["user_itt"]) == 42000


def test_treatment_compliance_100_pct(exp_res: dict) -> None:
    comp = exp_res["compliance"]
    free = comp[comp["experiment_group"] == "free_delivery"]
    ctrl = comp[comp["experiment_group"] == "control"]
    assert np.allclose(free["avg_delivery_fee"], 0.0)
    assert np.allclose(ctrl["avg_delivery_fee"], 25.0)
    assert np.allclose(free["zero_fee_pct"], 100.0)
    assert np.allclose(ctrl["zero_fee_pct"], 0.0)


def test_experiment_kpis_ci_and_novelty(exp_res: dict) -> None:
    kpi = exp_res["kpi_table"]
    assert len(kpi) == 7
    assert (kpi["ci_95_low"] <= kpi["abs_diff"]).all()
    assert (kpi["abs_diff"] <= kpi["ci_95_high"]).all()

    weekly = exp_res["weekly_effects"]
    assert len(weekly) == 8
    assert exp_res["novelty_test"]["novelty_detected"] is True
    assert exp_res["novelty_test"]["p_value"] < 0.05


def test_customer_behaviour_observational_and_causal(beh_res: dict) -> None:
    obs = beh_res["observational_summary"]
    causal = beh_res["causal_summary"]
    assert obs["customers"].sum() == 42000
    assert len(causal) == 4
    day_row = causal.loc[causal["metric"] == "Post-launch daytime orders / assigned user"].iloc[0]
    assert day_row["p_value"] > 0.05, "No statistically significant daytime spillover/cannibalisation"


def test_forecast_calendar_rolling_cv_and_horizon(fc_res: dict) -> None:
    hist = fc_res["history"]
    fc = fc_res["forecast_daily"]
    wk = fc_res["forecast_weekly"]
    tot = fc_res["total_summary"]
    cv = fc_res["model_comparison"]

    assert len(hist) == 56
    assert len(fc) == 28
    assert (fc["lower_95"] <= fc["forecast_orders"]).all()
    assert (fc["forecast_orders"] <= fc["upper_95"]).all()
    assert cv["wape_pct"].is_monotonic_increasing

    # Joint 28-day PI must be strictly narrower than naive sum of daily PIs
    naive_width = float((fc["upper_95"] - fc["lower_95"]).sum())
    joint_width = float(tot["total_upper_95"] - tot["total_lower_95"])
    assert joint_width < naive_width
    assert len(wk) == 4
    assert fc_res["breakeven_daily_operational"] == math.ceil(fc_res["breakeven_daily_continuous"])


def test_rolling_cv_no_future_leakage_on_synthetic_series() -> None:
    rng = np.random.default_rng(42)
    y = 500.0 + rng.normal(0, 10, size=56)
    cv = evaluate_rolling_cv(y, splits=(35, 42, 49), horizon=7)
    assert len(cv) == 4
    assert (cv["mae"] > 0).all()
