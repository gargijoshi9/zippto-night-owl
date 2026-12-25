"""Automated Streamlit smoke, filter, simulator, and reconciliation tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard_utils import (
    format_indian_number,
    format_inr,
    format_p_value,
    run_interactive_simulation,
)


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_indian_number_and_inr_formatting() -> None:
    assert format_indian_number(316981) == "3,16,981"
    assert format_indian_number(176256652.75, decimals=2) == "17,62,56,652.75"
    assert format_inr(-21.52) == "-₹21.52"
    assert format_inr(32123771.74, compact=True) == "₹3.21 Cr"
    assert format_inr(-631513.43, compact=True) == "-₹6.32 L"
    assert format_p_value(0.0) == "< 0.001"
    assert format_p_value(0.0, is_deterministic=True) == "Deterministic (no variance)"
    assert format_p_value(1.66e-10) == "1.66e-10"
    assert format_p_value(0.0005) == "< 0.001"
    assert format_p_value(0.3773) == "0.3773"


def test_all_6_pages_render_without_exceptions() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    pages = [
        "Executive Overview",
        "Unit Economics",
        "Experiment Lab",
        "Customer Behaviour",
        "Demand Forecast",
        "Data Quality & SQL",
    ]
    for page in pages:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page: {page}"


def test_executive_overview_defaults_to_night_and_switches_to_day() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Default Executive Overview MUST show Post-launch Night KPIs, not combined
    default_values = [m.value for m in at.metric]
    assert "29,343" in default_values
    assert "₹1.39 Cr" in default_values
    assert "₹475.08" in default_values
    assert "-₹21.52" in default_values
    assert "85.72%" in default_values
    assert "80.31%" in default_values
    assert "₹77.13" not in default_values

    # Switching Time Period to Day updates KPIs dynamically to Day metrics
    at.sidebar.selectbox[1].set_value("Day").run()
    assert not at.exception
    day_values = [m.value for m in at.metric]
    assert "1,44,383" in day_values
    assert "₹575.30" in day_values
    assert "₹97.17" in day_values


def test_filters_and_empty_state() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Filter to Bengaluru + Night
    at.sidebar.multiselect[0].select("Bengaluru").run()
    at.sidebar.selectbox[1].set_value("Night").run()
    assert not at.exception
    ben_values = [m.value for m in at.metric]
    assert "10,070" in ben_values
    assert "-₹1.77" in ben_values

    # Force empty state (Pre-launch + Post-launch Week 1)
    at.sidebar.selectbox[0].set_value("Pre-launch (Weeks 1–8)").run()
    at.sidebar.multiselect[2].select(1).run()
    assert not at.exception
    assert len(at.warning) >= 1


def test_simulator_scenario_and_breakeven_rounding() -> None:
    oe = pd.read_parquet("data/processed/orders_economics.parquet")
    sn = pd.read_parquet("data/processed/store_night_economics.parquet")
    base_night = oe[oe["is_post_launch"] & oe["is_night"] & oe["night_enabled"]]
    total_fixed = float(sn["fixed_store_cost"].sum())

    # Check 25% demand + 10% rider reduction scenario
    sim = run_interactive_simulation(base_night, total_fixed, 25, 10, 0, 0)
    assert np.isclose(sim["sim_contrib"], -61455.04, atol=1.0)
    assert isinstance(sim["remaining_order_gap"], int)
    assert sim["remaining_order_gap"] > 0


def test_raw_vs_sequential_cleaning_counts_and_sql_consistency() -> None:
    audit = pd.read_csv("data/processed/cleaning_audit.csv").set_index("step_number")
    assert int(audit.loc[1, "rows_before"]) == 340249
    assert int(audit.loc[2, "rows_removed"]) == 1133
    assert int(audit.loc[3, "rows_affected"]) == 102281
    assert int(audit.loc[4, "rows_affected"]) == 102044
    assert int(audit.loc[5, "rows_removed"]) == 2569
    assert int(audit.loc[6, "rows_removed"]) == 900
    assert int(audit.loc[10, "rows_after"]) == 316981

    ans = pd.read_csv("reports/answer_table.csv")
    assert len(ans) == 12
    assert "congestion" not in ans.loc[ans["question_number"] == 5, "short_interpretation"].iloc[0].lower()
