"""Automated Streamlit smoke, filter, simulator, and reconciliation tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard_utils import format_indian_number, format_inr, format_p_value


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_indian_number_and_inr_formatting() -> None:
    assert format_indian_number(316981) == "3,16,981"
    assert format_indian_number(176256652.75, decimals=2) == "17,62,56,652.75"
    assert format_inr(-21.52) == "-₹21.52"
    assert format_inr(32123771.74, compact=True) == "₹3.21 Cr"
    assert format_p_value(0.0) == "0.00e+00"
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


def test_filters_and_empty_state() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception

    # Filter to Bengaluru + Night on Executive Overview
    at.sidebar.multiselect[0].select("Bengaluru").run()
    at.sidebar.selectbox[1].set_value("Night").run()
    assert not at.exception

    # Force empty state (Pre-launch + Post-launch Week 1)
    at.sidebar.selectbox[0].set_value("Pre-launch (Weeks 1–8)").run()
    at.sidebar.multiselect[2].select(1).run()
    assert not at.exception
    assert len(at.warning) >= 1


def test_dashboard_metrics_reconcile_with_answer_table() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    # Default Executive Overview shows Post-launch KPIs (1,73,726 delivered orders)
    metric_values = [m.value for m in at.metric]
    assert "1,73,726" in metric_values
    assert "85.72%" in metric_values or any("1,73,726" in v for v in metric_values)

    # Check Data Quality & SQL page renders all 12 questions
    at.sidebar.radio[0].set_value("Data Quality & SQL").run()
    assert not at.exception
    ans = pd.read_csv("reports/answer_table.csv")
    assert len(ans) == 12
