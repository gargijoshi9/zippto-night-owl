"""Targeted tests for Store Strategy, Break-Even Sensitivity Heatmap, and Ask Night Owl."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.ask_night_owl import SUGGESTED_QUESTIONS, answer_question, generate_assistant_response
from src.dashboard_utils import load_dashboard_data
from src.economics_enhancements import (
    STRATEGY_ORDER,
    build_breakeven_heatmap_data,
    build_store_strategy_table,
)


@pytest.fixture(scope="module")
def full_data() -> dict:
    return load_dashboard_data()


def test_unfiltered_baselines_preserved(full_data: dict) -> None:
    oe = full_data["orders_econ"]
    sn = full_data["store_night_econ"]
    exp_sum = full_data["experiment_summary"]

    post_night = oe[oe["is_post_launch"] & oe["is_night"]]
    total_fixed = float(sn["fixed_store_cost"].sum())
    total_contrib = float(post_night["contribution_before_store_cost"].sum()) - total_fixed
    cpo = total_contrib / len(post_night)
    ord_lift = float(
        exp_sum.loc[exp_sum["metric"] == "Night orders per assigned user", "rel_lift_pct"].iloc[0]
    )

    assert len(oe) == 316_981
    assert len(post_night) == 29_343
    assert math.isclose(total_fixed, 2_060_800.0, abs_tol=0.01)
    assert math.isclose(total_contrib, -631_513.43, abs_tol=0.05)
    assert math.isclose(cpo, -21.52, abs_tol=0.01)
    assert math.isclose(ord_lift, 14.85, abs_tol=0.01)


def test_store_strategy_reconciles_and_covers_all_stores(full_data: dict) -> None:
    sn = full_data["store_night_econ"]
    cost_per_night = float(full_data["cost_sheet"]["night_store_cost_per_store_per_night_inr"])
    strat = build_store_strategy_table(sn, fixed_cost_per_store_night=cost_per_night)

    assert len(strat) == 16
    assert int(strat["operating_nights"].sum()) == 896
    assert math.isclose(
        float(strat["total_contribution"].sum()),
        float(sn["final_contribution"].sum()),
        abs_tol=0.01,
    )
    assert set(strat["recommendation"].unique()).issubset(set(STRATEGY_ORDER))
    # Never auto-recommend permanent closure
    for txt in strat["explanation"]:
        assert "permanently close" not in txt.lower()


def test_store_strategy_edge_cases_zero_order_and_non_positive_vc() -> None:
    synth = pd.DataFrame([
        # Store 1: Maintain (profitable)
        {"store_id": "S_PROF", "city": "Bengaluru", "night_order_count": 50, "contribution_before_store_cost": 3000.0, "fixed_store_cost": 2300.0, "final_contribution": 700.0},
        # Store 2: Optimise (loss <= 10% growth needed: avg 45, VC=50, BE=ceil(2300/50)=46 -> +2.2%)
        {"store_id": "S_OPT", "city": "Bengaluru", "night_order_count": 45, "contribution_before_store_cost": 2250.0, "fixed_store_cost": 2300.0, "final_contribution": -50.0},
        # Store 3: Restructure (10-30% growth needed: avg 40, VC=50, BE=46 -> +15%)
        {"store_id": "S_REST", "city": "Mumbai", "night_order_count": 40, "contribution_before_store_cost": 2000.0, "fixed_store_cost": 2300.0, "final_contribution": -300.0},
        # Store 4: Zero orders
        {"store_id": "S_ZERO", "city": "Gurugram", "night_order_count": 0, "contribution_before_store_cost": 0.0, "fixed_store_cost": 2300.0, "final_contribution": -2300.0},
        # Store 5: Non-positive VC
        {"store_id": "S_NEGVC", "city": "Hyderabad", "night_order_count": 20, "contribution_before_store_cost": -200.0, "fixed_store_cost": 2300.0, "final_contribution": -2500.0},
    ])
    strat = build_store_strategy_table(synth, fixed_cost_per_store_night=2300.0).set_index("store_id")

    assert strat.loc["S_PROF", "recommendation"] == "Maintain"
    assert strat.loc["S_OPT", "recommendation"] == "Optimise"
    assert strat.loc["S_REST", "recommendation"] == "Restructure"
    assert strat.loc["S_ZERO", "recommendation"] == "Review Operations"
    assert pd.isna(strat.loc["S_ZERO", "breakeven_orders_per_night"])
    assert strat.loc["S_NEGVC", "recommendation"] == "Review Operations"
    assert pd.isna(strat.loc["S_NEGVC", "breakeven_orders_per_night"])


def test_heatmap_baseline_matches_unit_economics(full_data: dict) -> None:
    oe = full_data["orders_econ"]
    sn = full_data["store_night_econ"]
    base_orders = oe[oe["is_post_launch"] & oe["is_night"] & oe["night_enabled"]]
    fixed_total = float(sn["fixed_store_cost"].sum())

    hm = build_breakeven_heatmap_data(base_orders, fixed_total)
    assert hm["z_contrib"].shape == (6, 15)
    assert hm["fee_steps"] == [0, 5, 10, 15, 20, 25]
    assert hm["demand_changes"][0] == -20 and hm["demand_changes"][-1] == 50

    d0 = hm["demand_changes"].index(0)
    f0 = hm["fee_steps"].index(0)
    expected_contrib = float(base_orders["contribution_before_store_cost"].sum()) - fixed_total
    assert math.isclose(hm["z_contrib"][f0, d0], expected_contrib, abs_tol=0.01)
    assert math.isclose(hm["z_orders"][f0, d0], len(base_orders), abs_tol=1e-6)
    assert hm["min_extra_fee_breakeven"] is not None and hm["min_extra_fee_breakeven"] > 0
    assert hm["min_demand_growth_breakeven_pct"] is not None and hm["min_demand_growth_breakeven_pct"] > 0


def test_heatmap_handles_non_positive_vc_and_empty_orders() -> None:
    neg_df = pd.DataFrame({"contribution_before_store_cost": [-10.0, -20.0]})
    hm_neg = build_breakeven_heatmap_data(neg_df, total_fixed_cost=1000.0)
    assert hm_neg["min_demand_growth_breakeven_pct"] is None

    empty_df = pd.DataFrame({"contribution_before_store_cost": pd.Series([], dtype=float)})
    hm_empty = build_breakeven_heatmap_data(empty_df, total_fixed_cost=1000.0)
    assert hm_empty["baseline_orders"] == 0
    assert hm_empty["min_extra_fee_breakeven"] is None


def test_ask_night_owl_deterministic_fallback_and_accuracy(
    full_data: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("src.ask_night_owl.get_openrouter_config", lambda: (None, "openai/gpt-4o-mini"))

    for sq in SUGGESTED_QUESTIONS:
        res = generate_assistant_response(sq, full_data=full_data, active_filters=None)
        assert res["supported"] is True
        assert res["used_llm"] is False
        assert res["fallback_reason"] == "missing_api_key"
        assert res["answer_md"].strip() != ""
        assert res["calculation"].strip() != ""

    # Official question Q1
    q1 = answer_question("What is Q1?", full_data=full_data)
    assert q1["supported"] is True and q1["intent"] == "official_q1"

    # Active filter scope respected for city profitability
    city_filtered = answer_question(
        "Which city loses the most money per night order?",
        full_data=full_data,
        active_filters={"launch_scope": "Post-launch (Weeks 9–16)", "time_period": "Night", "cities": ["Hyderabad"]},
    )
    assert "Active filter scope" in city_filtered["scope_note"]
    assert "Hyderabad" in city_filtered["answer_md"]

    # Unsupported question gracefully declined
    unsup = answer_question("What is the weather in Tokyo tomorrow?", full_data=full_data)
    assert unsup["supported"] is False
    assert unsup["intent"] == "unsupported"


def test_ask_night_owl_synonyms_typos_clarification_and_latex(full_data: dict) -> None:
    from src.ask_night_owl import _clean_formatting

    nl_cases = [
        ("what are total night sales?", "sales_gmv", "1.39 Cr"),
        ("how much rev did we make at night", "sales_gmv", "1.39 Cr"),
        ("total sals in night", "sales_gmv", "1.39 Cr"),
        ("which cty is burning cash fastest?", "city_profitability", "Hyderabad"),
        ("wrost city for night delivery", "city_profitability", "Hyderabad"),
        ("how are sales in blr?", "city_detail", "Bengaluru"),
        ("mubai night profit", "city_detail", "Mumbai"),
        ("gurgaon orders and loss", "city_detail", "Gurugram"),
        ("hydrabad gmv", "city_detail", "Hyderabad"),
        ("how is shyd 00 performing?", "store_detail", "SHYD00"),
        ("compare wk 1 and wk 8", "week_detail", "Week 8"),
        ("brekeven orders needed per day", "breakeven", "756"),
        ("forcast for next month", "forecast", "506"),
        ("how many duplicats were removed?", "data_quality", "3,702"),
        ("are we making proft overall?", "executive_recommendation", "21.52"),
        ("how is it going?", "clarify", "Which part"),
        ("tell me more", "clarify", "Which part"),
    ]
    for q, exp_intent, exp_sub in nl_cases:
        res = answer_question(q, full_data=full_data)
        assert res["intent"] == exp_intent, f"{q!r} -> {res['intent']} != {exp_intent}"
        assert exp_sub.lower() in res["answer_md"].lower(), f"{q!r} missing {exp_sub!r}"

    # Multi-turn follow-up keeps city context
    hist = [
        {"role": "user", "content": "how is Bengaluru doing?"},
        {"role": "assistant", "content": "In Bengaluru...", "intent": "city_detail"},
    ]
    fu = answer_question("what about its stores?", full_data=full_data, chat_history=hist)
    assert fu["intent"] == "store_strategy" and "Bengaluru" in fu["scope_note"]

    # LaTeX sanitizer strips delimiters and commands into clean Unicode
    cleaned = _clean_formatting(r"Formula: \[\text{BE} = \frac{2300}{48.71} \approx 48 \times 1\] and $x \le 10\%$")
    assert "\\" not in cleaned and "$" not in cleaned and "×" in cleaned and "≈" in cleaned and "≤" in cleaned
