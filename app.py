"""Zippto Night Owl — Delivery Economics & Growth Intelligence Streamlit Application."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.dashboard_pages import (
    render_customer_behaviour,
    render_data_quality_sql,
    render_demand_forecast,
    render_executive_overview,
    render_experiment_lab,
    render_unit_economics,
)
from src.dashboard_utils import apply_order_filters, load_dashboard_data
from src.ui.chatbot import render_ask_night_owl
from src.ui.components import NAV_PAGES, render_horizontal_filters, render_top_nav
from src.ui.landing import render_landing_page
from src.ui.theme import inject_global_css

_FAVICON_PATH = Path(__file__).resolve().parent / "assets" / "night_owl.png"

st.set_page_config(
    page_title="Zippto Night Owl | Delivery Economics",
    page_icon=str(_FAVICON_PATH) if _FAVICON_PATH.exists() else ":material/dark_mode:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Single authoritative page & theme resolution (Default: Landing, dark)
valid_pages = {"Landing"} | {item["key"] for item in NAV_PAGES}
qp_theme = st.query_params.get("theme", None)
if qp_theme in ("dark", "light"):
    st.session_state["theme"] = qp_theme
elif "theme" not in st.session_state:
    st.session_state["theme"] = "dark"

qp_page = st.query_params.get("page", None)
if qp_page in valid_pages:
    st.session_state["active_page"] = qp_page
elif "active_page" not in st.session_state or st.session_state["active_page"] not in valid_pages:
    st.session_state["active_page"] = "Landing"

theme_name = st.session_state["theme"]
active_page = st.session_state["active_page"]

# Inject centralised Dark/Light theme CSS
inject_global_css(theme_name)

# Landing Page (no dashboard nav pills, no filters, no data loading required)
if active_page == "Landing":
    render_landing_page(theme_name=theme_name)
    st.stop()

# Top horizontal pill navigation + theme toggle (callbacks mutate state BEFORE render)
render_top_nav(active_page, theme_name)

data = load_dashboard_data()
orders_econ = data["orders_econ"]
store_night_econ = data["store_night_econ"]

# Show compact horizontal filters ONLY on filterable pages (Overview, Economics)
is_filterable = any(item["key"] == active_page and item["filterable"] for item in NAV_PAGES)
if is_filterable:
    filters = render_horizontal_filters(orders_econ, theme_name)
    filtered_df, filtered_sn, can_allocate_fixed = apply_order_filters(orders_econ, store_night_econ, filters)
else:
    filters = {
        "launch_scope": "Post-launch (Weeks 9–16)",
        "cities": [],
        "time_period": "All",
        "rider_bands": [],
        "weeks": [],
        "experiment_groups": [],
        "stores": [],
    }
    filtered_df, filtered_sn, can_allocate_fixed = orders_econ, store_night_econ, True

# Route to selected dashboard page
if active_page == "Overview":
    render_executive_overview(filtered_df, filtered_sn, can_allocate_fixed, data, filters, theme_name=theme_name)
elif active_page == "Economics":
    render_unit_economics(filtered_df, filtered_sn, can_allocate_fixed, data, theme_name=theme_name)
elif active_page == "Experiment":
    render_experiment_lab(data, theme_name=theme_name)
elif active_page == "Customers":
    render_customer_behaviour(data, theme_name=theme_name)
elif active_page == "Forecast":
    render_demand_forecast(data, theme_name=theme_name)
elif active_page == "Data":
    render_data_quality_sql(data, theme_name=theme_name)

# Floating Ask Night Owl AI Assistant (dashboard pages only)
render_ask_night_owl(data, filters if is_filterable else None, theme_name=theme_name)
