"""Zippto Night Owl — Delivery Economics & Growth Intelligence Streamlit Application."""

from __future__ import annotations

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


st.set_page_config(
    page_title="Zippto Night Owl | Delivery Economics",
    page_icon=":material/dark_mode:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal, clean CSS for deep midnight navy sidebar & crisp white metric cards
st.markdown(
    """
    <style>
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] .stSelectbox label,
        [data-testid="stSidebar"] .stMultiSelect label,
        [data-testid="stSidebar"] .stRadio label {
            color: #CBD5E1 !important;
            font-size: 0.85rem;
        }
        [data-testid="stSidebar"] div[data-baseweb="select"] * {
            color: #0F172A !important;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 12px 14px;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

data = load_dashboard_data()
orders_econ = data["orders_econ"]
store_night_econ = data["store_night_econ"]

# Sidebar branding & navigation
with st.sidebar:
    st.markdown("## Zippto Night Owl")
    st.caption("Delivery Economics & Growth Intelligence")
    st.divider()

    page = st.radio(
        "Navigation",
        options=[
            "Executive Overview",
            "Unit Economics",
            "Experiment Lab",
            "Customer Behaviour",
            "Demand Forecast",
            "Data Quality & SQL",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**Global Filters**")

    def _reset_filters() -> None:
        st.session_state["f_scope"] = "Post-launch (Weeks 9–16)"
        st.session_state["f_cities"] = []
        st.session_state["f_period"] = "All"
        st.session_state["f_bands"] = []
        st.session_state["f_weeks"] = []
        st.session_state["f_exp"] = []
        st.session_state["f_stores"] = []

    st.button("Reset Filters", on_click=_reset_filters, use_container_width=True)

    launch_scope = st.selectbox(
        "Period Scope",
        ["Post-launch (Weeks 9–16)", "All 16 Weeks", "Pre-launch (Weeks 1–8)"],
        key="f_scope",
    )
    cities = st.multiselect("City", sorted(orders_econ["city"].unique().tolist()), key="f_cities")
    time_period = st.selectbox("Time Period", ["All", "Night", "Day"], key="f_period")
    rider_bands = st.multiselect("Rider Cost Band", ["Night", "Shoulder", "Day"], key="f_bands")
    weeks = st.multiselect("Post-Launch Week", list(range(1, 9)), key="f_weeks")
    exp_groups = st.multiselect("Experiment Group", ["free_delivery", "control"], key="f_exp")
    store_options = sorted(
        orders_econ.loc[orders_econ["city"].isin(cities), "store_id"].unique().tolist()
        if cities
        else orders_econ["store_id"].unique().tolist()
    )
    stores = st.multiselect("Store", store_options, key="f_stores")

filters = {
    "launch_scope": launch_scope,
    "cities": cities,
    "time_period": time_period,
    "rider_bands": rider_bands,
    "weeks": weeks,
    "experiment_groups": exp_groups,
    "stores": stores,
}

# Active filter badge bar
active_tags = [f"Scope: {launch_scope}"]
if cities:
    active_tags.append(f"Cities: {', '.join(cities)}")
if time_period != "All":
    active_tags.append(f"Period: {time_period}")
if rider_bands:
    active_tags.append(f"Rider Band: {', '.join(rider_bands)}")
if weeks:
    active_tags.append(f"Weeks: {', '.join(map(str, weeks))}")
if exp_groups:
    active_tags.append(f"Group: {', '.join(exp_groups)}")
if stores:
    active_tags.append(f"Stores: {', '.join(stores)}")

st.caption("Active Filters: " + " | ".join(active_tags))

filtered_df, filtered_sn, can_allocate_fixed = apply_order_filters(orders_econ, store_night_econ, filters)

# Route to selected page
if page == "Executive Overview":
    render_executive_overview(filtered_df, filtered_sn, can_allocate_fixed, data, filters)
elif page == "Unit Economics":
    render_unit_economics(filtered_df, filtered_sn, can_allocate_fixed, data)
elif page == "Experiment Lab":
    render_experiment_lab(data)
elif page == "Customer Behaviour":
    render_customer_behaviour(data)
elif page == "Demand Forecast":
    render_demand_forecast(data)
elif page == "Data Quality & SQL":
    render_data_quality_sql(data)
