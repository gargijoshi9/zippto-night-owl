"""Reusable UI components and horizontal navigation for Zippto Night Owl."""

from __future__ import annotations

from typing import Any, Sequence

import plotly.graph_objects as go
import streamlit as st

from src.ui.theme import get_theme


# Primary navigation items (clean labels, internal route keys, and filterability)
NAV_PAGES: list[dict[str, Any]] = [
    {"key": "Overview", "label": "Overview", "filterable": True},
    {"key": "Economics", "label": "Economics", "filterable": True},
    {"key": "Experiment", "label": "Experiment", "filterable": False},
    {"key": "Customers", "label": "Customers", "filterable": False},
    {"key": "Forecast", "label": "Forecast", "filterable": False},
    {"key": "Data", "label": "Data", "filterable": False},
]

# Architectural registry reserved for future additions (not rendered until implemented)
RESERVED_FUTURE_ROUTES: tuple[str, ...] = ("Landing", "Report", "Ask AI")


def _owl_logo_svg(theme_name: str) -> str:
    """Minimal geometric Night Owl crescent-eye mark."""
    t = get_theme(theme_name)
    return (
        f'<svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="32" height="32" rx="9" fill="{t["elevated"]}" stroke="{t["border"]}" stroke-width="1.2"/>'
        f'<path d="M9 11C11 9.2 13.5 9 16 11.2C18.5 9 21 9.2 23 11C23.5 16.8 20.5 22.5 16 24.5C11.5 22.5 8.5 16.8 9 11Z" '
        f'stroke="{t["primary"]}" stroke-width="1.8" stroke-linejoin="round"/>'
        f'<circle cx="13" cy="15" r="1.7" fill="{t["secondary"]}"/>'
        f'<circle cx="19" cy="15" r="1.7" fill="{t["secondary"]}"/>'
        f'</svg>'
    )


def render_top_nav(active_page: str, theme_name: str) -> tuple[str, str]:
    """Render top horizontal pill navigation with brand mark and sun/moon theme toggle."""
    t = get_theme(theme_name)
    col_brand, col_nav, col_toggle = st.columns([2.1, 6.2, 1.3], vertical_alignment="center")

    with col_brand:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;">'
            f'{_owl_logo_svg(theme_name)}'
            f'<div>'
            f'<div style="font-weight:700;font-size:1.0rem;line-height:1.15;color:{t["text"]};">Zippto Night Owl</div>'
            f'<div style="font-size:0.72rem;color:{t["text_muted"]};line-height:1.1;">Delivery Economics</div>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    with col_nav:
        nav_cols = st.columns(len(NAV_PAGES))
        selected_page = active_page
        for idx, item in enumerate(NAV_PAGES):
            is_active = item["key"] == active_page
            btn_type = "primary" if is_active else "secondary"
            if nav_cols[idx].button(
                item["label"],
                key=f"nav_{item['key']}",
                type=btn_type,
                use_container_width=True,
            ):
                selected_page = item["key"]
                st.session_state["active_page"] = selected_page
                st.query_params["page"] = selected_page

    with col_toggle:
        next_theme = "light" if theme_name == "dark" else "dark"
        toggle_label = "Light" if theme_name == "dark" else "Dark"
        toggle_icon = ":material/light_mode:" if theme_name == "dark" else ":material/dark_mode:"
        if st.button(
            toggle_label,
            icon=toggle_icon,
            key="theme_toggle_btn",
            use_container_width=True,
            help=f"Switch to {next_theme.title()} theme",
        ):
            st.session_state["theme"] = next_theme
            st.query_params["theme"] = next_theme
            st.rerun()

    return selected_page, st.session_state.get("theme", theme_name)


def render_horizontal_filters(orders_econ: Any, theme_name: str) -> dict[str, Any]:
    """Render compact horizontal filter controls and return the active filter state."""
    t = get_theme(theme_name)
    if "f_scope" not in st.session_state:
        st.session_state["f_scope"] = "Post-launch (Weeks 9–16)"
    if "f_period" not in st.session_state:
        st.session_state["f_period"] = "All"
    if "f_cities" not in st.session_state:
        st.session_state["f_cities"] = []
    if "f_weeks" not in st.session_state:
        st.session_state["f_weeks"] = []
    if "f_stores" not in st.session_state:
        st.session_state["f_stores"] = []
    if "f_exp" not in st.session_state:
        st.session_state["f_exp"] = []
    if "f_bands" not in st.session_state:
        st.session_state["f_bands"] = []

    def _reset() -> None:
        st.session_state["f_scope"] = "Post-launch (Weeks 9–16)"
        st.session_state["f_period"] = "All"
        st.session_state["f_cities"] = []
        st.session_state["f_weeks"] = []
        st.session_state["f_stores"] = []
        st.session_state["f_exp"] = []
        st.session_state["f_bands"] = []

    c1, c2, c3, c4, c5, c6 = st.columns([2.2, 1.4, 2.2, 2.0, 1.3, 0.9], vertical_alignment="bottom")
    launch_scope = c1.selectbox(
        "Period Scope",
        ["Post-launch (Weeks 9–16)", "All 16 Weeks", "Pre-launch (Weeks 1–8)"],
        key="f_scope",
    )
    time_period = c2.selectbox("Time Period", ["All", "Night", "Day"], key="f_period")
    cities = c3.multiselect(
        "City",
        sorted(orders_econ["city"].unique().tolist()),
        placeholder="All cities",
        key="f_cities",
    )
    weeks = c4.multiselect(
        "Post-Launch Week",
        list(range(1, 9)),
        placeholder="All 8 weeks",
        key="f_weeks",
    )
    with c5:
        with st.popover("More Filters", use_container_width=True):
            store_opts = sorted(
                orders_econ.loc[orders_econ["city"].isin(cities), "store_id"].unique().tolist()
                if cities
                else orders_econ["store_id"].unique().tolist()
            )
            stores = st.multiselect("Store", store_opts, key="f_stores")
            exp_groups = st.multiselect("Experiment Group", ["free_delivery", "control"], key="f_exp")
            rider_bands = st.multiselect("Rider Cost Band", ["Night", "Shoulder", "Day"], key="f_bands")
    c6.button("Reset", on_click=_reset, use_container_width=True)

    filters = {
        "launch_scope": launch_scope,
        "cities": cities,
        "time_period": time_period,
        "rider_bands": rider_bands,
        "weeks": weeks,
        "experiment_groups": exp_groups,
        "stores": stores,
    }

    # Compact active filter tags
    active_tags = [f"Scope: {launch_scope}"]
    if time_period != "All":
        active_tags.append(f"Period: {time_period}")
    if cities:
        active_tags.append(f"City: {', '.join(cities)}")
    if weeks:
        active_tags.append(f"Weeks: {', '.join(map(str, weeks))}")
    if stores:
        active_tags.append(f"Stores: {', '.join(stores)}")
    if exp_groups:
        active_tags.append(f"Group: {', '.join(exp_groups)}")
    if rider_bands:
        active_tags.append(f"Rider Band: {', '.join(rider_bands)}")

    st.markdown(
        f'<div style="font-size:0.78rem;color:{t["text_muted"]};margin:2px 0 10px 2px;">'
        f'Active Filters: {" &nbsp;•&nbsp; ".join(active_tags)}</div>',
        unsafe_allow_html=True,
    )
    return filters


def render_page_header(title: str, subtitle: str = "", badge: str = "", theme_name: str = "dark") -> None:
    """Consistent compact page title block."""
    t = get_theme(theme_name)
    badge_html = (
        f'<span style="background:{t["elevated"]};border:1px solid {t["border"]};color:{t["primary"]};'
        f'padding:3px 10px;border-radius:999px;font-size:0.75rem;font-weight:600;">{badge}</span>'
        if badge
        else ""
    )
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
        f'<div><h2 style="margin:0;font-size:1.75rem;font-weight:700;color:{t["text"]};">{title}</h2>'
        + (f'<p style="margin:2px 0 0 0;font-size:0.88rem;color:{t["text_muted"]};">{subtitle}</p>' if subtitle else "")
        + f'</div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str = "", theme_name: str = "dark") -> None:
    t = get_theme(theme_name)
    st.markdown(f'<h4 style="margin:14px 0 4px 0;font-size:1.05rem;font-weight:600;color:{t["text"]};">{title}</h4>', unsafe_allow_html=True)
    if caption:
        st.caption(caption)


def render_status_badge(label: str, tone: str = "neutral", theme_name: str = "dark") -> str:
    """Return HTML pill badge for positive, negative, or neutral states."""
    t = get_theme(theme_name)
    color_map = {"positive": t["positive"], "negative": t["negative"], "neutral": t["primary"]}
    c = color_map.get(tone, t["text_muted"])
    return (
        f'<span style="display:inline-block;padding:2px 10px;border-radius:999px;'
        f'border:1px solid {c};color:{c};font-size:0.75rem;font-weight:600;">{label}</span>'
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    sparkline: Sequence[float] | None = None,
    tone: str = "neutral",
    theme_name: str = "dark",
) -> None:
    """Render a reusable KPI card with optional real-data sparkline."""
    t = get_theme(theme_name)
    tone_color = {"positive": t["positive"], "negative": t["negative"], "neutral": t["primary"]}.get(tone, t["primary"])
    with st.container(border=True):
        st.markdown(
            f'<div style="font-size:0.80rem;color:{t["text_muted"]};font-weight:500;">{label}</div>'
            f'<div class="z-kpi-value" style="font-size:1.65rem;font-weight:700;color:{t["text"]};line-height:1.25;margin:4px 0;">{value}</div>'
            + (f'<div style="font-size:0.76rem;color:{tone_color};font-weight:500;">{subtitle}</div>' if subtitle else ""),
            unsafe_allow_html=True,
        )
        if sparkline is not None and len(sparkline) > 1:
            fig = go.Figure(
                go.Scatter(
                    y=list(sparkline),
                    mode="lines",
                    line=dict(color=tone_color, width=2),
                    fill="tozeroy",
                    fillcolor=t["interval_fill"],
                    hoverinfo="skip",
                )
            )
            fig.update_layout(
                height=44,
                margin=dict(l=0, r=0, t=4, b=0),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
            )
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_insight_panel(title: str, items: Sequence[str], theme_name: str = "dark") -> None:
    t = get_theme(theme_name)
    with st.container(border=True):
        st.markdown(f'<div style="font-weight:600;font-size:0.95rem;color:{t["text"]};margin-bottom:6px;">{title}</div>', unsafe_allow_html=True)
        for item in items:
            st.markdown(f"- {item}")


def render_recommendation_card(title: str, body: str, tone: str = "neutral", theme_name: str = "dark") -> None:
    t = get_theme(theme_name)
    accent = {"positive": t["positive"], "negative": t["negative"], "neutral": t["primary"]}.get(tone, t["primary"])
    st.markdown(
        f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-left:4px solid {accent};'
        f'border-radius:14px;padding:14px 16px;margin:8px 0 14px 0;">'
        f'<div style="font-weight:600;font-size:0.92rem;color:{t["text"]};margin-bottom:4px;">{title}</div>'
        f'<div style="font-size:0.86rem;color:{t["text_muted"]};line-height:1.45;">{body}</div></div>',
        unsafe_allow_html=True,
    )


def render_guided_next_page(next_page_key: str, label: str, description: str) -> None:
    """Architectural helper for guided next-page navigation in future iterations."""
    if st.button(f"{label} →", key=f"next_{next_page_key}", help=description):
        st.session_state["active_page"] = next_page_key
        st.query_params["page"] = next_page_key
        st.rerun()
