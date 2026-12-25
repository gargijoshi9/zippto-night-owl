"""Reusable UI components and horizontal navigation for Zippto Night Owl."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.ui.theme import get_theme


NAV_PAGES: list[dict[str, Any]] = [
    {"key": "Overview", "label": "Overview", "filterable": True},
    {"key": "Economics", "label": "Economics", "filterable": True},
    {"key": "Experiment", "label": "Experiment", "filterable": False},
    {"key": "Customers", "label": "Customers", "filterable": False},
    {"key": "Forecast", "label": "Forecast", "filterable": False},
    {"key": "Data", "label": "Data", "filterable": False},
]

RESERVED_FUTURE_ROUTES: tuple[str, ...] = ("Landing", "Report", "Ask AI")


def _owl_logo_svg(theme_name: str) -> str:
    """Minimal geometric Night Owl crescent-eye mark."""
    t = get_theme(theme_name)
    return (
        f'<svg width="26" height="26" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="32" height="32" rx="9" fill="{t["elevated"]}" stroke="{t["border"]}" stroke-width="1.2"/>'
        f'<path d="M9 11C11 9.2 13.5 9 16 11.2C18.5 9 21 9.2 23 11C23.5 16.8 20.5 22.5 16 24.5C11.5 22.5 8.5 16.8 9 11Z" '
        f'stroke="{t["primary"]}" stroke-width="1.8" stroke-linejoin="round"/>'
        f'<circle cx="13" cy="15" r="1.7" fill="{t["secondary"]}"/>'
        f'<circle cx="19" cy="15" r="1.7" fill="{t["secondary"]}"/>'
        f'</svg>'
    )


_OWL_ASSET_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "night_owl.png"


@lru_cache(maxsize=1)
def _load_owl_logo_data_uri() -> str:
    """Return cached base64 PNG data URI for assets/night_owl.png."""
    if not _OWL_ASSET_PATH.exists():
        return ""
    b64 = base64.b64encode(_OWL_ASSET_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _owl_logo_img(size: int = 46) -> str:
    """Render the shared owl PNG mascot logo at the requested pixel height."""
    uri = _load_owl_logo_data_uri()
    if not uri:
        return _owl_logo_svg("dark")
    return (
        f'<img src="{uri}" alt="Zippto Night Owl logo" '
        f'style="height:{size}px;width:auto;max-width:{size + 18}px;object-fit:contain;display:block;flex-shrink:0;" />'
    )


def _navigate_to(page_key: str) -> None:
    """Authoritative navigation callback executed BEFORE app rerenders."""
    st.session_state["active_page"] = page_key
    st.query_params["page"] = page_key


def _toggle_theme(next_theme: str) -> None:
    """Authoritative theme callback executed BEFORE app rerenders."""
    st.session_state["theme"] = next_theme
    st.query_params["theme"] = next_theme


def render_top_nav(active_page: str, theme_name: str) -> None:
    """Render compact horizontal pill navigation with brand mark and circular sun/moon toggle."""
    t = get_theme(theme_name)
    col_brand, col_nav, col_toggle = st.columns([2.2, 6.4, 0.7], vertical_alignment="center")

    with col_brand:
        st.markdown(
            f'<a class="z-brand-link" href="?page=Landing&theme={theme_name}" target="_self">'
            f'<span style="flex-shrink:0;display:inline-flex;align-items:center;">{_owl_logo_img(46)}</span>'
            f'<span style="display:inline-flex;flex-direction:column;justify-content:center;line-height:1.15;white-space:nowrap;">'
            f'<span style="font-weight:700;font-size:1.18rem;letter-spacing:-0.02em;color:{t["text"]};">Zippto Night Owl</span>'
            f'<span style="font-size:0.78rem;color:{t["text_muted"]};margin-top:1px;">Delivery Economics</span>'
            f'</span></a>',
            unsafe_allow_html=True,
        )

    with col_nav:
        nav_cols = st.columns(len(NAV_PAGES))
        for idx, item in enumerate(NAV_PAGES):
            is_active = item["key"] == active_page
            btn_type = "primary" if is_active else "secondary"
            nav_cols[idx].button(
                item["label"],
                key=f"nav_{item['key']}",
                type=btn_type,
                on_click=_navigate_to,
                args=(item["key"],),
                use_container_width=True,
            )

    with col_toggle:
        next_theme = "light" if theme_name == "dark" else "dark"
        toggle_icon = ":material/light_mode:" if theme_name == "dark" else ":material/dark_mode:"
        st.button(
            "",
            icon=toggle_icon,
            key="theme_toggle_btn",
            on_click=_toggle_theme,
            args=(next_theme,),
            use_container_width=True,
            help=f"Switch to {next_theme.title()} theme",
        )


def render_horizontal_filters(orders_econ: Any, theme_name: str) -> dict[str, Any]:
    """Render compact horizontal filter controls defaulting visibly to Night."""
    if "f_scope" not in st.session_state:
        st.session_state["f_scope"] = "Post-launch (Weeks 9–16)"
    if "f_period" not in st.session_state:
        st.session_state["f_period"] = "Night"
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
        st.session_state["f_period"] = "Night"
        st.session_state["f_cities"] = []
        st.session_state["f_weeks"] = []
        st.session_state["f_stores"] = []
        st.session_state["f_exp"] = []
        st.session_state["f_bands"] = []

    c1, c2, c3, c4, c5 = st.columns([1.4, 2.2, 2.0, 1.3, 0.9], vertical_alignment="bottom")
    time_period = c1.selectbox("Time Period", ["Night", "Day", "All"], key="f_period")
    cities = c2.multiselect(
        "City",
        sorted(orders_econ["city"].unique().tolist()),
        placeholder="All cities",
        key="f_cities",
    )
    weeks = c3.multiselect(
        "Week",
        list(range(1, 9)),
        placeholder="All 8 weeks",
        key="f_weeks",
    )
    with c4:
        with st.popover("More Filters", use_container_width=True):
            launch_scope = st.selectbox(
                "Period Scope",
                ["Post-launch (Weeks 9–16)", "All 16 Weeks", "Pre-launch (Weeks 1–8)"],
                key="f_scope",
            )
            store_opts = sorted(
                orders_econ.loc[orders_econ["city"].isin(cities), "store_id"].unique().tolist()
                if cities
                else orders_econ["store_id"].unique().tolist()
            )
            stores = st.multiselect("Store", store_opts, key="f_stores")
            exp_groups = st.multiselect("Experiment Group", ["free_delivery", "control"], key="f_exp")
            rider_bands = st.multiselect("Rider Cost Band", ["Night", "Shoulder", "Day"], key="f_bands")
    c5.button("Reset", key="f_reset_btn", on_click=_reset, use_container_width=True)

    return {
        "launch_scope": st.session_state["f_scope"],
        "cities": cities,
        "time_period": time_period,
        "rider_bands": rider_bands,
        "weeks": weeks,
        "experiment_groups": exp_groups,
        "stores": stores,
    }


def render_page_header(title: str, subtitle: str = "", badge: str = "", theme_name: str = "dark") -> None:
    t = get_theme(theme_name)
    badge_html = (
        f'<span style="background:{t["elevated"]};border:1px solid {t["border"]};color:{t["primary"]};'
        f'padding:3px 10px;border-radius:999px;font-size:0.75rem;font-weight:600;">{badge}</span>'
        if badge
        else ""
    )
    st.markdown(
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin:4px 0 8px 0;">'
        f'<div><h2 style="margin:0;font-size:1.75rem;font-weight:700;color:{t["text"]};">{title}</h2>'
        + (f'<div style="margin-top:2px;font-size:0.84rem;color:{t["text_muted"]};">{subtitle}</div>' if subtitle else "")
        + f'</div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


def render_section_header(title: str, caption: str = "", theme_name: str = "dark") -> None:
    t = get_theme(theme_name)
    st.markdown(
        f'<div style="margin:6px 0 6px 0;font-size:0.98rem;font-weight:600;color:{t["text"]};">{title}</div>'
        + (f'<div style="font-size:0.78rem;color:{t["text_muted"]};margin-bottom:6px;">{caption}</div>' if caption else ""),
        unsafe_allow_html=True,
    )


def render_status_badge(label: str, tone: str = "neutral", theme_name: str = "dark") -> str:
    t = get_theme(theme_name)
    color_map = {"positive": t["positive"], "negative": t["negative"], "neutral": t["primary"]}
    c = color_map.get(tone, t["text_muted"])
    return (
        f'<span style="display:inline-block;padding:2px 9px;border-radius:999px;'
        f'border:1px solid {c};color:{c};font-size:0.73rem;font-weight:600;">{label}</span>'
    )


def _sparkline_svg(values: Sequence[float], stroke_color: str, fill_color: str) -> str:
    """Render a crisp 34px-tall inline SVG sparkline from real data."""
    vals = [float(v) for v in values]
    w, h = 140.0, 34.0
    pad_y = 4.0
    vmin, vmax = min(vals), max(vals)
    span = (vmax - vmin) if vmax != vmin else 1.0
    pts = []
    for i, v in enumerate(vals):
        x = (i / (len(vals) - 1)) * w
        y = h - pad_y - ((v - vmin) / span) * (h - 2 * pad_y)
        pts.append(f"{x:.1f},{y:.1f}")
    line_pts = " ".join(pts)
    area_pts = f"0,{h:.1f} {line_pts} {w:.1f},{h:.1f}"
    return (
        f'<svg viewBox="0 0 {w:.0f} {h:.0f}" preserveAspectRatio="none" '
        f'style="width:100%;height:34px;display:block;">'
        f'<polygon points="{area_pts}" fill="{fill_color}" />'
        f'<polyline points="{line_pts}" fill="none" stroke="{stroke_color}" '
        f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />'
        f'</svg>'
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    sparkline: Sequence[float] | None = None,
    progress_pct: float | None = None,
    tone: str = "neutral",
    theme_name: str = "dark",
) -> None:
    """Render a uniform-height Bento KPI card with inline SVG sparkline or progress bar."""
    t = get_theme(theme_name)
    tone_color = {"positive": t["positive"], "negative": t["negative"], "neutral": t["primary"]}.get(tone, t["primary"])

    bottom_html = '<div style="height:34px;"></div>'
    if sparkline is not None and len(sparkline) >= 2:
        bottom_html = f'<div style="height:34px;margin-top:8px;">{_sparkline_svg(sparkline, tone_color, t["interval_fill"])}</div>'
    elif progress_pct is not None:
        clamped = max(0.0, min(100.0, float(progress_pct)))
        bottom_html = (
            f'<div style="height:34px;margin-top:8px;display:flex;align-items:center;">'
            f'<div style="width:100%;height:6px;border-radius:999px;background:{t["elevated"]};overflow:hidden;">'
            f'<div style="width:{clamped:.1f}%;height:100%;background:{tone_color};border-radius:999px;"></div>'
            f'</div></div>'
        )

    st.markdown(
        f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:18px;'
        f'padding:16px 18px;min-height:132px;display:flex;flex-direction:column;justify-content:space-between;">'
        f'<div>'
        f'<div style="font-size:0.78rem;color:{t["text_muted"]};font-weight:500;white-space:nowrap;">{label}</div>'
        f'<div class="z-kpi-value" style="font-size:1.52rem;font-weight:700;color:{t["text"]};line-height:1.25;margin:4px 0 2px 0;">{value}</div>'
        + (f'<div style="font-size:0.74rem;color:{tone_color};font-weight:500;">{subtitle}</div>' if subtitle else "")
        + f'</div>{bottom_html}</div>',
        unsafe_allow_html=True,
    )


def render_styled_table(df: pd.DataFrame, html_cols: Sequence[str] = ()) -> None:
    """Render a theme-aware HTML table (avoids Glide-Data-Grid dark canvas in Light mode)."""
    headers = "".join(f"<th>{col}</th>" for col in df.columns)
    rows_html = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            cells.append(f"<td>{val}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")
    st.markdown(
        f'<div class="z-table-wrap"><table class="z-table">'
        f'<thead><tr>{headers}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>',
        unsafe_allow_html=True,
    )


def render_guided_next_page(next_page_key: str, label: str, description: str, theme_name: str = "dark") -> None:
    t = get_theme(theme_name)
    c1, c2 = st.columns([5, 2], vertical_alignment="center")
    with c1:
        st.markdown(
            f'<div style="font-size:0.84rem;color:{t["text_muted"]};">{description}</div>',
            unsafe_allow_html=True,
        )
    with c2:
        if st.button(f"{label} →", key=f"next_{next_page_key}", use_container_width=True):
            st.session_state["active_page"] = next_page_key
            st.query_params["page"] = next_page_key
            st.rerun()
