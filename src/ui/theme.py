"""Centralised Dark/Light theme configuration, CSS injection, and Plotly styling."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st


THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "name": "dark",
        "bg": "#0B0D14",
        "surface": "#151823",
        "elevated": "#1D2130",
        "border": "#292E40",
        "text": "#F5F6FA",
        "text_muted": "#A2A9BE",
        "primary": "#B9A1FF",
        "secondary": "#62D9EF",
        "positive": "#65DFB2",
        "negative": "#FF858F",
        "highlight": "#F6D878",
        "muted_slate": "#64748B",
        "active_pill_bg": "#F5F6FA",
        "active_pill_text": "#0B0D14",
        "grid": "#23283A",
        "bar_bg": "rgba(185, 161, 255, 0.24)",
        "interval_fill": "rgba(185, 161, 255, 0.14)",
    },
    "light": {
        "name": "light",
        "bg": "#F5F6FA",
        "surface": "#FFFFFF",
        "elevated": "#F0EEFA",
        "border": "#E4E6EF",
        "text": "#171A2B",
        "text_muted": "#626A80",
        "primary": "#7254D8",
        "secondary": "#087FA5",
        "positive": "#087F5B",
        "negative": "#CE4052",
        "highlight": "#B77916",
        "muted_slate": "#64748B",
        "active_pill_bg": "#171A2B",
        "active_pill_text": "#FFFFFF",
        "grid": "#E4E6EF",
        "bar_bg": "rgba(114, 84, 216, 0.20)",
        "interval_fill": "rgba(114, 84, 216, 0.12)",
    },
}


def get_theme(theme_name: str = "dark") -> dict[str, str]:
    """Return the active theme dictionary (defaults to dark)."""
    return THEMES.get(theme_name, THEMES["dark"])


def get_semantic_colors(theme_name: str = "dark") -> dict[str, str]:
    """Semantic colour tokens for Night, Day, Contribution, Break-even, and Reference."""
    t = get_theme(theme_name)
    return {
        "night": t["primary"],
        "day": t["secondary"],
        "positive": t["positive"],
        "negative": t["negative"],
        "breakeven": t["highlight"],
        "muted": t["muted_slate"],
        "bar_bg": t["bar_bg"],
        "interval_fill": t["interval_fill"],
    }


def apply_chart_theme(
    fig: go.Figure,
    height: int = 380,
    theme_name: str = "dark",
) -> go.Figure:
    """Apply consistent Dark/Light theme styling to Plotly figures."""
    t = get_theme(theme_name)
    fig.update_layout(
        template="plotly_dark" if theme_name == "dark" else "plotly_white",
        height=height,
        margin=dict(l=14, r=14, t=48, b=16),
        font=dict(
            family="'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif",
            size=12,
            color=t["text"],
        ),
        title_font=dict(size=15, color=t["text"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            gridcolor=t["grid"],
            zerolinecolor=t["border"],
            tickfont=dict(color=t["text_muted"]),
            title_font=dict(color=t["text_muted"]),
        ),
        yaxis=dict(
            gridcolor=t["grid"],
            zerolinecolor=t["border"],
            tickfont=dict(color=t["text_muted"]),
            title_font=dict(color=t["text_muted"]),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=t["text_muted"], size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=t["elevated"],
            bordercolor=t["border"],
            font=dict(color=t["text"], size=12),
        ),
    )
    return fig


def inject_global_css(theme_name: str = "dark") -> None:
    """Inject scoped global CSS for Dark/Light themes, typography, pill nav, and controls."""
    t = get_theme(theme_name)
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {{
            --z-bg: {t["bg"]};
            --z-surface: {t["surface"]};
            --z-elevated: {t["elevated"]};
            --z-border: {t["border"]};
            --z-text: {t["text"]};
            --z-muted: {t["text_muted"]};
            --z-primary: {t["primary"]};
            --z-secondary: {t["secondary"]};
            --z-positive: {t["positive"]};
            --z-negative: {t["negative"]};
            --z-highlight: {t["highlight"]};
            --z-pill-bg: {t["active_pill_bg"]};
            --z-pill-text: {t["active_pill_text"]};
        }}

        /* Hide default Streamlit chrome & permanent sidebar */
        #MainMenu, footer, header[data-testid="stHeader"] {{
            visibility: hidden;
            height: 0;
        }}
        section[data-testid="stSidebar"], div[data-testid="collapsedControl"] {{
            display: none !important;
        }}

        /* Base app canvas & typography */
        html, body, .stApp, [data-testid="stAppViewContainer"] {{
            background-color: var(--z-bg) !important;
            color: var(--z-text) !important;
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}

        .block-container {{
            max-width: 1400px;
            padding-top: 1.1rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }}

        h1, h2, h3, h4, p, span, label, div {{
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        h1, h2, h3, h4 {{
            color: var(--z-text) !important;
            letter-spacing: -0.02em;
        }}

        /* Tabular numbers for financial KPIs */
        [data-testid="stMetricValue"], .z-kpi-value, td {{
            font-variant-numeric: tabular-nums;
        }}

        /* Metric cards & bordered containers */
        [data-testid="stMetric"] {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 18px !important;
            padding: 16px 18px !important;
        }}
        [data-testid="stMetricLabel"] p {{
            color: var(--z-muted) !important;
            font-size: 0.80rem !important;
            font-weight: 500 !important;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--z-text) !important;
            font-size: 1.65rem !important;
            font-weight: 700 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 18px !important;
        }}

        /* Buttons & Navigation Pills */
        .stButton > button, .stDownloadButton > button {{
            background-color: var(--z-surface) !important;
            color: var(--z-text) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 999px !important;
            font-weight: 500 !important;
            font-size: 0.86rem !important;
            padding: 0.42rem 0.95rem !important;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            background-color: var(--z-elevated) !important;
            border-color: var(--z-primary) !important;
            color: var(--z-text) !important;
        }}
        .stButton > button[kind="primary"] {{
            background-color: var(--z-pill-bg) !important;
            color: var(--z-pill-text) !important;
            border-color: var(--z-pill-bg) !important;
            font-weight: 600 !important;
        }}
        .stButton > button[kind="primary"] p {{
            color: var(--z-pill-text) !important;
        }}

        /* Inputs, Selectboxes, Multiselects & Popovers */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        [data-testid="stPopover"] > div > button {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 12px !important;
            color: var(--z-text) !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input,
        .stSelectbox label p,
        .stMultiSelect label p,
        .stSlider label p {{
            color: var(--z-text) !important;
        }}
        div[data-baseweb="tag"] {{
            background-color: var(--z-elevated) !important;
            border: 1px solid var(--z-border) !important;
            color: var(--z-text) !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="popover"], ul[role="listbox"], ul[role="listbox"] li {{
            background-color: var(--z-elevated) !important;
            color: var(--z-text) !important;
        }}
        ul[role="listbox"] li:hover {{
            background-color: var(--z-surface) !important;
        }}

        /* Tabs, Expanders & Alerts */
        button[data-baseweb="tab"] {{
            color: var(--z-muted) !important;
            font-weight: 500 !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--z-primary) !important;
            border-bottom-color: var(--z-primary) !important;
        }}
        [data-testid="stExpander"] {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 14px !important;
        }}
        [data-testid="stExpander"] summary p {{
            color: var(--z-text) !important;
        }}
        [data-testid="stAlert"] {{
            background-color: var(--z-elevated) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 14px !important;
            color: var(--z-text) !important;
        }}
        [data-testid="stAlert"] p {{
            color: var(--z-text) !important;
        }}

        /* Responsive adjustments */
        @media (max-width: 900px) {{
            .block-container {{
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
