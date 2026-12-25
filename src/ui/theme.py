"""Centralised Dark/Light theme configuration, CSS injection, and Plotly styling.

Streamlit 1.69+ uses React Aria (`[data-rac]`) instead of BaseWeb for selectboxes,
multiselects, dropdown menus, and tabs. `.streamlit/config.toml` keeps `base="light"`
for clean native light portals; this module dynamically styles EVERY control for both
Dark and Light modes from the single active `theme_name`.
"""

from __future__ import annotations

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
        "neg_tint": "rgba(255, 133, 143, 0.10)",
        "pos_tint": "rgba(101, 223, 178, 0.10)",
        "code_bg": "#1D2130",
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
        "neg_tint": "rgba(206, 64, 82, 0.08)",
        "pos_tint": "rgba(8, 127, 91, 0.08)",
        "code_bg": "#F0EEFA",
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
    height: int = 360,
    theme_name: str = "dark",
) -> go.Figure:
    """Apply consistent Dark/Light theme styling to Plotly figures."""
    t = get_theme(theme_name)
    fig.update_layout(
        template="plotly_dark" if theme_name == "dark" else "plotly_white",
        height=height,
        margin=dict(l=12, r=12, t=36, b=14),
        font=dict(
            family="'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif",
            size=12,
            color=t["text"],
        ),
        title_font=dict(size=15, color=t["text"]),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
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
    fig.update_xaxes(
        gridcolor=t["grid"],
        zerolinecolor=t["border"],
        tickfont=dict(color=t["text_muted"], size=11),
        title=dict(font=dict(color=t["text_muted"], size=11)),
    )
    fig.update_yaxes(
        gridcolor=t["grid"],
        zerolinecolor=t["border"],
        tickfont=dict(color=t["text_muted"], size=11),
        title=dict(font=dict(color=t["text_muted"], size=11)),
    )
    return fig


def inject_global_css(theme_name: str = "dark") -> None:
    """Inject clean, exact CSS targeting Streamlit 1.69 React Aria & native DOM elements."""
    t = get_theme(theme_name)
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {{
            color-scheme: {theme_name};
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
            --z-code-bg: {t["code_bg"]};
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
        html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: var(--z-bg) !important;
            color: var(--z-text) !important;
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}

        .block-container {{
            max-width: 1400px;
            padding-top: 0.75rem !important;
            padding-bottom: 2.25rem !important;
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

        /* Brand link: logo + wordmark on one horizontal row, no blue hyperlink styling */
        a.z-brand-link,
        a.z-brand-link:link,
        a.z-brand-link:visited,
        a.z-brand-link:hover,
        a.z-brand-link:active {{
            display: inline-flex !important;
            flex-direction: row !important;
            align-items: center !important;
            gap: 10px !important;
            text-decoration: none !important;
            color: var(--z-text) !important;
            white-space: nowrap !important;
            cursor: pointer !important;
        }}

        /* Vertically centre the shared navbar row (brand + nav pills + theme toggle) */
        div[data-testid="stHorizontalBlock"]:has(.z-brand-link) {{
            align-items: center !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(.z-brand-link) > div[data-testid="stColumn"] {{
            align-self: center !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(.z-brand-link) > div[data-testid="stColumn"] > div,
        div[data-testid="stHorizontalBlock"]:has(.z-brand-link) > div[data-testid="stColumn"] > div > div[data-testid="stVerticalBlock"] {{
            height: auto !important;
            justify-content: center !important;
        }}
        div[data-testid="stHorizontalBlock"]:has(.z-brand-link) [data-testid="stMarkdownContainer"] p {{
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1 !important;
            display: flex !important;
            align-items: center !important;
        }}
        div[data-testid="stMarkdown"]:has(.z-brand-link),
        div[data-testid="stMarkdownContainer"]:has(.z-brand-link) {{
            margin: 0 !important;
            padding: 0 !important;
            height: 46px !important;
            min-height: 46px !important;
            display: flex !important;
            align-items: center !important;
        }}

        [data-testid="stMetricValue"], .z-kpi-value, td, th {{
            font-variant-numeric: tabular-nums;
        }}

        /* Equal-height Bento panels */
        div[data-testid="stHorizontalBlock"] {{
            align-items: stretch !important;
        }}
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div,
        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] > div > div[data-testid="stVerticalBlock"] {{
            height: 100% !important;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 18px !important;
            padding: 2px !important;
            height: 100% !important;
        }}

        /* Buttons & Navigation Pills */
        button[data-testid="stBaseButton-secondary"],
        a[data-testid="stBaseLinkButton-secondary"],
        .stButton > button,
        .stDownloadButton > button {{
            background-color: var(--z-surface) !important;
            color: var(--z-text) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 999px !important;
            font-weight: 500 !important;
            font-size: 0.84rem !important;
            padding: 0.36rem 0.85rem !important;
            min-height: 36px !important;
            text-decoration: none !important;
        }}
        button[data-testid="stBaseButton-secondary"] p,
        button[data-testid="stBaseButton-secondary"] span,
        button[data-testid="stBaseButton-secondary"] svg,
        a[data-testid="stBaseLinkButton-secondary"] p,
        a[data-testid="stBaseLinkButton-secondary"] span,
        .stButton > button span {{
            color: var(--z-text) !important;
            fill: var(--z-text) !important;
        }}
        button[data-testid="stBaseButton-secondary"]:hover,
        a[data-testid="stBaseLinkButton-secondary"]:hover,
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            background-color: var(--z-elevated) !important;
            border-color: var(--z-primary) !important;
            color: var(--z-text) !important;
        }}
        button[data-testid="stBaseButton-primary"],
        .stButton > button[kind="primary"] {{
            background-color: var(--z-pill-bg) !important;
            color: var(--z-pill-text) !important;
            border: 1px solid var(--z-pill-bg) !important;
            border-radius: 999px !important;
            font-weight: 600 !important;
            font-size: 0.84rem !important;
            min-height: 36px !important;
        }}
        button[data-testid="stBaseButton-primary"] p,
        button[data-testid="stBaseButton-primary"] span {{
            color: var(--z-pill-text) !important;
        }}

        /* =====================================================================
           STREAMLIT 1.69 REACT ARIA SELECTBOX, MULTISELECT & POPOVER FIX
           ===================================================================== */
        div[data-testid="stHorizontalBlock"]:has([data-testid="stSelectbox"]):has([data-testid="stMultiSelect"]) {{
            align-items: flex-end !important;
        }}
        .react-aria-ComboBox [role="group"],
        [data-testid="stSelectbox"] [data-rac][role="group"],
        [data-testid="stMultiSelect"] [data-rac][role="group"] {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 12px !important;
            color: var(--z-text) !important;
            min-height: 40px !important;
            height: 40px !important;
            padding: 0 10px 0 12px !important;
            box-shadow: none !important;
            display: flex !important;
            align-items: center !important;
        }}
        [data-testid="stMultiSelect"] [data-rac][role="group"] {{
            height: auto !important;
        }}
        .react-aria-ComboBox [role="group"]:hover,
        .react-aria-ComboBox [role="group"]:focus-within {{
            border-color: var(--z-primary) !important;
        }}
        [data-testid="stMultiSelect"] [data-testid="stMultiSelectTagsContainer"] {{
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
            background: transparent !important;
            background-color: transparent !important;
            padding: 0 !important;
            margin: 0 !important;
            min-height: 38px !important;
            display: flex !important;
            align-items: center !important;
        }}
        .react-aria-ComboBox input[role="combobox"],
        [data-testid="stSelectbox"] input,
        [data-testid="stSelectbox"] input:focus,
        [data-testid="stMultiSelect"] input,
        [data-testid="stMultiSelect"] input:hover,
        [data-testid="stMultiSelect"] input:focus,
        [data-testid="stMultiSelect"] input:focus-visible {{
            color: var(--z-text) !important;
            caret-color: var(--z-text) !important;
            background: transparent !important;
            background-color: transparent !important;
            border: none !important;
            outline: none !important;
            box-shadow: none !important;
            padding: 0 !important;
            margin: 0 !important;
        }}
        .react-aria-ComboBox input::placeholder {{
            color: var(--z-muted) !important;
            opacity: 1 !important;
        }}
        .react-aria-ComboBox button {{
            color: var(--z-text) !important;
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0 !important;
            display: inline-flex !important;
            align-items: center !important;
        }}
        .react-aria-ComboBox svg {{
            color: var(--z-text) !important;
            background: transparent !important;
        }}
        /* Selected multiselect chips */
        [data-testid="stMultiSelectTagsContainer"] [data-rac] {{
            background-color: var(--z-elevated) !important;
            border: 1px solid var(--z-border) !important;
            color: var(--z-text) !important;
            border-radius: 8px !important;
        }}
        [data-testid="stMultiSelectTagsContainer"] [data-rac] * {{
            color: var(--z-text) !important;
            fill: var(--z-text) !important;
        }}

        /* Opened React Aria dropdown listbox & More Filters popover */
        div[role="listbox"][data-rac],
        .react-aria-Popover,
        [data-testid="stPopoverBody"],
        [data-testid="stPopoverBody"] > div {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 12px !important;
            color: var(--z-text) !important;
        }}
        div[role="option"][data-rac] {{
            background-color: var(--z-surface) !important;
            color: var(--z-text) !important;
        }}
        div[role="option"][data-rac]:hover,
        div[role="option"][data-rac][data-focused="true"],
        div[role="option"][data-rac][aria-selected="true"] {{
            background-color: var(--z-elevated) !important;
            color: var(--z-text) !important;
        }}
        [data-testid="stPopover"] > div > button,
        .st-key-f_reset_btn button {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 12px !important;
            color: var(--z-text) !important;
            min-height: 40px !important;
            height: 40px !important;
            padding: 0 14px !important;
            box-shadow: none !important;
        }}
        .st-key-f_reset_btn button:hover {{
            background-color: var(--z-elevated) !important;
            border-color: var(--z-primary) !important;
            color: var(--z-text) !important;
        }}
        [data-testid="stPopover"] > div > button p,
        [data-testid="stPopover"] > div > button svg {{
            color: var(--z-text) !important;
            fill: var(--z-text) !important;
        }}

        /* =====================================================================
           SEGMENTED CONTROLS (stSegmentedControl & stButtonGroup)
           ===================================================================== */
        [data-testid="stSegmentedControl"] button,
        [data-testid="stButtonGroup"] button {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            color: var(--z-text) !important;
        }}
        [data-testid="stSegmentedControl"] button p,
        [data-testid="stSegmentedControl"] button span,
        [data-testid="stButtonGroup"] button p,
        [data-testid="stButtonGroup"] button span {{
            color: var(--z-text) !important;
        }}
        [data-testid="stSegmentedControl"] button[aria-pressed="true"],
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"],
        [data-testid="stButtonGroup"] button[aria-pressed="true"],
        [data-testid="stButtonGroup"] button[aria-checked="true"],
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {{
            background-color: var(--z-elevated) !important;
            border-color: var(--z-primary) !important;
            color: var(--z-primary) !important;
        }}
        [data-testid="stSegmentedControl"] button[aria-pressed="true"] p,
        [data-testid="stSegmentedControl"] button[aria-checked="true"] p,
        [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] p,
        [data-testid="stButtonGroup"] button[aria-pressed="true"] p,
        [data-testid="stButtonGroup"] button[aria-checked="true"] p,
        [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] p {{
            color: var(--z-primary) !important;
        }}

        /* =====================================================================
           STREAMLIT 1.69 REACT ARIA TABS (div[role="tab"][data-rac])
           ===================================================================== */
        [data-testid="stTabs"] [role="tab"],
        [data-testid="stTabs"] [role="tab"] div,
        [data-testid="stTabs"] [role="tab"] p,
        [data-testid="stTabs"] [role="tab"] span {{
            color: var(--z-muted) !important;
            background-color: transparent !important;
            font-weight: 500 !important;
        }}
        [data-testid="stTabs"] [role="tab"]:hover p {{
            color: var(--z-text) !important;
        }}
        [data-testid="stTabs"] [role="tab"][aria-selected="true"],
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] p,
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] span {{
            color: var(--z-primary) !important;
            font-weight: 600 !important;
        }}
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] > div:last-child {{
            background-color: var(--z-primary) !important;
        }}

        /* Widget Labels & Sliders */
        [data-testid="stWidgetLabel"] p,
        .stSlider label p,
        [data-testid="stSliderTickBarMin"],
        [data-testid="stSliderTickBarMax"],
        [data-testid="stSliderThumbValue"] {{
            color: var(--z-text) !important;
            font-size: 0.78rem !important;
            font-weight: 500 !important;
        }}

        /* Expanders (collapsed, expanded, hover, arrow icon) */
        [data-testid="stExpander"],
        [data-testid="stExpander"] details {{
            background-color: var(--z-surface) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 14px !important;
        }}
        [data-testid="stExpander"] details summary,
        [data-testid="stExpander"] details summary:hover {{
            background-color: var(--z-surface) !important;
            color: var(--z-text) !important;
            border-radius: 14px !important;
        }}
        [data-testid="stExpander"] details[open] summary {{
            background-color: var(--z-elevated) !important;
            border-bottom-left-radius: 0 !important;
            border-bottom-right-radius: 0 !important;
        }}
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary svg {{
            color: var(--z-text) !important;
            fill: var(--z-text) !important;
        }}
        [data-testid="stExpanderDetails"] {{
            background-color: var(--z-surface) !important;
            color: var(--z-text) !important;
        }}

        /* Inline code & SQL code blocks */
        code {{
            background-color: var(--z-code-bg) !important;
            color: var(--z-text) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 6px !important;
            padding: 1px 6px !important;
        }}
        pre, [data-testid="stCodeBlock"] pre {{
            background-color: var(--z-code-bg) !important;
            color: var(--z-text) !important;
            border: 1px solid var(--z-border) !important;
            border-radius: 12px !important;
        }}
        pre code {{
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
        }}

        /* Captions */
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{
            color: var(--z-muted) !important;
        }}

        /* Styled HTML business table */
        .z-table-wrap {{
            width: 100%;
            overflow-x: auto;
            border: 1px solid var(--z-border);
            border-radius: 14px;
            background: var(--z-surface);
        }}
        .z-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
        }}
        .z-table th {{
            text-align: left;
            padding: 10px 12px;
            color: var(--z-muted);
            font-weight: 600;
            font-size: 0.76rem;
            border-bottom: 1px solid var(--z-border);
            background: var(--z-elevated);
            white-space: nowrap;
        }}
        .z-table td {{
            padding: 9px 12px;
            color: var(--z-text);
            border-bottom: 1px solid var(--z-border);
            white-space: nowrap;
        }}
        .z-table tr:last-child td {{
            border-bottom: none;
        }}
        .z-table tr:hover td {{
            background: var(--z-elevated);
        }}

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
