"""Dedicated executive case-study Landing Page for Zippto Night Owl."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from src.ui.components import _navigate_to, _owl_logo_img, _toggle_theme
from src.ui.theme import get_theme


_OWL_ASSET_PATH = Path(__file__).resolve().parent.parent.parent / "assets" / "night_owl.png"


def _load_owl_data_uri() -> str:
    """Return base64 PNG data URI for assets/night_owl.png if present."""
    if not _OWL_ASSET_PATH.exists():
        return ""
    b64 = base64.b64encode(_OWL_ASSET_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _midnight_visual_svg(theme_name: str) -> str:
    """Atmospheric midnight visual (moon, stars, gradient, horizon) with centred owl mascot."""
    owl_uri = _load_owl_data_uri()
    owl_layer = (
        f'<image href="{owl_uri}" x="57.5" y="34" width="345" height="232" '
        f'preserveAspectRatio="xMidYMid meet" />'
        if owl_uri
        else ""
    )
    if theme_name == "dark":
        sky_top, sky_bot = "#111526", "#1B1E36"
        glow_a, glow_b = "rgba(185,161,255,0.22)", "rgba(98,217,239,0.12)"
        pill_stroke = "rgba(185,161,255,0.28)"
        moon_fill = "#F5F6FA"
        moon_shadow = "#16192C"
        star_fill = "#B9A1FF"
        star_soft = "#62D9EF"
        horizon_a, horizon_b = "#151823", "#0D101B"
        border_col = "#292E40"
    else:
        sky_top, sky_bot = "#EEEAFE", "#DDE8F8"
        glow_a, glow_b = "rgba(114,84,216,0.18)", "rgba(8,127,165,0.12)"
        pill_stroke = "rgba(114,84,216,0.28)"
        moon_fill = "#7254D8"
        moon_shadow = "#E6E4FB"
        star_fill = "#7254D8"
        star_soft = "#087FA5"
        horizon_a, horizon_b = "#FFFFFF", "#F0EEFA"
        border_col = "#E4E6EF"

    return f"""
    <svg viewBox="0 0 460 310" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg"
         style="display:block;border-radius:20px;border:1px solid {border_col};">
      <defs>
        <linearGradient id="zSky" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="{sky_top}"/>
          <stop offset="100%" stop-color="{sky_bot}"/>
        </linearGradient>
        <radialGradient id="zGlowA" cx="50%" cy="44%" r="46%">
          <stop offset="0%" stop-color="{glow_a}"/>
          <stop offset="100%" stop-color="rgba(0,0,0,0)"/>
        </radialGradient>
        <radialGradient id="zGlowB" cx="78%" cy="22%" r="36%">
          <stop offset="0%" stop-color="{glow_b}"/>
          <stop offset="100%" stop-color="rgba(0,0,0,0)"/>
        </radialGradient>
      </defs>

      <rect width="460" height="310" fill="url(#zSky)"/>
      <rect width="460" height="310" fill="url(#zGlowA)"/>
      <rect width="460" height="310" fill="url(#zGlowB)"/>

      <!-- Restrained vector stars -->
      <circle cx="82" cy="58" r="2.2" fill="{star_fill}" opacity="0.85"/>
      <circle cx="134" cy="40" r="1.4" fill="{star_soft}" opacity="0.75"/>
      <circle cx="172" cy="78" r="1.6" fill="{star_fill}" opacity="0.6"/>
      <circle cx="288" cy="48" r="1.8" fill="{star_soft}" opacity="0.8"/>
      <circle cx="390" cy="118" r="2.1" fill="{star_fill}" opacity="0.75"/>
      <circle cx="62" cy="156" r="1.5" fill="{star_soft}" opacity="0.65"/>
      <circle cx="404" cy="182" r="1.4" fill="{star_fill}" opacity="0.6"/>
      <circle cx="112" cy="196" r="1.6" fill="{star_fill}" opacity="0.5"/>
      <path d="M98 104 L100.2 110.8 L107 113 L100.2 115.2 L98 122 L95.8 115.2 L89 113 L95.8 110.8 Z" fill="{star_soft}" opacity="0.75"/>
      <path d="M372 70 L373.8 75.2 L379 77 L373.8 78.8 L372 84 L370.2 78.8 L365 77 L370.2 75.2 Z" fill="{star_fill}" opacity="0.85"/>

      <!-- Crescent Moon -->
      <g transform="translate(382, 56)">
        <circle cx="0" cy="0" r="28" fill="{moon_fill}"/>
        <circle cx="11" cy="-7" r="24" fill="{moon_shadow}"/>
      </g>

      <!-- Subtle rolling horizon -->
      <path d="M0 252 Q115 224 230 240 T460 228 L460 310 L0 310 Z" fill="{horizon_a}" opacity="0.85"/>
      <path d="M0 272 Q150 252 310 270 T460 256 L460 310 L0 310 Z" fill="{horizon_b}"/>

      <!-- Centred transparent owl mascot (75% width, aspect ratio preserved) -->
      {owl_layer}

      <!-- Night window badge -->
      <rect x="171" y="272" width="118" height="24" rx="12" fill="{horizon_a}" stroke="{pill_stroke}" stroke-width="1"/>
      <text x="230" y="288" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif"
            font-size="10.5" font-weight="600" fill="{star_fill}" letter-spacing="0.06em">00:00 – 04:00 IST</text>
    </svg>
    """


def render_landing_page(theme_name: str = "dark") -> None:
    """Render the compact Zippto Night Owl case-study landing page fitting one desktop viewport."""
    t = get_theme(theme_name)

    # Compact Header: Brand left, Theme toggle right (no nav pills, no filters)
    h_left, h_right = st.columns([5, 0.7], vertical_alignment="center")
    with h_left:
        st.markdown(
            f'<div style="display:inline-flex;align-items:center;gap:9px;white-space:nowrap;">'
            f'{_owl_logo_img(34)}'
            f'<div style="display:flex;flex-direction:column;justify-content:center;line-height:1.14;">'
            f'<span style="font-weight:700;font-size:1.02rem;letter-spacing:-0.015em;color:{t["text"]};">Zippto Night Owl</span>'
            f'<span style="font-size:0.72rem;color:{t["text_muted"]};">Delivery Economics</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    with h_right:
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

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Balanced 55 / 45 Hero Section
    hero_l, hero_r = st.columns([55, 45], gap="large", vertical_alignment="center")
    with hero_l:
        st.markdown(
            f'<div style="font-size:0.70rem;font-weight:700;letter-spacing:0.12em;color:{t["primary"]};margin-bottom:8px;">'
            f'DATA ANALYTICS CASE STUDY</div>'
            f'<h1 style="font-size:3.0rem;font-weight:700;line-height:1.06;letter-spacing:-0.03em;'
            f'color:{t["text"]};margin:0 0 8px 0;">'
            f'The city sleeps.<br>'
            f'<span style="color:{t["primary"]};">Zippto delivers.</span></h1>'
            f'<div style="font-size:1.15rem;font-weight:600;color:{t["text"]};margin:0 0 10px 0;">'
            f'But is midnight delivery worth it?</div>'
            f'<p style="font-size:0.94rem;line-height:1.5;color:{t["text_muted"]};max-width:500px;margin:0 0 18px 0;">'
            f'Eight weeks of midnight-to-4 AM delivery across four cities and a free-delivery test '
            f'for half our customers. Should Zippto expand, restructure or pull back?</p>',
            unsafe_allow_html=True,
        )
        btn1, btn2, _ = st.columns([1.25, 1.05, 1.7])
        with btn1:
            st.button(
                "Explore Dashboard →",
                key="landing_explore",
                type="primary",
                on_click=_navigate_to,
                args=("Overview",),
                use_container_width=True,
            )
        with btn2:
            st.button(
                "View Report ↗",
                key="landing_report",
                type="secondary",
                on_click=_navigate_to,
                args=("Data",),
                use_container_width=True,
            )

    with hero_r:
        svg_bytes = _midnight_visual_svg(theme_name).strip().encode("utf-8")
        b64 = base64.b64encode(svg_bytes).decode("ascii")
        st.markdown(
            f'<img src="data:image/svg+xml;base64,{b64}" alt="Midnight delivery window visual" '
            f'style="width:100%;height:auto;display:block;border-radius:20px;" />',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # Compact Finance & Growth cards
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:16px;padding:13px 18px;">'
            f'<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;color:{t["negative"]};margin-bottom:2px;">FINANCE</div>'
            f'<div style="font-size:0.96rem;font-weight:600;color:{t["text"]};margin-bottom:2px;">Are we burning cash?</div>'
            f'<div style="font-size:0.82rem;color:{t["text_muted"]};line-height:1.4;">'
            f'Higher rider payouts and overnight operating costs threaten profitability.</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:16px;padding:13px 18px;">'
            f'<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;color:{t["secondary"]};margin-bottom:2px;">GROWTH</div>'
            f'<div style="font-size:0.96rem;font-weight:600;color:{t["text"]};margin-bottom:2px;">Are we building a habit?</div>'
            f'<div style="font-size:0.82rem;color:{t["text_muted"]};line-height:1.4;">'
            f'Late-night convenience could encourage repeat purchases and long-term engagement.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Single compact Dataset Overview & Experiment Timeline strip
    stats_html = "".join(
        f'<div style="text-align:left;">'
        f'<div class="z-kpi-value" style="font-size:1.32rem;font-weight:700;color:{t["text"]};line-height:1.2;">{val}</div>'
        f'<div style="font-size:0.73rem;color:{t["text_muted"]};margin-top:2px;">{lbl}</div></div>'
        for val, lbl in [
            ("3,40,249", "raw transaction rows"),
            ("42,000", "customers"),
            ("4", "cities"),
            ("16", "weeks of data"),
        ]
    )
    st.markdown(
        f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:16px;padding:14px 22px;">'
        f'<div style="display:grid;grid-template-columns:1.2fr 1fr 0.7fr 0.9fr 1.6fr;gap:16px;align-items:center;">'
        f'{stats_html}'
        f'<div style="border-left:1px solid {t["border"]};padding-left:18px;">'
        f'<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;color:{t["text_muted"]};margin-bottom:4px;">EXPERIMENT TIMELINE</div>'
        f'<div style="display:flex;align-items:center;gap:8px;font-size:0.78rem;color:{t["text"]};margin-bottom:3px;">'
        f'<span style="width:7px;height:7px;border-radius:999px;background:{t["muted_slate"]};display:inline-block;"></span>'
        f'<span><strong>3 Aug – 27 Sep 2026:</strong> Pre-launch, 8 weeks.</span></div>'
        f'<div style="display:flex;align-items:center;gap:8px;font-size:0.78rem;color:{t["text"]};">'
        f'<span style="width:7px;height:7px;border-radius:999px;background:{t["primary"]};display:inline-block;"></span>'
        f'<span><strong>28 Sep – 22 Nov 2026:</strong> Post-launch, 8 weeks.</span></div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )
