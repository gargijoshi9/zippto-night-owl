"""Dedicated executive case-study Landing Page for Zippto Night Owl."""

from __future__ import annotations

import streamlit as st

from src.ui.components import _navigate_to, _owl_logo_svg, _toggle_theme
from src.ui.theme import get_theme


def _midnight_visual_svg(theme_name: str) -> str:
    """Polished atmospheric midnight visual composition (moon, stars, subtle glow).

    Designed with a clean central focal space to accommodate the illustrated owl
    mascot when provided later.
    """
    if theme_name == "dark":
        sky_top, sky_bot = "#111526", "#1B1E36"
        glow_a, glow_b = "rgba(185,161,255,0.22)", "rgba(98,217,239,0.12)"
        ring_stroke = "rgba(185,161,255,0.16)"
        moon_fill = "#F5F6FA"
        moon_shadow = "#16192C"
        star_fill = "#B9A1FF"
        star_soft = "#62D9EF"
        horizon_a, horizon_b = "#151823", "#0D101B"
        border_col = "#292E40"
    else:
        sky_top, sky_bot = "#EEEAFE", "#DDE8F8"
        glow_a, glow_b = "rgba(114,84,216,0.18)", "rgba(8,127,165,0.12)"
        ring_stroke = "rgba(114,84,216,0.18)"
        moon_fill = "#7254D8"
        moon_shadow = "#E6E4FB"
        star_fill = "#7254D8"
        star_soft = "#087FA5"
        horizon_a, horizon_b = "#FFFFFF", "#F0EEFA"
        border_col = "#E4E6EF"

    return f"""
    <svg viewBox="0 0 460 340" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg"
         style="display:block;border-radius:22px;border:1px solid {border_col};">
      <defs>
        <linearGradient id="zSky" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="{sky_top}"/>
          <stop offset="100%" stop-color="{sky_bot}"/>
        </linearGradient>
        <radialGradient id="zGlowA" cx="50%" cy="42%" r="48%">
          <stop offset="0%" stop-color="{glow_a}"/>
          <stop offset="100%" stop-color="rgba(0,0,0,0)"/>
        </radialGradient>
        <radialGradient id="zGlowB" cx="76%" cy="24%" r="36%">
          <stop offset="0%" stop-color="{glow_b}"/>
          <stop offset="100%" stop-color="rgba(0,0,0,0)"/>
        </radialGradient>
      </defs>

      <!-- Atmospheric sky -->
      <rect width="460" height="340" fill="url(#zSky)"/>
      <rect width="460" height="340" fill="url(#zGlowA)"/>
      <rect width="460" height="340" fill="url(#zGlowB)"/>

      <!-- Subtle orbital rings around central focal zone -->
      <circle cx="230" cy="158" r="118" fill="none" stroke="{ring_stroke}" stroke-width="1"/>
      <circle cx="230" cy="158" r="82" fill="none" stroke="{ring_stroke}" stroke-width="1" stroke-dasharray="4 5"/>

      <!-- Restrained vector stars -->
      <circle cx="82" cy="64" r="2.2" fill="{star_fill}" opacity="0.85"/>
      <circle cx="134" cy="44" r="1.4" fill="{star_soft}" opacity="0.75"/>
      <circle cx="168" cy="86" r="1.6" fill="{star_fill}" opacity="0.6"/>
      <circle cx="288" cy="52" r="1.8" fill="{star_soft}" opacity="0.8"/>
      <circle cx="386" cy="128" r="2.1" fill="{star_fill}" opacity="0.75"/>
      <circle cx="64" cy="168" r="1.5" fill="{star_soft}" opacity="0.65"/>
      <circle cx="404" cy="196" r="1.4" fill="{star_fill}" opacity="0.6"/>
      <circle cx="112" cy="212" r="1.6" fill="{star_fill}" opacity="0.5"/>
      <!-- 4-point subtle sparkle -->
      <path d="M98 112 L100.2 118.8 L107 121 L100.2 123.2 L98 130 L95.8 123.2 L89 121 L95.8 118.8 Z" fill="{star_soft}" opacity="0.75"/>
      <path d="M372 78 L373.8 83.2 L379 85 L373.8 86.8 L372 92 L370.2 86.8 L365 85 L370.2 83.2 Z" fill="{star_fill}" opacity="0.85"/>

      <!-- Crescent Moon -->
      <g transform="translate(328, 72)">
        <circle cx="0" cy="0" r="34" fill="{moon_fill}"/>
        <circle cx="13" cy="-9" r="30" fill="{moon_shadow}"/>
      </g>

      <!-- Subtle skyline / rolling horizon -->
      <path d="M0 278 Q115 246 230 264 T460 250 L460 340 L0 340 Z" fill="{horizon_a}" opacity="0.85"/>
      <path d="M0 298 Q150 276 310 296 T460 282 L460 340 L0 340 Z" fill="{horizon_b}"/>

      <!-- Minimal clock marker for 00:00 - 04:00 IST window -->
      <rect x="171" y="294" width="118" height="24" rx="12" fill="{horizon_a}" stroke="{ring_stroke}" stroke-width="1"/>
      <text x="230" y="310" text-anchor="middle" font-family="Plus Jakarta Sans, Inter, sans-serif"
            font-size="10.5" font-weight="600" fill="{star_fill}" letter-spacing="0.06em">00:00 – 04:00 IST</text>
    </svg>
    """


def render_landing_page(theme_name: str = "dark") -> None:
    """Render the dedicated Zippto Night Owl case-study landing page."""
    t = get_theme(theme_name)

    # Compact Header: Brand left, Theme toggle right (no nav pills, no filters)
    h_left, h_right = st.columns([5, 0.7], vertical_alignment="center")
    with h_left:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;">'
            f'{_owl_logo_svg(theme_name)}'
            f'<div>'
            f'<div style="font-weight:700;font-size:1.0rem;line-height:1.1;color:{t["text"]};">Zippto Night Owl</div>'
            f'<div style="font-size:0.72rem;color:{t["text_muted"]};line-height:1.1;">Delivery Economics</div>'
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

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # Balanced split-screen Hero Section
    hero_l, hero_r = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
    with hero_l:
        st.markdown(
            f'<div style="font-size:0.72rem;font-weight:700;letter-spacing:0.12em;color:{t["primary"]};margin-bottom:12px;">'
            f'DATA ANALYTICS CASE STUDY</div>'
            f'<h1 style="font-size:3.1rem;font-weight:700;line-height:1.08;letter-spacing:-0.03em;'
            f'color:{t["text"]};margin:0 0 18px 0;">'
            f'Is <span style="color:{t["primary"]};">midnight delivery</span> worth it?</h1>'
            f'<p style="font-size:1.02rem;line-height:1.6;color:{t["text_muted"]};max-width:520px;margin:0 0 26px 0;">'
            f'Zippto launched midnight-to-4 AM grocery delivery across four cities and waived delivery fees '
            f'for half its customers. Eight weeks later, should it expand, restructure or pull back?</p>',
            unsafe_allow_html=True,
        )
        btn1, btn2, _ = st.columns([1.5, 1.3, 1.0])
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
        import base64
        svg_bytes = _midnight_visual_svg(theme_name).strip().encode("utf-8")
        b64 = base64.b64encode(svg_bytes).decode("ascii")
        st.markdown(
            f'<img src="data:image/svg+xml;base64,{b64}" alt="Midnight delivery window visual" '
            f'style="width:100%;height:auto;display:block;border-radius:22px;" />',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)

    # Business Context (two compact side-by-side cards)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:18px;padding:18px 22px;">'
            f'<div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;color:{t["negative"]};margin-bottom:4px;">FINANCE</div>'
            f'<div style="font-size:1.05rem;font-weight:600;color:{t["text"]};margin-bottom:4px;">Are we burning cash?</div>'
            f'<div style="font-size:0.86rem;color:{t["text_muted"]};line-height:1.45;">'
            f'Higher rider payouts and overnight operating costs threaten profitability.</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:18px;padding:18px 22px;">'
            f'<div style="font-size:0.72rem;font-weight:700;letter-spacing:0.08em;color:{t["secondary"]};margin-bottom:4px;">GROWTH</div>'
            f'<div style="font-size:1.05rem;font-weight:600;color:{t["text"]};margin-bottom:4px;">Are we building a habit?</div>'
            f'<div style="font-size:0.86rem;color:{t["text_muted"]};line-height:1.45;">'
            f'Late-night convenience could encourage repeat purchases and long-term engagement.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # Dataset Overview (4 compact stats + minimal experiment timeline)
    stats_html = "".join(
        f'<div style="text-align:left;">'
        f'<div class="z-kpi-value" style="font-size:1.45rem;font-weight:700;color:{t["text"]};line-height:1.2;">{val}</div>'
        f'<div style="font-size:0.76rem;color:{t["text_muted"]};margin-top:2px;">{lbl}</div></div>'
        for val, lbl in [
            ("3,40,249", "raw transaction rows"),
            ("42,000", "customers"),
            ("4", "cities"),
            ("16", "weeks of data"),
        ]
    )
    st.markdown(
        f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:18px;padding:18px 24px;">'
        f'<div style="display:grid;grid-template-columns:1.2fr 1fr 0.7fr 0.9fr 1.6fr;gap:18px;align-items:center;">'
        f'{stats_html}'
        f'<div style="border-left:1px solid {t["border"]};padding-left:20px;">'
        f'<div style="font-size:0.70rem;font-weight:700;letter-spacing:0.08em;color:{t["text_muted"]};margin-bottom:6px;">EXPERIMENT TIMELINE</div>'
        f'<div style="display:flex;align-items:center;gap:8px;font-size:0.80rem;color:{t["text"]};margin-bottom:4px;">'
        f'<span style="width:8px;height:8px;border-radius:999px;background:{t["muted_slate"]};display:inline-block;"></span>'
        f'<span><strong>3 Aug – 27 Sep 2026:</strong> Pre-launch, 8 weeks.</span></div>'
        f'<div style="display:flex;align-items:center;gap:8px;font-size:0.80rem;color:{t["text"]};">'
        f'<span style="width:8px;height:8px;border-radius:999px;background:{t["primary"]};display:inline-block;"></span>'
        f'<span><strong>28 Sep – 22 Nov 2026:</strong> Post-launch, 8 weeks.</span></div>'
        f'</div></div></div>',
        unsafe_allow_html=True,
    )
