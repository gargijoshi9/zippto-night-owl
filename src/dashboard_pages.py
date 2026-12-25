"""Modular page renderers for the Zippto Night Owl Streamlit dashboard."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard_utils import (
    CORAL,
    EMERALD,
    INDIGO,
    SLATE,
    apply_chart_theme,
    format_indian_number,
    format_inr,
    format_p_value,
    get_semantic_colors,
    run_interactive_simulation,
)
from src.ui.components import (
    render_guided_next_page,
    render_kpi_card,
    render_page_header,
    render_section_header,
    render_status_badge,
    render_styled_table,
)
from src.ui.theme import get_theme
from src.unit_economics import calculate_store_breakeven


def _empty_state(message: str = "No orders match the current filter selection.") -> None:
    st.warning(f"{message} Use **Reset** in the filter bar to restore the default view.")


# ==============================================================================
# PAGE 1 — EXECUTIVE OVERVIEW
# ==============================================================================
def render_executive_overview(
    df: pd.DataFrame,
    sn: pd.DataFrame,
    can_allocate_fixed: bool,
    full_data: dict[str, Any],
    filters: dict[str, Any],
    theme_name: str = "dark",
) -> None:
    t = get_theme(theme_name)
    sem = get_semantic_colors(theme_name)

    if df.empty:
        render_page_header("Executive Overview", theme_name=theme_name)
        _empty_state()
        return

    # Concise human-readable scope summary
    d_min = pd.to_datetime(df["order_date"].min()).strftime("%d %b")
    d_max = pd.to_datetime(df["order_date"].max()).strftime("%d %b %Y")
    n_cities = df["city"].nunique()
    n_weeks = df["post_launch_week"].dropna().nunique() if df["is_post_launch"].any() else df["week_number"].nunique()
    city_txt = f"{n_cities} cities" if n_cities > 1 else df["city"].iloc[0]
    week_txt = f"{n_weeks} week{'s' if n_weeks != 1 else ''}"
    render_page_header(
        "Executive Overview",
        subtitle=f"{d_min} – {d_max} · {city_txt} · {week_txt}",
        theme_name=theme_name,
    )

    # Primary KPI calculations on active selection
    n_orders = len(df)
    total_gmv = float(df["gmv"].sum())
    aov = total_gmv / n_orders
    on_time_pct = float(df["is_on_time"].mean() * 100.0)
    cust_counts = df.groupby("customer_id").size()
    repeat_rate = float((cust_counts >= 2).mean() * 100.0)

    fixed_cost_total = float(sn["fixed_store_cost"].sum()) if (can_allocate_fixed and filters["time_period"] != "Day") else 0.0
    pre_fixed_total = float(df["contribution_before_store_cost"].sum())
    total_contrib = pre_fixed_total - fixed_cost_total
    cpo = total_contrib / n_orders

    # Store profitability & experiment summary (fixed network/experiment references)
    full_sn = full_data["store_night_econ"]
    cost_per_night = float(full_data["cost_sheet"]["night_store_cost_per_store_per_night_inr"])
    active_sn = sn if (can_allocate_fixed and not sn.empty and filters["time_period"] == "Night") else full_sn
    be_active = calculate_store_breakeven(active_sn, fixed_cost_per_store_night=cost_per_night)
    prof_stores = int((be_active["total_8wk_contribution"] > 0).sum())
    total_stores = len(be_active)

    exp_sum = full_data["experiment_summary"]
    exp_orders_row = exp_sum[exp_sum["metric"] == "Night orders per assigned user"].iloc[0]
    exp_var_row = exp_sum[exp_sum["metric"] == "Night variable contribution per assigned user (INR)"].iloc[0]

    # --------------------------------------------------------------------------
    # BENTO EXECUTIVE FINANCIAL SUMMARY PANEL
    # --------------------------------------------------------------------------
    period_label = filters["time_period"].lower() if filters["time_period"] != "All" else "combined"
    if total_contrib < 0:
        headline = (
            "Night delivery is losing money."
            if filters["time_period"] == "Night" and not filters["cities"] and not filters["stores"]
            else f"Selected {period_label} segment is losing money."
        )
        accent_color = t["negative"]
        accent_tint = t["neg_tint"]
    else:
        headline = f"Selected {period_label} segment is contribution-positive."
        accent_color = t["positive"]
        accent_tint = t["pos_tint"]

    contrib_verb = "loses" if cpo < 0 else "earns"
    cpo_abs_str = format_inr(abs(cpo))
    scope_word = "night " if filters["time_period"] == "Night" else ""
    support_exp = (
        f"Each {scope_word}order {contrib_verb} {cpo_abs_str} despite a {repeat_rate:.2f}% repeat rate."
        if can_allocate_fixed
        else f"Variable contribution only (shared fixed store overhead not redistributed): {format_inr(cpo)}/order."
    )

    # 16-segment store profitability indicator
    segments_html = "".join(
        f'<span style="flex:1;height:6px;border-radius:3px;background:{t["positive"] if i < prof_stores else t["border"]};"></span>'
        for i in range(max(total_stores, 1))
    )

    # Single CSS Grid guarantees pixel-perfect top & bottom alignment between left hero and right stack
    st.markdown(
        f'<div style="display:grid;grid-template-columns:1.45fr 1fr;gap:16px;align-items:stretch;">'
        f'<div style="background:linear-gradient(135deg, {t["surface"]} 0%, {accent_tint} 100%);'
        f'border:1px solid {t["border"]};border-radius:20px;padding:22px 24px;'
        f'display:flex;flex-direction:column;justify-content:space-between;">'
        f'<div>'
        f'<div style="font-size:1.05rem;font-weight:600;color:{t["text"]};margin-bottom:8px;">{headline}</div>'
        f'<div class="z-kpi-value" style="font-size:2.45rem;font-weight:700;color:{accent_color};line-height:1.1;margin-bottom:6px;">'
        f'{format_inr(total_contrib, compact=True)}</div>'
        f'<div style="font-size:0.82rem;color:{t["text_muted"]};">Total contribution across {week_txt}</div>'
        f'</div>'
        f'<div style="font-size:0.88rem;color:{t["text"]};margin-top:12px;">{support_exp}</div>'
        f'</div>'
        f'<div style="display:flex;flex-direction:column;gap:12px;justify-content:space-between;">'
        f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:18px;padding:16px 18px;flex:1;display:flex;flex-direction:column;justify-content:space-between;">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;">'
        f'<span style="font-size:0.78rem;color:{t["text_muted"]};font-weight:600;">Store profitability</span>'
        f'<span class="z-kpi-value" style="font-size:1.25rem;font-weight:700;color:{t["text"]};">{prof_stores} / {total_stores}</span>'
        f'</div>'
        f'<div style="font-size:0.76rem;color:{t["text_muted"]};margin:2px 0 8px 0;">Stores earning positive night contribution</div>'
        f'<div style="display:flex;gap:3px;">{segments_html}</div>'
        f'</div>'
        f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:18px;padding:16px 18px;flex:1;display:flex;flex-direction:column;justify-content:space-between;">'
        f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">'
        f'<span style="font-size:0.78rem;color:{t["text_muted"]};font-weight:600;">Free delivery impact</span>'
        f'<span style="font-size:0.70rem;color:{t["text_muted"]};">Experiment-wide · 42,000 users</span>'
        f'</div>'
        f'<div style="display:flex;gap:18px;font-size:0.84rem;font-weight:600;">'
        f'<span style="color:{t["positive"]};">+{exp_orders_row["rel_lift_pct"]:.2f}% <span style="font-weight:400;color:{t["text_muted"]};">orders/user</span></span>'
        f'<span style="color:{t["negative"]};">{format_inr(exp_var_row["abs_diff"])} <span style="font-weight:400;color:{t["text_muted"]};">contribution/user</span></span>'
        f'</div></div></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # SIX COMPACT OPERATIONAL KPI CARDS (with real weekly sparklines / progress)
    # --------------------------------------------------------------------------
    wk_col = "post_launch_week" if (filters["launch_scope"] == "Post-launch (Weeks 9–16)" and df["post_launch_week"].notna().all()) else "week_number"
    wk_spark = (
        df.groupby(wk_col, as_index=False)
        .agg(orders=("order_id", "count"), gmv=("gmv", "sum"), pre_fixed=("contribution_before_store_cost", "sum"))
        .sort_values(wk_col)
    )
    if can_allocate_fixed and filters["time_period"] != "Day" and not sn.empty and wk_col == "post_launch_week":
        sn_wk = sn.groupby("post_launch_week", as_index=False)["fixed_store_cost"].sum()
        wk_spark = wk_spark.merge(sn_wk, on="post_launch_week", how="left").fillna(0.0)
    else:
        wk_spark["fixed_store_cost"] = 0.0
    wk_spark["aov"] = wk_spark["gmv"] / wk_spark["orders"]
    wk_spark["cpo"] = (wk_spark["pre_fixed"] - wk_spark["fixed_store_cost"]) / wk_spark["orders"]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card(
            "Delivered orders",
            format_indian_number(n_orders),
            sparkline=wk_spark["orders"].tolist(),
            tone="neutral",
            theme_name=theme_name,
        )
    with k2:
        render_kpi_card(
            "GMV",
            format_inr(total_gmv, compact=True),
            sparkline=wk_spark["gmv"].tolist(),
            tone="neutral",
            theme_name=theme_name,
        )
    with k3:
        render_kpi_card(
            "Average order value",
            format_inr(aov),
            sparkline=wk_spark["aov"].tolist(),
            tone="neutral",
            theme_name=theme_name,
        )
    with k4:
        render_kpi_card(
            "Contribution / order" if can_allocate_fixed else "Var. contrib / order",
            format_inr(cpo),
            sparkline=wk_spark["cpo"].tolist(),
            tone="positive" if cpo >= 0 else "negative",
            theme_name=theme_name,
        )
    with k5:
        render_kpi_card(
            "Repeat rate",
            f"{repeat_rate:.2f}%",
            progress_pct=repeat_rate,
            tone="positive",
            theme_name=theme_name,
        )
    with k6:
        render_kpi_card(
            "On-time delivery",
            f"{on_time_pct:.2f}%",
            progress_pct=on_time_pct,
            tone="neutral",
            theme_name=theme_name,
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # --------------------------------------------------------------------------
    # ANALYTICAL BENTO ROW 1: Weekly Performance (62%) & Day vs Night (38%)
    # --------------------------------------------------------------------------
    r1_left, r1_right = st.columns([1.65, 1.0], gap="medium")
    with r1_left:
        with st.container(border=True):
            h_col, s_col = st.columns([1.2, 1.8], vertical_alignment="center")
            h_col.markdown(f'<div style="font-size:0.95rem;font-weight:600;color:{t["text"]};padding:4px 0 0 6px;">Weekly performance</div>', unsafe_allow_html=True)
            metric_choice = s_col.segmented_control(
                "Weekly metric",
                options=["Orders", "Contribution", "Margin per order"],
                default="Orders",
                label_visibility="collapsed",
                key="ov_weekly_metric",
            )
            wk_spark["contrib"] = wk_spark["pre_fixed"] - wk_spark["fixed_store_cost"]
            wk_label_prefix = "Week " if wk_col == "post_launch_week" else "W"
            x_labels = [f"{wk_label_prefix}{int(w)}" for w in wk_spark[wk_col]]

            if metric_choice == "Contribution":
                y_vals = wk_spark["contrib"]
                y_fmt = "₹%{y:,.0f}"
                line_col = sem["negative"] if y_vals.mean() < 0 else sem["positive"]
            elif metric_choice == "Margin per order":
                y_vals = wk_spark["cpo"]
                y_fmt = "₹%{y:,.2f}"
                line_col = sem["negative"] if y_vals.mean() < 0 else sem["positive"]
            else:
                y_vals = wk_spark["orders"]
                y_fmt = "%{y:,}"
                line_col = sem["night"]

            fig_wk = go.Figure(
                go.Scatter(
                    x=x_labels,
                    y=y_vals,
                    mode="lines+markers",
                    line=dict(color=line_col, width=2.8),
                    marker=dict(size=7, color=line_col),
                    fill="tozeroy",
                    fillcolor=sem["interval_fill"],
                    hovertemplate=f"<b>%{{x}}</b><br>{metric_choice}: {y_fmt}<extra></extra>",
                )
            )
            if metric_choice in ("Contribution", "Margin per order"):
                fig_wk.add_hline(y=0, line_dash="dash", line_color=sem["muted"])
            apply_chart_theme(fig_wk, height=270, theme_name=theme_name)
            fig_wk.update_layout(margin=dict(l=10, r=10, t=12, b=10))
            st.plotly_chart(fig_wk, use_container_width=True, config={"displayModeBar": False})

    with r1_right:
        with st.container(border=True):
            # Compare Day vs Night under the same non-time filters
            all_oe = full_data["orders_econ"]
            base_nvd = all_oe.copy()
            if filters["launch_scope"] == "Post-launch (Weeks 9–16)":
                base_nvd = base_nvd[base_nvd["is_post_launch"]]
            elif filters["launch_scope"] == "Pre-launch (Weeks 1–8)":
                base_nvd = base_nvd[~base_nvd["is_post_launch"]]
            if filters["weeks"]:
                base_nvd = base_nvd[base_nvd["post_launch_week"].isin(filters["weeks"])]
            if filters["cities"]:
                base_nvd = base_nvd[base_nvd["city"].isin(filters["cities"])]
            if filters["stores"]:
                base_nvd = base_nvd[base_nvd["store_id"].isin(filters["stores"])]
            if filters["experiment_groups"]:
                base_nvd = base_nvd[base_nvd["experiment_group"].isin(filters["experiment_groups"])]

            nvd = (
                base_nvd.groupby("time_period", as_index=False)
                .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
            )
            sn_nvd_fixed = float(sn["fixed_store_cost"].sum()) if can_allocate_fixed else 0.0
            nvd["store_cost"] = np.where((nvd["time_period"] == "Night") & can_allocate_fixed, sn_nvd_fixed, 0.0)
            nvd["cpo"] = (nvd["pre_fixed"] - nvd["store_cost"]) / nvd["orders"]
            nvd_map = dict(zip(nvd["time_period"], nvd["cpo"]))
            day_cpo = float(nvd_map.get("Day", 0.0))
            night_cpo = float(nvd_map.get("Night", 0.0))
            gap = day_cpo - night_cpo

            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;padding:4px 6px 0 6px;">'
                f'<span style="font-size:0.95rem;font-weight:600;color:{t["text"]};">Day vs Night</span>'
                f'<span style="font-size:0.76rem;color:{t["text_muted"]};">Gap: {format_inr(gap)}/order</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

            fig_nvd = go.Figure(
                go.Bar(
                    y=["Day", "Night"],
                    x=[day_cpo, night_cpo],
                    orientation="h",
                    width=0.45,
                    marker_color=[sem["positive"] if day_cpo >= 0 else sem["negative"], sem["positive"] if night_cpo >= 0 else sem["negative"]],
                    text=[f"{'+' if v >= 0 else ''}{format_inr(v)}/order" for v in (day_cpo, night_cpo)],
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>Contribution: ₹%{x:,.2f}/order<extra></extra>",
                )
            )
            fig_nvd.add_vline(x=0, line_dash="dash", line_color=sem["muted"])
            x_min_pad = max(abs(night_cpo), 45.0) * 1.15
            x_max_pad = max(abs(day_cpo), 45.0) * 0.65
            apply_chart_theme(fig_nvd, height=270, theme_name=theme_name)
            fig_nvd.update_layout(
                margin=dict(l=16, r=32, t=12, b=10),
                xaxis=dict(range=[min(night_cpo, 0) - x_min_pad, max(day_cpo, 0) + x_max_pad], title="INR / Order"),
            )
            st.plotly_chart(fig_nvd, use_container_width=True, config={"displayModeBar": False})

    # --------------------------------------------------------------------------
    # ANALYTICAL BENTO ROW 2: City Profitability (50%) & Hourly Demand (50%)
    # --------------------------------------------------------------------------
    r2_left, r2_right = st.columns(2, gap="medium")
    with r2_left:
        with st.container(border=True):
            st.markdown(f'<div style="font-size:0.95rem;font-weight:600;color:{t["text"]};padding:4px 6px 8px 6px;">City profitability</div>', unsafe_allow_html=True)
            city_agg = (
                df.groupby("city", as_index=False)
                .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
            )
            if can_allocate_fixed and filters["time_period"] != "Day" and not sn.empty:
                city_sn = sn.groupby("city", as_index=False)["fixed_store_cost"].sum()
                city_agg = city_agg.merge(city_sn, on="city", how="left").fillna(0.0)
            else:
                city_agg["fixed_store_cost"] = 0.0
            city_agg["contrib"] = city_agg["pre_fixed"] - city_agg["fixed_store_cost"]
            city_agg["cpo"] = city_agg["contrib"] / city_agg["orders"]
            city_agg = city_agg.sort_values("cpo", ascending=False)

            max_abs_cpo = max(float(city_agg["cpo"].abs().max()), 1.0)
            rows_html = []
            for _, crow in city_agg.iterrows():
                val = float(crow["cpo"])
                pct_w = min(100.0, abs(val) / max_abs_cpo * 100.0)
                bar_col = t["positive"] if val >= 0 else t["negative"]
                sign_str = f"+{format_inr(val)}" if val >= 0 else format_inr(val)
                rows_html.append(
                    f'<div style="padding:10px 8px;border-bottom:1px solid {t["border"]};">'
                    f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">'
                    f'<span style="font-weight:600;font-size:0.88rem;color:{t["text"]};">{crow["city"]} '
                    f'<span style="font-weight:400;font-size:0.76rem;color:{t["text_muted"]};">({format_indian_number(crow["orders"])} orders)</span></span>'
                    f'<span class="z-kpi-value" style="font-weight:700;font-size:0.92rem;color:{bar_col};">{sign_str}/order</span>'
                    f'</div>'
                    f'<div style="height:7px;border-radius:999px;background:{t["elevated"]};overflow:hidden;">'
                    f'<div style="width:{pct_w:.1f}%;height:100%;background:{bar_col};border-radius:999px;"></div>'
                    f'</div></div>'
                )
            st.markdown("".join(rows_html), unsafe_allow_html=True)

    with r2_right:
        with st.container(border=True):
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;padding:4px 6px 0 6px;">'
                f'<span style="font-size:0.95rem;font-weight:600;color:{t["text"]};">Hourly demand (all-hours reference)</span>'
                f'<span style="font-size:0.72rem;color:{t["primary"]};">00–03 IST = Night</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            day_map = {
                "Monday": "Mon", "Tuesday": "Tue", "Wednesday": "Wed", "Thursday": "Thu",
                "Friday": "Fri", "Saturday": "Sat", "Sunday": "Sun",
            }
            all_ref = full_data["orders_econ"]
            if filters["launch_scope"] == "Post-launch (Weeks 9–16)":
                all_ref = all_ref[all_ref["is_post_launch"]]
            elif filters["launch_scope"] == "Pre-launch (Weeks 1–8)":
                all_ref = all_ref[~all_ref["is_post_launch"]]
            if filters["cities"]:
                all_ref = all_ref[all_ref["city"].isin(filters["cities"])]
            if filters["weeks"]:
                all_ref = all_ref[all_ref["post_launch_week"].isin(filters["weeks"])]

            hm_raw = (
                all_ref.assign(day_short=all_ref["day_of_week"].map(day_map))
                .groupby(["day_short", "order_hour"], as_index=False)
                .size()
                .pivot(index="day_short", columns="order_hour", values="size")
                .reindex(index=day_order, columns=list(range(24)))
            )
            colorscale = (
                [[0.0, "#151823"], [0.35, "#332E59"], [0.7, "#B9A1FF"], [1.0, "#62D9EF"]]
                if theme_name == "dark"
                else [[0.0, "#F5F6FA"], [0.35, "#DDD6FE"], [0.7, "#7254D8"], [1.0, "#087FA5"]]
            )
            fig_hm = go.Figure(
                go.Heatmap(
                    z=hm_raw.values,
                    x=list(range(24)),
                    y=day_order,
                    colorscale=colorscale,
                    hoverongaps=False,
                    hovertemplate="<b>%{y} · %{x:02d}:00 IST</b><br>Orders: %{z:,}<extra></extra>",
                    colorbar=dict(thickness=10, len=0.8),
                )
            )
            fig_hm.add_vrect(x0=-0.5, x1=3.5, line_width=1.5, line_dash="dot", line_color=sem["night"])
            apply_chart_theme(fig_hm, height=280, theme_name=theme_name)
            fig_hm.update_layout(
                margin=dict(l=8, r=8, t=10, b=10),
                xaxis=dict(dtick=2, title="Hour (IST)"),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_hm, use_container_width=True, config={"displayModeBar": False})

    # --------------------------------------------------------------------------
    # STORE PERFORMANCE LEADERBOARD & THREE CONCISE INSIGHTS
    # --------------------------------------------------------------------------
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    s_left, s_right = st.columns([1.75, 1.0], gap="medium")
    with s_left:
        with st.container(border=True):
            render_section_header("Store performance", theme_name=theme_name)
            if filters["time_period"] != "Day" and can_allocate_fixed and not sn.empty:
                be_tbl = calculate_store_breakeven(sn, fixed_cost_per_store_night=cost_per_night)
                be_tbl["cpo"] = be_tbl["total_8wk_contribution"] / be_tbl["total_night_orders"]
                be_tbl = be_tbl.sort_values("total_8wk_contribution", ascending=False)
                disp_tbl = pd.DataFrame({
                    "Store": be_tbl["store_id"],
                    "City": be_tbl["city"],
                    "Orders": [format_indian_number(v) for v in be_tbl["total_night_orders"]],
                    "Avg / night": [f"{v:.1f}" for v in be_tbl["actual_avg_orders_per_night"]],
                    "Break-even": [f"{int(v)}" if not pd.isna(v) else "N/A" for v in be_tbl["breakeven_orders_per_night"]],
                    "Contribution": [format_inr(v) for v in be_tbl["total_8wk_contribution"]],
                    "Status": [
                        render_status_badge("Profitable" if v > 0 else "Loss", "positive" if v > 0 else "negative", theme_name)
                        for v in be_tbl["total_8wk_contribution"]
                    ],
                })
                render_styled_table(disp_tbl.head(8))
                with st.expander("View all stores & per-order metrics"):
                    full_tbl = disp_tbl.copy()
                    full_tbl["Margin / order"] = [format_inr(v) for v in be_tbl["cpo"]]
                    render_styled_table(full_tbl)
            else:
                st_agg = (
                    df.groupby(["store_id", "city"], as_index=False)
                    .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
                    .sort_values("pre_fixed", ascending=False)
                )
                disp_tbl = pd.DataFrame({
                    "Store": st_agg["store_id"],
                    "City": st_agg["city"],
                    "Orders": [format_indian_number(v) for v in st_agg["orders"]],
                    "Var. Contrib": [format_inr(v) for v in st_agg["pre_fixed"]],
                    "Var. / Order": [format_inr(v / o) for v, o in zip(st_agg["pre_fixed"], st_agg["orders"])],
                })
                render_styled_table(disp_tbl.head(8))

    with s_right:
        with st.container(border=True):
            render_section_header("Key insights", theme_name=theme_name)
            avg_pre_fixed = pre_fixed_total / n_orders
            avg_fixed_order = fixed_cost_total / n_orders
            best_city = city_agg.iloc[0]

            insight_cards = []
            if can_allocate_fixed and filters["time_period"] != "Day":
                insight_cards.append((
                    "1. Fixed costs exceed earnings.",
                    f"{format_inr(avg_pre_fixed)} remains before store costs of {format_inr(avg_fixed_order)} per order.",
                    t["negative"],
                ))
            else:
                insight_cards.append((
                    "1. Variable unit margin.",
                    f"Selected orders earn {format_inr(avg_pre_fixed)} per order before fixed store overhead.",
                    t["primary"],
                ))
            insight_cards.append((
                f"2. {best_city['city']} leads city ranking.",
                f"Contribution is {format_inr(best_city['cpo'])} per order across {format_indian_number(best_city['orders'])} orders.",
                t["positive"] if best_city["cpo"] >= 0 else t["primary"],
            ))
            insight_cards.append((
                "3. Free delivery reduces contribution.",
                f"Experiment-wide (42,000 users): orders rose {exp_orders_row['rel_lift_pct']:.2f}%, while variable contribution fell {format_inr(abs(exp_var_row['abs_diff']))}/user.",
                t["highlight"],
            ))

            cards_html = "".join(
                f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};'
                f'border-left:3px solid {accent};border-radius:12px;padding:16px 18px;flex:1;'
                f'display:flex;flex-direction:column;justify-content:center;">'
                f'<div style="font-weight:600;font-size:0.88rem;color:{t["text"]};margin-bottom:5px;">{title}</div>'
                f'<div style="font-size:0.82rem;color:{t["text_muted"]};line-height:1.45;">{body}</div>'
                f'</div>'
                for title, body, accent in insight_cards
            )
            st.markdown(
                f'<div style="display:flex;flex-direction:column;gap:16px;padding:4px 0 12px 0;">{cards_html}</div>',
                unsafe_allow_html=True,
            )

    # --------------------------------------------------------------------------
    # GUIDED NAVIGATION (centered, no outer bordered container or subtitle)
    # --------------------------------------------------------------------------
    from src.ui.components import _navigate_to

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([2, 1.5, 2])
    with btn_col:
        st.button(
            "Explore unit economics →",
            key="next_Economics",
            on_click=_navigate_to,
            args=("Economics",),
            use_container_width=True,
        )


# ==============================================================================
# PAGE 2 — UNIT ECONOMICS
# ==============================================================================
def render_unit_economics(
    df: pd.DataFrame,
    sn: pd.DataFrame,
    can_allocate_fixed: bool,
    full_data: dict[str, Any],
    theme_name: str = "dark",
) -> None:
    sem = get_semantic_colors(theme_name)
    st.markdown("### Unit Economics & Contribution Margin")
    if df.empty:
        _empty_state()
        return

    night_df = df[df["is_night"]]
    col1, col2 = st.columns(2)
    with col1:
        if night_df.empty:
            st.info("No night orders in current filter selection for the night waterfall chart.")
        else:
            n_n = len(night_df)
            fixed_n = float(sn["fixed_store_cost"].sum()) if can_allocate_fixed else 0.0
            vals = [
                float(night_df["goods_margin"].sum()) / n_n,
                float(night_df["delivery_fee"].sum()) / n_n,
                -float(night_df["rider_cost"].sum()) / n_n,
                -float(night_df["packaging_cost"].sum()) / n_n,
                -fixed_n / n_n,
            ]
            final_v = sum(vals)
            fig_wf = go.Figure(
                go.Waterfall(
                    measure=["relative"] * 5 + ["total"],
                    x=["Goods Margin", "Delivery Fee", "Rider Cost", "Packaging", "Store Cost", "Contribution Margin"],
                    y=vals + [final_v],
                    text=[f"₹{v:+.2f}" for v in vals] + [f"₹{final_v:.2f}"],
                    textposition="outside",
                    increasing={"marker": {"color": sem["positive"]}},
                    decreasing={"marker": {"color": sem["negative"]}},
                    totals={"marker": {"color": sem["positive"] if final_v >= 0 else sem["negative"]}},
                )
            )
            fig_wf.add_hline(y=0, line_dash="dash", line_color=sem["muted"])
            fig_wf.update_layout(title="Average Night Order Contribution Waterfall (INR)", yaxis_title="INR / Order")
            st.plotly_chart(apply_chart_theme(fig_wf, 380, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    with col2:
        # Strict 0..23 hour axis; hours 4 and 5 have 0 orders and NaN margin (never interpolated)
        hr_obs = (
            df.groupby("order_hour", as_index=False)
            .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
        )
        hr_full = pd.DataFrame({"order_hour": list(range(24))}).merge(hr_obs, on="order_hour", how="left")
        hr_full["orders"] = hr_full["orders"].fillna(0).astype(int)
        hr_full["var_cpo"] = np.where(hr_full["orders"] > 0, hr_full["pre_fixed"] / hr_full["orders"], np.nan)

        fig_hr = make_subplots(specs=[[{"secondary_y": True}]])
        fig_hr.add_trace(
            go.Bar(x=hr_full["order_hour"], y=hr_full["orders"], name="Orders", marker_color="rgba(71,85,105,0.3)"),
            secondary_y=False,
        )
        fig_hr.add_trace(
            go.Scatter(
                x=hr_full["order_hour"],
                y=hr_full["var_cpo"],
                name="Pre-Fixed Margin/Order",
                mode="lines+markers",
                connectgaps=False,
                line=dict(color=sem["night"], width=2.5),
            ),
            secondary_y=True,
        )
        fig_hr.update_layout(
            title="Hourly Demand & Pre-Fixed Margin per Order (00–23 IST)",
            xaxis=dict(dtick=1, range=[-0.5, 23.5]),
        )
        fig_hr.update_yaxes(title_text="Orders", secondary_y=False)
        fig_hr.update_yaxes(title_text="Pre-Fixed Margin (INR)", secondary_y=True)
        st.plotly_chart(apply_chart_theme(fig_hr, 380, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    # Store Break-Even & Empty Store-Night Reconciliation
    st.markdown("#### Store Break-Even & Empty Store-Night Reconciliation (Post-Launch Night)")
    full_sn = full_data["store_night_econ"]
    cost_per_night = float(full_data["cost_sheet"]["night_store_cost_per_store_per_night_inr"])
    be_df = calculate_store_breakeven(full_sn, fixed_cost_per_store_night=cost_per_night)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Expected Store-Nights", f"{len(full_sn):,}")
    m2.metric("Zero-Order Store-Nights", f"{int(full_sn['is_zero_order_night'].sum()):,}")
    m3.metric("Total Fixed Night Cost", format_inr(float(full_sn["fixed_store_cost"].sum())))
    m4.metric("Profitable Night Stores", f"{int((be_df['total_8wk_contribution'] > 0).sum())} / {len(be_df)}")

    fig_be = go.Figure()
    fig_be.add_trace(
        go.Bar(
            x=be_df["store_id"],
            y=be_df["actual_avg_orders_per_night"],
            name="Actual Avg Orders / Night",
            marker_color=np.where(be_df["total_8wk_contribution"] >= 0, sem["positive"], sem["negative"]),
        )
    )
    fig_be.add_trace(
        go.Scatter(
            x=be_df["store_id"],
            y=be_df["breakeven_orders_per_night"],
            name="Operational Break-Even Orders / Night (Ceil)",
            mode="markers+lines",
            line=dict(color=sem["breakeven"], dash="dot"),
        )
    )
    fig_be.update_layout(title="Night-Enabled Stores: Actual vs. Operational Break-Even Orders per Night", yaxis_title="Orders / Night")
    st.plotly_chart(apply_chart_theme(fig_be, 360, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    # Interactive What-If Simulator (fixed scope: 8-week post-launch night network)
    st.markdown("#### Interactive What-If Simulator (Hypothetical 8-Week Post-Launch Night Network)")
    st.caption(
        "Scope: 16 night-enabled stores × 56 nights (29,343 baseline orders; ₹20.61 L fixed cost). "
        "Simulations hold basket mix/AOV constant and assume zero price elasticity when delivery fee changes."
    )
    all_oe = full_data["orders_econ"]
    base_post_night = all_oe[all_oe["is_post_launch"] & all_oe["is_night"] & all_oe["night_enabled"]]
    total_fixed_network = float(full_sn["fixed_store_cost"].sum())

    s1, s2, s3, s4 = st.columns(4)
    d_pct = s1.slider("Demand Growth (%)", -20, 100, 25, step=5)
    r_pct = s2.slider("Rider Cost Reduction (%)", 0, 40, 10, step=2)
    f_pct = s3.slider("Fixed Store Cost Reduction (%)", 0, 50, 0, step=5)
    extra_fee = s4.slider("Additional Delivery Fee (INR)", 0, 30, 0, step=5)

    sim = run_interactive_simulation(base_post_night, total_fixed_network, d_pct, r_pct, f_pct, extra_fee)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Baseline Night Contrib", format_inr(sim["base_contrib"]))
    k2.metric("Simulated Night Contrib", format_inr(sim["sim_contrib"]), delta=format_inr(sim["improvement"]))
    k3.metric("Simulated Margin / Order", format_inr(sim["sim_cpo"]))
    k4.metric("Break-Even Status", "Profitable" if sim["achieves_breakeven"] else "Below Break-Even")
    gap_str = f"{sim['remaining_order_gap']:,} orders" if not pd.isna(sim["remaining_order_gap"]) else "N/A"
    k5.metric("Additional Orders Needed", gap_str)


# ==============================================================================
# PAGE 3 — EXPERIMENT LAB
# ==============================================================================
def render_experiment_lab(full_data: dict[str, Any], theme_name: str = "dark") -> None:
    sem = get_semantic_colors(theme_name)
    st.markdown("### Experiment Lab — Free Delivery vs. Control")
    st.info(
        "**Fixed Population Notice:** Evaluates all **42,000 assigned customers** (`free_delivery`: 21,098 | `control`: 20,902) "
        "under Intention-to-Treat (ITT), unaffected by sidebar transaction filters. Shared fixed store costs are excluded so they are never double-charged."
    )

    exp_sum = full_data["experiment_summary"]
    exp_wk = full_data["experiment_weekly"]

    orders_row = exp_sum[exp_sum["metric"] == "Night orders per assigned user"].iloc[0]
    var_row = exp_sum[exp_sum["metric"] == "Night variable contribution per assigned user (INR)"].iloc[0]
    conv_row = exp_sum[exp_sum["metric"] == "Night conversion rate (%)"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Night Orders / User (Free vs Ctrl)",
        f"{orders_row['free_delivery']:.4f} vs {orders_row['control']:.4f}",
        delta=f"+{orders_row['rel_lift_pct']:.2f}%",
    )
    c2.metric(
        "Night Conversion (Free vs Ctrl)",
        f"{conv_row['free_delivery']:.2f}% vs {conv_row['control']:.2f}%",
        delta=f"{conv_row['abs_diff']:+.2f} pp (p = {format_p_value(conv_row['p_value'])})",
        delta_color="off",
    )
    c3.metric(
        "Var. Contrib / User (Free vs Ctrl)",
        f"{format_inr(var_row['free_delivery'])} vs {format_inr(var_row['control'])}",
        delta=f"{var_row['abs_diff']:+.2f} INR",
    )
    c4.metric(
        "Est. Incremental Variable Impact",
        format_inr(var_row["abs_diff"] * 21098),
        help="Estimated incremental variable contribution across 21,098 treatment users (distinct from observed network accounting loss).",
    )

    # Clean business-facing table
    is_det_col = exp_sum["is_deterministic"] if "is_deterministic" in exp_sum.columns else pd.Series(False, index=exp_sum.index)
    display_df = pd.DataFrame({
        "Framework": exp_sum["framework"],
        "Metric": exp_sum["metric"],
        "Free Delivery": exp_sum["free_delivery"].round(4),
        "Control": exp_sum["control"].round(4),
        "Abs. Diff": exp_sum["abs_diff"].round(4),
        "Rel. Lift (%)": exp_sum["rel_lift_pct"].round(2),
        "95% CI (Abs.)": [f"[{l:+.4f}, {h:+.4f}]" for l, h in zip(exp_sum["ci_95_low"], exp_sum["ci_95_high"])],
        "p-value": [format_p_value(p, bool(d)) for p, d in zip(exp_sum["p_value"], is_det_col)],
        "Stat. Sig. (5%)": ["Yes" if s else "No" for s in exp_sum["stat_sig_5pct"]],
    })
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    col_l, col_r = st.columns(2)
    with col_l:
        itt_only = exp_sum[exp_sum["framework"] == "ITT (All Assigned Users)"]
        rel_low = (
            itt_only["rel_ci_95_low"]
            if "rel_ci_95_low" in itt_only.columns
            else itt_only["ci_95_low"] / itt_only["control"] * 100.0
        )
        rel_high = (
            itt_only["rel_ci_95_high"]
            if "rel_ci_95_high" in itt_only.columns
            else itt_only["ci_95_high"] / itt_only["control"] * 100.0
        )
        fig_ci = go.Figure(
            go.Scatter(
                x=itt_only["rel_lift_pct"],
                y=itt_only["metric"],
                mode="markers",
                marker=dict(size=10, color=np.where(itt_only["abs_diff"] >= 0, sem["positive"], sem["negative"])),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=rel_high - itt_only["rel_lift_pct"],
                    arrayminus=itt_only["rel_lift_pct"] - rel_low,
                ),
            )
        )
        fig_ci.add_vline(x=0, line_dash="dash", line_color=sem["muted"])
        fig_ci.update_layout(title="ITT Relative Treatment Effects with 95% Relative Lift CIs (%)", xaxis_title="Relative Lift (%)")
        st.plotly_chart(apply_chart_theme(fig_ci, 340, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    with col_r:
        fig_wk = go.Figure(
            go.Scatter(
                x=exp_wk["post_launch_week"],
                y=exp_wk["rel_lift_pct"],
                mode="lines+markers+text",
                text=[f"{v:+.2f}%" for v in exp_wk["rel_lift_pct"]],
                textposition="top center",
                line=dict(color=sem["night"], width=2.5),
            )
        )
        fig_wk.add_hline(y=0, line_dash="dash", line_color=sem["muted"])
        fig_wk.update_layout(
            title="Weekly Treatment Lift in Night Orders / Assigned User (%)",
            xaxis=dict(title="Post-Launch Week", dtick=1),
            yaxis_title="Relative Lift (%)",
        )
        st.plotly_chart(apply_chart_theme(fig_wk, 340, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    st.markdown(
        "**Statistical & Business Interpretation:** Free delivery achieved 100% compliance (₹0 vs ₹25) and drove a statistically significant "
        "increase in night orders per user (**+14.85%**, $p = 1.66 \\times 10^{-10}$). However, there is **insufficient statistical evidence** "
        "of higher night conversion ($p = 0.3773$) or higher AOV ($p = 0.6923$). Weekly lift shows an **overall declining trend** from **+36.57%** "
        "in Week 1 to **−0.03%** in Week 8 (with temporary increases in Weeks 4 and 6; Week 8 − Week 1 customer-level difference is **−0.0291 orders/user**, "
        "$p = 1.69 \\times 10^{-12}$), where novelty is a plausible explanation. Estimated incremental variable impact (**−₹2.63 L**) is distinct from "
        "observed network night losses (**−₹6.32 L**). **Recommendation:** Discontinue blanket free night delivery."
    )


# ==============================================================================
# PAGE 4 — CUSTOMER BEHAVIOUR
# ==============================================================================
def render_customer_behaviour(full_data: dict[str, Any], theme_name: str = "dark") -> None:
    sem = get_semantic_colors(theme_name)
    st.markdown("### Customer Behaviour — Observational vs. Causal Evidence")
    st.info(
        "**Methodological Separation:** Observational comparisons (Night users vs. Non-night users) reflect customer self-selection, "
        "whereas randomised experiment comparisons (`free_delivery` vs. `control`) isolate causal treatment effects."
    )

    obs = full_data["beh_obs"]
    causal = full_data["beh_causal"]

    night_row = obs[obs["is_night_user"] == True].iloc[0]
    non_row = obs[obs["is_night_user"] == False].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Post-Launch Night Customers", format_indian_number(night_row["customers"]))
    c2.metric("Night Buyer Repeat Rate", "85.72%")
    c3.metric("Night Users: Pre → Post Day Orders", f"{night_row['pre_day_orders_per_user']:.2f} → {night_row['post_day_orders_per_user']:.2f}")
    c4.metric("Non-Night Users: Pre → Post Day Orders", f"{non_row['pre_day_orders_per_user']:.2f} → {non_row['post_day_orders_per_user']:.2f}")

    obs_display = pd.DataFrame({
        "Customer Segment": np.where(obs["is_night_user"], "Night Users (Post-Launch)", "Non-Night Users"),
        "Customers": obs["customers"].astype(int),
        "Pre-Launch Day Orders / User": obs["pre_day_orders_per_user"].round(4),
        "Post-Launch Day Orders / User": obs["post_day_orders_per_user"].round(4),
        "Day Orders Change": obs["day_orders_change"].round(4),
        "Post-Launch Day GMV / User (INR)": obs["post_day_gmv_per_user"].round(2),
        "Post-Launch Day Var. Contrib / User (INR)": obs["post_day_var_contrib_per_user"].round(2),
        "Day Repeat Rate (%)": obs["post_day_repeat_rate_pct"].round(2),
    })

    causal_display = pd.DataFrame({
        "Metric": causal["metric"],
        "Free Delivery": causal["free_delivery"].round(4),
        "Control": causal["control"].round(4),
        "Difference": causal["abs_diff"].round(4),
        "p-value": [format_p_value(p) for p in causal["p_value"]],
        "Stat. Sig. (5%)": ["Yes" if s else "No" for s in causal["stat_sig_5pct"]],
    })

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Observational: Night Users vs. Non-Night Users")
        st.dataframe(obs_display, use_container_width=True, hide_index=True)

        oe = full_data["orders_econ"]
        freq = oe[oe["is_post_launch"] & oe["is_night"]].groupby("customer_id").size().clip(upper=10).value_counts().sort_index()
        fig_freq = px.bar(
            x=[f"{i}+" if i == 10 else str(i) for i in freq.index],
            y=freq.values,
            title="Night Order Frequency Distribution (Post-Launch Buyers)",
            labels={"x": "Night Orders Placed", "y": "Customers"},
            color_discrete_sequence=[sem["night"]],
        )
        st.plotly_chart(apply_chart_theme(fig_freq, 320, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    with col2:
        st.markdown("#### Randomised Experiment: Daytime & Total Contribution")
        st.dataframe(causal_display, use_container_width=True, hide_index=True)
        st.markdown(
            "**Interpretation:** Night users placed slightly more *pre-launch* daytime orders (`3.45` vs `3.40`), indicating mild pre-existing "
            "selection differences. The observed 85.72% repeat rate does not establish that night delivery caused long-term habit formation. "
            "In the randomised experiment, the daytime order difference (+0.0326 orders/user, $p = 0.2752$) provides **insufficient statistical evidence** "
            "of either daytime cannibalisation or a positive halo effect. Total Day + Night variable contribution is **−₹7.47/user** lower under free delivery ($p = 0.0204$)."
        )


# ==============================================================================
# PAGE 5 — DEMAND FORECAST
# ==============================================================================
def render_demand_forecast(full_data: dict[str, Any], theme_name: str = "dark") -> None:
    sem = get_semantic_colors(theme_name)
    st.markdown("### 4-Week Night Demand Forecast (2026-11-23 to 2026-12-20)")
    st.caption("Network-wide 28-day demand projection following the 56-day post-launch history.")

    hist = full_data["fc_history"]
    cv = full_data["fc_comparison"]
    fc = full_data["fc_28d"]
    wk_fc = full_data["fc_weekly"]
    tot_fc = full_data["fc_total"].iloc[0]

    best_model = str(cv.iloc[0]["model"])
    total_28d = float(tot_fc["total_forecast_orders"])
    expected_net_28d = float(tot_fc["expected_net_contrib"])
    be_daily_cont = float(fc["breakeven_daily_continuous"].iloc[0])
    be_daily_op = int(fc["breakeven_daily_operational"].iloc[0])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", best_model)
    c2.metric("7-Day Rolling CV Accuracy", f"{cv.iloc[0]['wape_pct']:.2f}% WAPE (MAE {cv.iloc[0]['mae']:.2f})")
    c3.metric("28-Day Point Forecast", format_indian_number(total_28d, 0))
    c4.metric("Projected 28-Day Net Contrib", format_inr(expected_net_28d))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["order_date"], y=hist["night_orders"], mode="lines+markers", name="Historical (56d)", line=dict(color=sem["muted"])))
    fig.add_trace(go.Scatter(x=fc["order_date"], y=fc["forecast_orders"], mode="lines+markers", name=f"Forecast ({best_model})", line=dict(color=sem["night"])))
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc["order_date"], fc["order_date"][::-1]]),
            y=pd.concat([fc["upper_95"], fc["lower_95"][::-1]]),
            fill="toself",
            fillcolor=sem["interval_fill"],
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Prediction Interval",
        )
    )
    fig.add_vline(x="2026-11-23", line_dash="dot", line_color=sem["muted"])
    fig.add_hline(y=be_daily_op, line_dash="dash", line_color=sem["breakeven"], annotation_text=f"Operational Break-Even: {be_daily_op}/day")
    fig.update_layout(title="Historical Night Demand & 28-Day Forecast vs. Break-Even", yaxis_title="Daily Night Orders")
    st.plotly_chart(apply_chart_theme(fig, 400, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Rolling Cross-Validation Model Comparison (h = 7)")
        cv_disp = pd.DataFrame({
            "Model": cv["model"],
            "CV Folds": cv["cv_folds"],
            "MAE (orders/day)": cv["mae"],
            "WAPE (%)": cv["wape_pct"],
        })
        st.dataframe(cv_disp, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### Weekly Forecast Totals (Joint 95% Simulation PIs)")
        wk_disp = pd.DataFrame({
            "Date Range": wk_fc["date_range"],
            "Point Forecast": wk_fc["forecast_orders"].round(1),
            "95% PI Low": wk_fc["lower_95"].round(1),
            "95% PI High": wk_fc["upper_95"].round(1),
            "Projected Net Contrib (INR)": wk_fc["expected_net_contrib"].round(2),
        })
        st.dataframe(wk_disp, use_container_width=True, hide_index=True)

    st.info(
        f"**Forecast & Uncertainty Notes:** Based on 56 historical post-launch days, **{best_model}** achieved the lowest 7-day rolling WAPE "
        f"(**{cv.iloc[0]['wape_pct']:.2f}%**); this 7-day validation metric does not guarantee the same accuracy across the full 28-day horizon. "
        f"Aggregate 28-day joint 95% PI (from 5,000 simulated state-space paths): **{tot_fc['total_lower_95']:,.0f}** to **{tot_fc['total_upper_95']:,.0f}** orders. "
        f"At ~506 orders/day vs. **{be_daily_cont:.1f} continuous** (**{be_daily_op} operational**) break-even orders/day, projected 28-day net contribution "
        f"under constant unit economics is **{format_inr(expected_net_28d)}**."
    )


# ==============================================================================
# PAGE 6 — DATA QUALITY & SQL
# ==============================================================================
def render_data_quality_sql(full_data: dict[str, Any], theme_name: str = "dark") -> None:
    sem = get_semantic_colors(theme_name)
    st.markdown("### Data Quality Audit & Official SQL Business Questions")
    tab1, tab2 = st.tabs(["Data Quality & Reconciliation", "12 Official Business Questions"])

    with tab1:
        audit = full_data["cleaning_audit"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Transaction Rows", "3,40,249")
        c2.metric("Clean Delivered Orders", "3,16,981")
        c3.metric("Total Duplicates Removed", "3,702")
        c4.metric("Raw UTC Timestamps", "1,02,224")

        audit_disp = pd.DataFrame({
            "Step": audit["step_number"],
            "Type": audit["step_type"],
            "Cleaning Operation": audit["cleaning_operation"],
            "Rows Before": audit["rows_before"],
            "Rows Affected": audit["rows_affected"],
            "Rows Removed": audit["rows_removed"],
            "Rows After": audit["rows_after"],
            "Validation": audit["validation_result"],
        })
        st.dataframe(audit_disp, use_container_width=True, hide_index=True)
        st.markdown(
            "**Raw vs. Sequential Counts & Refund Reconciliation:** "
            "Raw issues overlap across rows — **1,02,224** raw UTC timestamps (**1,02,044** converted after exact dedup), "
            "**917** raw test rows (**900** removed after dedup), **1,02,359** raw non-canonical city rows (**1,02,281** corrected after exact dedup), "
            "and **3,702** total duplicate rows (**1,133** exact + **2,569** near-duplicate transaction IDs). "
            "All **10,005** unique `-R` refund rows occurred **6.0 hours** after their original delivered order "
            "(**3,845** crossing calendar dates, **4,303** crossing Night/Day boundaries, **33** crossing the launch boundary) "
            "and are attributed strictly to the original order."
        )

    with tab2:
        st.caption("Official answers are computed directly by DuckDB SQL and remain independent of sidebar filters.")
        ans = full_data["answer_table"]
        st.download_button(
            "Download Official Answer Table (CSV)",
            data=ans.to_csv(index=False).encode("utf-8"),
            file_name="zippto_answer_table.csv",
            mime="text/csv",
        )
        for _, row in ans.iterrows():
            with st.container(border=True):
                q_num = int(row["question_number"])
                st.markdown(f"**Q{q_num}. {row['original_question']}**")
                st.markdown(f"**Answer:** `{row['actual_calculated_answer']}` ({row['units']}) — {row['short_interpretation']}")
                with st.expander(f"View & Copy SQL (Q{q_num})"):
                    st.code(row["sql_query"], language="sql")

        st.markdown("#### Reserved: AI Judgment & Verification Log")
        st.caption("Space reserved for documenting manual AI output reviews and corrections prior to final submission.")
