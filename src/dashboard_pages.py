"""Modular page renderers for the Zippto Night Owl Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.dashboard_utils import (
    apply_chart_theme,
    format_indian_number,
    format_inr,
    format_p_value,
    get_semantic_colors,
    run_interactive_simulation,
)
from src.economics_enhancements import (
    STRATEGY_ORDER,
    build_breakeven_heatmap_data,
    build_store_strategy_table,
)
from src.ui.components import (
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
    from src.ui.components import _navigate_to

    t = get_theme(theme_name)
    sem = get_semantic_colors(theme_name)

    if df.empty:
        render_page_header("Unit Economics", theme_name=theme_name)
        _empty_state()
        return

    d_min = pd.to_datetime(df["order_date"].min()).strftime("%d %b")
    d_max = pd.to_datetime(df["order_date"].max()).strftime("%d %b %Y")
    time_vals = sorted(df["time_period"].unique().tolist())
    scope_lbl = time_vals[0] if len(time_vals) == 1 else "All hours"
    render_page_header(
        "Unit Economics",
        subtitle=f"{d_min} – {d_max} · {scope_lbl} · {format_indian_number(len(df))} delivered orders",
        theme_name=theme_name,
    )

    # Compute featured insight values dynamically on active scope
    n_orders = len(df)
    pre_fixed_cpo = float(df["contribution_before_store_cost"].sum()) / n_orders
    fixed_total = float(sn["fixed_store_cost"].sum()) if (can_allocate_fixed and scope_lbl != "Day") else 0.0
    alloc_cpo = fixed_total / n_orders
    final_cpo = pre_fixed_cpo - alloc_cpo

    if final_cpo < 0:
        hero_headline = "Fixed store overhead turns positive order margins negative."
        hero_accent = t["negative"]
        hero_tint = t["neg_tint"]
    elif can_allocate_fixed:
        hero_headline = "Selected orders are contribution-positive after allocated costs."
        hero_accent = t["positive"]
        hero_tint = t["pos_tint"]
    else:
        hero_headline = "Showing variable contribution before fixed night-store overhead."
        hero_accent = t["primary"]
        hero_tint = t["elevated"]

    st.markdown(
        f'<div style="background:linear-gradient(135deg, {t["surface"]} 0%, {hero_tint} 100%);'
        f'border:1px solid {t["border"]};border-radius:18px;padding:18px 22px;margin-bottom:14px;'
        f'display:grid;grid-template-columns:1.6fr 1fr 1fr 1fr;gap:16px;align-items:center;">'
        f'<div>'
        f'<div style="font-size:0.98rem;font-weight:600;color:{t["text"]};margin-bottom:4px;">{hero_headline}</div>'
        f'<div style="font-size:0.80rem;color:{t["text_muted"]};">Official formula: 22% × (GMV − discount) + delivery fee − rider − packaging − store cost.</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:16px;">'
        f'<div style="font-size:0.74rem;color:{t["text_muted"]};">Before store cost</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["positive"] if pre_fixed_cpo >= 0 else t["negative"]};">{format_inr(pre_fixed_cpo)}/order</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:16px;">'
        f'<div style="font-size:0.74rem;color:{t["text_muted"]};">Allocated store cost</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["text"]};">{"-" if alloc_cpo > 0 else ""}{format_inr(alloc_cpo)}/order</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:16px;">'
        f'<div style="font-size:0.74rem;color:{t["text_muted"]};">Final contribution</div>'
        f'<div class="z-kpi-value" style="font-size:1.45rem;font-weight:700;color:{hero_accent};">{format_inr(final_cpo)}/order</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Row 1: Waterfall & Hourly Performance (equal-height rounded panels)
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            render_section_header("Contribution waterfall", f"Average {scope_lbl.lower()} order (INR)", theme_name=theme_name)
            vals = [
                float(df["goods_margin"].sum()) / n_orders,
                float(df["delivery_fee"].sum()) / n_orders,
                -float(df["rider_cost"].sum()) / n_orders,
                -float(df["packaging_cost"].sum()) / n_orders,
                -alloc_cpo,
            ]
            final_v = sum(vals)
            fig_wf = go.Figure(
                go.Waterfall(
                    measure=["relative"] * 5 + ["total"],
                    x=["Goods margin", "Delivery fee", "Rider", "Packaging", "Store cost", "Final"],
                    y=vals + [final_v],
                    text=[f"₹{v:+.2f}" for v in vals] + [f"{'+' if final_v >= 0 else ''}₹{final_v:.2f}"],
                    textposition="outside",
                    cliponaxis=False,
                    increasing={"marker": {"color": sem["positive"]}},
                    decreasing={"marker": {"color": sem["negative"]}},
                    totals={"marker": {"color": sem["positive"] if final_v >= 0 else sem["negative"]}},
                )
            )
            fig_wf.add_hline(y=0, line_dash="dash", line_color=sem["muted"])
            fig_wf.update_layout(margin=dict(l=12, r=12, t=22, b=14), yaxis_title="INR / order", showlegend=False)
            apply_chart_theme(fig_wf, height=320, theme_name=theme_name)
            st.plotly_chart(fig_wf, use_container_width=True, config={"displayModeBar": False})

    with col2:
        with st.container(border=True):
            # Dynamically restrict x-axis hours to active scope (Night: 00-03, Day: 04-23, All: 00-23)
            if scope_lbl == "Night":
                hour_range = [0, 1, 2, 3]
                hr_sub = "Midnight–04:00 IST (hours 00–03)"
            elif scope_lbl == "Day":
                hour_range = list(range(4, 24))
                hr_sub = "04:00–23:59 IST (04–05 have zero orders)"
            else:
                hour_range = list(range(24))
                hr_sub = "00:00–23:59 IST (04–05 have zero orders)"

            render_section_header("Hourly performance", hr_sub, theme_name=theme_name)
            hr_obs = (
                df.groupby("order_hour", as_index=False)
                .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
            )
            hr_full = pd.DataFrame({"order_hour": hour_range}).merge(hr_obs, on="order_hour", how="left")
            hr_full["orders"] = hr_full["orders"].fillna(0).astype(int)
            hr_full["var_cpo"] = np.where(hr_full["orders"] > 0, hr_full["pre_fixed"] / hr_full["orders"], np.nan)
            x_labels = [f"{h:02d}" for h in hr_full["order_hour"]]

            fig_hr = make_subplots(specs=[[{"secondary_y": True}]])
            fig_hr.add_trace(
                go.Bar(
                    x=x_labels,
                    y=hr_full["orders"],
                    name="Orders",
                    marker_color=sem["bar_bg"],
                    hovertemplate="<b>%{x}:00 IST</b><br>Orders: %{y:,}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_hr.add_trace(
                go.Scatter(
                    x=x_labels,
                    y=hr_full["var_cpo"],
                    name="Pre-fixed ₹/order",
                    mode="lines+markers",
                    connectgaps=False,
                    line=dict(color=sem["night"], width=2.5),
                    marker=dict(size=7, color=sem["night"]),
                    hovertemplate="<b>%{x}:00 IST</b><br>Pre-fixed margin: ₹%{y:,.2f}<extra></extra>",
                ),
                secondary_y=True,
            )
            fig_hr.update_layout(
                margin=dict(l=12, r=12, t=22, b=14),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(type="category", title="Hour (IST)"),
            )
            fig_hr.update_yaxes(title_text="Orders", secondary_y=False)
            fig_hr.update_yaxes(title_text="₹ / order", tickprefix="₹", secondary_y=True)
            apply_chart_theme(fig_hr, height=320, theme_name=theme_name)
            st.plotly_chart(fig_hr, use_container_width=True, config={"displayModeBar": False})

    # Row 2: Store profitability (break-even grouped by city)
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    full_sn = full_data["store_night_econ"]
    cost_per_night = float(full_data["cost_sheet"]["night_store_cost_per_store_per_night_inr"])
    be_df = calculate_store_breakeven(full_sn, fixed_cost_per_store_night=cost_per_night).sort_values(["city", "total_8wk_contribution"], ascending=[True, False])

    with st.container(border=True):
        s_hdr, s_m1, s_m2, s_m3 = st.columns([2.2, 1.0, 1.0, 1.0], vertical_alignment="center")
        with s_hdr:
            render_section_header("Store profitability", "Night-enabled stores · 56 post-launch operating nights", theme_name=theme_name)
        s_m1.markdown(f'<div style="text-align:right;"><div style="font-size:0.72rem;color:{t["text_muted"]};">Fixed night cost</div><div class="z-kpi-value" style="font-size:1.15rem;font-weight:700;color:{t["text"]};">{format_inr(float(full_sn["fixed_store_cost"].sum()), compact=True)}</div></div>', unsafe_allow_html=True)
        s_m2.markdown(f'<div style="text-align:right;"><div style="font-size:0.72rem;color:{t["text_muted"]};">Profitable stores</div><div class="z-kpi-value" style="font-size:1.15rem;font-weight:700;color:{t["positive"]};">{int((be_df["total_8wk_contribution"] > 0).sum())} / {len(be_df)}</div></div>', unsafe_allow_html=True)
        s_m3.markdown(f'<div style="text-align:right;"><div style="font-size:0.72rem;color:{t["text_muted"]};">Store-nights</div><div class="z-kpi-value" style="font-size:1.15rem;font-weight:700;color:{t["text"]};">{len(full_sn):,}</div></div>', unsafe_allow_html=True)

        be_df["short_label"] = be_df["store_id"] + " (" + be_df["city"].str[:3] + ")"
        fig_be = go.Figure()
        fig_be.add_trace(
            go.Bar(
                x=be_df["short_label"],
                y=be_df["actual_avg_orders_per_night"],
                name="Actual avg orders/night",
                marker_color=np.where(be_df["total_8wk_contribution"] > 0, sem["positive"], sem["negative"]),
                hovertemplate="<b>%{x}</b><br>Actual: %{y:.1f} orders/night<extra></extra>",
            )
        )
        fig_be.add_trace(
            go.Scatter(
                x=be_df["short_label"],
                y=be_df["breakeven_orders_per_night"],
                name="Required break-even/night",
                mode="markers",
                marker=dict(size=10, symbol="line-ew-open", line=dict(width=3, color=sem["breakeven"])),
                hovertemplate="<b>%{x}</b><br>Break-even: %{y:.0f} orders/night<extra></extra>",
            )
        )
        apply_chart_theme(fig_be, height=320, theme_name=theme_name)
        fig_be.update_layout(
            margin=dict(l=12, r=12, t=20, b=16),
            yaxis_title="Orders / night",
            xaxis_tickangle=-25,
        )
        st.plotly_chart(fig_be, use_container_width=True, config={"displayModeBar": False})

        with st.expander("Detailed store-night reconciliation"):
            recon_disp = pd.DataFrame({
                "Store": be_df["store_id"],
                "City": be_df["city"],
                "Nights": be_df["operating_nights"],
                "Night Orders": [format_indian_number(v) for v in be_df["total_night_orders"]],
                "Avg / Night": [f"{v:.2f}" for v in be_df["actual_avg_orders_per_night"]],
                "Break-Even": [f"{int(v)}" if not pd.isna(v) else "N/A" for v in be_df["breakeven_orders_per_night"]],
                "8-Week Fixed Cost": [format_inr(v) for v in be_df["total_fixed_cost"]],
                "8-Week Contribution": [format_inr(v) for v in be_df["total_8wk_contribution"]],
                "Status": [
                    render_status_badge("Profitable" if v > 0 else "Loss", "positive" if v > 0 else "negative", theme_name)
                    for v in be_df["total_8wk_contribution"]
                ],
            })
            st.caption(
                f"Expected store-nights: **{len(full_sn):,}** | Observed with orders: **{int((full_sn['night_order_count'] > 0).sum()):,}** | "
                f"Zero-order store-nights: **{int(full_sn['is_zero_order_night'].sum()):,}** (unallocated cost: {format_inr(float(full_sn['unallocated_store_cost'].sum()))})."
            )
            render_styled_table(recon_disp)

    # Row 2b: Store Strategy — Decision Engine
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    strategy_df = build_store_strategy_table(full_sn, fixed_cost_per_store_night=cost_per_night)
    cat_tone_map = {
        "Maintain": ("positive", t["positive"]),
        "Optimise": ("neutral", t["secondary"]),
        "Restructure": ("neutral", t["highlight"]),
        "Review Operations": ("negative", t["negative"]),
    }

    with st.container(border=True):
        render_section_header(
            "Store strategy",
            "Decision-support guidance across all 16 night-enabled stores · proposed management rules",
            theme_name=theme_name,
        )
        cat_counts = strategy_df["recommendation"].value_counts().to_dict()
        sc_cols = st.columns(4, gap="small")
        for idx, cat in enumerate(STRATEGY_ORDER):
            _, accent = cat_tone_map[cat]
            cnt = int(cat_counts.get(cat, 0))
            sc_cols[idx].markdown(
                f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};'
                f'border-left:3px solid {accent};border-radius:12px;padding:12px 14px;margin-bottom:10px;">'
                f'<div style="font-size:0.72rem;color:{t["text_muted"]};font-weight:500;">{cat}</div>'
                f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{accent};margin-top:2px;">{cnt} '
                f'<span style="font-size:0.76rem;font-weight:500;color:{t["text_muted"]};">stores</span></div></div>',
                unsafe_allow_html=True,
            )

        sf1, sf2, sf3 = st.columns([1.4, 1.6, 1.4], gap="small")
        city_opts = sorted(strategy_df["city"].unique().tolist())
        sel_strat_cities = sf1.multiselect("Filter city", city_opts, placeholder="All cities", key="ue_strat_city")
        sel_strat_cats = sf2.multiselect("Filter recommendation", list(STRATEGY_ORDER), placeholder="All actions", key="ue_strat_cat")
        sort_choice = sf3.selectbox(
            "Sort by",
            ["Contribution (Low → High)", "Contribution (High → Low)", "Required Growth % (High → Low)", "Avg Orders / Night (High → Low)", "Store ID (A → Z)"],
            key="ue_strat_sort",
        )

        strat_view = strategy_df.copy()
        if sel_strat_cities:
            strat_view = strat_view[strat_view["city"].isin(sel_strat_cities)]
        if sel_strat_cats:
            strat_view = strat_view[strat_view["recommendation"].isin(sel_strat_cats)]

        if sort_choice == "Contribution (Low → High)":
            strat_view = strat_view.sort_values("total_contribution", ascending=True)
        elif sort_choice == "Contribution (High → Low)":
            strat_view = strat_view.sort_values("total_contribution", ascending=False)
        elif sort_choice == "Required Growth % (High → Low)":
            strat_view = strat_view.sort_values("required_demand_growth_pct", ascending=False, na_position="first")
        elif sort_choice == "Avg Orders / Night (High → Low)":
            strat_view = strat_view.sort_values("avg_orders_per_night", ascending=False)
        else:
            strat_view = strat_view.sort_values("store_id", ascending=True)

        if strat_view.empty:
            st.caption("No stores match the selected strategy filters.")
        else:
            strat_disp = pd.DataFrame({
                "Store": strat_view["store_id"],
                "City": strat_view["city"],
                "Night Orders": [format_indian_number(v) for v in strat_view["total_night_orders"]],
                "Avg / Night": [f"{v:.1f}" for v in strat_view["avg_orders_per_night"]],
                "Var. Contrib / Order": [format_inr(v) if pd.notna(v) else "N/A" for v in strat_view["variable_contrib_per_order"]],
                "Fixed / Night": [format_inr(v, decimals=0) for v in strat_view["fixed_cost_per_night"]],
                "Break-Even": [f"{int(v)}" if pd.notna(v) else "N/A" for v in strat_view["breakeven_orders_per_night"]],
                "Order Gap": [f"+{v:.1f}" if pd.notna(v) and v > 0 else ("0" if pd.notna(v) else "N/A") for v in strat_view["order_gap_to_breakeven"]],
                "Req. Growth": [f"{v:.1f}%" if pd.notna(v) else "N/A" for v in strat_view["required_demand_growth_pct"]],
                "Total Contrib": [format_inr(v) for v in strat_view["total_contribution"]],
                "Action": [
                    render_status_badge(rec, cat_tone_map[rec][0], theme_name)
                    for rec in strat_view["recommendation"]
                ],
                "Why": [
                    f'<div style="white-space:normal;min-width:210px;max-width:280px;line-height:1.35;font-size:0.78rem;">{exp}</div>'
                    for exp in strat_view["explanation"]
                ],
            })
            render_styled_table(strat_disp)

        with st.expander("Store strategy methodology & formulas"):
            st.markdown(
                """- **Break-even orders / night** = `CEIL(Fixed cost per night / Variable contribution per order)`
- **Required additional orders** = `MAX(0, Break-even orders − Average orders per night)`
- **Required demand growth (%)** = `(Required additional orders / Average orders per night) × 100`
- **Proposed management rules** (decision-support thresholds, *not* statistically derived conclusions):
  - **Maintain**: Total contribution ≥ ₹0
  - **Optimise**: Loss-making, requiring ≤ 10% demand growth
  - **Restructure**: Loss-making, requiring > 10% and ≤ 30% demand growth
  - **Review Operations**: Requiring > 30% demand growth, zero night demand, or non-positive variable contribution per order
- All eligible operating nights (including zero-order nights) are retained. Actions provide decision-support guidance rather than automatic permanent closure recommendations."""
            )

    # Row 3: Signature What-If Simulator Bento Panel
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    all_oe = full_data["orders_econ"]
    base_post_night = all_oe[all_oe["is_post_launch"] & all_oe["is_night"] & all_oe["night_enabled"]]
    total_fixed_network = float(full_sn["fixed_store_cost"].sum())

    with st.container(border=True):
        render_section_header(
            "What-if simulator",
            "8-week post-launch night network · 29,343 baseline orders · ₹20.61 L fixed store cost",
            theme_name=theme_name,
        )
        sim_l, sim_r = st.columns([1.05, 1.35], gap="large")
        with sim_l:
            d_pct = st.slider("Demand growth (%)", -20, 100, 25, step=5, key="ue_sim_d")
            r_pct = st.slider("Rider cost reduction (%)", 0, 40, 10, step=2, key="ue_sim_r")
            f_pct = st.slider("Fixed store cost reduction (%)", 0, 50, 0, step=5, key="ue_sim_f")
            extra_fee = st.slider("Additional delivery fee (₹)", 0, 30, 0, step=5, key="ue_sim_fee")

        sim = run_interactive_simulation(base_post_night, total_fixed_network, d_pct, r_pct, f_pct, extra_fee)
        status_badge = render_status_badge(
            "Profitable" if sim["achieves_breakeven"] else "Below break-even",
            "positive" if sim["achieves_breakeven"] else "negative",
            theme_name,
        )
        gap_str = f"{sim['remaining_order_gap']:,}" if not pd.isna(sim["remaining_order_gap"]) else "N/A"
        imp_color = t["positive"] if sim["improvement"] >= 0 else t["negative"]
        sim_color = t["positive"] if sim["sim_contrib"] >= 0 else t["negative"]

        with sim_r:
            st.markdown(
                f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;height:100%;align-content:center;">'
                f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-radius:14px;padding:16px 18px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
                f'<span style="font-size:0.76rem;color:{t["text_muted"]};">Simulated contribution</span>{status_badge}</div>'
                f'<div class="z-kpi-value" style="font-size:1.65rem;font-weight:700;color:{sim_color};">{format_inr(sim["sim_contrib"], compact=True)}</div>'
                f'<div style="font-size:0.74rem;color:{t["text_muted"]};margin-top:2px;">Baseline: {format_inr(sim["base_contrib"], compact=True)}</div>'
                f'</div>'
                f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-radius:14px;padding:16px 18px;">'
                f'<div style="font-size:0.76rem;color:{t["text_muted"]};margin-bottom:6px;">Improvement vs baseline</div>'
                f'<div class="z-kpi-value" style="font-size:1.65rem;font-weight:700;color:{imp_color};">{"+" if sim["improvement"] >= 0 else ""}{format_inr(sim["improvement"], compact=True)}</div>'
                f'<div style="font-size:0.74rem;color:{t["text_muted"]};margin-top:2px;">Over 8 post-launch weeks</div>'
                f'</div>'
                f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-radius:14px;padding:16px 18px;">'
                f'<div style="font-size:0.76rem;color:{t["text_muted"]};margin-bottom:6px;">Projected margin / order</div>'
                f'<div class="z-kpi-value" style="font-size:1.50rem;font-weight:700;color:{sim_color};">{format_inr(sim["sim_cpo"])}</div>'
                f'<div style="font-size:0.74rem;color:{t["text_muted"]};margin-top:2px;">Baseline: {format_inr(sim["base_cpo"])}</div>'
                f'</div>'
                f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-radius:14px;padding:16px 18px;">'
                f'<div style="font-size:0.76rem;color:{t["text_muted"]};margin-bottom:6px;">Remaining order gap</div>'
                f'<div class="z-kpi-value" style="font-size:1.50rem;font-weight:700;color:{t["text"]};">{gap_str}</div>'
                f'<div style="font-size:0.74rem;color:{t["text_muted"]};margin-top:2px;">Additional orders needed to break even</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

        with st.expander("Simulation assumptions"):
            st.markdown(
                """- Demand-growth scenarios hold basket mix, AOV, discounts, and variable per-order costs constant while keeping fixed night-store costs unchanged.
- Additional delivery fee scenarios hold order demand constant; actual customer price elasticity is not estimated here.
- Hypothetical outputs are unit-economics simulations, not forecasts or causal predictions."""
            )

    # Row 4: Break-Even Sensitivity Heatmap
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    hm_orders = df[df["is_night"] & df["night_enabled"]] if scope_lbl != "Day" else df.iloc[0:0]
    hm_fixed = float(sn["fixed_store_cost"].sum()) if (can_allocate_fixed and scope_lbl != "Day") else total_fixed_network
    if hm_orders.empty or not can_allocate_fixed or scope_lbl == "Day":
        hm_orders = base_post_night
        hm_fixed = total_fixed_network
        hm_scope_note = "Full 8-week post-launch night network (fixed overhead applies only to night-enabled stores)"
    else:
        active_cities_hm = sorted(hm_orders["city"].unique().tolist())
        city_txt = ", ".join(active_cities_hm) if len(active_cities_hm) < 4 else "All 4 cities"
        hm_scope_note = f"{city_txt} · {format_indian_number(len(hm_orders))} baseline night orders · {format_inr(hm_fixed, compact=True)} fixed cost"

    hm = build_breakeven_heatmap_data(hm_orders, hm_fixed)

    with st.container(border=True):
        render_section_header(
            "What Would Make Night Delivery Profitable?",
            f"Break-even sensitivity heatmap · {hm_scope_note}",
            theme_name=theme_name,
        )
        x_labels_hm = [f"{d:+d}%" for d in hm["demand_changes"]]
        y_labels_hm = [f"+₹{f}" for f in hm["fee_steps"]]

        # Diverging scale centered strictly at ₹0 (red = negative, neutral around 0, green = positive)
        def _fmt_hm_cell(v: float) -> str:
            av = abs(float(v))
            s = "−" if v < 0 else ("+" if v > 0 else "")
            if av >= 1e7:
                return f"{s}₹{av / 1e7:.1f}Cr"
            if av >= 1e5:
                return f"{s}₹{av / 1e5:.2f}L"
            if av >= 1e3:
                return f"{s}₹{av / 1e3:.0f}k"
            return f"{s}₹{av:.0f}"

        z_vals = hm["z_contrib"]
        z_abs = max(float(np.max(np.abs(z_vals))), 1.0)
        text_labels = [[_fmt_hm_cell(v) for v in row] for row in z_vals]
        customdata = np.stack([hm["z_orders"], hm["z_cpo"]], axis=-1)

        if theme_name == "dark":
            neutral_hex = "#23283A"
            neg_hex = "#D65B68"
            pos_hex = "#2EA97F"
        else:
            neutral_hex = "#F1F3F8"
            neg_hex = "#CE4052"
            pos_hex = "#087F5B"

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=hm["demand_changes"],
                y=hm["fee_steps"],
                zmin=-z_abs,
                zmid=0.0,
                zmax=z_abs,
                colorscale=[[0.0, neg_hex], [0.5, neutral_hex], [1.0, pos_hex]],
                text=text_labels,
                texttemplate="%{text}",
                textfont=dict(size=10, color=t["text"]),
                customdata=customdata,
                hovertemplate=(
                    "<b>Demand change: %{x:+d}%</b> · <b>Extra fee: +₹%{y}</b><br>"
                    "Projected orders: %{customdata[0]:,.0f}<br>"
                    "Total contribution: ₹%{z:,.0f}<br>"
                    "Contribution / order: ₹%{customdata[1]:,.2f}"
                    "<extra></extra>"
                ),
                colorbar=dict(
                    title=dict(text="Total Contrib (₹)", font=dict(color=t["text_muted"], size=11)),
                    tickfont=dict(color=t["text_muted"], size=10),
                ),
                xgap=2,
                ygap=2,
            )
        )

        # Highlight break-even boundary line where mathematically within plotted range
        if hm["boundary_demand"]:
            fig_hm.add_trace(
                go.Scatter(
                    x=hm["boundary_demand"],
                    y=hm["boundary_fee"],
                    mode="lines",
                    name="Break-even (₹0)",
                    line=dict(color=t["highlight"], width=2.5, dash="dash"),
                    hovertemplate="Break-even: %{x:+.1f}% demand, +₹%{y:.2f} fee<extra></extra>",
                )
            )

        # Highlight current baseline cell (0% demand change, ₹0 extra fee)
        fig_hm.add_shape(
            type="rect",
            x0=-2.5,
            x1=2.5,
            y0=-2.5,
            y1=2.5,
            line=dict(color=t["text"], width=2.5),
            fillcolor="rgba(0,0,0,0)",
        )
        fig_hm.add_annotation(
            x=0,
            y=0,
            text="Baseline",
            showarrow=True,
            arrowhead=2,
            ax=0,
            ay=-28,
            font=dict(size=10, color=t["text"]),
            bgcolor=t["elevated"],
            bordercolor=t["border"],
            borderwidth=1,
            borderpad=3,
        )

        apply_chart_theme(fig_hm, height=380, theme_name=theme_name)
        fig_hm.update_layout(
            margin=dict(l=12, r=12, t=26, b=16),
            xaxis=dict(
                title="Demand change (%)",
                tickvals=hm["demand_changes"],
                ticktext=x_labels_hm,
            ),
            yaxis=dict(
                title="Additional delivery fee / order",
                tickvals=hm["fee_steps"],
                ticktext=y_labels_hm,
            ),
        )
        st.plotly_chart(fig_hm, use_container_width=True, config={"displayModeBar": False})

        # Dynamic summary callouts below heatmap
        min_fee = hm["min_extra_fee_breakeven"]
        min_growth = hm["min_demand_growth_breakeven_pct"]
        fee_txt = f"+{format_inr(min_fee)}/order" if min_fee is not None else "N/A"
        growth_txt = f"+{min_growth:.1f}%" if min_growth is not None else "N/A (non-positive VC)"
        hm_c1, hm_c2, hm_c3 = st.columns([1.0, 1.0, 1.8], gap="medium")
        hm_c1.markdown(
            f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-radius:12px;padding:12px 14px;">'
            f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Min extra fee at current demand</div>'
            f'<div class="z-kpi-value" style="font-size:1.30rem;font-weight:700;color:{t["primary"]};margin-top:2px;">{fee_txt}</div></div>',
            unsafe_allow_html=True,
        )
        hm_c2.markdown(
            f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-radius:12px;padding:12px 14px;">'
            f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Min demand growth at current fees</div>'
            f'<div class="z-kpi-value" style="font-size:1.30rem;font-weight:700;color:{t["secondary"]};margin-top:2px;">{growth_txt}</div></div>',
            unsafe_allow_html=True,
        )
        interp_txt = (
            f"At baseline ({format_inr(hm['baseline_contrib'])}), reaching ₹0 contribution requires either "
            f"**{fee_txt}** in added fees or **{growth_txt}** higher night demand—or a smaller combination of both along the dashed boundary."
            if min_growth is not None
            else "Variable contribution per order is non-positive in this slice, so demand growth alone cannot achieve break-even."
        )
        hm_c3.markdown(
            f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-radius:12px;padding:12px 14px;font-size:0.82rem;color:{t["text"]};line-height:1.42;">'
            f'{interp_txt.replace("**", "")}</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Sensitivity analysis only — not a forecast. Demand and fee changes are independent scenario assumptions; "
            "higher fees may reduce actual demand, and higher volume may require additional rider/store capacity."
        )

    # Centered guided navigation
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([2, 1.5, 2])
    with btn_col:
        st.button(
            "Explore the experiment →",
            key="next_Experiment",
            on_click=_navigate_to,
            args=("Experiment",),
            use_container_width=True,
        )


# ==============================================================================
# PAGE 3 — EXPERIMENT LAB
# ==============================================================================
def render_experiment_lab(full_data: dict[str, Any], theme_name: str = "dark") -> None:
    from src.ui.components import _navigate_to

    t = get_theme(theme_name)
    sem = get_semantic_colors(theme_name)

    exp_sum = full_data["experiment_summary"]
    exp_wk = full_data["experiment_weekly"]

    orders_row = exp_sum[exp_sum["metric"] == "Night orders per assigned user"].iloc[0]
    var_row = exp_sum[exp_sum["metric"] == "Night variable contribution per assigned user (INR)"].iloc[0]
    conv_row = exp_sum[exp_sum["metric"] == "Night conversion rate (%)"].iloc[0]
    inc_total = float(var_row["abs_diff"]) * 21098

    render_page_header(
        "Free Delivery Experiment",
        subtitle="42,000 assigned customers · Free Delivery: 21,098 · Control: 20,902 · 28 Sep – 22 Nov 2026",
        theme_name=theme_name,
    )

    # Overview-style featured conclusion panel
    st.markdown(
        f'<div style="background:linear-gradient(135deg, {t["surface"]} 0%, {t["neg_tint"]} 100%);'
        f'border:1px solid {t["border"]};border-radius:18px;padding:20px 22px;margin-bottom:14px;'
        f'display:grid;grid-template-columns:1.5fr 1fr 1fr 1fr 1fr;gap:14px;align-items:center;">'
        f'<div>'
        f'<div style="font-size:1.05rem;font-weight:700;color:{t["text"]};line-height:1.3;">Free delivery increased orders but reduced contribution.</div>'
        f'<div style="font-size:0.78rem;color:{t["text_muted"]};margin-top:4px;">Intention-to-treat across all 42,000 assigned users</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:14px;">'
        f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Order lift</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["positive"]};">+{orders_row["rel_lift_pct"]:.2f}%</div>'
        f'<div style="font-size:0.70rem;color:{t["text_muted"]};">p = {format_p_value(orders_row["p_value"])}</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:14px;">'
        f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Conversion diff</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["text"]};">{conv_row["abs_diff"]:+.2f} pp</div>'
        f'<div style="font-size:0.70rem;color:{t["text_muted"]};">p = {format_p_value(conv_row["p_value"])}</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:14px;">'
        f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Var. contrib / user</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["negative"]};">{format_inr(var_row["abs_diff"])}</div>'
        f'<div style="font-size:0.70rem;color:{t["text_muted"]};">p = {format_p_value(var_row["p_value"])}</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:14px;">'
        f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Est. incremental impact</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["negative"]};">{format_inr(inc_total, compact=True)}</div>'
        f'<div style="font-size:0.70rem;color:{t["text_muted"]};">21,098 treatment users</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Free Delivery vs Control comparison cards
    cmp_cols = st.columns(3, gap="medium")
    cmp_specs = [
        ("Night orders / assigned user", f"{orders_row['free_delivery']:.4f}", f"{orders_row['control']:.4f}", f"+{orders_row['abs_diff']:.4f} (+{orders_row['rel_lift_pct']:.2f}%)", t["positive"]),
        ("Night conversion rate", f"{conv_row['free_delivery']:.2f}%", f"{conv_row['control']:.2f}%", f"{conv_row['abs_diff']:+.2f} pp (not sig.)", t["text_muted"]),
        ("Variable contrib / assigned user", format_inr(var_row["free_delivery"]), format_inr(var_row["control"]), f"{format_inr(var_row['abs_diff'])} ({var_row['rel_lift_pct']:.2f}%)", t["negative"]),
    ]
    for col, (m_label, f_val, c_val, diff_txt, d_col) in zip(cmp_cols, cmp_specs):
        with col:
            st.markdown(
                f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:16px;padding:14px 18px;">'
                f'<div style="font-size:0.76rem;color:{t["text_muted"]};font-weight:500;margin-bottom:8px;">{m_label}</div>'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;">'
                f'<span style="font-size:0.74rem;color:{t["text_muted"]};">Free Delivery</span>'
                f'<span class="z-kpi-value" style="font-size:1.15rem;font-weight:700;color:{t["text"]};">{f_val}</span></div>'
                f'<div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;">'
                f'<span style="font-size:0.74rem;color:{t["text_muted"]};">Control</span>'
                f'<span class="z-kpi-value" style="font-size:1.05rem;font-weight:600;color:{t["text_muted"]};">{c_val}</span></div>'
                f'<div style="border-top:1px solid {t["border"]};padding-top:6px;font-size:0.78rem;font-weight:600;color:{d_col};">Diff: {diff_txt}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Charts ABOVE the detailed table: Weekly Lift (primary, 60%) & 95% Relative Lift CIs (40%)
    col_l, col_r = st.columns([1.45, 1.0], gap="medium")
    with col_l:
        with st.container(border=True):
            render_section_header("Weekly treatment lift", "Overall declining trend with upticks in Weeks 4 & 6 (Week 1: +36.57% → Week 8: −0.03%)", theme_name=theme_name)
            w_colors = [sem["positive"] if w == 1 else (sem["negative"] if w == 8 else sem["night"]) for w in exp_wk["post_launch_week"]]
            fig_wk = go.Figure(
                go.Scatter(
                    x=[f"W{int(w)}" for w in exp_wk["post_launch_week"]],
                    y=exp_wk["rel_lift_pct"],
                    mode="lines+markers+text",
                    text=[f"{v:+.2f}%" for v in exp_wk["rel_lift_pct"]],
                    textposition="top center",
                    cliponaxis=False,
                    line=dict(color=sem["night"], width=2.8),
                    marker=dict(size=9, color=w_colors),
                    fill="tozeroy",
                    fillcolor=sem["interval_fill"],
                    hovertemplate="<b>%{x}</b><br>Relative lift: %{y:+.2f}%<extra></extra>",
                )
            )
            fig_wk.add_hline(y=0, line_dash="dash", line_color=sem["muted"])
            apply_chart_theme(fig_wk, height=300, theme_name=theme_name)
            y_min = min(float(exp_wk["rel_lift_pct"].min()), -3.0) - 6.0
            y_max = float(exp_wk["rel_lift_pct"].max()) + 10.0
            fig_wk.update_layout(margin=dict(l=12, r=18, t=22, b=14), yaxis=dict(range=[y_min, y_max], title="Relative lift (%)"), showlegend=False)
            st.plotly_chart(fig_wk, use_container_width=True, config={"displayModeBar": False})

    with col_r:
        with st.container(border=True):
            render_section_header("95% relative lift CIs", "Intention-to-treat outcomes (all 42,000 users)", theme_name=theme_name)
            itt_only = exp_sum[exp_sum["framework"] == "ITT (All Assigned Users)"].copy()
            short_names = {
                "Night conversion rate (%)": "Conversion rate",
                "Night orders per assigned user": "Orders / user",
                "Night variable contribution per assigned user (INR)": "Var. contrib / user",
            }
            itt_only["short_metric"] = itt_only["metric"].map(short_names).fillna(itt_only["metric"])
            rel_low = itt_only["rel_ci_95_low"] if "rel_ci_95_low" in itt_only.columns else itt_only["ci_95_low"] / itt_only["control"] * 100.0
            rel_high = itt_only["rel_ci_95_high"] if "rel_ci_95_high" in itt_only.columns else itt_only["ci_95_high"] / itt_only["control"] * 100.0

            fig_ci = go.Figure(
                go.Scatter(
                    x=itt_only["rel_lift_pct"],
                    y=itt_only["short_metric"],
                    mode="markers",
                    marker=dict(size=11, color=np.where(itt_only["abs_diff"] >= 0, sem["positive"], sem["negative"])),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=rel_high - itt_only["rel_lift_pct"],
                        arrayminus=itt_only["rel_lift_pct"] - rel_low,
                        color=t["text_muted"],
                        thickness=2,
                        width=6,
                    ),
                    hovertemplate="<b>%{y}</b><br>Lift: %{x:+.2f}%<extra></extra>",
                )
            )
            fig_ci.add_vline(x=0, line_dash="dash", line_color=sem["muted"])
            apply_chart_theme(fig_ci, height=300, theme_name=theme_name)
            fig_ci.update_layout(margin=dict(l=12, r=16, t=22, b=14), xaxis_title="Relative lift (%)", showlegend=False)
            st.plotly_chart(fig_ci, use_container_width=True, config={"displayModeBar": False})

    # Three concise insight cards + recommendation
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    ic1, ic2, ic3 = st.columns(3, gap="medium")
    exp_insights = [
        ("Demand", f"Night orders rose +{orders_row['rel_lift_pct']:.2f}% per assigned user (p = {format_p_value(orders_row['p_value'])}), with insufficient evidence of higher conversion (p = {format_p_value(conv_row['p_value'])}).", t["positive"]),
        ("Profitability", f"Waiving the ₹25 fee lowered variable contribution by {format_inr(abs(var_row['abs_diff']))}/user ({format_inr(inc_total, compact=True)} est. incremental impact, separate from observed network loss).", t["negative"]),
        ("Novelty", "Weekly lift declined overall from +36.57% (W1) to −0.03% (W8), with upticks in W4 & W6 (W8 − W1 diff: −0.0291, p = 1.69e-12); novelty is a plausible explanation.", t["highlight"]),
    ]
    for col, (title, body, accent) in zip((ic1, ic2, ic3), exp_insights):
        with col:
            st.markdown(
                f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-left:3px solid {accent};'
                f'border-radius:14px;padding:14px 16px;min-height:112px;">'
                f'<div style="font-weight:600;font-size:0.86rem;color:{t["text"]};margin-bottom:4px;">{title}</div>'
                f'<div style="font-size:0.80rem;color:{t["text_muted"]};line-height:1.45;">{body}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown(
        f'<div style="background:{t["elevated"]};border:1px solid {t["border"]};border-left:4px solid {t["negative"]};'
        f'border-radius:14px;padding:12px 18px;margin-top:12px;font-size:0.86rem;color:{t["text"]};">'
        f'<strong>Recommendation:</strong> Discontinue blanket free night delivery. Test targeted minimum-basket thresholds or fee waivers only in high-density stores approaching break-even.</div>',
        unsafe_allow_html=True,
    )

    # Expandable Detailed Statistical Table, Randomisation Checks & Methodology
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    with st.expander("Complete statistical results & confidence intervals"):
        is_det_col = exp_sum["is_deterministic"] if "is_deterministic" in exp_sum.columns else pd.Series(False, index=exp_sum.index)
        tbl_df = pd.DataFrame({
            "Framework": exp_sum["framework"],
            "Metric": exp_sum["metric"],
            "Free Delivery": exp_sum["free_delivery"].round(4),
            "Control": exp_sum["control"].round(4),
            "Abs. Diff": exp_sum["abs_diff"].round(4),
            "Rel. Lift (%)": [f"{v:+.2f}%" for v in exp_sum["rel_lift_pct"]],
            "95% CI (Abs.)": [f"[{l:+.4f}, {h:+.4f}]" for l, h in zip(exp_sum["ci_95_low"], exp_sum["ci_95_high"])],
            "p-value": ["N/A" if bool(d) else format_p_value(p) for p, d in zip(exp_sum["p_value"], is_det_col)],
            "Stat. Sig. (5%)": ["N/A" if bool(d) else ("Yes" if s else "No") for s, d in zip(exp_sum["stat_sig_5pct"], is_det_col)],
        })
        render_styled_table(tbl_df)

    with st.expander("Randomisation checks, compliance & methodology"):
        st.markdown(
            """- **Sample Ratio Mismatch (SRM):** 21,098 (`free_delivery`, 50.23%) vs. 20,902 (`control`, 49.77%), χ² = 0.9147, p = 0.3389.
- **Geographic & Pre-Launch Balance:** Balanced across all 4 cities (χ² = 0.7229, p = 0.8678) and pre-launch orders/GMV (p > 0.65).
- **Treatment Compliance:** 100% across all 8 launch weeks — `free_delivery` charged ₹0.00 and `control` charged ₹25.00 on every night order.
- **Methodology:** Primary evaluation uses Intention-to-Treat (ITT) across all 42,000 assigned users (including zero-order users). Shared fixed store costs (₹2,300/store/night) are excluded from group comparisons so they are never double-charged. Delivery fee has zero variance within both groups, so statistical significance is marked **N/A**."""
        )

    # Centered guided navigation
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([2, 1.5, 2])
    with btn_col:
        st.button(
            "Explore customer behaviour →",
            key="next_Customers",
            on_click=_navigate_to,
            args=("Customers",),
            use_container_width=True,
        )


# ==============================================================================
# PAGE 4 — CUSTOMER BEHAVIOUR
# ==============================================================================
def render_customer_behaviour(full_data: dict[str, Any], theme_name: str = "dark") -> None:
    from src.ui.components import _navigate_to

    t = get_theme(theme_name)
    sem = get_semantic_colors(theme_name)

    obs = full_data["beh_obs"]
    causal = full_data["beh_causal"]
    oe = full_data["orders_econ"]

    night_row = obs[obs["is_night_user"] == True].iloc[0]
    non_row = obs[obs["is_night_user"] == False].iloc[0]
    post_night_cust = oe[oe["is_post_launch"] & oe["is_night"]].groupby("customer_id").size()
    n_night_cust = int(len(post_night_cust))
    n_repeat_cust = int((post_night_cust >= 2).sum())
    repeat_rate = n_repeat_cust / n_night_cust * 100.0 if n_night_cust > 0 else 0.0
    combined_row = causal[causal["metric"].str.contains(r"Total Day \+ Night")].iloc[0]

    render_page_header(
        "Customer Behaviour",
        subtitle="42,000 customers · Pre-launch vs. post-launch daytime activity & randomised experiment",
        theme_name=theme_name,
    )

    # Featured insight card (replaces blue st.info banner)
    st.markdown(
        f'<div style="background:linear-gradient(135deg, {t["surface"]} 0%, {t["elevated"]} 100%);'
        f'border:1px solid {t["border"]};border-radius:18px;padding:20px 22px;margin-bottom:14px;'
        f'display:grid;grid-template-columns:1.6fr 1fr 1fr 1fr 1fr;gap:14px;align-items:center;">'
        f'<div>'
        f'<div style="font-size:1.02rem;font-weight:700;color:{t["text"]};line-height:1.3;">'
        f'Customers return at night, but daytime demand shows no clear increase from free delivery.</div>'
        f'<div style="font-size:0.78rem;color:{t["text_muted"]};margin-top:4px;">Observational retention vs. randomised causal spillover</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:14px;">'
        f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Night customers</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["text"]};">{format_indian_number(n_night_cust)}</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:14px;">'
        f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Repeat customers</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["text"]};">{format_indian_number(n_repeat_cust)}</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:14px;">'
        f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Night repeat rate</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["positive"]};">{repeat_rate:.2f}%</div>'
        f'</div>'
        f'<div style="border-left:1px solid {t["border"]};padding-left:14px;">'
        f'<div style="font-size:0.72rem;color:{t["text_muted"]};">Day + Night impact</div>'
        f'<div class="z-kpi-value" style="font-size:1.35rem;font-weight:700;color:{t["negative"]};">{format_inr(combined_row["abs_diff"])}/user</div>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    # Visual comparisons (equal-height rounded panels)
    col1, col2 = st.columns(2, gap="medium")
    with col1:
        with st.container(border=True):
            render_section_header(
                "Daytime orders: pre vs. post-launch",
                "Observational comparison (self-selected customer groups)",
                theme_name=theme_name,
            )
            fig_slope = go.Figure()
            fig_slope.add_trace(
                go.Scatter(
                    x=["Pre-launch", "Post-launch"],
                    y=[float(night_row["pre_day_orders_per_user"]), float(night_row["post_day_orders_per_user"])],
                    mode="lines+markers+text",
                    name="Night users",
                    text=[f"{night_row['pre_day_orders_per_user']:.2f}", f"{night_row['post_day_orders_per_user']:.2f}"],
                    textposition=["middle left", "middle right"],
                    line=dict(color=sem["night"], width=3),
                    marker=dict(size=10, color=sem["night"]),
                )
            )
            fig_slope.add_trace(
                go.Scatter(
                    x=["Pre-launch", "Post-launch"],
                    y=[float(non_row["pre_day_orders_per_user"]), float(non_row["post_day_orders_per_user"])],
                    mode="lines+markers+text",
                    name="Non-night users",
                    text=[f"{non_row['pre_day_orders_per_user']:.2f}", f"{non_row['post_day_orders_per_user']:.2f}"],
                    textposition=["middle left", "middle right"],
                    line=dict(color=sem["day"], width=3),
                    marker=dict(size=10, color=sem["day"]),
                )
            )
            apply_chart_theme(fig_slope, height=300, theme_name=theme_name)
            fig_slope.update_layout(
                margin=dict(l=28, r=28, t=22, b=16),
                yaxis=dict(range=[3.32, 3.52], title="Day orders / customer"),
            )
            st.plotly_chart(fig_slope, use_container_width=True, config={"displayModeBar": False})

    with col2:
        with st.container(border=True):
            render_section_header(
                "Night order frequency",
                "Post-launch night buyers (8,968 customers)",
                theme_name=theme_name,
            )
            freq = post_night_cust.clip(upper=10).value_counts().sort_index()
            fig_freq = go.Figure(
                go.Bar(
                    x=[f"{i}+" if i == 10 else str(i) for i in freq.index],
                    y=freq.values,
                    marker_color=sem["night"],
                    hovertemplate="<b>%{x} night orders</b><br>Customers: %{y:,}<extra></extra>",
                )
            )
            apply_chart_theme(fig_freq, height=300, theme_name=theme_name)
            fig_freq.update_layout(
                margin=dict(l=12, r=12, t=22, b=16),
                xaxis_title="Night orders placed",
                yaxis_title="Customers",
                showlegend=False,
            )
            st.plotly_chart(fig_freq, use_container_width=True, config={"displayModeBar": False})

    # Randomised experiment findings as compact cards with significance badges
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    render_section_header(
        "Randomised experiment effects (Free Delivery vs. Control)",
        "Causal comparison across all 42,000 assigned users — distinct from observational segment comparisons above",
        theme_name=theme_name,
    )
    c_cols = st.columns(len(causal), gap="medium")
    short_labels = [
        "Daytime orders / user",
        "Day orders change (post−pre)",
        "Daytime var. contrib / user",
        "Total Day + Night var. contrib",
    ]
    for idx, (_, crow) in enumerate(causal.iterrows()):
        is_sig = bool(crow["stat_sig_5pct"])
        diff_val = float(crow["abs_diff"])
        is_inr = "contrib" in str(crow["metric"]).lower()
        diff_str = format_inr(diff_val) if is_inr else f"{diff_val:+.4f}"
        badge = render_status_badge("Sig. (p < 0.05)" if is_sig else "Not sig.", "negative" if (is_sig and diff_val < 0) else ("positive" if is_sig else "neutral"), theme_name)
        val_color = t["negative"] if (is_sig and diff_val < 0) else (t["positive"] if (is_sig and diff_val > 0) else t["text"])
        with c_cols[idx]:
            st.markdown(
                f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:16px;'
                f'padding:14px 16px;min-height:118px;display:flex;flex-direction:column;justify-content:space-between;">'
                f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px;">'
                f'<span style="font-size:0.74rem;color:{t["text_muted"]};font-weight:500;">{short_labels[idx]}</span>{badge}</div>'
                f'<div class="z-kpi-value" style="font-size:1.38rem;font-weight:700;color:{val_color};margin:6px 0 2px 0;">{diff_str}</div>'
                f'<div style="font-size:0.72rem;color:{t["text_muted"]};">p = {format_p_value(crow["p_value"])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Expandable complete statistical tables & methodology
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    with st.expander("Detailed statistical tables & methodology"):
        obs_display = pd.DataFrame({
            "Segment": np.where(obs["is_night_user"], "Night Users (Post-Launch)", "Non-Night Users"),
            "Customers": [format_indian_number(v) for v in obs["customers"]],
            "Pre-Launch Day Orders": [f"{v:.4f}" for v in obs["pre_day_orders_per_user"]],
            "Post-Launch Day Orders": [f"{v:.4f}" for v in obs["post_day_orders_per_user"]],
            "Change": [f"{v:+.4f}" for v in obs["day_orders_change"]],
            "Post-Launch Day GMV / User": [format_inr(v) for v in obs["post_day_gmv_per_user"]],
            "Day Var. Contrib / User": [format_inr(v) for v in obs["post_day_var_contrib_per_user"]],
            "Day Repeat Rate": [f"{v:.2f}%" for v in obs["post_day_repeat_rate_pct"]],
        })
        st.markdown("**Observational Segment Comparison**")
        render_styled_table(obs_display)

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        causal_display = pd.DataFrame({
            "Metric": causal["metric"],
            "Free Delivery": [f"{v:.4f}" for v in causal["free_delivery"]],
            "Control": [f"{v:.4f}" for v in causal["control"]],
            "Difference": [f"{v:+.4f}" for v in causal["abs_diff"]],
            "p-value": [format_p_value(p) for p in causal["p_value"]],
            "Stat. Sig. (5%)": ["Yes" if s else "No" for s in causal["stat_sig_5pct"]],
        })
        st.markdown("**Randomised Experiment Comparison (ITT, 42,000 Users)**")
        render_styled_table(causal_display)
        st.caption(
            "The observed 85.72% repeat rate does not establish causal habit formation. "
            "Statistically insignificant daytime treatment differences indicate insufficient evidence of cannibalisation or a halo effect."
        )

    # Centered guided navigation
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([2, 1.5, 2])
    with btn_col:
        st.button(
            "Explore demand forecast →",
            key="next_Forecast",
            on_click=_navigate_to,
            args=("Forecast",),
            use_container_width=True,
        )


# ==============================================================================
# PAGE 5 — DEMAND FORECAST
# ==============================================================================
def render_demand_forecast(full_data: dict[str, Any], theme_name: str = "dark") -> None:
    from src.ui.components import _navigate_to

    t = get_theme(theme_name)
    sem = get_semantic_colors(theme_name)

    hist = full_data["fc_history"]
    cv = full_data["fc_comparison"]
    fc = full_data["fc_28d"]
    wk_fc = full_data["fc_weekly"]
    tot_fc = full_data["fc_total"].iloc[0]

    best_model = str(cv.iloc[0]["model"])
    total_28d = float(tot_fc["total_forecast_orders"])
    avg_daily_fc = total_28d / len(fc)
    expected_net_28d = float(tot_fc["expected_net_contrib"])
    be_daily_cont = float(fc["breakeven_daily_continuous"].iloc[0])
    be_daily_op = int(fc["breakeven_daily_operational"].iloc[0])
    daily_shortfall = be_daily_op - avg_daily_fc

    render_page_header(
        "Demand Forecast",
        subtitle="23 Nov – 20 Dec 2026 · 28-day network night demand projection",
        theme_name=theme_name,
    )

    # 4 clean KPI cards (no truncated model/CV text)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Forecast orders", format_indian_number(total_28d, 0), subtitle="Next 28 days", tone="neutral", theme_name=theme_name)
    with k2:
        render_kpi_card("Daily demand", f"{avg_daily_fc:.0f} / day", subtitle="Expected average", tone="neutral", theme_name=theme_name)
    with k3:
        render_kpi_card("Daily break-even", f"{be_daily_op} / day", subtitle=f"{be_daily_cont:.1f} continuous", tone="neutral", theme_name=theme_name)
    with k4:
        render_kpi_card("Projected contribution", format_inr(expected_net_28d, compact=True), subtitle="Constant unit economics", tone="negative" if expected_net_28d < 0 else "positive", theme_name=theme_name)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Featured shortfall insight card
    st.markdown(
        f'<div style="background:linear-gradient(135deg, {t["surface"]} 0%, {t["neg_tint"]} 100%);'
        f'border:1px solid {t["border"]};border-radius:18px;padding:18px 22px;margin-bottom:14px;'
        f'display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">'
        f'<div>'
        f'<div style="font-size:1.0rem;font-weight:700;color:{t["text"]};">'
        f'Projected demand falls ~{daily_shortfall:.0f} orders/day short of break-even.</div>'
        f'<div style="font-size:0.82rem;color:{t["text_muted"]};margin-top:3px;">'
        f'Expected {avg_daily_fc:.0f}/day vs. {be_daily_op} required/day — projected {format_inr(expected_net_28d, compact=True)} contribution over 28 days.</div>'
        f'</div>'
        f'{render_status_badge("Below break-even", "negative", theme_name)}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Main forecast chart inside rounded panel
    with st.container(border=True):
        render_section_header(
            "28-day night order forecast",
            f"Historical 56 days + {best_model} projection with 95% joint prediction interval",
            theme_name=theme_name,
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist["order_date"],
                y=hist["night_orders"],
                mode="lines",
                name="Historical (56d)",
                line=dict(color=sem["day"], width=2.2),
                hovertemplate="<b>%{x}</b><br>Actual: %{y:,} orders<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc["order_date"],
                y=fc["forecast_orders"],
                mode="lines+markers",
                name="Forecast (28d)",
                line=dict(color=sem["night"], width=2.8),
                marker=dict(size=5, color=sem["night"]),
                hovertemplate="<b>%{x}</b><br>Forecast: %{y:.1f} orders<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fc["order_date"], fc["order_date"][::-1]]),
                y=pd.concat([fc["upper_95"], fc["lower_95"][::-1]]),
                fill="toself",
                fillcolor=sem["interval_fill"],
                line=dict(color="rgba(255,255,255,0)"),
                name="95% prediction interval",
                hoverinfo="skip",
            )
        )
        fig.add_vline(x="2026-11-23", line_dash="dot", line_color=sem["muted"])
        fig.add_hline(
            y=be_daily_op,
            line_dash="dash",
            line_color=sem["breakeven"],
            annotation_text=f"Break-even: {be_daily_op}/day",
            annotation_position="top left",
            annotation_font=dict(color=sem["breakeven"], size=11),
        )
        apply_chart_theme(fig, height=360, theme_name=theme_name)
        fig.update_layout(margin=dict(l=12, r=12, t=28, b=14), yaxis_title="Daily night orders")
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Secondary row: Forecast vs Required comparison & Weekly summary table
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    col1, col2 = st.columns([1.0, 1.45], gap="medium")
    with col1:
        with st.container(border=True):
            render_section_header("Forecast vs. required demand", "Daily network average (orders/day)", theme_name=theme_name)
            fig_cmp = go.Figure(
                go.Bar(
                    x=["Expected", "Required (break-even)"],
                    y=[avg_daily_fc, be_daily_op],
                    width=0.48,
                    marker_color=[sem["night"], sem["breakeven"]],
                    text=[f"{avg_daily_fc:.0f}/day", f"{be_daily_op}/day"],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            apply_chart_theme(fig_cmp, height=250, theme_name=theme_name)
            fig_cmp.update_layout(
                margin=dict(l=12, r=12, t=18, b=12),
                yaxis=dict(range=[0, be_daily_op * 1.25], title="Orders / day"),
                showlegend=False,
            )
            st.plotly_chart(fig_cmp, use_container_width=True, config={"displayModeBar": False})

    with col2:
        with st.container(border=True):
            render_section_header("Weekly forecast summary", "Joint 95% prediction intervals from 5,000 simulated paths", theme_name=theme_name)
            wk_disp = pd.DataFrame({
                "Date Range": wk_fc["date_range"],
                "Forecast": [f"{v:,.0f}" for v in wk_fc["forecast_orders"]],
                "95% PI Low": [f"{v:,.0f}" for v in wk_fc["lower_95"]],
                "95% PI High": [f"{v:,.0f}" for v in wk_fc["upper_95"]],
                "Projected Contrib": [format_inr(v) for v in wk_fc["expected_net_contrib"]],
            })
            render_styled_table(wk_disp)

    # Expandable technical methodology (replaces blue technical paragraph)
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    with st.expander("How the forecast works"):
        cv_disp = pd.DataFrame({
            "Model": cv["model"],
            "CV Folds": cv["cv_folds"],
            "MAE (orders/day)": [f"{v:.2f}" for v in cv["mae"]],
            "WAPE (%)": [f"{v:.2f}%" for v in cv["wape_pct"]],
        })
        render_styled_table(cv_disp)
        st.caption(
            f"**Selected model:** {best_model} (lowest 7-day rolling WAPE: {cv.iloc[0]['wape_pct']:.2f}% across 3 time-ordered folds). "
            f"7-day validation accuracy does not guarantee equal accuracy over the full 28-day horizon. "
            f"Aggregate 28-day joint 95% PI: {tot_fc['total_lower_95']:,.0f} – {tot_fc['total_upper_95']:,.0f} orders. "
            f"Financial projections assume constant average unit economics."
        )

    # Centered guided navigation
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([2, 1.5, 2])
    with btn_col:
        st.button(
            "Review data quality →",
            key="next_Data",
            on_click=_navigate_to,
            args=("Data",),
            use_container_width=True,
        )


# ==============================================================================
# PAGE 6 — DATA QUALITY & SQL
# ==============================================================================
def render_data_quality_sql(full_data: dict[str, Any], theme_name: str = "dark") -> None:
    from src.ui.components import _navigate_to

    t = get_theme(theme_name)
    sem = get_semantic_colors(theme_name)

    render_page_header(
        "Data Quality & SQL",
        subtitle="End-to-end audit trail, reconciliation checks, and all 12 official SQL answers",
        theme_name=theme_name,
    )

    tab1, tab2 = st.tabs(["Data Quality & Reconciliation", "12 Official Business Questions"])

    with tab1:
        audit = full_data["cleaning_audit"]
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        with c1:
            render_kpi_card("Raw Transaction Rows", "3,40,249", subtitle="Source orders.csv", tone="neutral", theme_name=theme_name)
        with c2:
            render_kpi_card("Clean Delivered Orders", "3,16,981", subtitle="Validated output", tone="positive", theme_name=theme_name)
        with c3:
            render_kpi_card("Total Duplicates Removed", "3,702", subtitle="1,133 exact + 2,569 near", tone="negative", theme_name=theme_name)
        with c4:
            render_kpi_card("Raw UTC Timestamps", "1,02,224", subtitle="1,02,044 post-dedup", tone="neutral", theme_name=theme_name)

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        # Visual cleaning waterfall
        with st.container(border=True):
            render_section_header("Sequential cleaning waterfall", "Row progression from raw transactions to clean delivered orders", theme_name=theme_name)
            wf_labels = ["Raw rows", "Exact dups", "Near-dups", "Test orders", "Cancelled & refunds", "Clean delivered"]
            wf_vals = [
                int(audit.loc[audit["step_number"] == 1, "rows_before"].iloc[0]),
                -int(audit.loc[audit["step_number"] == 2, "rows_removed"].iloc[0]),
                -int(audit.loc[audit["step_number"] == 5, "rows_removed"].iloc[0]),
                -int(audit.loc[audit["step_number"] == 6, "rows_removed"].iloc[0]),
                -int(audit.loc[audit["step_number"] == 7, "rows_removed"].iloc[0]),
                int(audit.loc[audit["step_number"] == 10, "rows_after"].iloc[0]),
            ]
            wf_measures = ["absolute", "relative", "relative", "relative", "relative", "total"]
            fig_clean = go.Figure(
                go.Waterfall(
                    measure=wf_measures,
                    x=wf_labels,
                    y=wf_vals,
                    text=[f"{v:,}" if m != "relative" else f"{v:,}" for v, m in zip(wf_vals, wf_measures)],
                    textposition="outside",
                    cliponaxis=False,
                    increasing={"marker": {"color": sem["positive"]}},
                    decreasing={"marker": {"color": sem["negative"]}},
                    totals={"marker": {"color": sem["night"]}},
                )
            )
            fig_clean.update_layout(margin=dict(l=12, r=12, t=22, b=14), yaxis_title="Rows", showlegend=False)
            apply_chart_theme(fig_clean, height=300, theme_name=theme_name)
            st.plotly_chart(fig_clean, use_container_width=True, config={"displayModeBar": False})

        # Five compact issue cards (raw vs sequential counts clearly separated)
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        ic_cols = st.columns(5, gap="small")
        issue_specs = [
            ("Duplicates", "3,702 removed", "1,133 exact + 2,569 near-dups removed deterministically."),
            ("UTC → IST", "1,02,224 raw", "1,02,044 legacy_pos rows converted +05:30 post-dedup."),
            ("City names", "1,02,359 raw", "1,02,281 mapped from 13 variants to 4 canonical cities."),
            ("Test orders", "917 raw", "900 is_test rows excluded post-dedup (C_TEST_QA)."),
            ("Refunds", "10,005 unique", "Attributed to original order (6h lag; 0 unmatched)."),
        ]
        for col, (title, stat, desc) in zip(ic_cols, issue_specs):
            with col:
                st.markdown(
                    f'<div style="background:{t["surface"]};border:1px solid {t["border"]};border-radius:14px;'
                    f'padding:12px 14px;min-height:112px;">'
                    f'<div style="font-size:0.74rem;color:{t["text_muted"]};font-weight:500;">{title}</div>'
                    f'<div class="z-kpi-value" style="font-size:1.10rem;font-weight:700;color:{t["text"]};margin:4px 0;">{stat}</div>'
                    f'<div style="font-size:0.72rem;color:{t["text_muted"]};line-height:1.35;">{desc}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        st.markdown(
            f'<div style="font-size:0.80rem;color:{t["text_muted"]};margin:18px 0 14px 0;line-height:1.5;">'
            f'Refund timing check: 3,845 refunds cross calendar dates, 4,303 cross Day/Night boundaries, '
            f'and 33 cross the 28 Sep 2026 launch boundary. Attributing refunds to original orders prevents revenue misallocation.'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Expandable complete cleaning audit table (theme-aware HTML table with badges)
        with st.expander("Complete sequential cleaning audit"):
            audit_disp = pd.DataFrame({
                "Step": audit["step_number"],
                "Type": audit["step_type"],
                "Operation": audit["cleaning_operation"],
                "Before": [format_indian_number(v) for v in audit["rows_before"]],
                "Affected": [format_indian_number(v) for v in audit["rows_affected"]],
                "Removed": [format_indian_number(v) for v in audit["rows_removed"]],
                "After": [format_indian_number(v) for v in audit["rows_after"]],
                "Status": [
                    render_status_badge("PASS", "positive", theme_name)
                    if str(v).startswith("PASS")
                    else render_status_badge("CHECK", "neutral", theme_name)
                    for v in audit["validation_result"]
                ],
            })
            render_styled_table(audit_disp)

    with tab2:
        ans = full_data["answer_table"]
        dl_col1, dl_col2 = st.columns([4, 1.5], vertical_alignment="center")
        dl_col1.caption("All 12 official answers are computed directly by DuckDB SQL and remain independent of sidebar filters.")
        dl_col2.download_button(
            "Download CSV",
            data=ans.to_csv(index=False).encode("utf-8"),
            file_name="zippto_answer_table.csv",
            mime="text/csv",
            use_container_width=True,
        )
        for _, row in ans.iterrows():
            with st.container(border=True):
                q_num = int(row["question_number"])
                st.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:4px;">'
                    f'<span style="font-weight:600;font-size:0.90rem;color:{t["text"]};">Q{q_num}. {row["original_question"]}</span>'
                    f'{render_status_badge(str(row["units"]), "neutral", theme_name)}'
                    f'</div>'
                    f'<div class="z-kpi-value" style="font-size:1.05rem;font-weight:700;color:{t["primary"]};margin-bottom:3px;">{row["actual_calculated_answer"]}</div>'
                    f'<div style="font-size:0.80rem;color:{t["text_muted"]};">{row["short_interpretation"]}</div>',
                    unsafe_allow_html=True,
                )
                with st.expander(f"View & copy SQL (Q{q_num})"):
                    st.code(row["sql_query"], language="sql")

    # Centered guided navigation
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    _, btn_col, _ = st.columns([2, 1.5, 2])
    with btn_col:
        st.button(
            "Back to overview →",
            key="next_Overview",
            on_click=_navigate_to,
            args=("Overview",),
            use_container_width=True,
        )
