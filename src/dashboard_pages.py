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
    get_semantic_colors,
    format_indian_number,
    format_inr,
    format_p_value,
    run_interactive_simulation,
)
from src.unit_economics import calculate_store_breakeven


def _empty_state(message: str = "No orders match the current filter selection.") -> None:
    st.warning(f"{message} Use **Reset Filters** in the sidebar to restore the default view.")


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
    sem = get_semantic_colors(theme_name)
    st.markdown("### Executive Overview")
    if df.empty:
        _empty_state()
        return

    date_min, date_max = df["order_date"].min(), df["order_date"].max()

    # Default view ("All") focuses primary KPIs, weekly trend, city ranking, and store drill-down
    # on NIGHT delivery (the core business problem), while keeping Day/All accessible via filter.
    if filters["time_period"] == "Day":
        focus_label = "Day"
        focus_df = df[~df["is_night"]]
        focus_fixed_total = 0.0
        focus_can_alloc = can_allocate_fixed
    else:
        focus_label = "Night"
        focus_df = df[df["is_night"]]
        focus_fixed_total = float(sn["fixed_store_cost"].sum()) if can_allocate_fixed else 0.0
        focus_can_alloc = can_allocate_fixed

    st.caption(
        f"Active window: **{date_min}** to **{date_max}** | Scope: **{filters['launch_scope']}** | "
        f"Primary KPI Focus: **{focus_label} Orders**"
    )

    if focus_df.empty:
        _empty_state(f"No {focus_label.lower()} orders match the current filter selection.")
        return

    # Weighted KPI calculations on focus_df
    n_orders = len(focus_df)
    total_gmv = float(focus_df["gmv"].sum())
    aov = total_gmv / n_orders
    on_time_pct = float(focus_df["is_on_time"].mean() * 100.0)
    cust_counts = focus_df.groupby("customer_id").size()
    repeat_rate = float((cust_counts >= 2).mean() * 100.0)

    pre_fixed_total = float(focus_df["contribution_before_store_cost"].sum())
    total_contrib = pre_fixed_total - focus_fixed_total
    cpo = total_contrib / n_orders

    # Dynamic Executive Summary Banner (adapts cleanly to filters)
    is_default_network = (
        filters["launch_scope"] == "Post-launch (Weeks 9–16)"
        and can_allocate_fixed
        and filters["time_period"] == "All"
        and not filters["cities"]
        and not filters["weeks"]
        and not filters["stores"]
    )
    if is_default_network:
        full_be = calculate_store_breakeven(
            full_data["store_night_econ"],
            float(full_data["cost_sheet"]["night_store_cost_per_store_per_night_inr"]),
        )
        prof_stores = int((full_be["total_8wk_contribution"] > 0).sum())
        st.error(
            f"**Executive Decision Signal — Pause Blanket Expansion & Restructure Night Economics:** "
            f"Post-launch night delivery generated **{format_inr(total_contrib, compact=True)}** "
            f"(**{format_inr(cpo)}/night order**), with only **{prof_stores} of {len(full_be)} night stores** profitable. "
            f"Despite a **{repeat_rate:.2f}%** night repeat rate, free delivery lifted night orders by **+14.85%** "
            f"while reducing variable contribution by **−₹12.48/assigned user**."
        )
    elif not focus_can_alloc:
        st.info(
            "Fixed night-store overhead (₹2,300/store/night) is not redistributed when filtering by experiment group, "
            "hour band, or pre-launch periods. Contribution metrics below reflect **variable contribution**."
        )
    else:
        st.info(
            f"**Filtered {focus_label} Summary ({date_min} to {date_max}):** "
            f"{format_indian_number(n_orders)} {focus_label.lower()} orders | Total Contribution: **{format_inr(total_contrib, compact=True)}** "
            f"(**{format_inr(cpo)}/order**)."
        )

    # 6 Primary KPI Cards (dynamically labelled for Night or Day)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric(f"Delivered {focus_label} Orders", format_indian_number(n_orders))
    c2.metric(f"{focus_label} GMV", format_inr(total_gmv, compact=True))
    c3.metric(f"{focus_label} AOV", format_inr(aov))
    c4.metric(
        f"Contribution / {focus_label} Order" if focus_can_alloc else f"Var. Contrib / {focus_label} Order",
        format_inr(cpo),
    )
    c5.metric(f"{focus_label} Repeat Rate", f"{repeat_rate:.2f}%")
    c6.metric(f"{focus_label} On-Time Delivery", f"{on_time_pct:.2f}%")

    # Row 1: Night vs Day Comparison & Weekly Focus Trend
    col_left, col_right = st.columns(2)
    with col_left:
        nvd = (
            df.groupby("time_period", as_index=False)
            .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
        )
        nvd["store_cost"] = np.where(
            (nvd["time_period"] == "Night") & can_allocate_fixed, float(sn["fixed_store_cost"].sum()), 0.0
        )
        nvd["total_contrib"] = nvd["pre_fixed"] - nvd["store_cost"]
        nvd["cpo"] = nvd["total_contrib"] / nvd["orders"]
        nvd["color"] = np.where(nvd["cpo"] >= 0, sem["positive"], sem["negative"])

        fig_nvd = go.Figure(
            go.Bar(
                x=nvd["time_period"],
                y=nvd["cpo"],
                marker_color=nvd["color"],
                text=[format_inr(v) for v in nvd["cpo"]],
                textposition="outside",
                customdata=np.stack([nvd["orders"], nvd["total_contrib"]], axis=-1),
                hovertemplate="<b>%{x}</b><br>Margin/Order: ₹%{y:,.2f}<br>Orders: %{customdata[0]:,}<br>Total Contrib: ₹%{customdata[1]:,.0f}<extra></extra>",
            )
        )
        fig_nvd.add_hline(y=0, line_dash="dash", line_color=sem["muted"])
        fig_nvd.update_layout(title="Night vs. Day Contribution per Order (INR)", yaxis_title="INR / Order")
        st.plotly_chart(apply_chart_theme(fig_nvd, 350, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    with col_right:
        wk = (
            focus_df.groupby("week_number", as_index=False)
            .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
            .sort_values("week_number")
        )
        if focus_label == "Night" and focus_can_alloc and not sn.empty:
            sn_wk = sn.groupby("post_launch_week", as_index=False)["fixed_store_cost"].sum()
            sn_wk["week_number"] = sn_wk["post_launch_week"] + 8
            wk = wk.merge(sn_wk[["week_number", "fixed_store_cost"]], on="week_number", how="left").fillna(0.0)
        else:
            wk["fixed_store_cost"] = 0.0
        wk["contrib"] = wk["pre_fixed"] - wk["fixed_store_cost"]

        fig_wk = make_subplots(specs=[[{"secondary_y": True}]])
        fig_wk.add_trace(
            go.Bar(x=wk["week_number"], y=wk["orders"], name=f"{focus_label} Orders", marker_color=sem["bar_bg"]),
            secondary_y=False,
        )
        fig_wk.add_trace(
            go.Scatter(
                x=wk["week_number"],
                y=wk["contrib"],
                name=f"{focus_label} Contribution (INR)",
                mode="lines+markers",
                line=dict(color=sem["night"], width=2.5),
            ),
            secondary_y=True,
        )
        fig_wk.update_layout(title=f"Weekly {focus_label} Demand & Contribution Trend", xaxis_title="Week Number")
        fig_wk.update_yaxes(title_text="Orders", secondary_y=False)
        fig_wk.update_yaxes(title_text="Contribution (INR)", secondary_y=True)
        st.plotly_chart(apply_chart_theme(fig_wk, 350, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    # Row 2: City Ranking (focus_df) & Hourly Demand Heatmap (All-Hours Reference)
    c_left, c_right = st.columns(2)
    with c_left:
        city_agg = (
            focus_df.groupby("city", as_index=False)
            .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
        )
        if focus_label == "Night" and focus_can_alloc and not sn.empty:
            city_sn = sn.groupby("city", as_index=False)["fixed_store_cost"].sum()
            city_agg = city_agg.merge(city_sn, on="city", how="left").fillna(0.0)
        else:
            city_agg["fixed_store_cost"] = 0.0
        city_agg["contrib"] = city_agg["pre_fixed"] - city_agg["fixed_store_cost"]
        city_agg["cpo"] = city_agg["contrib"] / city_agg["orders"]
        city_agg = city_agg.sort_values("cpo")

        fig_city = go.Figure(
            go.Bar(
                y=city_agg["city"],
                x=city_agg["cpo"],
                orientation="h",
                marker_color=np.where(city_agg["cpo"] >= 0, sem["positive"], sem["negative"]),
                text=[format_inr(v) for v in city_agg["cpo"]],
                textposition="outside",
            )
        )
        fig_city.add_vline(x=0, line_dash="dash", line_color=sem["muted"])
        fig_city.update_layout(title=f"City-Level {focus_label} Contribution per Order (INR)", xaxis_title="INR / Order")
        st.plotly_chart(apply_chart_theme(fig_city, 340, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    with c_right:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        hm = (
            df.groupby(["day_of_week", "order_hour"], as_index=False)
            .size()
            .pivot(index="day_of_week", columns="order_hour", values="size")
            .reindex(index=day_order, columns=list(range(24)), fill_value=0)
            .fillna(0)
        )
        fig_hm = px.imshow(
            hm,
            color_continuous_scale="Blues",
            aspect="auto",
            title="All-Hours Reference: Order Demand Heatmap (Day × IST Hour)",
            labels=dict(x="Hour (IST)", y="", color="Orders"),
        )
        st.plotly_chart(apply_chart_theme(fig_hm, 340, theme_name=theme_name), use_container_width=True, config={'displayModeBar': False})

    # Row 3: Interactive City -> Store Drill-down (16 night-enabled stores by default)
    st.markdown(f"#### {focus_label} Store Performance & Interactive Drill-Down")
    d_col1, d_col2 = st.columns([2, 1])
    with d_col1:
        drill_city = st.selectbox("Drill into City Stores", options=["All Cities"] + sorted(focus_df["city"].unique().tolist()))
        sub_df = focus_df if drill_city == "All Cities" else focus_df[focus_df["city"] == drill_city]
        sub_sn = sn if drill_city == "All Cities" else sn[sn["city"] == drill_city]

        if focus_label == "Night" and focus_can_alloc and not sub_sn.empty:
            be_sub = calculate_store_breakeven(
                sub_sn, float(full_data["cost_sheet"]["night_store_cost_per_store_per_night_inr"])
            )
            store_display = pd.DataFrame({
                "Store ID": be_sub["store_id"],
                "City": be_sub["city"],
                "Night Orders": be_sub["total_night_orders"],
                "Avg Orders / Night": be_sub["actual_avg_orders_per_night"],
                "Break-Even Orders / Night": be_sub["breakeven_orders_per_night"],
                "Total Night Contribution (INR)": be_sub["total_8wk_contribution"].round(2),
                "Contribution / Night Order (INR)": (
                    be_sub["total_8wk_contribution"] / be_sub["total_night_orders"]
                ).round(2),
                "Profitability Status": be_sub["breakeven_status"],
            }).sort_values("Total Night Contribution (INR)", ascending=False)
        else:
            store_agg = (
                sub_df.groupby(["store_id", "city"], as_index=False)
                .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
            )
            store_display = pd.DataFrame({
                "Store ID": store_agg["store_id"],
                "City": store_agg["city"],
                f"{focus_label} Orders": store_agg["orders"],
                f"Var. Contrib (INR)": store_agg["pre_fixed"].round(2),
                f"Var. Contrib / Order (INR)": (store_agg["pre_fixed"] / store_agg["orders"]).round(2),
            }).sort_values("Var. Contrib (INR)", ascending=False)

        st.dataframe(store_display, use_container_width=True, hide_index=True, height=260)

    with d_col2:
        st.markdown("**Three Evidence-Backed Findings**")
        st.markdown(
            "1. **Fixed overhead drives night losses:** Every night-enabled store earns positive pre-fixed margin (~₹46–₹51/order), "
            "but ₹2,300/store/night fixed cost yields **−₹21.52/order** overall (−₹6.32 L total).\n"
            "2. **Demand is concentrated:** Night repeat rate is **85.72%**, yet only **1 of 16 stores (`SBEN01`, +₹636.62)** breaks even.\n"
            "3. **Free delivery erodes unit margin:** Free delivery increased night orders/user by **+14.85%**, "
            "but lowered variable contribution by **−₹12.48/assigned user**."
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
