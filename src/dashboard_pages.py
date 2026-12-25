"""Modular page renderers for the Zippto Night Owl Streamlit dashboard."""

from __future__ import annotations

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
) -> None:
    st.markdown("### Executive Overview")
    if df.empty:
        _empty_state()
        return

    date_min, date_max = df["order_date"].min(), df["order_date"].max()
    st.caption(f"Active window: **{date_min}** to **{date_max}** | Scope: **{filters['launch_scope']}**")

    # Core KPI calculations (weighted)
    n_orders = len(df)
    total_gmv = float(df["gmv"].sum())
    aov = total_gmv / n_orders
    on_time_pct = float(df["is_on_time"].mean() * 100.0)
    cust_counts = df.groupby("customer_id").size()
    repeat_rate = float((cust_counts >= 2).mean() * 100.0)

    fixed_cost_total = float(sn["fixed_store_cost"].sum()) if can_allocate_fixed else 0.0
    pre_fixed_total = float(df["contribution_before_store_cost"].sum())
    total_contrib = pre_fixed_total - fixed_cost_total
    cpo = total_contrib / n_orders

    # Executive Decision Summary Banner
    if filters["launch_scope"] == "Post-launch (Weeks 9–16)" and can_allocate_fixed and filters["time_period"] == "All":
        night_df = df[df["is_night"]]
        night_cpo = (
            (float(night_df["contribution_before_store_cost"].sum()) - fixed_cost_total) / len(night_df)
            if len(night_df) > 0
            else 0.0
        )
        day_df = df[~df["is_night"]]
        day_cpo = float(day_df["contribution_before_store_cost"].sum()) / len(day_df) if len(day_df) > 0 else 0.0
        st.error(
            f"**Executive Decision Signal — Pause Blanket Expansion & Re-price / Restructure Night Operations:** "
            f"Night delivery generates **{format_inr(night_cpo)}/order** (vs **{format_inr(day_cpo)}/order** daytime) "
            f"despite an **85.72% repeat rate** among night buyers. Free delivery lifted night orders by **+14.85%** "
            f"but reduced variable contribution by **−₹12.48/assigned user**."
        )
    elif not can_allocate_fixed:
        st.info(
            "Fixed night-store overhead (₹2,300/store/night) is not redistributed when filtering by experiment group, "
            "hour band, or pre-launch periods. Contribution metrics below reflect **variable contribution**."
        )

    # 6 Primary KPI Cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Delivered Orders", format_indian_number(n_orders))
    c2.metric("Gross GMV", format_inr(total_gmv, compact=True))
    c3.metric("Average Order Value", format_inr(aov))
    c4.metric(
        "Contribution / Order" if can_allocate_fixed else "Variable Contrib / Order",
        format_inr(cpo),
    )
    c5.metric("Customer Repeat Rate", f"{repeat_rate:.2f}%")
    c6.metric("On-Time Delivery", f"{on_time_pct:.2f}%")

    # Row 1: Night vs Day Comparison & Weekly Demand/Profitability Trend
    col_left, col_right = st.columns(2)
    with col_left:
        nvd = (
            df.groupby("time_period", as_index=False)
            .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
        )
        nvd["store_cost"] = np.where(
            (nvd["time_period"] == "Night") & can_allocate_fixed, fixed_cost_total, 0.0
        )
        nvd["total_contrib"] = nvd["pre_fixed"] - nvd["store_cost"]
        nvd["cpo"] = nvd["total_contrib"] / nvd["orders"]
        nvd["color"] = np.where(nvd["cpo"] >= 0, EMERALD, CORAL)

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
        fig_nvd.add_hline(y=0, line_dash="dash", line_color=SLATE)
        fig_nvd.update_layout(title="Night vs. Day Contribution per Order (INR)", yaxis_title="INR / Order")
        st.plotly_chart(apply_chart_theme(fig_nvd, 350), use_container_width=True)

    with col_right:
        wk = (
            df.groupby("week_number", as_index=False)
            .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
            .sort_values("week_number")
        )
        if can_allocate_fixed and not sn.empty:
            sn_wk = sn.groupby("post_launch_week", as_index=False)["fixed_store_cost"].sum()
            sn_wk["week_number"] = sn_wk["post_launch_week"] + 8
            wk = wk.merge(sn_wk[["week_number", "fixed_store_cost"]], on="week_number", how="left").fillna(0.0)
        else:
            wk["fixed_store_cost"] = 0.0
        wk["contrib"] = wk["pre_fixed"] - wk["fixed_store_cost"]

        fig_wk = make_subplots(specs=[[{"secondary_y": True}]])
        fig_wk.add_trace(
            go.Bar(x=wk["week_number"], y=wk["orders"], name="Orders", marker_color="rgba(79,70,229,0.28)"),
            secondary_y=False,
        )
        fig_wk.add_trace(
            go.Scatter(
                x=wk["week_number"],
                y=wk["contrib"],
                name="Total Contribution (INR)",
                mode="lines+markers",
                line=dict(color=INDIGO, width=2.5),
            ),
            secondary_y=True,
        )
        fig_wk.update_layout(title="Weekly Demand & Total Contribution Trend", xaxis_title="Week Number")
        fig_wk.update_yaxes(title_text="Orders", secondary_y=False)
        fig_wk.update_yaxes(title_text="Contribution (INR)", secondary_y=True)
        st.plotly_chart(apply_chart_theme(fig_wk, 350), use_container_width=True)

    # Row 2: City Ranking & Hourly Demand Heatmap
    c_left, c_right = st.columns(2)
    with c_left:
        city_agg = (
            df.groupby("city", as_index=False)
            .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
        )
        if can_allocate_fixed and filters["time_period"] in ("All", "Night") and not sn.empty:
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
                marker_color=np.where(city_agg["cpo"] >= 0, EMERALD, CORAL),
                text=[format_inr(v) for v in city_agg["cpo"]],
                textposition="outside",
            )
        )
        fig_city.add_vline(x=0, line_dash="dash", line_color=SLATE)
        fig_city.update_layout(title="City-Level Contribution per Order (INR)", xaxis_title="INR / Order")
        st.plotly_chart(apply_chart_theme(fig_city, 340), use_container_width=True)

    with c_right:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        hm = (
            df.groupby(["day_of_week", "order_hour"], as_index=False)
            .size()
            .pivot(index="day_of_week", columns="order_hour", values="size")
            .reindex(day_order)
            .fillna(0)
        )
        fig_hm = px.imshow(
            hm,
            color_continuous_scale="Blues",
            aspect="auto",
            title="Hourly Order Demand Heatmap (Day of Week × IST Hour)",
            labels=dict(x="Hour (IST)", y="", color="Orders"),
        )
        st.plotly_chart(apply_chart_theme(fig_hm, 340), use_container_width=True)

    # Row 3: Interactive City -> Store Drill-down & Key Insights
    st.markdown("#### Store Profitability Overview & Interactive Drill-Down")
    d_col1, d_col2 = st.columns([2, 1])
    with d_col1:
        drill_city = st.selectbox("Drill into City Stores", options=["All Cities"] + sorted(df["city"].unique().tolist()))
        sub_df = df if drill_city == "All Cities" else df[df["city"] == drill_city]
        sub_sn = sn if drill_city == "All Cities" else sn[sn["city"] == drill_city]

        store_agg = (
            sub_df.groupby(["store_id", "city", "night_enabled"], as_index=False)
            .agg(orders=("order_id", "count"), gmv=("gmv", "sum"), pre_fixed=("contribution_before_store_cost", "sum"))
        )
        if can_allocate_fixed and not sub_sn.empty:
            s_sn = sub_sn.groupby("store_id", as_index=False)["fixed_store_cost"].sum()
            store_agg = store_agg.merge(s_sn, on="store_id", how="left").fillna(0.0)
        else:
            store_agg["fixed_store_cost"] = 0.0
        store_agg["contribution"] = store_agg["pre_fixed"] - store_agg["fixed_store_cost"]
        store_agg["cpo"] = store_agg["contribution"] / store_agg["orders"]
        st.dataframe(
            store_agg.sort_values("contribution", ascending=False),
            use_container_width=True,
            hide_index=True,
            height=260,
        )

    with d_col2:
        st.markdown("**Three Evidence-Backed Findings**")
        st.markdown(
            "1. **Fixed overhead drives night losses:** Every night-enabled store earns positive variable margin (~₹46–₹51/order), "
            "but ₹2,300/store/night fixed cost creates a **−₹21.52/order** net loss.\n"
            "2. **Demand exists, but concentrated:** Night repeat rate is **85.72%**, yet only **1 of 16 stores (`SBEN01`)** breaks even.\n"
            "3. **Volume ≠ Profitability:** Free delivery raised night orders by **+14.85%**, yet reduced variable contribution by **−₹12.48/user**."
        )


# ==============================================================================
# PAGE 2 — UNIT ECONOMICS
# ==============================================================================
def render_unit_economics(
    df: pd.DataFrame,
    sn: pd.DataFrame,
    can_allocate_fixed: bool,
    full_data: dict[str, Any],
) -> None:
    st.markdown("### Unit Economics & Profitability")
    if df.empty:
        _empty_state()
        return

    # 1. Waterfall for average night order (within filtered data, or post-launch night baseline)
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
                    x=["Goods Margin", "Delivery Fee", "Rider Cost", "Packaging", "Store Cost", "Net Margin"],
                    y=vals + [final_v],
                    text=[f"₹{v:+.2f}" for v in vals] + [f"₹{final_v:.2f}"],
                    textposition="outside",
                    increasing={"marker": {"color": EMERALD}},
                    decreasing={"marker": {"color": CORAL}},
                    totals={"marker": {"color": EMERALD if final_v >= 0 else CORAL}},
                )
            )
            fig_wf.add_hline(y=0, line_dash="dash", line_color=SLATE)
            fig_wf.update_layout(title="Average Night Order Contribution Waterfall (INR)", yaxis_title="INR / Order")
            st.plotly_chart(apply_chart_theme(fig_wf, 380), use_container_width=True)

    with col2:
        hr = (
            df.groupby("order_hour", as_index=False)
            .agg(orders=("order_id", "count"), pre_fixed=("contribution_before_store_cost", "sum"))
            .sort_values("order_hour")
        )
        hr["var_cpo"] = hr["pre_fixed"] / hr["orders"]
        fig_hr = make_subplots(specs=[[{"secondary_y": True}]])
        fig_hr.add_trace(
            go.Bar(x=hr["order_hour"], y=hr["orders"], name="Orders", marker_color="rgba(71,85,105,0.3)"),
            secondary_y=False,
        )
        fig_hr.add_trace(
            go.Scatter(
                x=hr["order_hour"], y=hr["var_cpo"], name="Pre-Fixed Margin/Order",
                mode="lines+markers", line=dict(color=INDIGO, width=2.5),
            ),
            secondary_y=True,
        )
        fig_hr.update_layout(title="Hourly Demand & Pre-Fixed Margin per Order (IST)", xaxis=dict(dtick=1))
        fig_hr.update_yaxes(title_text="Orders", secondary_y=False)
        fig_hr.update_yaxes(title_text="Pre-Fixed Margin (INR)", secondary_y=True)
        st.plotly_chart(apply_chart_theme(fig_hr, 380), use_container_width=True)

    # 2. Break-Even & Store Matrix (uses complete store_night_economics)
    st.markdown("#### Store Break-Even & Empty Store-Night Reconciliation")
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
            marker_color=np.where(be_df["total_8wk_contribution"] >= 0, EMERALD, CORAL),
        )
    )
    fig_be.add_trace(
        go.Scatter(
            x=be_df["store_id"],
            y=be_df["breakeven_orders_per_night"],
            name="Break-Even Orders / Night",
            mode="markers+lines",
            line=dict(color=SLATE, dash="dot"),
        )
    )
    fig_be.update_layout(title="Night-Enabled Stores: Actual vs. Break-Even Orders per Night", yaxis_title="Orders / Night")
    st.plotly_chart(apply_chart_theme(fig_be, 360), use_container_width=True)

    # 3. Interactive What-If Simulator (fixed population: all post-launch night orders)
    st.markdown("#### Interactive What-If Simulator (Post-Launch Night Network)")
    st.caption(
        "Simulates hypothetical unit economics on the full 8-week post-launch night network (29,343 orders, ₹20.61 L fixed cost). "
        "Assumes constant order mix/AOV and zero price elasticity when delivery fee changes."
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
    k1.metric("Current Night Contrib", format_inr(sim["base_contrib"]))
    k2.metric("Simulated Night Contrib", format_inr(sim["sim_contrib"]), delta=format_inr(sim["improvement"]))
    k3.metric("Simulated Margin / Order", format_inr(sim["sim_cpo"]))
    k4.metric("Break-Even Status", "Profitable" if sim["achieves_breakeven"] else "Below Break-Even")
    gap_str = f"{sim['remaining_order_gap']:,.0f} orders" if not np.isnan(sim["remaining_order_gap"]) else "N/A"
    k5.metric("Remaining Order Gap", gap_str)


# ==============================================================================
# PAGE 3 — EXPERIMENT LAB
# ==============================================================================
def render_experiment_lab(full_data: dict[str, Any]) -> None:
    st.markdown("### Experiment Lab — Free Delivery vs. Control")
    st.info(
        "**Fixed Population Notice:** Experiment metrics evaluate all **42,000 assigned customers** under Intention-to-Treat (ITT) "
        "and are unaffected by sidebar transaction filters. Shared fixed store costs are excluded so they are never double-charged."
    )

    exp_sum = full_data["experiment_summary"]
    exp_wk = full_data["experiment_weekly"]

    # Top cards
    orders_row = exp_sum[exp_sum["metric"] == "Night orders per assigned user"].iloc[0]
    var_row = exp_sum[exp_sum["metric"] == "Night variable contribution per assigned user (INR)"].iloc[0]
    conv_row = exp_sum[exp_sum["metric"] == "Night conversion rate (%)"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Night Orders / Assigned User", f"{orders_row['free_delivery']:.4f} vs {orders_row['control']:.4f}", delta=f"+{orders_row['rel_lift_pct']:.2f}%")
    c2.metric("Night Conversion Rate", f"{conv_row['free_delivery']:.2f}% vs {conv_row['control']:.2f}%", delta=f"p = {format_p_value(conv_row['p_value'])}")
    c3.metric("Variable Contrib / User", f"{format_inr(var_row['free_delivery'])} vs {format_inr(var_row['control'])}", delta=f"{var_row['abs_diff']:+.2f} INR")
    c4.metric("Est. Incremental Variable Impact", format_inr(var_row["abs_diff"] * 21098), help="Estimated incremental variable contribution across 21,098 treatment users (distinct from observed accounting loss).")

    # Display KPI Table with clean p-value formatting
    display_df = exp_sum.copy()
    display_df["p_value"] = display_df["p_value"].apply(format_p_value)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    col_l, col_r = st.columns(2)
    with col_l:
        itt_only = exp_sum[exp_sum["framework"] == "ITT (All Assigned Users)"]
        fig_ci = go.Figure(
            go.Scatter(
                x=itt_only["rel_lift_pct"],
                y=itt_only["metric"],
                mode="markers",
                marker=dict(size=10, color=np.where(itt_only["abs_diff"] >= 0, EMERALD, CORAL)),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(itt_only["ci_95_high"] - itt_only["abs_diff"]) / itt_only["control"] * 100.0,
                    arrayminus=(itt_only["abs_diff"] - itt_only["ci_95_low"]) / itt_only["control"] * 100.0,
                ),
            )
        )
        fig_ci.add_vline(x=0, line_dash="dash", line_color=SLATE)
        fig_ci.update_layout(title="ITT Relative Treatment Effects with 95% Bootstrap CIs (%)", xaxis_title="Relative Lift (%)")
        st.plotly_chart(apply_chart_theme(fig_ci, 340), use_container_width=True)

    with col_r:
        fig_wk = go.Figure(
            go.Scatter(
                x=exp_wk["post_launch_week"],
                y=exp_wk["rel_lift_pct"],
                mode="lines+markers+text",
                text=[f"{v:+.1f}%" for v in exp_wk["rel_lift_pct"]],
                textposition="top center",
                line=dict(color=INDIGO, width=2.5),
            )
        )
        fig_wk.add_hline(y=0, line_dash="dash", line_color=SLATE)
        fig_wk.update_layout(
            title="Weekly Treatment Lift in Night Orders / Assigned User (%)",
            xaxis=dict(title="Post-Launch Week", dtick=1),
            yaxis_title="Relative Lift (%)",
        )
        st.plotly_chart(apply_chart_theme(fig_wk, 340), use_container_width=True)

    st.markdown(
        "**Statistical & Business Interpretation:** Free delivery achieved 100% compliance (₹0 vs ₹25) and drove a statistically significant "
        "increase in night orders per user (**+14.85%**, $p = 1.66 \\times 10^{-10}$). However, there is **insufficient statistical evidence** "
        "of higher night conversion ($p = 0.3773$) or higher AOV ($p = 0.6923$). Weekly lift shows an **overall declining trend** from **+36.57%** "
        "in Week 1 to **−0.03%** in Week 8 (with small upticks in Weeks 4 and 6; Week 8 − Week 1 customer-level difference is **−0.0291 orders/user**, "
        "$p = 1.69 \\times 10^{-12}$), where novelty is a plausible interpretation. **Recommendation:** Discontinue blanket free night delivery."
    )


# ==============================================================================
# PAGE 4 — CUSTOMER BEHAVIOUR
# ==============================================================================
def render_customer_behaviour(full_data: dict[str, Any]) -> None:
    st.markdown("### Customer Behaviour — Observational vs. Causal Evidence")
    st.info(
        "**Methodological Separation:** Observational comparisons (Night users vs. Non-night users) reflect customer self-selection, "
        "whereas randomised experiment comparisons (`free_delivery` vs. `control`) isolate causal treatment effects."
    )

    obs = full_data["beh_obs"]
    causal = full_data["beh_causal"].copy()
    causal["p_value"] = causal["p_value"].apply(format_p_value)

    night_row = obs[obs["is_night_user"] == True].iloc[0]
    non_row = obs[obs["is_night_user"] == False].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Post-Launch Night Customers", format_indian_number(night_row["customers"]))
    c2.metric("Night Buyer Repeat Rate", "85.72%")
    c3.metric("Night Users: Pre → Post Day Orders", f"{night_row['pre_day_orders_per_user']:.2f} → {night_row['post_day_orders_per_user']:.2f}")
    c4.metric("Non-Night Users: Pre → Post Day Orders", f"{non_row['pre_day_orders_per_user']:.2f} → {non_row['post_day_orders_per_user']:.2f}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Observational: Night Users vs. Non-Night Users")
        st.dataframe(obs, use_container_width=True, hide_index=True)

        oe = full_data["orders_econ"]
        freq = oe[oe["is_post_launch"] & oe["is_night"]].groupby("customer_id").size().clip(upper=10).value_counts().sort_index()
        fig_freq = px.bar(
            x=[f"{i}+" if i == 10 else str(i) for i in freq.index],
            y=freq.values,
            title="Night Order Frequency Distribution (Post-Launch Buyers)",
            labels={"x": "Night Orders Placed", "y": "Customers"},
            color_discrete_sequence=[INDIGO],
        )
        st.plotly_chart(apply_chart_theme(fig_freq, 320), use_container_width=True)

    with col2:
        st.markdown("#### Randomised Experiment: Daytime & Total Contribution")
        st.dataframe(causal, use_container_width=True, hide_index=True)
        st.markdown(
            "**Interpretation:** Night users placed slightly more *pre-launch* daytime orders (`3.45` vs `3.40`), indicating mild pre-existing "
            "selection differences rather than a post-launch daytime surge. In the randomised experiment, the daytime order difference "
            "(+0.0326 orders/user, $p = 0.2752$) is statistically insignificant — providing **insufficient statistical evidence** of either "
            "daytime cannibalisation or a positive halo effect. Total Day + Night variable contribution is **−₹7.47/user** lower under free delivery ($p = 0.0204$)."
        )


# ==============================================================================
# PAGE 5 — DEMAND FORECAST
# ==============================================================================
def render_demand_forecast(full_data: dict[str, Any]) -> None:
    st.markdown("### 4-Week Night Demand Forecast (28 Days)")
    st.caption("Uses pre-computed rolling-CV selection and 28-day forecast from `src/forecasting.py` (no runtime retraining).")

    hist = full_data["fc_history"]
    cv = full_data["fc_comparison"]
    fc = full_data["fc_28d"]

    best_model = str(cv.iloc[0]["model"])
    total_28d = float(fc["forecast_orders"].sum())
    expected_net_28d = float(fc["expected_net_contrib"].sum())
    be_daily = float(fc["breakeven_daily_orders"].iloc[0])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", best_model)
    c2.metric("Rolling CV WAPE (7d)", f"{cv.iloc[0]['wape_pct']:.2f}% (MAE {cv.iloc[0]['mae']:.2f})")
    c3.metric("28-Day Forecast Orders", format_indian_number(total_28d, 0))
    c4.metric("Projected 28-Day Net Contrib", format_inr(expected_net_28d))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["order_date"], y=hist["night_orders"], mode="lines+markers", name="Historical (56d)", line=dict(color=SLATE)))
    fig.add_trace(go.Scatter(x=fc["order_date"], y=fc["forecast_orders"], mode="lines+markers", name=f"Forecast ({best_model})", line=dict(color=INDIGO)))
    fig.add_trace(
        go.Scatter(
            x=pd.concat([fc["order_date"], fc["order_date"][::-1]]),
            y=pd.concat([fc["upper_95"], fc["lower_95"][::-1]]),
            fill="toself",
            fillcolor="rgba(79,70,229,0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="95% Prediction Interval",
        )
    )
    fig.add_vline(x="2026-11-23", line_dash="dot", line_color=SLATE)
    fig.add_hline(y=be_daily, line_dash="dash", line_color=CORAL, annotation_text=f"Break-Even: {be_daily:.1f}/day")
    fig.update_layout(title="Historical Night Demand & 28-Day Forecast vs. Break-Even", yaxis_title="Daily Night Orders")
    st.plotly_chart(apply_chart_theme(fig, 400), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Rolling Cross-Validation Model Comparison (h = 7)")
        st.dataframe(cv, use_container_width=True, hide_index=True)
    with col2:
        wk_fc = (
            fc.groupby("forecast_week", as_index=False)
            .agg(forecast_orders=("forecast_orders", "sum"), lower_95=("lower_95", "sum"), upper_95=("upper_95", "sum"), expected_net_contrib=("expected_net_contrib", "sum"))
        )
        st.markdown("#### Weekly Forecast Summary (Weeks 9–12)")
        st.dataframe(wk_fc, use_container_width=True, hide_index=True)

    st.info(
        "**Forecast Uncertainty Note:** Model selection reflects 7-day rolling validation accuracy across an 8-week (56-day) post-launch sample. "
        "Over a full 28-day horizon, prediction intervals widen substantially (`8,903` to `19,446` total orders) and constant unit economics are assumed."
    )


# ==============================================================================
# PAGE 6 — DATA QUALITY & SQL
# ==============================================================================
def render_data_quality_sql(full_data: dict[str, Any]) -> None:
    st.markdown("### Data Quality Audit & Official SQL Business Questions")
    tab1, tab2 = st.tabs(["Data Quality & Reconciliation", "12 Official Business Questions"])

    with tab1:
        audit = full_data["cleaning_audit"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Raw Order Rows", "3,40,249")
        c2.metric("Clean Delivered Orders", "3,16,981")
        c3.metric("Duplicates Removed", "3,702 (1,133 exact + 2,569 near)")
        c4.metric("UTC Rows Converted", "1,02,224 (legacy_pos)")

        st.dataframe(audit, use_container_width=True, hide_index=True)
        st.markdown(
            "**Key Reconciliation Highlights:** All 10,005 `-R` refund rows occurred exactly **6.0 hours** after their original delivered order "
            "(3,845 crossing dates, 4,303 crossing Night/Day, 33 crossing launch) and are attributed to the original order's timestamp and city. "
            "All 917 raw `is_test = True` rows (`C_TEST_QA`) and 13 raw city variants were resolved cleanly."
        )

    with tab2:
        st.caption("Official answers are computed directly by DuckDB SQL (`sql/business_questions.sql`) and remain independent of sidebar filters.")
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
