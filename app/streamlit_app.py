"""Streamlit web app: forecasts, order recommendations, alerts and model accuracy.

Run locally:  make app   ->  http://localhost:8501
Reads the same artifacts as the API through balaji_forecast.serving.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from balaji_forecast.config import load_settings
from balaji_forecast.serving.artifacts import ServingData

st.set_page_config(page_title="Balaji Wafers – demand forecasting", layout="wide")
BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#9e9e9e"


@st.cache_resource
def load() -> ServingData:
    settings = load_settings()
    return ServingData.from_dir(settings.path("artifacts"), settings["replenishment"])


d = load()
info = d.run_info()
products = pd.DataFrame(d.meta["products"])
territories = pd.DataFrame(d.meta["territories"])
distributors = pd.DataFrame(d.meta["distributors"])
sku_label = dict(zip(products["sku_id"], products["sku_id"] + " · " + products["sku_name"], strict=True))
terr_label = dict(zip(territories["territory_id"],
                      territories["territory_name"] + " (" + territories["state"] + ")", strict=True))

st.title("Balaji Wafers – weekly demand forecasting and replenishment")
st.caption(f"Forecast run {info['run_id']} · history through {info['trained_through_week']} · "
           f"model backend {info['gbm_backend']} · **All data is synthetic** and does not represent "
           "Balaji Wafers' actual business.")

tab_overview, tab_fc, tab_rep, tab_acc = st.tabs(
    ["Overview", "Forecast explorer", "Orders and alerts", "Model accuracy"])

# ---------------------------------------------------------------------------
with tab_overview:
    overall = pd.DataFrame(d.accuracy("overall"))
    champ = overall[overall["model"] == "Champion"].iloc[0]
    base = overall[overall["model"] == "M1_moving_average_4"].iloc[0]
    sim = d.simulation
    asis = sim.get("test", {}).get("as_is", {})
    fdr = sim.get("test_result_forecast_driven", {})

    c = st.columns(4)
    c[0].metric("Forecast error (WAPE, test)", f"{champ['wape_pct']:.1f}%",
                f"{champ['wape_pct'] - base['wape_pct']:+.1f} pts vs baseline", delta_color="inverse")
    c[1].metric("Forecast bias (test)", f"{champ['bias_pct']:+.1f}%")
    if fdr:
        c[2].metric("Stock-out weeks (simulated)", f"{fdr['stockout_week_pct']:.2f}%",
                    f"{fdr['stockout_weeks_change_pct']:+.0f}% vs as-is rule", delta_color="inverse")
        c[3].metric("Inventory (simulated)", f"{fdr['avg_inventory_weeks_of_demand']:.2f} wks",
                    f"{fdr['inventory_change_pct']:+.0f}% vs as-is rule", delta_color="inverse")

    st.markdown(
        f"- The champion model forecasts each territory × SKU 1–4 weeks ahead with **{champ['wape_pct']:.1f}%** "
        f"error on four untouched test months, against **{base['wape_pct']:.1f}%** for a 4-week moving average.\n"
        f"- Replayed against true demand, forecast-driven ordering cut stock-out weeks from "
        f"**{asis.get('stockout_week_pct', float('nan')):.2f}%** to **{fdr.get('stockout_week_pct', float('nan')):.2f}%** "
        f"while holding **{fdr.get('inventory_change_pct', 0):+.0f}%** inventory.")

    weekly = (d.forecast.groupby(["target_week", "category"])["forecast_units"].sum().reset_index())
    fig = go.Figure()
    for cat, g in weekly.groupby("category"):
        fig.add_bar(x=g["target_week"], y=g["forecast_units"], name=cat)
    fig.update_layout(barmode="stack", title="Forecast for the next 4 weeks by category (packs)",
                      height=380, margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
with tab_fc:
    c1, c2 = st.columns(2)
    terr = c1.selectbox("Territory", list(terr_label), format_func=terr_label.get, key="fc_terr")
    available = sorted(d.forecast.loc[d.forecast["territory_id"] == terr, "sku_id"].unique())
    sku = c2.selectbox("SKU", available, format_func=sku_label.get, key="fc_sku")

    hist = d.history_rows(sku, terr, 52)
    fc = d.forecast_rows(sku, terr)
    fig = go.Figure()
    fig.add_scatter(x=hist["week_start"], y=hist["units_sold"], name="Recorded sales",
                    line=dict(color=GREY, width=1.5))
    fig.add_scatter(x=hist["week_start"], y=hist["demand"], name="Demand (cleaned)",
                    line=dict(color=BLUE, width=2))
    fig.add_scatter(x=fc["target_week"], y=fc["upper_80"], line=dict(width=0), showlegend=False,
                    hoverinfo="skip")
    fig.add_scatter(x=fc["target_week"], y=fc["lower_80"], fill="tonexty", line=dict(width=0),
                    fillcolor="rgba(255,127,14,0.2)", name="80% interval")
    fig.add_scatter(x=fc["target_week"], y=fc["forecast_units"], name="Forecast",
                    line=dict(color=ORANGE, width=2.5), mode="lines+markers")
    fig.update_layout(height=420, margin=dict(t=30, b=10), yaxis_title="packs per week",
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

    payload = d.forecast_payload(sku, terr)
    rows = []
    for r in payload["forecasts"]:
        drivers = ", ".join(f"{x['driver']} {x['effect_pct']:+.0f}%" for x in r["top_drivers"]) or "–"
        rows.append({"Week": r["target_week"], "Forecast": int(r["forecast_units"]),
                     "80% range": f"{int(r['lower_80']):,} – {int(r['upper_80']):,}",
                     "Model": r["model_name"], "Top drivers (vs recent level)": drivers,
                     "Review": r["review_reasons"] or "–"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
with tab_rep:
    rep = d.replenishment
    c = st.columns(4)
    for col, status in zip(c, ["Will stock out", "At risk", "Excess", "OK"], strict=True):
        col.metric(status, int((rep["alert_status"] == status).sum()))
    st.caption(f"Stock position as of {pd.Timestamp(rep['stock_week'].iloc[0]).date()} · "
               f"service-level setting {info['service_level']} (calibrated by simulation)")

    f1, f2 = st.columns(2)
    states = ["All"] + sorted(rep["state"].unique())
    state = f1.selectbox("State", states)
    status = f2.multiselect("Alert status", ["Will stock out", "At risk", "Excess", "OK"],
                            default=["Will stock out", "At risk", "Excess"])
    total, alerts = d.alerts(None if state == "All" else state, status or None, limit=500)
    show = alerts[["distributor_id", "sku_id", "alert_status", "on_hand_units", "in_transit_units",
                   "forecast_week1", "safety_stock", "reorder_point", "recommended_order_units",
                   "weeks_of_cover_after_order"]]
    st.write(f"{total} items")
    st.dataframe(show, hide_index=True, use_container_width=True)

    st.subheader("What-if order calculator")
    w1, w2, w3, w4 = st.columns(4)
    dist = w1.selectbox("Distributor", sorted(rep["distributor_id"].unique()))
    skus = sorted(rep.loc[rep["distributor_id"] == dist, "sku_id"].unique())
    wsku = w2.selectbox("SKU ", skus, format_func=sku_label.get)
    current = rep[(rep["distributor_id"] == dist) & (rep["sku_id"] == wsku)].iloc[0]
    on_hand = w3.number_input("On hand (packs)", min_value=0, value=int(current["on_hand_units"]), step=50)
    in_transit = w4.number_input("In transit (packs)", min_value=0, value=int(current["in_transit_units"]),
                                 step=50)
    res = d.simulate_order(dist, wsku, on_hand, in_transit)
    r = st.columns(4)
    r[0].metric("Recommended order", f"{res['recommended_order_units']:,} packs")
    r[1].metric("Reorder point", f"{res['reorder_point']:,.0f}")
    r[2].metric("Safety stock", f"{res['safety_stock']:,.0f}")
    r[3].metric("Alert", res["alert_status"])

# ---------------------------------------------------------------------------
with tab_acc:
    overall = pd.DataFrame(d.accuracy("overall")).sort_values("wape_pct")
    fig = go.Figure(go.Bar(x=overall["wape_pct"], y=overall["model"], orientation="h",
                           marker_color=[ORANGE if m == "Champion" else BLUE for m in overall["model"]],
                           text=overall["wape_pct"].map("{:.1f}%".format), textposition="outside"))
    fig.update_layout(title="Test WAPE by model (Aug–Nov 2026, lower is better)", height=340,
                      margin=dict(t=50, b=10), xaxis_title="WAPE %", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, use_container_width=True)

    by_h = pd.DataFrame(d.accuracy("horizon"))
    by_h = by_h[by_h["model"].isin(["Champion", "M1_moving_average_4", "M0_seasonal_naive"])]
    fig = go.Figure()
    for m, g in by_h.groupby("model"):
        fig.add_scatter(x=g["horizon"], y=g["wape_pct"], name=m, mode="lines+markers")
    fig.update_layout(title="Test WAPE by weeks ahead", height=320, margin=dict(t=50, b=10),
                      xaxis=dict(dtick=1, title="weeks ahead"), yaxis_title="WAPE %")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.markdown("**Champion per category** (chosen on the tuning origins)")
    c1.dataframe(pd.DataFrame(d.registry.get("champions", []))[
        ["category", "champion", "tune_wape_pct", "tune_bias_pct"]], hide_index=True)
    c2.markdown("**By category (test)**")
    cat = pd.DataFrame(d.accuracy("category", model="Champion"))
    c2.dataframe(cat[["category", "wape_pct", "bias_pct"]], hide_index=True)
    st.caption(f"80% prediction interval coverage on the test origins: "
               f"{d.registry.get('interval_coverage_test', float('nan')):.1%}")
