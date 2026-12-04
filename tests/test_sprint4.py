"""Replenishment rules, alerts, simulation, drivers and review flags (tests T-07, T-08, T-11)."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from balaji_forecast.explain.drivers import driver_of, top_drivers
from balaji_forecast.pipeline import add_review_flags
from balaji_forecast.replenishment.policy import (
    demand_over,
    distributor_error_sigma,
    distributor_shares,
    recommend,
)
from balaji_forecast.replenishment.simulate import simulate

Z95 = norm.ppf(0.95)


def sigma_for_ss(ss, lead_days, review=1.0):
    return ss / (Z95 * np.sqrt(lead_days / 7 + review))


def test_worked_example_reorder_point_is_420():
    """100 packs/day, 3-day lead time, 120 safety stock -> ROP = 420 (Phase 1 acceptance FR-07/08)."""
    rec = recommend([[700, 700, 700, 700]], sigma_for_ss(120, 3), 3, on_hand=1000, in_transit=0,
                    case_size=1, shelf_life_days=365)
    assert rec["reorder_point"].iloc[0] == pytest.approx(420)
    assert rec["safety_stock"].iloc[0] == pytest.approx(120)


def test_alert_when_stock_below_reorder_point():
    rec = recommend([[700] * 4] * 3, sigma_for_ss(120, 3), 3, on_hand=[200, 380, 1000], in_transit=0,
                    case_size=1, shelf_life_days=365)
    # stock left at arrival = on hand - 300: -100 (stock-out), 80 (< SS 120, at risk), 700 (ok)
    assert rec["alert_status"].tolist() == ["Will stock out", "At risk", "OK"]


def test_order_up_to_and_case_rounding():
    rec = recommend([[700] * 4], sigma_for_ss(120, 3), 3, on_hand=500, in_transit=100,
                    case_size=48, shelf_life_days=365)
    # S = 700 * (3/7 + 1) + 120 = 1120; position 600; need 520 -> 11 cases = 528
    assert rec["order_up_to"].iloc[0] == pytest.approx(1120)
    assert rec["recommended_order_units"].iloc[0] == 528


def test_shelf_life_caps_the_order_and_flags_excess():
    # wafers: 120-day shelf life -> max cover 0.4 * 120 / 7 = 6.86 weeks
    rec = recommend([[100] * 4], 400, 3, on_hand=600, in_transit=0, case_size=10, shelf_life_days=120)
    assert rec["shelf_life_capped"].iloc[0]
    assert (600 + rec["recommended_order_units"].iloc[0]) / 100 <= 6.86 + 1e-9
    excess = recommend([[100] * 4], 10, 3, on_hand=900, in_transit=0, case_size=10, shelf_life_days=120)
    assert excess["alert_status"].iloc[0] == "Excess"
    assert excess["recommended_order_units"].iloc[0] == 0


def test_demand_over_fractional_weeks():
    f = np.array([[100.0, 200.0, 300.0, 400.0]])
    assert demand_over(f, np.array([0.5]))[0] == pytest.approx(50)
    assert demand_over(f, np.array([1.5]))[0] == pytest.approx(200)
    assert demand_over(f, np.array([5.0]))[0] == pytest.approx(1400)


def test_distributor_shares_sum_to_one(cleaned):
    sh = distributor_shares(cleaned, 8)
    totals = sh.groupby(["territory_id", "sku_id"])["share"].sum()
    assert np.allclose(totals, 1.0)
    assert (sh["share"] > 0).all()


def test_driver_labels_and_top_drivers():
    assert driver_of("fest_diwali") == "Diwali"
    assert driver_of("lag_3") == "Recent sales trend"
    assert driver_of("discount_pct") == "Promotion"
    cols = ["lag_1", "roll_mean_4", "fest_diwali", "promotion_flag", "month"]
    contrib = np.array([[0.02, 0.03, 0.30, 0.10, -0.04]])
    out = json.loads(top_drivers(contrib, cols, k=3)[0])
    assert out[0] == {"driver": "Diwali", "effect_pct": 30.0}
    assert out[1]["driver"] == "Promotion"
    assert {d["driver"] for d in out} == {"Diwali", "Promotion", "Recent sales trend"}


def test_review_flags():
    fc = pd.DataFrame({"forecast_units": [100, 150, 100], "recent_4wk_avg": [100, 100, 100],
                       "weeks_of_history": [50, 50, 5], "lower_80": [90, 130, 90],
                       "upper_80": [110, 170, 110], "festival_window": [False, False, False]})
    out = add_review_flags(fc)
    assert out["review_flag"].tolist() == [False, True, True]
    assert out["review_reasons"].iloc[1] == "change_vs_recent_over_30pct"
    assert out["review_reasons"].iloc[2] == "short_history"


def test_simulation_forecast_policy_beats_as_is_on_spike():
    weeks = pd.date_range("2026-08-03", periods=12, freq="7D")
    demand = np.r_[np.full(6, 100.0), 250.0, 260.0, np.full(4, 100.0)]          # festival-like spike
    truth = pd.DataFrame({"week_start": weeks, "distributor_id": "D1", "sku_id": "S1",
                          "true_demand_units": demand})
    history = pd.DataFrame({"week_start": weeks[0] - pd.to_timedelta([7, 14], unit="D"),
                            "distributor_id": "D1", "sku_id": "S1", "units_sold": [100, 100]})
    champ = pd.DataFrame({"week_start": weeks, "territory_id": "T1", "sku_id": "S1", "forecast": demand})
    shares = pd.DataFrame({"territory_id": ["T1"], "sku_id": ["S1"], "distributor_id": ["D1"], "share": [1.0]})
    sigma = pd.DataFrame({"distributor_id": ["D1"], "sku_id": ["S1"], "sigma_distributor": [10.0]})
    products = pd.DataFrame({"sku_id": ["S1"], "case_size": [1], "shelf_life_days": [120]})
    territories = pd.DataFrame({"territory_id": ["T1"], "lead_time_days": [3]})
    dists = pd.DataFrame({"distributor_id": ["D1"], "territory_id": ["T1"]})
    cfg = {"service_level": 0.95, "review_period_weeks": 1, "shelf_life_cover_cap": 0.4}
    res = simulate(truth, history, champ, shares, sigma, products, territories, dists, cfg,
                   service_levels=[0.95, 0.99])
    assert res["as_is"]["stockout_week_pct"] > 0
    for key in ["forecast_driven_0.950", "forecast_driven_0.990"]:
        assert res[key]["stockout_week_pct"] < res["as_is"]["stockout_week_pct"]
    assert res["forecast_driven_0.990"]["avg_inventory_weeks_of_demand"] >= \
        res["forecast_driven_0.950"]["avg_inventory_weeks_of_demand"]


def test_distributor_error_sigma(cleaned):
    weeks = cleaned["week_start"].drop_duplicates().nlargest(10)
    terr = (cleaned[cleaned["week_start"].isin(weeks)]
            .groupby(["week_start", "territory_id", "sku_id"], as_index=False)["demand_clean"].sum()
            .rename(columns={"demand_clean": "forecast"}))
    sh = distributor_shares(cleaned, 8)
    sig = distributor_error_sigma(terr, cleaned, sh)
    assert {"distributor_id", "sku_id", "sigma_distributor"} <= set(sig.columns)
    assert (sig["sigma_distributor"].dropna() >= 0).all()
    assert sig["sigma_distributor"].notna().mean() > 0.9
