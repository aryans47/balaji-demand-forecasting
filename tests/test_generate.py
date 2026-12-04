"""Tests for the synthetic data generator (requirement FR-01, test T-01)."""

import numpy as np
import pandas as pd

from balaji_forecast.data.calendar import festival_table
from balaji_forecast.data.generate import generate, summary

KEYS = ["week_start", "distributor_id", "sku_id"]


def _joined(data):
    t = data.tables
    return t["secondary_sales"].merge(t["true_demand"], on=KEYS).merge(
        t["products"][["sku_id", "category"]], on="sku_id").merge(
        t["distributors"][["distributor_id", "territory_id"]], on="distributor_id")


def test_dimensions(clean_data):
    t = clean_data.tables
    assert len(t["products"]) == 40
    assert len(t["territories"]) == 12
    assert len(t["distributors"]) == 36
    assert t["secondary_sales"]["week_start"].nunique() == 205
    assert t["products"].groupby("category").size().to_dict() == {
        "Confectionery": 4, "Namkeen": 12, "Noodles": 4, "Wafers": 14, "Western snacks": 6}


def test_keys_unique_and_non_negative(clean_data):
    s = clean_data.tables["secondary_sales"]
    assert not s.duplicated(KEYS).any()
    assert (s["units_sold"] >= 0).all()
    assert (clean_data.tables["true_demand"]["true_demand_units"] >= 0).all()


def test_sales_are_capped_demand(clean_data):
    """Recorded sales equal true demand except in stock-out weeks, where they are lower."""
    df = _joined(clean_data)
    normal = df[~df["stockout_flag"]]
    out = df[df["stockout_flag"]]
    assert (normal["units_sold"] == normal["true_demand_units"]).all()
    assert (out["units_sold"] < out["true_demand_units"]).all()


def test_stockout_rate_in_target_range(clean_data):
    rate = summary(clean_data)["stockout_rate"]
    assert 0.02 <= rate <= 0.06, rate


def test_stockouts_more_likely_in_promotions(clean_data):
    s = clean_data.tables["secondary_sales"]
    rates = s.groupby("promotion_flag")["stockout_flag"].mean()
    assert rates[True] > 2 * rates[False]


def test_promotion_uplift(clean_data):
    df = _joined(clean_data)
    by_flag = df.groupby("promotion_flag")["true_demand_units"].mean()
    assert by_flag[True] > 1.1 * by_flag[False]


def test_diwali_uplift_for_namkeen(clean_data):
    df = _joined(clean_data)
    nmk = df[df["category"] == "Namkeen"].groupby("week_start")["true_demand_units"].sum()
    diwali_weeks = festival_table().query("festival_name == 'Diwali'")["festival_week"]
    peak = nmk.reindex(pd.DatetimeIndex(diwali_weeks)).dropna()
    # compare with the median of the 8 weeks starting 6 weeks before each Diwali week
    base = [nmk[(nmk.index >= w - pd.Timedelta(weeks=14)) & (nmk.index < w - pd.Timedelta(weeks=6))].median()
            for w in peak.index]
    assert (peak.values > 1.3 * np.array(base)).all()


def test_regional_taste_namkeen_gujarat_vs_maharashtra(clean_data):
    df = _joined(clean_data)
    df["state"] = df["territory_id"].str[:2]
    share = (df.groupby(["state", "category"])["true_demand_units"].sum()
             / df.groupby("state")["true_demand_units"].sum())
    assert share[("GJ", "Namkeen")] > share[("MH", "Namkeen")]
    assert share[("MH", "Western snacks")] > share[("GJ", "Western snacks")]


def test_inventory_balances(clean_data):
    inv = clean_data.tables["stock"]
    lhs = inv["opening_units"] + inv["receipts_units"] - inv["sales_units"] - inv["expired_units"]
    assert (lhs == inv["closing_units"]).all()


def test_product_lifecycle(clean_data):
    s = clean_data.tables["secondary_sales"]
    first = s.groupby("sku_id")["week_start"].min()
    last = s.groupby("sku_id")["week_start"].max()
    assert first["WAF-PD-045"] == pd.Timestamp("2025-03-03")
    assert last["CNF-JL-100"] < pd.Timestamp("2026-06-29")


def test_late_distributors_start_on_onboard_date(clean_data):
    s = clean_data.tables["secondary_sales"]
    first = s.groupby("distributor_id")["week_start"].min()
    assert first["D-RJ-JAI-04"] == pd.Timestamp("2024-07-01")
    assert first["D-MH-NGP-03"] == pd.Timestamp("2025-04-07")


def test_reproducible(small_settings):
    a = generate(small_settings, n_weeks=20).tables["true_demand"]["true_demand_units"].sum()
    b = generate(small_settings, n_weeks=20).tables["true_demand"]["true_demand_units"].sum()
    assert a == b
