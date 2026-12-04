"""Demand cleaning tests (requirement FR-03, rules BR-03/BR-04, test T-03)."""

import pandas as pd

from balaji_forecast.features.clean_demand import (
    clean_distributor_demand,
    evaluate_cleaning,
    territory_panel,
)


def test_uncensored_weeks_unchanged(cleaned):
    ok = cleaned[~cleaned["censored"]]
    assert (ok["demand_clean"] == ok["units_sold"]).all()


def test_censored_weeks_never_below_recorded(cleaned):
    c = cleaned[cleaned["stockout_flag"]]
    assert (c["demand_clean"] >= c["units_sold"]).all()
    assert (c["demand_clean"] > c["units_sold"]).mean() > 0.9


def test_cleaning_moves_closer_to_true_demand(clean_data, cleaned):
    rep = evaluate_cleaning(cleaned, clean_data.tables["true_demand"])
    assert abs(rep["cleaned_vs_true_gap_pct"]) < abs(rep["recorded_vs_true_gap_pct"]) / 2
    assert rep["cleaned_wape_pct"] < rep["recorded_wape_pct"]
    assert rep["lost_demand_recovered_pct"] > 50


def test_missing_file_week_is_imputed(clean_data):
    t = clean_data.tables
    sales = t["secondary_sales"]
    week = pd.Timestamp("2025-06-02")
    drop = (sales["week_start"] == week) & (sales["distributor_id"] == "D-GJ-AHM-01")
    out = clean_distributor_demand(sales[~drop], t["distributors"])
    rows = out[(out["week_start"] == week) & (out["distributor_id"] == "D-GJ-AHM-01")]
    assert len(rows) == drop.sum()
    assert rows["missing_flag"].all()
    assert (rows["demand_clean"] > 0).all()


def test_reference_uses_only_past_weeks(clean_data):
    """Changing a later week must not change the cleaned value of an earlier week."""
    t = clean_data.tables
    sales = t["secondary_sales"].copy()
    base = clean_distributor_demand(sales, t["distributors"])
    cutoff = pd.Timestamp("2025-01-06")
    sales.loc[sales["week_start"] > cutoff, "units_sold"] *= 3
    changed = clean_distributor_demand(sales, t["distributors"])
    before = base["week_start"] <= cutoff
    pd.testing.assert_series_equal(base.loc[before, "demand_clean"], changed.loc[before, "demand_clean"])


def test_territory_panel_sums_distributors(clean_data, cleaned):
    panel = territory_panel(cleaned, clean_data.tables["promotions"])
    assert panel["demand"].sum() == cleaned["demand_clean"].sum()
    assert not panel.duplicated(["territory_id", "sku_id", "week_start"]).any()
    assert 0.03 < panel["promotion_flag"].mean() < 0.12
