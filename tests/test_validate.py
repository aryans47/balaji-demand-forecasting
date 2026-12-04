"""Tests for data validation rules DV-01 to DV-08 (requirement FR-02, test T-02)."""

import pandas as pd
import pytest

from balaji_forecast.data import validate as v
from balaji_forecast.data.generate import generate, write_raw
from balaji_forecast.data.load import validate_all

DISTS = {"D1", "D2"}
SKUS = {"S1", "S2"}


def sales_row(**kw):
    row = {"week_start": "2026-11-30", "distributor_id": "D1", "sku_id": "S1", "units_sold": 100,
           "gross_sales_inr": 850.0, "discount_inr": 17.0, "net_sales_inr": 833.0,
           "return_units": 0, "promotion_flag": False, "stockout_flag": False}
    row.update(kw)
    return row


def run(rows):
    return v.validate_feed(pd.DataFrame(rows), "secondary_sales", DISTS, SKUS)


def test_clean_rows_pass():
    res = run([sales_row(), sales_row(sku_id="S2")])
    assert len(res.clean) == 2 and len(res.rejects) == 0


def test_dv01_missing_column_rejects_file():
    df = pd.DataFrame([sales_row()]).drop(columns=["units_sold"])
    with pytest.raises(v.SchemaError):
        v.validate_feed(df, "secondary_sales", DISTS, SKUS)


@pytest.mark.parametrize("bad, rule", [
    (sales_row(distributor_id=None), "DV-02"),
    (sales_row(week_start="not a date"), "DV-02"),
    (sales_row(distributor_id="D9"), "DV-03"),
    (sales_row(sku_id="S9"), "DV-03"),
    (sales_row(units_sold=-5), "DV-04"),
    (sales_row(units_sold="abc"), "DV-04"),
    (sales_row(net_sales_inr=999.0), "DV-04"),
])
def test_bad_rows_are_rejected_with_rule(bad, rule):
    res = run([sales_row(sku_id="S2"), bad])
    assert len(res.clean) == 1
    assert res.rejects["rule"].tolist() == [rule]


def test_dv05_duplicate_keeps_last():
    res = run([sales_row(units_sold=100), sales_row(units_sold=120)])
    assert res.clean["units_sold"].tolist() == [120]
    assert res.rejects["rule"].tolist() == ["DV-05"]


def test_dv06_missing_distributor():
    clean = pd.DataFrame([sales_row()])
    dists = pd.DataFrame({"distributor_id": ["D1", "D2", "D3"],
                          "onboard_date": ["2023-01-02", "2023-01-02", "2027-01-04"]})
    assert v.missing_distributors(clean, pd.Timestamp("2026-11-30"), dists) == ["D2"]


def test_dv07_flags_spike_but_keeps_row():
    weeks = pd.date_range("2026-01-05", periods=10, freq="7D")
    units = [100, 110, 95, 105, 100, 98, 102, 100, 900, 101]
    df = pd.DataFrame({"week_start": weeks, "distributor_id": "D1", "sku_id": "S1", "units_sold": units})
    flags = v.flag_outliers(df)
    assert flags.tolist() == [False] * 8 + [True, False]


def test_dv08_stops_run():
    assert v.check_batch(1000, 10, 0.02) == 0.01
    with pytest.raises(v.BatchRejected):
        v.check_batch(1000, 30, 0.02)


def test_end_to_end_validation_catches_injected_problems(small_settings):
    data = generate(small_settings, n_weeks=30)
    write_raw(data, small_settings)
    result = validate_all(small_settings)
    inj = data.injected
    assert result.report["rejects_by_rule"] == {
        "DV-03": inj["unknown_sku"], "DV-04": inj["negative"], "DV-05": inj["duplicate"]}
    assert result.report["flags_by_rule"].get("DV-06") == 1
    sales = result.tables["fact_sales_weekly"]
    assert not sales.duplicated(["week_start", "distributor_id", "sku_id"]).any()
    assert (sales["units_sold"] >= 0).all()
    assert result.tables["dim_date"]["week_start"].is_unique
