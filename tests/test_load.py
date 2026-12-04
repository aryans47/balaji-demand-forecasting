"""Warehouse load tests: totals reconcile and reloading is idempotent (NFR-05)."""

import pytest

from balaji_forecast.data.generate import generate, write_raw
from balaji_forecast.data.load import load_warehouse, validate_all, write_staging

duckdb = pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")


def test_load_reconciles_and_is_idempotent(small_settings):
    write_raw(generate(small_settings, n_weeks=12), small_settings)
    result = validate_all(small_settings)
    write_staging(result, small_settings)
    db = load_warehouse(result, small_settings)
    load_warehouse(result, small_settings)        # second run must not duplicate rows

    sales = result.tables["fact_sales_weekly"]
    con = duckdb.connect(str(db), read_only=True)
    n, units = con.execute("SELECT COUNT(*), SUM(units_sold) FROM fact_sales_weekly").fetchone()
    n_dim = con.execute("SELECT COUNT(*) FROM dim_product").fetchone()[0]
    con.close()
    assert n == len(sales)
    assert units == sales["units_sold"].sum()
    assert n_dim == 40
    assert (small_settings.path("staging") / "dq_report.json").exists()
