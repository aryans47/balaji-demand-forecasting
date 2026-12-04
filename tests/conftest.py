import copy
import json

import pandas as pd
import pytest

from balaji_forecast.config import Settings, load_settings
from balaji_forecast.data.generate import generate
from balaji_forecast.serving.artifacts import ServingData


def make_settings(root, **generator_overrides) -> Settings:
    base = load_settings()
    raw = copy.deepcopy(base.raw)
    raw["generator"].update(generator_overrides)
    return Settings(raw=raw, root=root)


@pytest.fixture(scope="session")
def clean_data(tmp_path_factory):
    """Full history, no injected errors: used to test the demand mechanics."""
    settings = make_settings(tmp_path_factory.mktemp("clean"), inject_errors=False)
    return generate(settings)


@pytest.fixture(scope="session")
def cleaned(clean_data):
    """Distributor-level cleaned demand from the clean dataset."""
    from balaji_forecast.features.clean_demand import clean_distributor_demand
    t = clean_data.tables
    return clean_distributor_demand(t["secondary_sales"], t["distributors"])


@pytest.fixture(scope="session")
def panel(clean_data, cleaned):
    from balaji_forecast.features.build_features import extend_panel
    from balaji_forecast.features.clean_demand import promotion_weeks, territory_panel
    promos = clean_data.tables["promotions"]
    return extend_panel(territory_panel(cleaned, promos), promotion_weeks(promos), 4)


@pytest.fixture(scope="session")
def frames(clean_data, panel):
    from balaji_forecast.features.build_features import build_all
    t = clean_data.tables
    return build_all(panel, t["products"], t["territories"], [1, 2, 3, 4])


@pytest.fixture
def small_settings(tmp_path):
    """Settings writing into a temp folder; used with a short history for speed."""
    return make_settings(tmp_path)


CFG = {"service_level": 0.95, "review_period_weeks": 1, "shelf_life_cover_cap": 0.4, "expiry_alert_days": 30}
WEEKS = pd.date_range("2026-12-07", periods=4, freq="7D")


@pytest.fixture
def sd() -> ServingData:
    forecast = pd.DataFrame({
        "run_id": "2026W50-x", "forecast_origin": WEEKS[0], "target_week": WEEKS, "horizon": [1, 2, 3, 4],
        "territory_id": "GJ-AHM", "sku_id": "WAF-MS-045", "category": "Wafers", "state": "Gujarat",
        "model_name": "M3_lightgbm", "forecast_units": [1400.0, 1500.0, 1400.0, 1400.0],
        "lower_80": [1200.0] * 4, "upper_80": [1600.0] * 4, "model_version": "M3_lightgbm-2026.12.07",
        "review_flag": [False, True, False, False], "review_reasons": ["", "festival_window", "", ""],
        "top_drivers": [json.dumps([{"driver": "Promotion", "effect_pct": 12.0}])] + ["[]"] * 3,
    })
    rep = pd.DataFrame({
        "distributor_id": ["D-GJ-AHM-01", "D-GJ-AHM-02"], "territory_id": "GJ-AHM", "state": "Gujarat",
        "sku_id": "WAF-MS-045", "category": "Wafers", "share": [0.5, 0.5], "lead_time_days": 3,
        "case_size": 60, "on_hand_units": [100, 900], "in_transit_units": [0, 0],
        "sigma_weekly": [80.0, 80.0], "projected_stock_at_arrival": [-200.0, 600.0],
        "alert_status": ["Will stock out", "OK"], "recommended_order_units": [960, 120],
        "stock_week": pd.Timestamp("2026-11-30"), "service_level": 0.99,
    })
    hist = pd.DataFrame({"territory_id": "GJ-AHM", "sku_id": "WAF-MS-045",
                         "week_start": pd.date_range("2025-12-08", periods=52, freq="7D"),
                         "units_sold": 1300, "demand": 1350.0, "promotion_flag": False})
    metrics = {"overall": [{"model": "Champion", "split": "test", "wape_pct": 9.9, "bias_pct": -0.9},
                           {"model": "M1_moving_average_4", "split": "test", "wape_pct": 14.6, "bias_pct": -1.5},
                           {"model": "Champion", "split": "tune", "wape_pct": 9.4, "bias_pct": 0.0}]}
    meta = {"products": [{"sku_id": "WAF-MS-045", "sku_name": "Masala 45 g", "category": "Wafers",
                          "shelf_life_days": 120}],
            "territories": [{"territory_id": "GJ-AHM", "territory_name": "Ahmedabad", "state": "Gujarat"}],
            "distributors": [{"distributor_id": "D-GJ-AHM-01"}, {"distributor_id": "D-GJ-AHM-02"}]}
    return ServingData(forecast, rep, hist, pd.DataFrame(), metrics, {"last_run_id": "2026W50-x"},
                       {"chosen_service_level": 0.99}, meta, CFG)


