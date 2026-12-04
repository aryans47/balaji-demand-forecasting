"""Serving layer and API tests (requirement FR-09, test T-09)."""

import numpy as np
import pytest

from balaji_forecast.serving.artifacts import NotFound


def test_forecast_payload(sd):
    p = sd.forecast_payload("WAF-MS-045", "GJ-AHM")
    assert [f["horizon"] for f in p["forecasts"]] == [1, 2, 3, 4]
    assert p["forecasts"][0]["top_drivers"][0]["driver"] == "Promotion"
    assert p["forecasts"][1]["review_flag"] is True


def test_unknown_ids_raise(sd):
    with pytest.raises(NotFound) as e:
        sd.forecast_payload("NOPE", "GJ-AHM")
    assert e.value.code == "unknown_sku"
    with pytest.raises(NotFound):
        sd.replenishment_rows("D-XX-99")


def test_alerts_most_urgent_first(sd):
    total, rows = sd.alerts()
    assert total == 1 and rows["alert_status"].iloc[0] == "Will stock out"
    total, rows = sd.alerts(status=["OK", "Will stock out"])
    assert rows["alert_status"].tolist() == ["Will stock out", "OK"]


def test_accuracy_filters(sd):
    rows = sd.accuracy("overall", split="test")
    assert {r["model"] for r in rows} == {"Champion", "M1_moving_average_4"}
    assert sd.accuracy("overall", model="Champion", split="tune")[0]["wape_pct"] == 9.4


def test_simulate_order_is_consistent(sd):
    low = sd.simulate_order("D-GJ-AHM-01", "WAF-MS-045", on_hand=0, in_transit=0)
    high = sd.simulate_order("D-GJ-AHM-01", "WAF-MS-045", on_hand=5000, in_transit=0)
    assert low["recommended_order_units"] > 0 and low["recommended_order_units"] % 60 == 0
    assert low["alert_status"] == "Will stock out"
    assert high["recommended_order_units"] == 0
    assert np.allclose(low["weekly_forecast"], [700, 750, 700, 700])
