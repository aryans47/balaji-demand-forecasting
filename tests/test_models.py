"""Metrics, baselines and backtest tests (tests T-05, T-06)."""

import numpy as np
import pandas as pd
import pytest

from balaji_forecast.models.backtest import make_origins, report, run_backtest
from balaji_forecast.models.baselines import moving_average_4, seasonal_naive_trend
from balaji_forecast.models.metrics import bias, mae, summarize, wape
from balaji_forecast.pipeline import baseline_models


def test_metric_values():
    actual, forecast = [100, 200, 0], [110, 180, 10]
    assert wape(actual, forecast) == pytest.approx(40 / 300)
    assert bias(actual, forecast) == pytest.approx(0 / 300)
    assert bias([100], [120]) == pytest.approx(0.2)          # over-forecast is positive (BR-22)
    assert mae(actual, forecast) == pytest.approx(40 / 3)


def test_summarize_groups():
    df = pd.DataFrame({"g": ["a", "a", "b"], "actual": [100, 100, 50], "forecast": [90, 110, 75]})
    s = summarize(df, ["g"]).set_index("g")
    assert s.loc["a", "wape_pct"] == 10.0 and s.loc["a", "bias_pct"] == 0.0
    assert s.loc["b", "bias_pct"] == 50.0


def test_origins_match_config():
    o = make_origins("2025-12-29", 12, 4)
    assert o[0] == pd.Timestamp("2025-12-29") and o[-1] == pd.Timestamp("2026-11-02")
    assert all(d.weekday() == 0 for d in o)
    with pytest.raises(ValueError):
        make_origins("2025-12-30", 2, 4)


def test_seasonal_naive_trend():
    f = pd.DataFrame({"roll_mean_4": [110.0, 50.0], "lag_52": [100.0, np.nan],
                      "roll_mean_4_ly": [100.0, np.nan]})
    assert seasonal_naive_trend(f) == pytest.approx([110.0, 50.0])   # +10% trend; fallback to MA4
    assert moving_average_4(f).tolist() == [110.0, 50.0]


def test_backtest_shape_and_splits(frames):
    origins = make_origins("2026-08-10", 4, 4)
    res = run_backtest(frames, baseline_models(), origins, tuning_origins=2)
    n_series = (frames[1]["week_start"] == pd.Timestamp("2026-08-10")).sum()
    assert len(res) == pytest.approx(2 * 4 * 4 * n_series, rel=0.02)   # models x origins x horizons
    assert set(res["split"]) == {"tune", "test"}
    assert (res["forecast"] >= 0).all()
    rep = report(res)
    assert {"overall", "by_horizon", "by_category"} <= set(rep)


def test_backtest_target_weeks(frames):
    origin = pd.Timestamp("2026-08-10")
    res = run_backtest(frames, baseline_models(), [origin], tuning_origins=0)
    got = res.groupby("horizon")["week_start"].first()
    for h in range(1, 5):
        assert got[h] == origin + pd.Timedelta(weeks=h - 1)
