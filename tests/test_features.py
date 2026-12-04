"""Feature tests: no leakage, correct lags and festival offsets (test T-04)."""

import numpy as np
import pandas as pd
import pytest

from balaji_forecast.features.build_features import build_horizon_frame, feature_columns


@pytest.mark.parametrize("h", [1, 2, 3, 4])
def test_lags_respect_horizon(frames, h):
    lags = [c for c in frames[h].columns if c.startswith("lag_")]
    assert all(int(c.split("_")[1]) >= h for c in lags)


@pytest.mark.parametrize("h", [1, 4])
def test_no_leakage(clean_data, panel, h):
    """Changing demand after a cut-off must not change features of rows with target <= cut-off + h."""
    t = clean_data.tables
    series = panel[panel["territory_id"].isin(["GJ-AHM", "RJ-JAI"])].copy()
    base = build_horizon_frame(series, h, t["products"], t["territories"])
    cutoff = pd.Timestamp("2026-03-02")
    shocked = series.copy()
    shocked.loc[shocked["week_start"] > cutoff, "demand"] *= 10
    after = build_horizon_frame(shocked, h, t["products"], t["territories"])

    keep = base["week_start"] <= cutoff + pd.Timedelta(weeks=h)
    cols = [c for c in feature_columns(base) if base[c].dtype.kind in "fiub"]
    pd.testing.assert_frame_equal(base.loc[keep, cols], after.loc[keep, cols])
    # and the features of a later row *do* react, so the test can detect leakage
    later = base["week_start"] == cutoff + pd.Timedelta(weeks=h + 1)
    assert not np.allclose(base.loc[later, "roll_mean_4"], after.loc[later, "roll_mean_4"])


def test_lag_values(frames):
    f = frames[1]
    s = f[(f["territory_id"] == "GJ-RJK") & (f["sku_id"] == "WAF-SS-020")].reset_index(drop=True)
    assert s.loc[10, "lag_1"] == s.loc[9, "demand"]
    assert s.loc[60, "lag_52"] == s.loc[8, "demand"]
    assert s.loc[10, "roll_mean_4"] == pytest.approx(s.loc[6:9, "demand"].mean())


def test_festival_offsets(frames):
    f = frames[1].drop_duplicates("week_start").set_index("week_start")
    assert f.loc[pd.Timestamp("2026-11-02"), "fest_diwali"] == 0      # Diwali 8 Nov 2026
    assert f.loc[pd.Timestamp("2026-10-26"), "fest_diwali"] == -1
    assert f.loc[pd.Timestamp("2026-11-09"), "fest_diwali"] == 1
    assert np.isnan(f.loc[pd.Timestamp("2026-07-06"), "fest_diwali"])


def test_future_rows_exist_without_demand(frames):
    f = frames[1]
    future = f[f["demand"].isna()]
    assert future["week_start"].nunique() == 4
    assert future["week_start"].min() == pd.Timestamp("2026-12-07")
