"""ETS, gradient boosting, ensemble, champion selection and interval tests (T-05)."""

import numpy as np
import pandas as pd
import pytest

from balaji_forecast.models.ets import DampedHoltETS, damped_sum
from balaji_forecast.models.gbm import GlobalGBM
from balaji_forecast.models.select import (
    add_ensemble,
    apply_intervals,
    choose_champions,
    coverage,
    interval_table,
)

WEEKS = pd.date_range("2025-01-06", periods=40, freq="7D")


def toy_panel(values_a, values_b=None):
    rows = [{"territory_id": "T1", "sku_id": "A", "week_start": w, "demand": v} for w, v in zip(WEEKS, values_a, strict=True)]
    if values_b is not None:
        rows += [{"territory_id": "T1", "sku_id": "B", "week_start": w, "demand": v}
                 for w, v in zip(WEEKS, values_b, strict=True)]
    return pd.DataFrame(rows)


def make_rows(sku, target, h, category="Wafers"):
    return pd.DataFrame({"territory_id": ["T1"], "sku_id": [sku], "week_start": [target],
                         "horizon": [h], "category": [category], "roll_mean_4": [np.nan]})


def test_damped_sum():
    assert damped_sum(1.0, 3) == 3
    assert damped_sum(0.5, 2) == pytest.approx(0.75)


def test_ets_constant_series_forecasts_constant():
    ets = DampedHoltETS(toy_panel([100.0] * 40), {"A": "Wafers"})
    ets.params = {"Wafers": (0.3, 0.1, 0.9)}
    assert ets.predict(make_rows("A", WEEKS[30], 2))[0] == pytest.approx(100.0)


def test_ets_follows_trend():
    ets = DampedHoltETS(toy_panel([100.0 + 10 * i for i in range(40)]), {"A": "Wafers"})
    ets.params = {"Wafers": (0.6, 0.3, 1.0)}
    fc = ets.predict(make_rows("A", WEEKS[30], 1))[0]       # true value 400
    assert 385 < fc < 415


def test_ets_uses_only_data_before_origin():
    base = [100.0] * 40
    shocked = base[:25] + [1000.0] * 15
    target, h = WEEKS[26], 2                                  # origin = week 25, state at week 24
    a = DampedHoltETS(toy_panel(base), {"A": "Wafers"})
    b = DampedHoltETS(toy_panel(shocked), {"A": "Wafers"})
    for m in (a, b):
        m.params = {"Wafers": (0.5, 0.1, 0.9)}
    assert a.predict(make_rows("A", target, h))[0] == pytest.approx(b.predict(make_rows("A", target, h))[0])


def test_ets_tune_picks_params_per_category():
    rng = np.random.default_rng(0)
    smooth = 100 + rng.normal(0, 1, 40)
    jumpy = np.r_[np.full(20, 100.0), np.full(20, 200.0)]
    ets = DampedHoltETS(toy_panel(smooth, jumpy), {"A": "Wafers", "B": "Namkeen"})
    rows = pd.concat([make_rows("A", w, 1, "Wafers") for w in WEEKS[22:30]]
                     + [make_rows("B", w, 1, "Namkeen") for w in WEEKS[22:30]], ignore_index=True)
    rows["demand"] = np.r_[smooth[22:30], jumpy[22:30]]
    params = ets.tune(rows, {"alpha": [0.1, 0.8], "beta": [0.0], "phi": [0.9]})
    assert params["Namkeen"][0] == 0.8        # level shift -> react fast
    assert params["Wafers"][0] == 0.1         # noise only -> smooth heavily


def test_gbm_fits_and_predicts(frames):
    f = frames[1]
    f = f[f["territory_id"].isin(["GJ-AHM", "MH-PUN"])]
    origin = pd.Timestamp("2026-09-07")
    train = f[(f["week_start"] < origin) & f["demand"].notna()]
    test = f[f["week_start"] == origin]
    model = GlobalGBM({"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 15,
                       "min_child_samples": 20}).fit(train)
    fc = model.predict(test)
    assert len(fc) == len(test) and (fc >= 0).all()
    ratio = fc.sum() / test["demand"].sum()
    assert 0.7 < ratio < 1.3


def _results():
    rows = []
    for split in ["tune", "test"]:
        for i in range(50):
            actual = 100.0
            for model, fc in [("M1_moving_average_4", 120.0), ("M2_ets_damped", 110.0),
                              ("M3_lightgbm", 92.0 + (i % 3)), ("M9_biased", 107.0)]:
                rows.append({"model": model, "split": split, "origin": pd.Timestamp("2026-01-05"),
                             "horizon": 1 + i % 2, "territory_id": f"T{i}", "sku_id": "A",
                             "category": "Wafers", "actual": actual, "forecast": fc})
    return pd.DataFrame(rows)


def test_add_ensemble_averages_members():
    res = add_ensemble(_results(), ["M2_ets_damped", "M3_lightgbm"], "M4_ensemble")
    ens = res[res["model"] == "M4_ensemble"]
    assert len(ens) == 100
    assert ens["forecast"].iloc[0] == pytest.approx((110 + 92) / 2)


def test_champion_needs_low_bias_and_to_beat_baseline():
    res = _results()
    champ = choose_champions(res, max_abs_bias=0.05).set_index("category")
    # M3 has WAPE ~7% and bias ~-7% (too biased); M9 has 7% WAPE but +7% bias; M2 is 10%/+10%.
    # Nothing passes the bias rule, so the best baseline is kept.
    assert champ.loc["Wafers", "champion"] == "M1_moving_average_4"
    res.loc[res["model"] == "M3_lightgbm", "forecast"] = 98.0
    champ = choose_champions(res, max_abs_bias=0.05).set_index("category")
    assert champ.loc["Wafers", "champion"] == "M3_lightgbm"


def test_intervals_and_coverage():
    rng = np.random.default_rng(1)
    n = 2000
    df = pd.DataFrame({"split": "tune", "category": "Wafers", "horizon": 1,
                       "forecast": 100.0, "actual": 100 * rng.lognormal(0, 0.1, n)})
    table = interval_table(df)
    test = df.assign(split="test", actual=100 * rng.lognormal(0, 0.1, n))
    with_iv = apply_intervals(test, table)
    assert (with_iv["lower_80"] < with_iv["forecast"]).all()
    assert (with_iv["upper_80"] > with_iv["forecast"]).all()
    assert 0.75 < coverage(with_iv) < 0.85
