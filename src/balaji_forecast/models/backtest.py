"""Rolling-origin backtest (requirements FR-05 and FR-06).

For each forecast origin o (a Monday), every model forecasts weeks o .. o+3
(horizons 1-4). A model may train only on rows whose target week is before o,
and the feature frames guarantee test-row features use data up to o-1 only.

Origins: 12 origins every 4 weeks from 29 Dec 2025. The first 8 are for tuning;
the last 4 (Aug-Nov 2026) are the untouched test that gets reported.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from balaji_forecast.models.metrics import summarize

# A model takes (train_frame, test_frame) and returns one forecast per test row
Model = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]
KEYS = ["territory_id", "sku_id", "week_start"]


def make_origins(first_origin, n_origins: int, step_weeks: int) -> list[pd.Timestamp]:
    first = pd.Timestamp(first_origin)
    if first.weekday() != 0:
        raise ValueError("first_origin must be a Monday")
    return [first + pd.Timedelta(weeks=step_weeks * i) for i in range(n_origins)]


def run_backtest(frames: dict[int, pd.DataFrame], models: dict[str, Model],
                 origins: list[pd.Timestamp], tuning_origins: int) -> pd.DataFrame:
    rows = []
    for i, origin in enumerate(origins):
        split = "tune" if i < tuning_origins else "test"
        for h, frame in frames.items():
            target = origin + pd.Timedelta(weeks=h - 1)
            test = frame[(frame["week_start"] == target) & frame["demand"].notna()]
            if test.empty:
                continue
            train = frame[(frame["week_start"] < origin) & frame["demand"].notna()]
            for name, model in models.items():
                fc = np.clip(np.asarray(model(train, test), dtype=float), 0, None)
                rows.append(pd.DataFrame({
                    "model": name, "origin": origin, "split": split, "horizon": h,
                    "territory_id": test["territory_id"].astype(str).values,
                    "sku_id": test["sku_id"].astype(str).values,
                    "category": test["category"].astype(str).values,
                    "state": test["state"].astype(str).values,
                    "week_start": test["week_start"].values,
                    "festival_window": test["festival_window"].values,
                    "actual": test["demand"].values,
                    "forecast": fc,
                }))
    return pd.concat(rows, ignore_index=True)


def attach_truth(results: pd.DataFrame, truth_territory: pd.DataFrame) -> pd.DataFrame:
    """Add simulated true demand (territory level) for evaluation only (BR-23)."""
    return results.merge(truth_territory.rename(columns={"true_demand_units": "actual_true"}),
                         on=KEYS, how="left")


def report(results: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {
        "overall": summarize(results, ["model", "split"]),
        "by_horizon": summarize(results, ["model", "split", "horizon"]),
        "by_category": summarize(results, ["model", "split", "category"]),
        "by_state": summarize(results, ["model", "split", "state"]),
        "festival_vs_normal": summarize(results, ["model", "split", "festival_window"]),
    }
    if "actual_true" in results and results["actual_true"].notna().any():
        r = results.dropna(subset=["actual_true"])
        out["overall_vs_true"] = summarize(r, ["model", "split"], actual="actual_true")
    return out
