"""Forecast accuracy metrics (business rules BR-21 to BR-23).

WAPE  = sum|actual - forecast| / sum actual        (volume-weighted error)
Bias  = sum(forecast - actual) / sum actual         (+ over-forecast, - under-forecast)
MAE   = mean|actual - forecast|                     (in units)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    denom = a.sum()
    return float(np.abs(a - f).sum() / denom) if denom else np.nan


def bias(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    denom = a.sum()
    return float((f - a).sum() / denom) if denom else np.nan


def mae(actual, forecast) -> float:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(a - f).mean()) if len(a) else np.nan


def summarize(df: pd.DataFrame, by: list[str], actual: str = "actual",
              forecast: str = "forecast") -> pd.DataFrame:
    """WAPE, bias and MAE per group, as percentages for WAPE and bias."""
    def one(g: pd.DataFrame) -> pd.Series:
        return pd.Series({
            "wape_pct": 100 * wape(g[actual], g[forecast]),
            "bias_pct": 100 * bias(g[actual], g[forecast]),
            "mae": mae(g[actual], g[forecast]),
            "n": len(g),
        })
    out = df.groupby(by, observed=True)[[actual, forecast]].apply(one).reset_index()
    out["n"] = out["n"].astype(int)
    return out.round({"wape_pct": 2, "bias_pct": 2, "mae": 1})
