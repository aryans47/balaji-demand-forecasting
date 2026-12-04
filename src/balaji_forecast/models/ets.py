"""M2: exponential smoothing with a damped trend (damped Holt), vectorised across series.

    level_t = a * y_t + (1 - a) * (level_{t-1} + phi * trend_{t-1})
    trend_t = b * (level_t - level_{t-1}) + (1 - b) * phi * trend_{t-1}
    forecast(t + h) = level_t + (phi + phi^2 + ... + phi^h) * trend_t

Design choices (explain these in an interview):
  * One parameter set (a, b, phi) per category, chosen by grid search on the
    *tuning* origins only. Fitting 480 series separately at 12 origins would
    mean ~5,800 optimiser runs, and short or noisy series overfit.
  * The filter runs once over all weeks for all series at the same time (a
    weeks x series matrix), so the state at week t uses data up to t only.
    A forecast from origin o reads the state at week o-1: no refitting needed.
  * No 52-week seasonal term: festivals move by up to 3 weeks between years,
    and the trend + level adapt within weeks. Festivals and promotions are
    left to the machine-learning model (M3).
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from balaji_forecast.models.metrics import wape

SERIES = ["territory_id", "sku_id"]


def damped_sum(phi: float, h: int) -> float:
    return float(sum(phi ** i for i in range(1, h + 1)))


class DampedHoltETS:
    def __init__(self, panel: pd.DataFrame, category_of_sku: dict[str, str]):
        hist = panel.dropna(subset=["demand"])
        y = hist.pivot_table(index="week_start", columns=SERIES, values="demand", aggfunc="sum")
        self.weeks = y.index
        self.series = y.columns
        self.Y = y.to_numpy(dtype=float)                                   # weeks x series (NaN before start)
        self.week_pos = {w: i for i, w in enumerate(self.weeks)}
        self.series_pos = {s: j for j, s in enumerate(self.series)}
        self.category = np.array([category_of_sku[s[1]] for s in self.series])
        self.params: dict[str, tuple[float, float, float]] = {}
        self._states: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    # -- filtering ------------------------------------------------------------
    def states(self, a: float, b: float, phi: float) -> tuple[np.ndarray, np.ndarray]:
        key = (a, b, phi)
        if key in self._states:
            return self._states[key]
        T, S = self.Y.shape
        level = np.full((T, S), np.nan)
        trend = np.full((T, S), np.nan)
        lv = np.full(S, np.nan)
        tr = np.zeros(S)
        for t in range(T):
            y = self.Y[t]
            obs = ~np.isnan(y)
            start = obs & np.isnan(lv)                     # first observation of a series
            lv = np.where(start, y, lv)
            upd = obs & ~start
            prev = lv.copy()
            new_lv = a * y + (1 - a) * (prev + phi * tr)
            lv = np.where(upd, new_lv, lv)
            tr = np.where(upd, b * (lv - prev) + (1 - b) * phi * tr, tr)
            level[t], trend[t] = lv, tr
        self._states[key] = (level, trend)
        return level, trend

    def _index(self, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Series column and state row (target week - h = last week before the origin) per test row."""
        keys = zip(test["territory_id"].astype(str), test["sku_id"].astype(str), strict=True)
        j = np.array([self.series_pos.get(k, -1) for k in keys], dtype=int)
        h = test["horizon"].to_numpy(dtype=int)
        state_week = pd.to_datetime(test["week_start"]) - pd.to_timedelta(7 * h, unit="D")
        t = state_week.map(self.week_pos).fillna(-1).to_numpy(dtype=int)
        return j, t, h

    def _forecast(self, test: pd.DataFrame, a: float, b: float, phi: float) -> np.ndarray:
        level, trend = self.states(a, b, phi)
        j, t, h = self._index(test)
        ok = (j >= 0) & (t >= 0)
        out = np.full(len(test), np.nan)
        damp = np.array([damped_sum(phi, k) for k in range(0, int(h.max(initial=0)) + 1)])
        out[ok] = level[t[ok], j[ok]] + damp[h[ok]] * trend[t[ok], j[ok]]
        return out

    # -- tuning ---------------------------------------------------------------
    def tune(self, tuning_rows: pd.DataFrame, grid: dict[str, list[float]]) -> dict[str, tuple]:
        """Pick (a, b, phi) per category with the lowest WAPE on the tuning rows."""
        best: dict[str, tuple[float, tuple]] = {}
        cats = tuning_rows["category"].astype(str).to_numpy()
        actual = tuning_rows["demand"].to_numpy(dtype=float)
        for a, b, phi in product(grid["alpha"], grid["beta"], grid["phi"]):
            fc = self._forecast(tuning_rows, a, b, phi)
            fc = np.where(np.isnan(fc), 0.0, np.clip(fc, 0, None))
            for c in np.unique(cats):
                m = cats == c
                score = wape(actual[m], fc[m])
                if c not in best or score < best[c][0]:
                    best[c] = (score, (a, b, phi))
        self.params = {c: p for c, (_, p) in best.items()}
        self._states = {k: v for k, v in self._states.items() if k in set(self.params.values())}
        return self.params

    # -- prediction -----------------------------------------------------------
    def predict(self, test: pd.DataFrame) -> np.ndarray:
        if not self.params:
            raise RuntimeError("call tune() first")
        out = np.full(len(test), np.nan)
        cats = test["category"].astype(str).to_numpy()
        for c, (a, b, phi) in self.params.items():
            m = cats == c
            if m.any():
                out[m] = self._forecast(test[m], a, b, phi)
        # series with no history yet (e.g. new SKU): fall back to the recent mean
        fallback = test["roll_mean_4"].to_numpy(dtype=float)
        return np.where(np.isnan(out), fallback, out)
