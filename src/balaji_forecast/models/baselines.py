"""Baseline models M0 and M1 (Phase 3, candidate models).

Both work directly on a horizon feature frame, so they use exactly the same
information as the machine-learning models: nothing after week (target - h).

M0  Seasonal naive with trend: same week last year, scaled by how the last
    4 weeks compare with the same 4 weeks a year earlier (ratio clipped to
    0.5-2.0). Falls back to M1 when a series has no history a year ago.
M1  Moving average of the last 4 known weeks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def moving_average_4(frame: pd.DataFrame) -> np.ndarray:
    return frame["roll_mean_4"].to_numpy(dtype=float)


def seasonal_naive_trend(frame: pd.DataFrame) -> np.ndarray:
    ma4 = frame["roll_mean_4"].to_numpy(dtype=float)
    ly = frame["lag_52"].to_numpy(dtype=float)
    ly_ma4 = frame["roll_mean_4_ly"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.clip(ma4 / ly_ma4, 0.5, 2.0)
    fc = ly * ratio
    return np.where(np.isfinite(fc), fc, ma4)


BASELINES = {
    "M0_seasonal_naive": seasonal_naive_trend,
    "M1_moving_average_4": moving_average_4,
}
