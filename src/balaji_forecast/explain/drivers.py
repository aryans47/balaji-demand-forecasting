"""Forecast explanations (requirement FR-11).

LightGBM computes exact SHAP values for tree models itself (predict with
pred_contrib=True), so the separate `shap` package is not needed at forecast
time. Each feature's SHAP value is its contribution to the predicted demand
ratio (demand / recent 8-week level). Contributions are grouped into business
drivers and expressed as a percentage of the recent level, e.g.

    [{"driver": "Diwali", "effect_pct": 34.2}, {"driver": "Promotion", "effect_pct": 12.0}, ...]

meaning "Diwali adds about 34% to this week's demand compared with the recent level".
"""

from __future__ import annotations

import json

import numpy as np

FESTIVAL_LABELS = {
    "fest_diwali": "Diwali", "fest_navratri": "Navratri", "fest_holi": "Holi",
    "fest_eid_al_fitr": "Eid", "fest_ganesh_chaturthi": "Ganesh Chaturthi", "fest_uttarayan": "Uttarayan",
}


def driver_of(feature: str) -> str:
    if feature in FESTIVAL_LABELS:
        return FESTIVAL_LABELS[feature]
    if feature == "festival_window":
        return "Festival season"
    if feature == "roll_mean_4_ly" or feature == "lag_52":
        return "Same period last year"
    if feature.startswith(("lag_", "roll_mean", "roll_std")):
        return "Recent sales trend"
    if feature in ("promotion_flag", "discount_pct"):
        return "Promotion"
    if feature == "post_promo":
        return "After-promotion dip"
    if feature in ("week_of_year", "month", "fiscal_quarter"):
        return "Time of year"
    if feature == "censored_share_8":
        return "Recent stock-outs"
    if feature == "n_distributors":
        return "Distributor coverage"
    if feature == "weeks_since_launch":
        return "Product age"
    if feature in ("territory_id", "state", "region"):
        return "Region"
    return "Product"


def top_drivers(contrib: np.ndarray, columns: list[str], k: int = 3) -> list[str]:
    """JSON list of the k largest drivers (by absolute effect) for each row."""
    labels = np.array([driver_of(c) for c in columns])
    names = sorted(set(labels))
    grouped = np.column_stack([contrib[:, labels == n].sum(axis=1) for n in names])   # rows x drivers
    out = []
    for row in grouped:
        idx = np.argsort(-np.abs(row))[:k]
        out.append(json.dumps([{"driver": names[i], "effect_pct": round(100 * float(row[i]), 1)}
                               for i in idx if abs(row[i]) >= 0.005]))
    return out
