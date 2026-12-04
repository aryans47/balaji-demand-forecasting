"""Festival calendar, festival demand effects and yearly seasonality.

Festival dates (main day) were taken from published Indian holiday calendars
(government / bank holiday lists). At weekly grain a one-day difference between
calendars does not change which week a festival falls in, except at week edges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FESTIVAL_DATES = {
    "Uttarayan": ["2023-01-14", "2024-01-14", "2025-01-14", "2026-01-14", "2027-01-14"],
    "Holi": ["2023-03-08", "2024-03-25", "2025-03-14", "2026-03-04"],
    "Eid al-Fitr": ["2023-04-22", "2024-04-11", "2025-03-31", "2026-03-21"],
    "Ganesh Chaturthi": ["2023-09-19", "2024-09-07", "2025-08-27", "2026-09-14"],
    "Navratri": ["2023-10-15", "2024-10-03", "2025-09-22", "2026-10-11"],
    "Diwali": ["2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08"],
}

# Peak uplift by category (fraction, e.g. 0.6 = +60% in the peak week)
FESTIVAL_CATEGORY_UPLIFT = {
    "Diwali":           {"Wafers": 0.30, "Namkeen": 0.60, "Western snacks": 0.25, "Noodles": 0.05, "Confectionery": 0.40},
    "Navratri":         {"Wafers": 0.20, "Namkeen": 0.15, "Western snacks": 0.15, "Noodles": 0.05, "Confectionery": 0.10},
    "Holi":             {"Wafers": 0.15, "Namkeen": 0.25, "Western snacks": 0.10, "Noodles": 0.00, "Confectionery": 0.10},
    "Eid al-Fitr":      {"Wafers": 0.05, "Namkeen": 0.10, "Western snacks": 0.05, "Noodles": 0.05, "Confectionery": 0.10},
    "Ganesh Chaturthi": {"Wafers": 0.20, "Namkeen": 0.25, "Western snacks": 0.20, "Noodles": 0.05, "Confectionery": 0.15},
    "Uttarayan":        {"Wafers": 0.25, "Namkeen": 0.30, "Western snacks": 0.10, "Noodles": 0.00, "Confectionery": 0.15},
}

# How strongly each state celebrates (multiplies the category uplift)
FESTIVAL_STATE_WEIGHT = {
    "Diwali":           {"Gujarat": 1.0, "Maharashtra": 1.0, "Madhya Pradesh": 1.0, "Rajasthan": 1.0},
    "Navratri":         {"Gujarat": 1.0, "Maharashtra": 0.5, "Madhya Pradesh": 0.5, "Rajasthan": 0.4},
    "Holi":             {"Gujarat": 0.8, "Maharashtra": 0.6, "Madhya Pradesh": 1.0, "Rajasthan": 1.0},
    "Eid al-Fitr":      {"Gujarat": 0.6, "Maharashtra": 1.0, "Madhya Pradesh": 1.0, "Rajasthan": 0.8},
    "Ganesh Chaturthi": {"Gujarat": 0.3, "Maharashtra": 1.0, "Madhya Pradesh": 0.3, "Rajasthan": 0.2},
    "Uttarayan":        {"Gujarat": 1.0, "Maharashtra": 0.2, "Madhya Pradesh": 0.2, "Rajasthan": 0.4},
}

# Shape of the effect by week offset (week - festival week). Buying happens ahead
# of the festival; the week after shows a small hangover dip.
FESTIVAL_WEEK_SHAPE = {-3: 0.25, -2: 0.55, -1: 0.90, 0: 1.00, 1: -0.15}

# Yearly seasonality: multiplier at mid-month, interpolated by day of year.
# Snacking dips in peak summer and rises through monsoon and the festive season.
_MONTH_MID_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
SEASONALITY = {
    "default":  [1.00, 0.98, 0.97, 0.93, 0.92, 0.98, 1.06, 1.08, 1.06, 1.03, 1.02, 1.01],
    "Noodles":  [1.06, 1.02, 0.96, 0.90, 0.88, 0.97, 1.10, 1.12, 1.06, 1.00, 1.02, 1.06],
    "Confectionery": [0.98, 0.98, 1.00, 1.02, 1.03, 1.00, 0.98, 0.98, 1.00, 1.02, 1.03, 1.02],
}


def week_start(d: pd.Timestamp | str) -> pd.Timestamp:
    """Monday of the week containing date d."""
    d = pd.Timestamp(d)
    return (d - pd.Timedelta(days=d.weekday())).normalize()


def festival_table() -> pd.DataFrame:
    """dim_festival: one row per festival occurrence."""
    rows = []
    for name, dates in FESTIVAL_DATES.items():
        weights = FESTIVAL_STATE_WEIGHT[name]
        cats = FESTIVAL_CATEGORY_UPLIFT[name]
        for d in dates:
            d = pd.Timestamp(d)
            rows.append({
                "festival_id": f"{name.upper().replace(' ', '-')}-{d.year}",
                "festival_name": name,
                "festival_date": d,
                "festival_week": week_start(d),
                "states": ";".join(s for s, w in weights.items() if w >= 0.5),
                "categories": ";".join(c for c, u in cats.items() if u >= 0.15),
            })
    return pd.DataFrame(rows).sort_values("festival_date").reset_index(drop=True)


def festival_multiplier(weeks: pd.DatetimeIndex, state: str, category: str) -> np.ndarray:
    """Multiplicative festival effect for each week, for one state x category."""
    mult = np.ones(len(weeks))
    week_vals = weeks.values
    for name, dates in FESTIVAL_DATES.items():
        peak = FESTIVAL_CATEGORY_UPLIFT[name][category] * FESTIVAL_STATE_WEIGHT[name][state]
        if peak == 0:
            continue
        for d in dates:
            fw = week_start(d)
            for offset, shape in FESTIVAL_WEEK_SHAPE.items():
                target = (fw + pd.Timedelta(weeks=offset)).to_datetime64()
                mult[week_vals == target] *= 1.0 + peak * shape
    return mult


def seasonality(weeks: pd.DatetimeIndex, category: str) -> np.ndarray:
    values = np.array(SEASONALITY.get(category, SEASONALITY["default"]))
    doy = (weeks + pd.Timedelta(days=3)).dayofyear.values  # mid-week
    # wrap around the year end for smooth interpolation
    x = np.concatenate([_MONTH_MID_DOY - 365, _MONTH_MID_DOY, _MONTH_MID_DOY + 365])
    y = np.concatenate([values, values, values])
    return np.interp(doy, x, y)
