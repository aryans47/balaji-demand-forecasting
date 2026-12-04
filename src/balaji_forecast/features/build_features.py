"""Model features per forecast horizon (Phase 3 design, section 3).

One feature frame is built per horizon h (direct strategy). Every row is a
target week t for one territory x SKU series. Features in that row only use
demand up to week t - h, i.e. what would be known at forecast time when
forecasting h weeks ahead. Promotions, festivals and the calendar are known in
advance, so they are taken at the target week itself.

Leakage guard: tests change demand after a cut-off week and check that no
feature in rows with target week <= cut-off + h changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from balaji_forecast.data.calendar import FESTIVAL_DATES, week_start

SERIES = ["territory_id", "sku_id"]
LAGS = [1, 2, 3, 4, 8, 13, 52]
WINDOWS = [4, 8, 13]
FESTIVAL_WINDOW = (-3, 1)
CATEGORICAL = ["territory_id", "sku_id", "state", "region", "category", "product_family", "flavour"]


def festival_slug(name: str) -> str:
    return "fest_" + name.lower().replace(" ", "_").replace("-", "_")


def extend_panel(panel: pd.DataFrame, promotions_weekly: pd.DataFrame | None,
                 n_future: int, discontinued: dict[str, pd.Timestamp] | None = None) -> pd.DataFrame:
    """Append future weeks (demand unknown) for series active in the last history week."""
    last = panel["week_start"].max()
    active = panel.loc[panel["week_start"] == last, SERIES].drop_duplicates()
    future_weeks = pd.date_range(last + pd.Timedelta(weeks=1), periods=n_future, freq="7D")
    fut = active.merge(pd.DataFrame({"week_start": future_weeks}), how="cross")
    if discontinued:
        stop = fut["sku_id"].map(discontinued)
        fut = fut[stop.isna() | (fut["week_start"] < stop)]
    fut["demand"] = np.nan
    if promotions_weekly is not None and len(promotions_weekly):
        fut = fut.merge(promotions_weekly, on=[*SERIES, "week_start"], how="left")
    fut["discount_pct"] = fut.get("discount_pct", pd.Series(0.0, index=fut.index)).fillna(0.0)
    fut["promotion_flag"] = fut["discount_pct"] > 0
    out = pd.concat([panel, fut], ignore_index=True)
    return out.sort_values([*SERIES, "week_start"]).reset_index(drop=True)


def _festival_offsets(weeks: pd.Series) -> pd.DataFrame:
    """Week offset to each festival (target week - festival week) inside the window, else NaN."""
    lo, hi = FESTIVAL_WINDOW
    out = {}
    w = weeks.values.astype("datetime64[ns]")
    for name, dates in FESTIVAL_DATES.items():
        col = np.full(len(w), np.nan)
        for d in dates:
            fw = np.datetime64(week_start(d), "ns")
            off = (w - fw) / np.timedelta64(7, "D")
            inside = (off >= lo) & (off <= hi)
            col[inside] = off[inside]
        out[festival_slug(name)] = col
    df = pd.DataFrame(out, index=weeks.index)
    df["festival_window"] = df.notna().any(axis=1)
    return df


def build_horizon_frame(panel: pd.DataFrame, horizon: int, products: pd.DataFrame,
                        territories: pd.DataFrame) -> pd.DataFrame:
    """Feature frame for one horizon. `panel` must be sorted with contiguous weeks per series."""
    h = horizon
    df = panel[[*SERIES, "week_start", "demand", "discount_pct", "promotion_flag",
                "n_distributors", "censored_share"]].copy()
    df = df.sort_values([*SERIES, "week_start"]).reset_index(drop=True)
    g = df.groupby(SERIES, sort=False)
    y = g["demand"]

    feats = {}
    for k in LAGS:
        if k >= h:
            feats[f"lag_{k}"] = y.shift(k)
    past = y.shift(h)                                   # last value known at forecast time
    gp = past.groupby([df[c] for c in SERIES], sort=False)
    for w in WINDOWS:
        feats[f"roll_mean_{w}"] = gp.transform(lambda x, w=w: x.rolling(w, min_periods=1).mean())
        feats[f"roll_std_{w}"] = gp.transform(lambda x, w=w: x.rolling(w, min_periods=2).std())
    past_ly = y.shift(h + 52)
    feats["roll_mean_4_ly"] = past_ly.groupby([df[c] for c in SERIES], sort=False).transform(
        lambda x: x.rolling(4, min_periods=1).mean())
    feats["censored_share_8"] = g["censored_share"].shift(h).groupby(
        [df[c] for c in SERIES], sort=False).transform(lambda x: x.rolling(8, min_periods=1).mean())
    feats["n_distributors"] = g["n_distributors"].shift(h)
    feats["post_promo"] = g["promotion_flag"].shift(1, fill_value=False).astype(bool) & ~df["promotion_flag"]
    feats["weeks_since_launch"] = g.cumcount()

    out = pd.concat([df[[*SERIES, "week_start", "demand", "discount_pct", "promotion_flag"]],
                     pd.DataFrame(feats)], axis=1)
    out["horizon"] = h
    out["week_of_year"] = out["week_start"].dt.isocalendar().week.astype(int)
    out["month"] = out["week_start"].dt.month
    out["fiscal_quarter"] = ((out["month"] - 4) % 12) // 3 + 1
    out = pd.concat([out, _festival_offsets(out["week_start"])], axis=1)

    out = out.merge(territories[["territory_id", "state", "region"]], on="territory_id", how="left")
    out = out.merge(products[["sku_id", "category", "product_family", "flavour",
                              "pack_size_g", "mrp_inr"]], on="sku_id", how="left")
    for c in CATEGORICAL:
        out[c] = out[c].astype("category")
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Columns a model may use (everything except keys, target and bookkeeping)."""
    drop = {"week_start", "demand", "horizon"}
    return [c for c in frame.columns if c not in drop]


def build_all(panel: pd.DataFrame, products: pd.DataFrame, territories: pd.DataFrame,
              horizons: list[int]) -> dict[int, pd.DataFrame]:
    return {h: build_horizon_frame(panel, h, products, territories) for h in horizons}
