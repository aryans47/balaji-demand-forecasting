"""Replenishment rules BR-07 and BR-11 to BR-17 (requirements FR-07, FR-08).

All quantities are in packs; time is in weeks. With weekly forecast F, lead
time L (days / 7) and review period R (1 week):

  Safety stock   SS  = z x sigma x sqrt(L + R)          (BR-11, z from the service level)
  Reorder point  ROP = demand over L + SS               (BR-12)
  Order-up-to    S   = demand over (L + R) + SS         (BR-13)
  Order          max(0, S - inventory position), rounded up to full cases (BR-14)
  Inventory position = on hand + in transit - committed
  Shelf-life cap stock after ordering <= 40% of shelf life in weeks of cover (BR-15)

Alerts (BR-16, BR-17), checked in this order:
  "Will stock out"  stock left when the next delivery arrives < 0
  "At risk"         stock left when the next delivery arrives < SS
  "Excess"          weeks of cover above the shelf-life cap, or close to expiry
  "OK"              otherwise

Worked example from the business study: 100 packs/day, 3-day lead time and
120 packs of safety stock give a reorder point of 100 x 3 + 120 = 420.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm


def demand_over(weekly: np.ndarray, weeks: np.ndarray) -> np.ndarray:
    """Forecast demand over a fractional number of weeks.

    weekly: (n, H) weekly forecasts for horizons 1..H; weeks: (n,) length of the period.
    Full weeks are summed, the last partial week is pro-rated.
    """
    weekly = np.atleast_2d(np.asarray(weekly, float))
    weeks = np.broadcast_to(np.asarray(weeks, float), (weekly.shape[0],))
    H = weekly.shape[1]
    out = np.zeros(weekly.shape[0])
    for k in range(H):
        frac = np.clip(weeks - k, 0.0, 1.0)
        out += frac * weekly[:, k]
    beyond = np.clip(weeks - H, 0.0, None)            # longer than the horizon: repeat the last week
    return out + beyond * weekly[:, -1]


def recommend(weekly_forecast, sigma_weekly, lead_time_days, on_hand, in_transit, case_size,
              shelf_life_days, service_level: float = 0.95, review_period_weeks: float = 1.0,
              shelf_cover_cap: float = 0.40, expiry_days: int = 30, committed=0) -> pd.DataFrame:
    """Vectorised order recommendation. Scalars or arrays; returns one row per item."""
    F = np.atleast_2d(np.asarray(weekly_forecast, float))
    n = F.shape[0]
    arr = lambda x: np.broadcast_to(np.asarray(x, float), (n,)).copy()  # noqa: E731
    sigma, lead_days, on_hand, in_transit = map(arr, (sigma_weekly, lead_time_days, on_hand, in_transit))
    case, shelf, committed = map(arr, (case_size, shelf_life_days, committed))

    z = norm.ppf(service_level)
    L = lead_days / 7.0
    R = review_period_weeks
    ss = z * sigma * np.sqrt(L + R)
    d_lead = demand_over(F, L)
    d_cycle = demand_over(F, L + R)
    rop = d_lead + ss
    s_level = d_cycle + ss
    position = on_hand + in_transit - committed

    raw = np.maximum(0.0, s_level - position)
    order = np.ceil(raw / np.maximum(case, 1)) * case

    weekly_rate = np.maximum(F[:, 0], 1e-9)
    max_cover_weeks = shelf_cover_cap * shelf / 7.0
    cap_units = max_cover_weeks * weekly_rate
    over = position + order > cap_units
    capped = np.maximum(0.0, np.floor((cap_units - position) / np.maximum(case, 1)) * case)
    order = np.where(over, np.minimum(order, capped), order)

    left_at_arrival = position - d_lead               # stock left when the order arrives
    cover_now = position / weekly_rate
    near_expiry = cover_now > np.maximum(shelf - expiry_days, 0) / 7.0
    status = np.select(
        [left_at_arrival < 0, left_at_arrival < ss, (cover_now > max_cover_weeks) | near_expiry],
        ["Will stock out", "At risk", "Excess"], "OK")

    return pd.DataFrame({
        "sigma_weekly": sigma, "forecast_week1": F[:, 0], "demand_lead_time": d_lead, "demand_lead_plus_review": d_cycle,
        "safety_stock": ss, "reorder_point": rop, "order_up_to": s_level,
        "inventory_position": position, "recommended_order_units": order.astype(int),
        "weeks_of_cover_after_order": (position + order) / weekly_rate,
        "max_cover_weeks": max_cover_weeks, "shelf_life_capped": over,
        "projected_stock_at_arrival": left_at_arrival, "alert_status": status,
    })


# ---------------------------------------------------------------------------
# Inputs from the pipeline tables
# ---------------------------------------------------------------------------
def distributor_shares(dist_demand: pd.DataFrame, weeks: int = 8, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """BR-07: each distributor's share of territory demand over the last `weeks` uncensored weeks.

    A distributor with fewer than 4 such weeks gets an equal share in its territory.
    """
    d = dist_demand if as_of is None else dist_demand[dist_demand["week_start"] <= as_of]
    last = d["week_start"].max()
    recent = d[(d["week_start"] > last - pd.Timedelta(weeks=weeks)) & ~d["censored"]]
    by_dist = recent.groupby(["territory_id", "sku_id", "distributor_id"]).agg(
        units=("demand_clean", "sum"), n_weeks=("week_start", "nunique")).reset_index()
    active = d[d["week_start"] == last][["territory_id", "sku_id", "distributor_id"]]
    sh = active.merge(by_dist, how="left").fillna({"units": 0.0, "n_weeks": 0})
    tot = sh.groupby(["territory_id", "sku_id"])["units"].transform("sum")
    n = sh.groupby(["territory_id", "sku_id"])["distributor_id"].transform("count")
    sh["share"] = np.where((sh["n_weeks"] >= 4) & (tot > 0), sh["units"] / tot.where(tot > 0, 1), np.nan)
    # distributors without enough history: equal share; then renormalise
    sh["share"] = sh["share"].fillna(1.0 / n)
    sh["share"] = sh["share"] / sh.groupby(["territory_id", "sku_id"])["share"].transform("sum")
    return sh[["territory_id", "sku_id", "distributor_id", "share"]]


def forecast_error_sigma(champion_backtest: pd.DataFrame) -> pd.DataFrame:
    """Weekly forecast-error standard deviation per territory x SKU (champion, all horizons)."""
    b = champion_backtest
    err = (b["actual"] - b["forecast"]).groupby([b["territory_id"], b["sku_id"]]).std()
    return err.rename("sigma_territory").reset_index()


def distributor_error_sigma(champion_backtest: pd.DataFrame, dist_demand: pd.DataFrame,
                            shares: pd.DataFrame) -> pd.DataFrame:
    """Weekly forecast-error standard deviation per distributor x SKU.

    The error that safety stock must cover is at the distributor: territory forecast x
    share vs the distributor's own (cleaned) demand. It is larger, relative to volume,
    than the territory error, because distributor demand is noisier and the share
    split adds its own error.
    """
    fc = champion_backtest[["week_start", "territory_id", "sku_id", "forecast"]]
    d = (dist_demand[["week_start", "distributor_id", "sku_id", "territory_id", "demand_clean"]]
         .merge(fc, on=["week_start", "territory_id", "sku_id"])
         .merge(shares, on=["territory_id", "sku_id", "distributor_id"]))
    d["error"] = d["demand_clean"] - d["forecast"] * d["share"]
    return (d.groupby(["distributor_id", "sku_id"])["error"].std()
            .rename("sigma_distributor").reset_index())


def build_replenishment(forecast: pd.DataFrame, shares: pd.DataFrame, sigma_dist: pd.DataFrame,
                        inventory: pd.DataFrame, products: pd.DataFrame, territories: pd.DataFrame,
                        cfg: dict) -> pd.DataFrame:
    """One recommendation per distributor x SKU from the latest forecast and stock position."""
    wide = (forecast.pivot_table(index=["territory_id", "sku_id"], columns="horizon",
                                 values="forecast_units").sort_index(axis=1))
    wide.columns = [f"f_h{h}" for h in wide.columns]
    base = shares.merge(wide.reset_index(), on=["territory_id", "sku_id"], how="inner")
    base = base.merge(sigma_dist, on=["distributor_id", "sku_id"], how="left")
    last = inventory["week_start"].max()
    inv = inventory[inventory["week_start"] == last][["distributor_id", "sku_id", "closing_units",
                                                      "in_transit_units"]]
    base = (base.merge(inv, on=["distributor_id", "sku_id"], how="left")
            .merge(products[["sku_id", "case_size", "shelf_life_days", "category"]], on="sku_id")
            .merge(territories[["territory_id", "lead_time_days", "state"]], on="territory_id"))
    base[["closing_units", "in_transit_units"]] = base[["closing_units", "in_transit_units"]].fillna(0)

    fcols = [c for c in base.columns if c.startswith("f_h")]
    weekly = base[fcols].to_numpy(float) * base[["share"]].to_numpy(float)
    # series without backtest history (e.g. a new SKU) fall back to 25% of the weekly forecast
    sigma_d = base["sigma_distributor"].fillna(0.25 * pd.Series(weekly[:, 0], index=base.index))

    rec = recommend(weekly, sigma_d, base["lead_time_days"], base["closing_units"], base["in_transit_units"],
                    base["case_size"], base["shelf_life_days"],
                    service_level=cfg["service_level"], review_period_weeks=cfg["review_period_weeks"],
                    shelf_cover_cap=cfg["shelf_life_cover_cap"], expiry_days=cfg["expiry_alert_days"])
    out = pd.concat([base[["distributor_id", "territory_id", "state", "sku_id", "category", "share",
                           "lead_time_days", "case_size", "closing_units", "in_transit_units"]]
                     .rename(columns={"closing_units": "on_hand_units"}).reset_index(drop=True),
                     rec.reset_index(drop=True)], axis=1)
    out["stock_week"] = last
    num = out.select_dtypes("float").columns
    out[num] = out[num].round(2)
    return out
