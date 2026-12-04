"""Demand cleaning (requirement FR-03, business rules BR-03 and BR-04).

Recorded sales understate demand when a distributor runs out of stock: the
customer wanted more than could be sold. Training a model on those weeks
teaches it to under-forecast, which causes more stock-outs (a vicious circle).

Rule BR-03, as implemented:
  * A week is *censored* if it is flagged as a stock-out, or if the
    distributor's file for that week is missing (DV-06).
  * Reference level = median of the last 4 uncensored weeks for that
    distributor x SKU.
  * Peer index = how this week compares with normal for the *other*
    distributors of the same SKU in the same territory that did not stock out.
    It carries festival, promotion and seasonal effects into the estimate.
  * Expected demand mu = reference x peer index; spread sigma = mu x the
    pair's recent coefficient of variation (last 13 uncensored weeks).
  * In a stock-out week we know demand was *at least* the units sold (all
    available stock went). Cleaned demand is the expected demand given that it
    exceeded the units sold - the mean of a normal distribution truncated at
    the units sold:  mu + sigma x phi(a) / (1 - Phi(a)),  a = (sold - mu) / sigma.
    A simple "median of normal weeks" understates demand, because stock-outs
    happen precisely in the weeks when demand runs above normal.
  * Missing-file weeks (nothing recorded) use mu.
  * Uncensored weeks keep their recorded sales unchanged.
BR-04: returns are not negative demand, so units_sold is used as is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

PAIR = ["distributor_id", "sku_id"]
CV_WINDOW = 13
DEFAULT_CV = 0.2


def _complete_grid(sales: pd.DataFrame) -> pd.DataFrame:
    """Add rows for weeks missing between a pair's first and last week (missing files)."""
    weeks = np.sort(sales["week_start"].unique())
    span = sales.groupby(PAIR)["week_start"].agg(["min", "max"]).reset_index()
    first = np.searchsorted(weeks, span["min"].values)
    last = np.searchsorted(weeks, span["max"].values)
    reps = last - first + 1
    grid = pd.DataFrame({
        "distributor_id": np.repeat(span["distributor_id"].values, reps),
        "sku_id": np.repeat(span["sku_id"].values, reps),
        "week_start": np.concatenate([weeks[a:b + 1] for a, b in zip(first, last, strict=True)]),
    })
    out = grid.merge(sales, on=["week_start", *PAIR], how="left")
    out["missing_flag"] = out["units_sold"].isna()
    return out


def clean_distributor_demand(sales: pd.DataFrame, distributors: pd.DataFrame,
                             window: int = 4, index_bounds: tuple[float, float] = (0.5, 3.0)) -> pd.DataFrame:
    """Cleaned weekly demand per distributor x SKU (one row per week, no gaps)."""
    df = _complete_grid(sales[["week_start", *PAIR, "units_sold", "stockout_flag"]])
    df = df.merge(distributors[["distributor_id", "territory_id"]], on="distributor_id", how="left")
    df = df.sort_values([*PAIR, "week_start"]).reset_index(drop=True)
    df["stockout_flag"] = df["stockout_flag"].eq(True)    # missing-file rows -> False
    df["censored"] = df["stockout_flag"] | df["missing_flag"]

    # Reference level and variability from uncensored weeks, known *before* each week:
    # compute on uncensored rows, then shift one week and carry forward over censored weeks.
    ok = df[~df["censored"]]
    g = ok.groupby(PAIR, sort=False)["units_sold"]
    df["med_upto"] = g.transform(lambda x: x.rolling(window, min_periods=1).median()).reindex(df.index)
    std = g.transform(lambda x: x.rolling(CV_WINDOW, min_periods=4).std())
    mean = g.transform(lambda x: x.rolling(CV_WINDOW, min_periods=4).mean())
    df["cv_upto"] = (std / mean.where(mean > 0)).reindex(df.index)
    for src, dst in [("med_upto", "ref_units"), ("cv_upto", "ref_cv")]:
        df[dst] = df.groupby(PAIR, sort=False)[src].transform(lambda x: x.shift(1).ffill())

    # Peer index: same territory, SKU and week, uncensored distributors only
    peers = df[~df["censored"] & df["ref_units"].gt(0)]
    idx = (peers.groupby(["week_start", "territory_id", "sku_id"])[["units_sold", "ref_units"]].sum()
           .assign(peer_index=lambda t: t["units_sold"] / t["ref_units"])["peer_index"])
    df = df.merge(idx.reset_index(), on=["week_start", "territory_id", "sku_id"], how="left")
    df["peer_index"] = df["peer_index"].clip(*index_bounds).fillna(1.0)

    recorded = df["units_sold"].fillna(0)
    mu = df["ref_units"] * df["peer_index"]
    sigma = mu * df["ref_cv"].fillna(DEFAULT_CV).clip(0.05, 1.0)
    a = ((recorded - mu) / sigma).clip(-8, 8)
    truncated_mean = mu + sigma * norm.pdf(a) / norm.sf(a)
    estimate = np.where(df["missing_flag"], mu, np.maximum(recorded, truncated_mean))
    estimate = pd.Series(np.round(estimate), index=df.index)

    df["demand_clean"] = np.where(df["censored"] & estimate.notna(), estimate, recorded).astype("int64")
    df["units_sold"] = recorded.astype("int64")
    return df[["week_start", "distributor_id", "sku_id", "territory_id", "units_sold",
               "stockout_flag", "missing_flag", "censored", "ref_units", "peer_index", "demand_clean"]]


def promotion_weeks(promotions: pd.DataFrame) -> pd.DataFrame:
    """Expand promotions to one row per territory x SKU x week."""
    if promotions.empty:
        return pd.DataFrame(columns=["territory_id", "sku_id", "week_start", "discount_pct"])
    rows = promotions.assign(week_start=[pd.date_range(s, e, freq="7D")
                                         for s, e in zip(promotions["start_week"], promotions["end_week"],
                                                         strict=True)])
    rows = rows.explode("week_start")
    rows["week_start"] = pd.to_datetime(rows["week_start"])
    return (rows.groupby(["territory_id", "sku_id", "week_start"], as_index=False)["discount_pct"].max())


def territory_panel(dist_demand: pd.DataFrame, promotions: pd.DataFrame) -> pd.DataFrame:
    """Forecasting panel: one row per territory x SKU x week (BR-02)."""
    panel = (dist_demand.groupby(["territory_id", "sku_id", "week_start"], as_index=False)
             .agg(demand=("demand_clean", "sum"),
                  units_sold=("units_sold", "sum"),
                  n_distributors=("distributor_id", "nunique"),
                  censored_share=("censored", "mean")))
    promo = promotion_weeks(promotions)
    panel = panel.merge(promo, on=["territory_id", "sku_id", "week_start"], how="left")
    panel["discount_pct"] = panel["discount_pct"].fillna(0.0)
    panel["promotion_flag"] = panel["discount_pct"] > 0
    return panel.sort_values(["territory_id", "sku_id", "week_start"]).reset_index(drop=True)


def evaluate_cleaning(dist_demand: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Compare recorded and cleaned demand with the simulated truth on censored weeks."""
    df = dist_demand.merge(truth, on=["week_start", *PAIR], how="inner")
    c = df[df["stockout_flag"]]          # missing-file rows have no truth row in the feed
    if c.empty:
        return {}
    t = c["true_demand_units"].sum()
    sold, clean, true = c["units_sold"], c["demand_clean"], c["true_demand_units"]
    return {
        "stockout_rows": int(len(c)),
        "recorded_vs_true_gap_pct": round(float(100 * (sold.sum() - t) / t), 2),
        "cleaned_vs_true_gap_pct": round(float(100 * (clean.sum() - t) / t), 2),
        "recorded_wape_pct": round(float(100 * (sold - true).abs().sum() / t), 2),
        "cleaned_wape_pct": round(float(100 * (clean - true).abs().sum() / t), 2),
        "lost_demand_recovered_pct": round(
            float(100 * (clean.sum() - sold.sum()) / max(t - sold.sum(), 1)), 1),
    }
