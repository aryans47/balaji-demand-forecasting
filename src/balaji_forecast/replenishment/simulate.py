"""Policy simulation: as-is ordering vs forecast-driven ordering (Phase 1 success measures).

Replays the backtest period week by week for every distributor x SKU against the
simulated *true* demand (the "real world" here), under two ordering policies:

  as-is            order up to 1.5 x the average of the last 2 weeks' sales
                   (the rule the distributors used when the data was generated)
  forecast-driven  order up to S = forecast over lead time + review period + safety
                   stock (BR-11 to BR-15), using the champion's backtest forecasts

Orders placed at the end of week t arrive at the start of week t+1 (all lead
times are under a week, as in the data generator), so inside this weekly
simulation the stock only has to cover the review period: S = next week's
forecast + safety stock for one week. Each forecast was made at an origin no
later than the week it is used in, distributor shares are taken as of the start
of the period and forecast errors come from the tuning origins only, so the
forecast-driven policy never sees the future.

Phase 1 targets: at least 30% fewer stock-out weeks, average inventory no more
than 10% higher.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

KEYS = ["distributor_id", "sku_id"]


def _matrix(df: pd.DataFrame, value: str, pairs: pd.MultiIndex, weeks: pd.DatetimeIndex) -> np.ndarray:
    wide = df.pivot_table(index="week_start", columns=KEYS, values=value, aggfunc="sum")
    return wide.reindex(index=weeks, columns=pairs).to_numpy(float)


def simulate(truth: pd.DataFrame, history_sales: pd.DataFrame, champion_fc: pd.DataFrame,
             shares: pd.DataFrame, sigma_dist: pd.DataFrame, products: pd.DataFrame, territories: pd.DataFrame,
             distributors: pd.DataFrame, cfg: dict, asis_cover: float = 1.5,
             service_levels: list[float] | None = None) -> dict:
    """Simulate as-is and forecast-driven ordering; the latter at one or more service levels."""
    weeks = pd.DatetimeIndex(sorted(champion_fc["week_start"].unique()))
    start = weeks[0]

    # distributor x SKU pairs active through the whole period
    t = truth[truth["week_start"].isin(weeks)]
    counts = t.groupby(KEYS)["week_start"].nunique()
    pairs = pd.MultiIndex.from_tuples(counts[counts == len(weeks)].index, names=KEYS)
    D = _matrix(t, "true_demand_units", pairs, weeks)                       # weeks x pairs

    pair_df = pairs.to_frame(index=False).merge(distributors[["distributor_id", "territory_id"]])
    pair_df = (pair_df.merge(shares, on=["territory_id", "sku_id", "distributor_id"], how="left")
               .merge(sigma_dist, on=["distributor_id", "sku_id"], how="left")
               .merge(products[["sku_id", "case_size", "shelf_life_days"]], on="sku_id")
               .merge(territories[["territory_id", "lead_time_days"]], on="territory_id"))
    share = pair_df["share"].fillna(0).to_numpy()
    case = pair_df["case_size"].to_numpy(float)

    # forecasts for each week (made at an origin <= that week), split to distributors
    fc = champion_fc.pivot_table(index="week_start", columns=["territory_id", "sku_id"], values="forecast")
    cols = pd.MultiIndex.from_frame(pair_df[["territory_id", "sku_id"]])
    F = fc.reindex(index=weeks, columns=cols).to_numpy(float) * share       # weeks x pairs
    F = np.where(np.isnan(F), np.nanmean(F, axis=0), F)

    R = cfg["review_period_weeks"]
    sigma_d = pair_df["sigma_distributor"].to_numpy(float)
    sigma_d = np.where(np.isnan(sigma_d), 0.25 * F[0], sigma_d)
    max_cover = cfg["shelf_life_cover_cap"] * pair_df["shelf_life_days"].to_numpy(float) / 7.0

    # starting point: the actual stock and recent sales just before the period
    prev = history_sales[history_sales["week_start"] < start]
    last2 = prev[prev["week_start"] >= start - pd.Timedelta(weeks=2)]
    recent = (last2.groupby(KEYS)["units_sold"].mean().reindex(pairs).fillna(0).to_numpy(float))
    start_stock = np.round(asis_cover * recent)

    levels = service_levels or [cfg["service_level"]]
    runs = [("as_is", None)] + [(f"forecast_driven_{lv:.3f}", lv) for lv in levels]
    results = {}
    for policy, level in runs:
        ss = 0.0 if level is None else norm.ppf(level) * sigma_d * np.sqrt(R)
        stock = start_stock.copy()
        arriving = np.zeros(len(pairs))
        sales_hist = [recent.copy(), recent.copy()]
        so = np.zeros(len(pairs))
        lost = sold = inv_sum = 0.0
        for i in range(len(weeks)):
            avail = stock + arriving
            demand = D[i]
            s = np.minimum(demand, avail)
            so += demand > avail
            lost += (demand - s).sum()
            sold += s.sum()
            stock = avail - s
            inv_sum += stock.sum()
            sales_hist = [sales_hist[1], s]
            if level is None:
                target = asis_cover * (sales_hist[0] + sales_hist[1]) / 2
            else:
                nxt = F[min(i + 1, len(weeks) - 1)]
                target = nxt * R + ss             # next week's demand + safety stock
                target = np.minimum(target, max_cover * np.maximum(nxt, 1e-9))
            need = np.maximum(0.0, target - stock)
            arriving = np.ceil(need / case) * case
        n = len(weeks) * len(pairs)
        results[policy] = {
            "service_level": level,
            "stockout_week_pct": round(float(100 * so.sum() / n), 2),
            "lost_sales_pct": round(float(100 * lost / (lost + sold)), 2),
            "avg_inventory_weeks_of_demand": round(float(inv_sum / len(weeks) / (D.sum() / len(weeks))), 3),
        }
    a = results["as_is"]
    for policy, _level in runs[1:]:
        f = results[policy]
        f["stockout_weeks_change_pct"] = round(100 * (f["stockout_week_pct"] / a["stockout_week_pct"] - 1), 1)
        f["inventory_change_pct"] = round(
            100 * (f["avg_inventory_weeks_of_demand"] / a["avg_inventory_weeks_of_demand"] - 1), 1)
        f["meets_phase1_target"] = bool(f["stockout_weeks_change_pct"] <= -30 and f["inventory_change_pct"] <= 10)
    results["period"] = {"from": str(weeks[0].date()), "to": str(weeks[-1].date()),
                         "weeks": len(weeks), "distributor_sku_pairs": len(pairs)}
    return results
