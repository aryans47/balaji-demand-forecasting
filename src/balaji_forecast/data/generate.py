"""Generate the synthetic Balaji Wafers dataset (requirement FR-01).

Demand is built from known components so that later models can be checked
against the truth:

    true demand = base level x regional taste x trend x seasonality
                  x festival effect x promotion effect x territory shock
                  x distributor share, with count noise (gamma-Poisson)

Distributors then follow a simple "as-is" ordering policy (order up to a cover of
recent sales). When demand exceeds stock, recorded sales are capped and the week
is flagged as a stock-out. The true demand is saved separately for evaluation only.

Run:  python -m balaji_forecast.data.generate
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from balaji_forecast.config import Settings, load_settings
from balaji_forecast.data import calendar, master

PROMO_TYPES = ["Price-off", "Extra grams", "Display"]


@dataclass
class GeneratedData:
    tables: dict[str, pd.DataFrame]
    injected: dict[str, int] = field(default_factory=dict)


def _weeks(settings: Settings, n_weeks: int | None) -> pd.DatetimeIndex:
    hist = settings["history"]
    weeks = pd.date_range(pd.Timestamp(hist["start_week"]), pd.Timestamp(hist["end_week"]), freq="7D")
    if weeks[0].weekday() != 0:
        raise ValueError("history.start_week must be a Monday")
    return weeks[:n_weeks] if n_weeks else weeks


def _promotions(weeks: pd.DatetimeIndex, territories: pd.DataFrame, products: pd.DataFrame,
                active_ts: np.ndarray, gen: dict, rng: np.random.Generator):
    """Promotion flags and discounts per week x (territory, sku)."""
    T = len(weeks)
    n_ts = len(territories) * len(products)
    flag = np.zeros((T, n_ts), dtype=bool)
    disc = np.zeros((T, n_ts))
    rows = []
    years = T / 52.0
    lo_len, hi_len = gen["promo_length_weeks"]
    lo_d, hi_d = gen["promo_discount_range"]
    for ti, terr in enumerate(territories.itertuples()):
        for si, sku in enumerate(products.itertuples()):
            col = ti * len(products) + si
            n_events = rng.poisson(gen["promo_events_per_year"] * years)
            for _ in range(n_events):
                start = int(rng.integers(0, T))
                length = int(rng.integers(lo_len, hi_len + 1))
                end = min(T, start + length)
                if not active_ts[start:end, col].all() or flag[start:end, col].any():
                    continue  # skip promos on inactive SKUs or overlapping promos
                d = round(float(rng.uniform(lo_d, hi_d)), 2)
                flag[start:end, col] = True
                disc[start:end, col] = d
                rows.append({
                    "promo_id": f"P{len(rows) + 1:05d}",
                    "sku_id": sku.sku_id,
                    "territory_id": terr.territory_id,
                    "start_week": weeks[start],
                    "end_week": weeks[end - 1],
                    "discount_pct": d,
                    "promo_type": PROMO_TYPES[int(rng.integers(0, len(PROMO_TYPES)))],
                })
    promos = pd.DataFrame(rows, columns=["promo_id", "sku_id", "territory_id", "start_week",
                                         "end_week", "discount_pct", "promo_type"])
    return flag, disc, promos


def generate(settings: Settings | None = None, n_weeks: int | None = None) -> GeneratedData:
    settings = settings or load_settings()
    gen = settings["generator"]
    rng = np.random.default_rng(settings["random_seed"])
    weeks = _weeks(settings, n_weeks)
    T = len(weeks)

    territories = master.build_territories()
    products = master.build_products(rng)
    distributors = master.build_distributors(territories, weeks[0], rng)
    festivals = calendar.festival_table()
    nT, nS = len(territories), len(products)

    # ---- 1. Expected demand per week x (territory, sku) -------------------------
    t_years = np.arange(T) / 52.0
    week_vals = weeks.values[:, None]
    launch = products["launch_date"].values[None, :]
    disc_date = products["discontinue_date"].values[None, :]
    sku_active = (week_vals >= launch) & ~(week_vals >= disc_date)       # (T, nS); NaT compares False
    weeks_since_launch = (week_vals - launch) / np.timedelta64(7, "D")
    launch_ramp = np.clip(0.3 + 0.7 * weeks_since_launch / 12.0, 0.3, 1.0)
    launched_in_window = (products["launch_date"] > weeks[0]).values[None, :]
    lifecycle = np.where(launched_in_window, launch_ramp, 1.0) * sku_active

    season = {c: calendar.seasonality(weeks, c) for c in products["category"].unique()}
    fest = {(s, c): calendar.festival_multiplier(weeks, s, c)
            for s in territories["state"].unique() for c in products["category"].unique()}

    mu_ts = np.zeros((T, nT * nS))
    active_ts = np.zeros((T, nT * nS), dtype=bool)
    for ti, terr in enumerate(territories.itertuples()):
        trend = (1 + master.STATE_GROWTH[terr.state]) ** t_years
        shock = rng.lognormal(0.0, gen["territory_shock_sd"], size=T)
        for si, sku in enumerate(products.itertuples()):
            col = ti * nS + si
            level = (sku.base_units * sku.popularity * terr.market_scale
                     * master.REGIONAL_TASTE[terr.state][sku.category]
                     * rng.lognormal(0.0, 0.15))                     # persistent local preference
            mu_ts[:, col] = (level * trend * season[sku.category]
                             * fest[(terr.state, sku.category)] * shock * lifecycle[:, si])
            active_ts[:, col] = sku_active[:, si]

    promo_flag, promo_disc, promotions = _promotions(weeks, territories, products, active_ts, gen, rng)
    promo_mult = 1.0 + gen["promo_uplift_per_discount"] * promo_disc
    post_promo = np.zeros_like(promo_flag)
    post_promo[1:] = promo_flag[:-1] & ~promo_flag[1:]
    promo_mult = np.where(post_promo, gen["post_promo_dip"], promo_mult)
    mu_ts *= promo_mult

    # ---- 2. Split to distributors and draw true demand ---------------------------
    terr_index = {t: i for i, t in enumerate(territories["territory_id"])}
    dist = distributors.reset_index(drop=True)
    nD = len(dist)
    onboard = dist["onboard_date"].values[None, :]
    dist_active = week_vals >= onboard                                    # (T, nD)
    jitter = rng.lognormal(0.0, 0.03, size=(T, nD))
    raw_share = dist["base_share"].values[None, :] * jitter * dist_active
    terr_of_dist = dist["territory_id"].map(terr_index).values
    share = np.zeros_like(raw_share)
    for ti in range(nT):
        cols = terr_of_dist == ti
        tot = raw_share[:, cols].sum(axis=1, keepdims=True)
        share[:, cols] = raw_share[:, cols] / np.where(tot == 0, 1, tot)

    # Pair index: distributor-major, sku-minor
    pair_dist = np.repeat(np.arange(nD), nS)
    pair_sku = np.tile(np.arange(nS), nD)
    pair_ts_col = terr_of_dist[pair_dist] * nS + pair_sku
    n_pairs = nD * nS

    mu_pair = mu_ts[:, pair_ts_col] * share[:, pair_dist]
    active = active_ts[:, pair_ts_col] & dist_active[:, pair_dist]
    k = gen["noise_shape"]
    lam = mu_pair * rng.gamma(k, 1.0 / k, size=mu_pair.shape)
    demand = np.where(active, rng.poisson(lam), 0)

    # ---- 3. Inventory simulation with the as-is ordering policy ------------------
    plants = territories["plant_id"].values[terr_of_dist[pair_dist]]
    plant_ids = np.unique(plants)
    shortage = {p: rng.random(T) < gen["plant_shortage_prob"] for p in plant_ids}
    case = products["case_size"].values[pair_sku]
    shelf_weeks = products["shelf_life_days"].values[pair_sku] / 7.0

    shape = (T, n_pairs)
    opening = np.zeros(shape, dtype=np.int64)
    receipts = np.zeros(shape, dtype=np.int64)
    sales = np.zeros(shape, dtype=np.int64)
    expired = np.zeros(shape, dtype=np.int64)
    closing = np.zeros(shape, dtype=np.int64)
    ordered = np.zeros(shape, dtype=np.int64)
    dispatched = np.zeros(shape, dtype=np.int64)
    stockout = np.zeros(shape, dtype=bool)

    prev_closing = np.zeros(n_pairs, dtype=np.int64)
    in_transit = np.zeros(n_pairs, dtype=np.int64)
    started = np.zeros(n_pairs, dtype=bool)
    for t in range(T):
        act = active[t]
        new = act & ~started
        # First active week: start with some stock in hand
        prev_closing[new] = np.round(gen["initial_cover_weeks"] * mu_pair[t, new]).astype(np.int64)
        started |= new

        opening[t] = np.where(act, prev_closing, 0)
        receipts[t] = np.where(act, in_transit, 0)
        available = opening[t] + receipts[t]
        sales[t] = np.minimum(demand[t], available)
        stockout[t] = act & (demand[t] > available)

        recent = sales[max(0, t - 1): t + 1].mean(axis=0)
        left = available - sales[t]
        cover = left / np.maximum(recent, 1.0)
        exp_mask = act & (cover > 0.4 * shelf_weeks)
        expired[t] = np.where(exp_mask, np.round(0.03 * left), 0).astype(np.int64)
        closing[t] = np.where(act, left - expired[t], prev_closing)

        # As-is policy: order up to `cover` weeks of the average of the last 2 weeks' sales
        target = gen["asis_order_cover_weeks"] * recent
        need = np.maximum(0.0, target - closing[t])
        qty = (np.ceil(need / case) * case).astype(np.int64)
        ordered[t] = np.where(act, qty, 0)
        fill = np.full(n_pairs, gen["factory_fill_rate"])
        for p in plant_ids:
            if shortage[p][t]:
                fill[plants == p] = gen["plant_shortage_fill"]
        dispatched[t] = rng.binomial(ordered[t], fill)
        in_transit = np.where(act, dispatched[t], 0)
        prev_closing = closing[t]

    returns = rng.binomial(sales, gen["damage_return_rate"])

    # ---- 4. Long tables --------------------------------------------------------
    t_idx, p_idx = np.nonzero(active)
    sku_ids = products["sku_id"].values
    dist_ids = dist["distributor_id"].values
    ts_promo_flag = promo_flag[t_idx, pair_ts_col[p_idx]]
    ts_promo_disc = promo_disc[t_idx, pair_ts_col[p_idx]]
    price = 0.85 * products["mrp_inr"].values[pair_sku[p_idx]]
    units = sales[t_idx, p_idx]
    gross = np.round(units * price, 2)
    discount = np.round(gross * (0.02 + np.where(ts_promo_flag, ts_promo_disc, 0.0)), 2)

    keys = pd.DataFrame({
        "week_start": weeks.values[t_idx],
        "distributor_id": dist_ids[pair_dist[p_idx]],
        "sku_id": sku_ids[pair_sku[p_idx]],
    })
    fact_sales = keys.assign(
        units_sold=units,
        gross_sales_inr=gross,
        discount_inr=discount,
        net_sales_inr=np.round(gross - discount, 2),
        return_units=returns[t_idx, p_idx],
        promotion_flag=ts_promo_flag,
        stockout_flag=stockout[t_idx, p_idx],
    )
    o, d = ordered[t_idx, p_idx], dispatched[t_idx, p_idx]
    fact_primary = keys.assign(
        ordered_units=o,
        dispatched_units=d,
        fill_rate=np.round(np.where(o > 0, d / np.maximum(o, 1), 1.0), 4),
    )
    fact_inventory = keys.assign(
        opening_units=opening[t_idx, p_idx],
        receipts_units=receipts[t_idx, p_idx],
        sales_units=units,
        return_units=returns[t_idx, p_idx],
        expired_units=expired[t_idx, p_idx],
        closing_units=closing[t_idx, p_idx],
        in_transit_units=d,
    )
    eval_truth = keys.assign(true_demand_units=demand[t_idx, p_idx])

    dim_territory = territories[["territory_id", "territory_name", "city", "state", "region",
                                 "plant_id", "lead_time_days"]].copy()
    dim_product = products.drop(columns=["popularity", "base_units"])
    dim_distributor = dist[["distributor_id", "distributor_name", "territory_id",
                            "onboard_date", "tier", "credit_days"]].copy()
    dim_festival = festivals.drop(columns=["festival_week"])

    data = GeneratedData(tables={
        "products": dim_product,
        "territories": dim_territory,
        "distributors": dim_distributor,
        "festivals": dim_festival,
        "promotions": promotions,
        "secondary_sales": fact_sales,
        "primary_orders": fact_primary,
        "stock": fact_inventory,
        "true_demand": eval_truth,
    })
    if gen.get("inject_errors"):
        _inject_errors(data, rng)
    return data


def _inject_errors(data: GeneratedData, rng: np.random.Generator) -> None:
    """Add a handful of realistic data problems so validation (DV rules) has work to do."""
    sales = data.tables["secondary_sales"]
    weeks = sales["week_start"].unique()
    pick = lambda n: sales.iloc[rng.choice(len(sales), n, replace=False)].copy()  # noqa: E731

    neg = pick(5)
    neg["units_sold"] = -neg["units_sold"].clip(lower=1)                  # DV-04
    unknown = pick(3)
    unknown["sku_id"] = "WAF-XX-999"                                      # DV-03
    dup = pick(4)                                                         # DV-05
    outlier_idx = sales.index[rng.choice(len(sales), 2, replace=False)]
    sales.loc[outlier_idx, "units_sold"] = sales.loc[outlier_idx, "units_sold"] * 8 + 500  # DV-07

    # DV-06: one distributor's file is missing for one week
    miss_week = weeks[len(weeks) // 2]
    missing = (sales["week_start"] == miss_week) & (sales["distributor_id"] == "D-GJ-SUR-02")

    sales = pd.concat([sales[~missing], neg, unknown, dup], ignore_index=True)
    data.tables["secondary_sales"] = sales.sort_values(
        ["week_start", "distributor_id", "sku_id"], kind="stable").reset_index(drop=True)
    data.injected = {"negative": 5, "unknown_sku": 3, "duplicate": 4, "outlier": 2,
                     "missing_distributor_rows": int(missing.sum())}


def week_label(ts: pd.Timestamp) -> str:
    iso = pd.Timestamp(ts).isocalendar()
    return f"{iso.year}W{iso.week:02d}"


def write_raw(data: GeneratedData, settings: Settings) -> Path:
    """Write master files and one folder of weekly feed files per week (simulated drops)."""
    raw = settings.path("raw")
    if raw.exists():
        shutil.rmtree(raw)
    (raw / "master").mkdir(parents=True)
    t = data.tables
    for name in ["products", "territories", "distributors", "festivals", "promotions"]:
        t[name].to_csv(raw / "master" / f"{name}.csv", index=False, date_format="%Y-%m-%d")

    for feed in ["secondary_sales", "primary_orders", "stock"]:
        for wk, chunk in t[feed].groupby("week_start", sort=True):
            folder = raw / "weekly" / week_label(wk)
            folder.mkdir(parents=True, exist_ok=True)
            chunk.to_csv(folder / f"{feed}.csv", index=False, date_format="%Y-%m-%d")

    eval_dir = settings.path("eval")
    eval_dir.mkdir(parents=True, exist_ok=True)
    t["true_demand"].to_csv(eval_dir / "true_demand.csv", index=False, date_format="%Y-%m-%d")
    return raw


def summary(data: GeneratedData) -> pd.Series:
    s = data.tables["secondary_sales"]
    truth = data.tables["true_demand"]
    return pd.Series({
        "weeks": s["week_start"].nunique(),
        "distributors": s["distributor_id"].nunique(),
        "skus": data.tables["products"]["sku_id"].nunique(),
        "sales_rows": len(s),
        "stockout_rate": round(float(s["stockout_flag"].mean()), 4),
        "promo_week_share": round(float(s["promotion_flag"].mean()), 4),
        "units_sold": int(s["units_sold"].clip(lower=0).sum()),
        "true_demand_units": int(truth["true_demand_units"].sum()),
        "lost_sales_share": round(1 - s["units_sold"].clip(lower=0).sum()
                                  / truth["true_demand_units"].sum(), 4),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic dataset")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    settings = load_settings(args.config)
    data = generate(settings)
    out = write_raw(data, settings)
    print(f"Wrote raw data to {out}")
    print(summary(data).to_string())
    print("Injected data problems:", data.injected)


if __name__ == "__main__":
    main()
