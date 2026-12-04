"""Validate raw feeds, write staging files and load the DuckDB warehouse.

Steps:
  1. Read master files and build dim_date.
  2. For each weekly folder: validate each feed (DV-01..DV-06), stop on DV-08.
  3. Flag outliers across history (DV-07).
  4. Write staging Parquet files, the rejection log and a data-quality report.
  5. Load the warehouse. Loading is idempotent: each week's rows are deleted
     and re-inserted, so re-running a week never duplicates data.

Run:  python -m balaji_forecast.data.load
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from balaji_forecast.config import Settings, load_settings
from balaji_forecast.data import validate as v
from balaji_forecast.data.calendar import festival_table

# Warehouse schema: table -> {column: DuckDB type}. Mirrors the Phase 2 data dictionary.
SCHEMA: dict[str, dict[str, str]] = {
    "dim_date": {
        "week_start": "DATE", "iso_year": "INTEGER", "iso_week": "INTEGER", "month": "INTEGER",
        "quarter": "INTEGER", "year": "INTEGER", "fiscal_year": "VARCHAR",
        "is_festival_week": "BOOLEAN", "festival_names": "VARCHAR",
    },
    "dim_product": {
        "sku_id": "VARCHAR", "sku_name": "VARCHAR", "category": "VARCHAR",
        "product_family": "VARCHAR", "flavour": "VARCHAR", "pack_size_g": "INTEGER",
        "mrp_inr": "DOUBLE", "case_size": "INTEGER", "shelf_life_days": "INTEGER",
        "unit_cost_inr": "DOUBLE", "launch_date": "DATE", "discontinue_date": "DATE",
    },
    "dim_territory": {
        "territory_id": "VARCHAR", "territory_name": "VARCHAR", "city": "VARCHAR",
        "state": "VARCHAR", "region": "VARCHAR", "plant_id": "VARCHAR", "lead_time_days": "INTEGER",
    },
    "dim_distributor": {
        "distributor_id": "VARCHAR", "distributor_name": "VARCHAR", "territory_id": "VARCHAR",
        "onboard_date": "DATE", "tier": "VARCHAR", "credit_days": "INTEGER",
    },
    "dim_festival": {
        "festival_id": "VARCHAR", "festival_name": "VARCHAR", "festival_date": "DATE",
        "states": "VARCHAR", "categories": "VARCHAR",
    },
    "fact_promotion": {
        "promo_id": "VARCHAR", "sku_id": "VARCHAR", "territory_id": "VARCHAR",
        "start_week": "DATE", "end_week": "DATE", "discount_pct": "DOUBLE", "promo_type": "VARCHAR",
    },
    "fact_sales_weekly": {
        "week_start": "DATE", "distributor_id": "VARCHAR", "sku_id": "VARCHAR",
        "units_sold": "BIGINT", "gross_sales_inr": "DOUBLE", "discount_inr": "DOUBLE",
        "net_sales_inr": "DOUBLE", "return_units": "BIGINT", "promotion_flag": "BOOLEAN",
        "stockout_flag": "BOOLEAN", "dq_outlier_flag": "BOOLEAN",
    },
    "fact_primary_orders": {
        "week_start": "DATE", "distributor_id": "VARCHAR", "sku_id": "VARCHAR",
        "ordered_units": "BIGINT", "dispatched_units": "BIGINT", "fill_rate": "DOUBLE",
    },
    "fact_inventory_weekly": {
        "week_start": "DATE", "distributor_id": "VARCHAR", "sku_id": "VARCHAR",
        "opening_units": "BIGINT", "receipts_units": "BIGINT", "sales_units": "BIGINT",
        "return_units": "BIGINT", "expired_units": "BIGINT", "closing_units": "BIGINT",
        "in_transit_units": "BIGINT",
    },
}
FEED_TO_TABLE = {"secondary_sales": "fact_sales_weekly", "primary_orders": "fact_primary_orders",
                 "stock": "fact_inventory_weekly"}
WEEKLY_TABLES = set(FEED_TO_TABLE.values())


@dataclass
class LoadResult:
    tables: dict[str, pd.DataFrame]
    rejects: pd.DataFrame
    report: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------
def build_dim_date(start: str, end: str, future_weeks: int = 8) -> pd.DataFrame:
    weeks = pd.date_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(weeks=future_weeks),
                          freq="7D")
    iso = weeks.isocalendar()
    fy_start = weeks.year - (weeks.month < 4).astype(int)   # Indian fiscal year starts 1 April
    fest = festival_table()
    fest_by_week = fest.groupby("festival_week")["festival_name"].apply(lambda s: "; ".join(sorted(set(s))))
    df = pd.DataFrame({
        "week_start": weeks,
        "iso_year": iso["year"].astype(int).values,
        "iso_week": iso["week"].astype(int).values,
        "month": weeks.month,
        "quarter": weeks.quarter,
        "year": weeks.year,
        "fiscal_year": [f"FY{y}-{(y + 1) % 100:02d}" for y in fy_start],
    })
    df["festival_names"] = df["week_start"].map(fest_by_week).fillna("")
    df["is_festival_week"] = df["festival_names"] != ""
    return df


def read_master(raw: Path) -> dict[str, pd.DataFrame]:
    m = raw / "master"
    dates = {"products": ["launch_date", "discontinue_date"], "distributors": ["onboard_date"],
             "festivals": ["festival_date"], "promotions": ["start_week", "end_week"]}
    out = {}
    for name in ["products", "territories", "distributors", "festivals", "promotions"]:
        df = pd.read_csv(m / f"{name}.csv")
        for c in dates.get(name, []):
            df[c] = pd.to_datetime(df[c], errors="coerce")
        out[name] = df
    # Master data must have unique IDs (DV-05 applied to master files)
    for name, key in [("products", "sku_id"), ("territories", "territory_id"),
                      ("distributors", "distributor_id"), ("promotions", "promo_id")]:
        dup = out[name][key].duplicated()
        if dup.any():
            raise v.SchemaError(f"{name}: duplicate {key}: {out[name].loc[dup, key].tolist()}")
    return out


# ---------------------------------------------------------------------------
# Validation of weekly feeds
# ---------------------------------------------------------------------------
def validate_all(settings: Settings, weeks: list[str] | None = None) -> LoadResult:
    raw = settings.path("raw")
    master = read_master(raw)
    valid_d = set(master["distributors"]["distributor_id"])
    valid_s = set(master["products"]["sku_id"])
    max_share = settings["validation"]["max_reject_share"]

    folders = sorted(p for p in (raw / "weekly").iterdir() if p.is_dir())
    if weeks:
        folders = [p for p in folders if p.name in set(weeks)]
    clean: dict[str, list[pd.DataFrame]] = {f: [] for f in v.FEEDS}
    rejects, flags, batch_stats = [], [], []

    for folder in folders:
        n_rows = n_rej = 0
        for feed in v.FEEDS:
            path = folder / f"{feed}.csv"
            if not path.exists():
                flags.append({"week": folder.name, "rule": "DV-06", "detail": f"{feed}.csv missing"})
                continue
            res = v.validate_feed(pd.read_csv(path), feed, valid_d, valid_s)
            res.rejects.insert(1, "week_folder", folder.name)
            clean[feed].append(res.clean)
            rejects.append(res.rejects)
            n_rows += res.n_in
            n_rej += len(res.rejects)
            if feed == "secondary_sales" and len(res.clean):
                week = res.clean["week_start"].iloc[0]
                for d in v.missing_distributors(res.clean, week, master["distributors"]):
                    flags.append({"week": folder.name, "rule": "DV-06",
                                  "detail": f"no secondary sales from {d}"})
        share = v.check_batch(n_rows, n_rej, max_share)       # DV-08: raises if too many
        batch_stats.append({"week": folder.name, "rows": n_rows, "rejected": n_rej, "share": share})

    tables = {FEED_TO_TABLE[f]: pd.concat(parts, ignore_index=True) for f, parts in clean.items() if parts}
    sales = tables["fact_sales_weekly"]
    sales["dq_outlier_flag"] = v.flag_outliers(sales, settings["validation"]["outlier_multiple"],
                                               settings["validation"]["outlier_window_weeks"])
    for _, row in sales[sales["dq_outlier_flag"]].iterrows():
        flags.append({"week": str(row["week_start"].date()), "rule": "DV-07",
                      "detail": f"{row['distributor_id']} {row['sku_id']} units={row['units_sold']}"})

    hist = settings["history"]
    tables.update({
        "dim_date": build_dim_date(hist["start_week"], hist["end_week"]),
        "dim_product": master["products"],
        "dim_territory": master["territories"],
        "dim_distributor": master["distributors"],
        "dim_festival": master["festivals"],
        "fact_promotion": master["promotions"],
    })
    tables = {name: df[list(SCHEMA[name])] for name, df in tables.items()}

    rej = pd.concat([r for r in rejects if len(r)], ignore_index=True) if rejects else pd.DataFrame()
    report = {
        "weeks_loaded": len(folders),
        "rows_in": int(sum(b["rows"] for b in batch_stats)),
        "rows_rejected": int(len(rej)),
        "rejects_by_rule": rej.groupby("rule").size().to_dict() if len(rej) else {},
        "flags_by_rule": pd.Series([f["rule"] for f in flags]).value_counts().to_dict() if flags else {},
        "max_weekly_reject_share": max((b["share"] for b in batch_stats), default=0.0),
        "flags": flags,
        "table_rows": {k: int(len(df)) for k, df in tables.items()},
    }
    return LoadResult(tables=tables, rejects=rej, report=report)


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def write_staging(result: LoadResult, settings: Settings) -> Path:
    staging = settings.path("staging")
    staging.mkdir(parents=True, exist_ok=True)
    for name, df in result.tables.items():
        df.to_parquet(staging / f"{name}.parquet", index=False)
    result.rejects.to_csv(staging / "rejects.csv", index=False)
    with open(staging / "dq_report.json", "w", encoding="utf-8") as f:
        json.dump(result.report, f, indent=2, default=str)
    return staging


def _ddl(table: str) -> str:
    cols = ", ".join(f"{c} {t}" for c, t in SCHEMA[table].items())
    return f"CREATE TABLE IF NOT EXISTS {table} ({cols})"


def load_warehouse(result: LoadResult, settings: Settings) -> Path:
    import duckdb  # imported here so validation can run without DuckDB installed

    db_path = settings.path("warehouse")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        con.execute("BEGIN TRANSACTION")
        for table, df in result.tables.items():
            con.execute(_ddl(table))
            cols = list(SCHEMA[table])
            select = ", ".join(f"CAST({c} AS {t}) AS {c}" for c, t in SCHEMA[table].items())
            con.register("incoming", df)
            if table in WEEKLY_TABLES:
                # Idempotent: replace only the weeks present in this batch
                con.execute(f"DELETE FROM {table} WHERE week_start IN "
                            f"(SELECT DISTINCT CAST(week_start AS DATE) FROM incoming)")
            else:
                con.execute(f"DELETE FROM {table}")          # dimensions: full refresh
            con.execute(f"INSERT INTO {table} ({', '.join(cols)}) SELECT {select} FROM incoming")
            con.unregister("incoming")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    return db_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw feeds and load the warehouse")
    parser.add_argument("--config", default=None)
    parser.add_argument("--weeks", nargs="*", help="week folders to load, e.g. 2026W48 (default: all)")
    args = parser.parse_args()
    settings = load_settings(args.config)

    result = validate_all(settings, args.weeks)
    staging = write_staging(result, settings)
    db = load_warehouse(result, settings)
    r = result.report
    print(f"Weeks loaded: {r['weeks_loaded']}  rows in: {r['rows_in']:,}  rejected: {r['rows_rejected']}")
    print(f"Rejected by rule: {r['rejects_by_rule']}")
    print(f"Flags by rule: {r['flags_by_rule']}")
    print(f"Staging: {staging}\nWarehouse: {db}")


if __name__ == "__main__":
    main()
