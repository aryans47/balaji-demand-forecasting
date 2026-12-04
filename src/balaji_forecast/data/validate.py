"""Data validation rules DV-01 to DV-08 (requirement FR-02).

Each weekly feed is checked before it is loaded. Bad rows are not silently
dropped: they go to a rejection log with the rule ID and a reason.

| Rule  | Check                                           | Action          |
|-------|-------------------------------------------------|-----------------|
| DV-01 | Required columns present                        | Reject file     |
| DV-02 | No missing keys                                 | Reject row      |
| DV-03 | Distributor and SKU exist in master data        | Reject row      |
| DV-04 | No negative/missing values; net <= gross        | Reject row      |
| DV-05 | No duplicate week x distributor x SKU           | Keep last       |
| DV-06 | Every active distributor sent data              | Flag            |
| DV-07 | Units > 5x rolling 8-week median                | Flag, keep row  |
| DV-08 | More than 2% of rows rejected in a batch        | Stop the run    |
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KEYS = ["week_start", "distributor_id", "sku_id"]

FEEDS: dict[str, dict[str, str]] = {
    "secondary_sales": {
        "week_start": "date", "distributor_id": "str", "sku_id": "str",
        "units_sold": "int", "gross_sales_inr": "float", "discount_inr": "float",
        "net_sales_inr": "float", "return_units": "int",
        "promotion_flag": "bool", "stockout_flag": "bool",
    },
    "primary_orders": {
        "week_start": "date", "distributor_id": "str", "sku_id": "str",
        "ordered_units": "int", "dispatched_units": "int", "fill_rate": "float",
    },
    "stock": {
        "week_start": "date", "distributor_id": "str", "sku_id": "str",
        "opening_units": "int", "receipts_units": "int", "sales_units": "int",
        "return_units": "int", "expired_units": "int", "closing_units": "int",
        "in_transit_units": "int",
    },
}


class SchemaError(ValueError):
    """DV-01: a file is missing required columns."""


class BatchRejected(RuntimeError):
    """DV-08: too many rows rejected; the run must stop."""


@dataclass
class ValidationResult:
    clean: pd.DataFrame
    rejects: pd.DataFrame
    flags: list[dict] = field(default_factory=list)

    @property
    def n_in(self) -> int:
        return len(self.clean) + len(self.rejects)


def _to_bool(s: pd.Series) -> pd.Series:
    mapped = s.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False, "yes": True, "no": False})
    return mapped


def coerce(df: pd.DataFrame, feed: str) -> pd.DataFrame:
    """DV-01 plus type coercion. Values that cannot be parsed become missing."""
    spec = FEEDS[feed]
    missing = [c for c in spec if c not in df.columns]
    if missing:
        raise SchemaError(f"{feed}: missing required columns {missing}")
    out = df[list(spec)].copy()
    for col, kind in spec.items():
        if kind == "date":
            out[col] = pd.to_datetime(out[col], errors="coerce")
        elif kind in ("int", "float"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
        elif kind == "bool":
            out[col] = _to_bool(out[col])
        else:
            out[col] = out[col].astype("string").str.strip()
    return out


def _reject(df: pd.DataFrame, mask: pd.Series, rule: str, reason: str) -> pd.DataFrame:
    r = df[mask].copy()
    r["rule"] = rule
    r["reason"] = reason
    return r


def validate_feed(df: pd.DataFrame, feed: str, valid_distributors: set[str],
                  valid_skus: set[str]) -> ValidationResult:
    """Apply DV-01 to DV-05 to one feed file."""
    spec = FEEDS[feed]
    df = coerce(df, feed).reset_index(drop=True)
    rejects = []

    # DV-02 missing keys
    m = df[KEYS].isna().any(axis=1)
    rejects.append(_reject(df, m, "DV-02", "missing key value"))
    df = df[~m]

    # DV-03 unknown IDs
    m_d = ~df["distributor_id"].isin(valid_distributors)
    m_s = ~df["sku_id"].isin(valid_skus)
    rejects.append(_reject(df, m_d, "DV-03", "unknown distributor_id"))
    rejects.append(_reject(df, ~m_d & m_s, "DV-03", "unknown sku_id"))
    df = df[~(m_d | m_s)]

    # DV-04 values: numeric columns present and not negative; flags present
    value_cols = [c for c, k in spec.items() if k in ("int", "float", "bool")]
    num_cols = [c for c, k in spec.items() if k in ("int", "float")]
    m_missing = df[value_cols].isna().any(axis=1)
    m_neg = (df[num_cols] < 0).any(axis=1) & ~m_missing
    m_net = pd.Series(False, index=df.index)
    if feed == "secondary_sales":
        m_net = (df["net_sales_inr"] > df["gross_sales_inr"] + 0.01) & ~m_missing & ~m_neg
    rejects.append(_reject(df, m_missing, "DV-04", "missing or unparseable value"))
    rejects.append(_reject(df, m_neg, "DV-04", "negative value"))
    rejects.append(_reject(df, m_net, "DV-04", "net sales above gross sales"))
    df = df[~(m_missing | m_neg | m_net)]

    # DV-05 duplicates: keep the last occurrence (latest correction wins)
    m_dup = df.duplicated(subset=KEYS, keep="last")
    rejects.append(_reject(df, m_dup, "DV-05", "duplicate key, later row kept"))
    df = df[~m_dup]

    for c, k in spec.items():
        if k == "int":
            df[c] = df[c].astype("int64")
        elif k == "bool":
            df[c] = df[c].astype(bool)
        elif k == "str":
            df[c] = df[c].astype(str)

    rej = pd.concat([r for r in rejects if len(r)], ignore_index=True) if any(len(r) for r in rejects) \
        else pd.DataFrame(columns=[*spec, "rule", "reason"])
    rej.insert(0, "feed", feed)
    return ValidationResult(clean=df.reset_index(drop=True), rejects=rej)


def missing_distributors(clean: pd.DataFrame, week: pd.Timestamp,
                         distributors: pd.DataFrame) -> list[str]:
    """DV-06: active distributors (onboarded by this week) with no rows in the feed."""
    active = distributors.loc[pd.to_datetime(distributors["onboard_date"]) <= week, "distributor_id"]
    present = set(clean["distributor_id"].unique())
    return sorted(set(active) - present)


def flag_outliers(sales: pd.DataFrame, multiple: float = 5.0, window: int = 8) -> pd.Series:
    """DV-07: units above `multiple` x the median of the previous `window` weeks.

    Returns a boolean Series aligned to `sales`. Rows are flagged, never removed.
    """
    s = sales.sort_values(KEYS)
    prev_median = (s.groupby(["distributor_id", "sku_id"])["units_sold"]
                   .transform(lambda x: x.shift(1).rolling(window, min_periods=4).median()))
    flag = (s["units_sold"] > multiple * prev_median) & prev_median.notna() & (s["units_sold"] > 50)
    return flag.reindex(sales.index).fillna(False).astype(bool)


def check_batch(n_rows: int, n_rejected: int, max_share: float) -> float:
    """DV-08: stop the run if the rejected share exceeds the limit."""
    share = n_rejected / n_rows if n_rows else 0.0
    if share > max_share:
        raise BatchRejected(f"{n_rejected} of {n_rows} rows rejected ({share:.2%}) "
                            f"exceeds the {max_share:.0%} limit")
    return share


def reconcile(a: pd.DataFrame, b: pd.DataFrame, col: str) -> bool:
    """True when two tables have the same row count and total for a column."""
    return len(a) == len(b) and np.isclose(a[col].sum(), b[col].sum())
