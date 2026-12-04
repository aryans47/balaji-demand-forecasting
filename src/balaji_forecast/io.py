"""Read pipeline tables from the staging layer and the evaluation folder."""

from __future__ import annotations

import pandas as pd

from balaji_forecast.config import Settings

DATE_COLS = ["week_start", "launch_date", "discontinue_date", "onboard_date", "festival_date",
             "start_week", "end_week", "target_week", "origin"]


def _fix_dates(df: pd.DataFrame) -> pd.DataFrame:
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def read_staging(settings: Settings, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Validated tables written by `make load` (Parquet files in data/staging)."""
    staging = settings.path("staging")
    files = sorted(staging.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No staging files in {staging}. Run `make data` and `make load` first.")
    out = {}
    for f in files:
        if names is None or f.stem in names:
            out[f.stem] = _fix_dates(pd.read_parquet(f))
    return out


def read_truth(settings: Settings) -> pd.DataFrame:
    """Simulated true demand. Evaluation only: never pass this into training."""
    return _fix_dates(pd.read_csv(settings.path("eval") / "true_demand.csv"))
