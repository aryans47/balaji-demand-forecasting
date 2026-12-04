"""Weekly pipeline stages after loading.

  python -m balaji_forecast.pipeline features   # clean demand, build panel and features
  python -m balaji_forecast.pipeline backtest   # rolling backtest of the models
  python -m balaji_forecast.pipeline all
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from balaji_forecast.config import Settings, load_settings
from balaji_forecast.features.build_features import build_all, extend_panel
from balaji_forecast.features.clean_demand import (
    clean_distributor_demand,
    evaluate_cleaning,
    promotion_weeks,
    territory_panel,
)
from balaji_forecast.io import read_staging, read_truth
from balaji_forecast.models.backtest import attach_truth, make_origins, report, run_backtest
from balaji_forecast.models.baselines import BASELINES


def _features_dir(settings: Settings):
    d = settings.path("features")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _artifacts(settings: Settings):
    d = settings.path("artifacts")
    d.mkdir(parents=True, exist_ok=True)
    return d


def truth_by_territory(settings: Settings, distributors: pd.DataFrame) -> pd.DataFrame:
    truth = read_truth(settings).merge(distributors[["distributor_id", "territory_id"]], on="distributor_id")
    return truth.groupby(["territory_id", "sku_id", "week_start"], as_index=False)["true_demand_units"].sum()


def stage_features(settings: Settings) -> dict:
    t = read_staging(settings)
    horizons = settings["forecast"]["horizons"]
    dist_demand = clean_distributor_demand(t["fact_sales_weekly"], t["dim_distributor"],
                                           window=settings["forecast"]["cleaning_window_weeks"])
    panel = territory_panel(dist_demand, t["fact_promotion"])
    discontinued = (t["dim_product"].dropna(subset=["discontinue_date"])
                    .set_index("sku_id")["discontinue_date"].to_dict())
    panel_ext = extend_panel(panel, promotion_weeks(t["fact_promotion"]), max(horizons), discontinued)
    frames = build_all(panel_ext, t["dim_product"], t["dim_territory"], horizons)

    out = _features_dir(settings)
    dist_demand.to_parquet(out / "distributor_demand.parquet", index=False)
    panel_ext.to_parquet(out / "panel.parquet", index=False)
    for h, f in frames.items():
        f.to_parquet(out / f"features_h{h}.parquet", index=False)

    cleaning = evaluate_cleaning(dist_demand, read_truth(settings))
    with open(_artifacts(settings) / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(cleaning, f, indent=2)
    print(f"Panel: {panel['sku_id'].nunique()} SKUs x {panel['territory_id'].nunique()} territories, "
          f"{len(panel):,} rows; features for horizons {horizons} in {out}")
    print("Demand cleaning vs true demand (stock-out weeks):", cleaning)
    return cleaning


def load_frames(settings: Settings) -> dict[int, pd.DataFrame]:
    d = settings.path("features")
    return {h: pd.read_parquet(d / f"features_h{h}.parquet") for h in settings["forecast"]["horizons"]}


def baseline_models() -> dict:
    return {name: (lambda train, test, fn=fn: fn(test)) for name, fn in BASELINES.items()}


def stage_backtest(settings: Settings, models: dict | None = None) -> dict[str, pd.DataFrame]:
    bt = settings["backtest"]
    frames = load_frames(settings)
    origins = make_origins(bt["first_origin"], bt["n_origins"], bt["step_weeks"])
    results = run_backtest(frames, models or baseline_models(), origins, bt["tuning_origins"])
    t = read_staging(settings, ["dim_distributor"])
    results = attach_truth(results, truth_by_territory(settings, t["dim_distributor"]))

    bt_dir = settings.path("features").parent / "backtest"
    bt_dir.mkdir(parents=True, exist_ok=True)
    results.to_parquet(bt_dir / "backtest.parquet", index=False)
    rep = report(results)
    with open(_artifacts(settings) / "backtest_metrics.json", "w", encoding="utf-8") as f:
        json.dump({k: json.loads(v.to_json(orient="records")) for k, v in rep.items()}, f, indent=2)

    pd.set_option("display.width", 140)
    print("Backtest, overall (actual = cleaned demand):")
    print(rep["overall"].to_string(index=False))
    print("\nTest origins by horizon:")
    print(rep["by_horizon"].query("split == 'test'").to_string(index=False))
    return rep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["features", "backtest", "all"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.stage in ("features", "all"):
        stage_features(settings)
    if args.stage in ("backtest", "all"):
        stage_backtest(settings)


if __name__ == "__main__":
    main()
