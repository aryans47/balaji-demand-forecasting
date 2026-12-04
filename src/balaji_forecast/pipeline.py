"""Weekly pipeline stages after loading.

  python -m balaji_forecast.pipeline features   # clean demand, build panel and features
  python -m balaji_forecast.pipeline backtest   # tune + backtest all models, pick champions
  python -m balaji_forecast.pipeline forecast   # train on all history, forecast the next 4 weeks
  python -m balaji_forecast.pipeline all
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime

import numpy as np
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
from balaji_forecast.models import gbm
from balaji_forecast.models.backtest import attach_truth, make_origins, report, run_backtest
from balaji_forecast.models.baselines import BASELINES
from balaji_forecast.models.ets import DampedHoltETS
from balaji_forecast.models.select import (
    add_ensemble,
    apply_intervals,
    champion_rows,
    choose_champions,
    coverage,
    interval_table,
)

ETS, GBM, ENS = "M2_ets_damped", "M3_lightgbm", "M4_ensemble"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _dir(settings: Settings, name: str):
    d = settings.path(name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _backtest_dir(settings: Settings):
    d = settings.path("features").parent / "backtest"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(obj, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def _records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records", date_format="iso"))


def truth_by_territory(settings: Settings, distributors: pd.DataFrame) -> pd.DataFrame:
    truth = read_truth(settings).merge(distributors[["distributor_id", "territory_id"]], on="distributor_id")
    return truth.groupby(["territory_id", "sku_id", "week_start"], as_index=False)["true_demand_units"].sum()


def load_frames(settings: Settings) -> dict[int, pd.DataFrame]:
    d = settings.path("features")
    return {h: pd.read_parquet(d / f"features_h{h}.parquet") for h in settings["forecast"]["horizons"]}


def baseline_models() -> dict:
    return {name: (lambda train, test, fn=fn: fn(test)) for name, fn in BASELINES.items()}


def gbm_params(settings: Settings, config: dict) -> dict:
    return {**settings["models"]["gbm_common"], **config}


# ---------------------------------------------------------------------------
# stage: features
# ---------------------------------------------------------------------------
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

    out = _dir(settings, "features")
    dist_demand.to_parquet(out / "distributor_demand.parquet", index=False)
    panel_ext.to_parquet(out / "panel.parquet", index=False)
    for h, f in frames.items():
        f.to_parquet(out / f"features_h{h}.parquet", index=False)

    cleaning = evaluate_cleaning(dist_demand, read_truth(settings))
    _write_json(cleaning, _dir(settings, "artifacts") / "cleaning_report.json")
    print(f"Panel: {panel['sku_id'].nunique()} SKUs x {panel['territory_id'].nunique()} territories, "
          f"{len(panel):,} rows; features for horizons {horizons} in {out}")
    print("Demand cleaning vs true demand (stock-out weeks):", cleaning)
    return cleaning


# ---------------------------------------------------------------------------
# stage: backtest (tune, compare, choose champions, intervals)
# ---------------------------------------------------------------------------
def _tuning_rows(frames: dict[int, pd.DataFrame], origins: list[pd.Timestamp]) -> pd.DataFrame:
    parts = []
    for o in origins:
        for h, f in frames.items():
            target = o + pd.Timedelta(weeks=h - 1)
            parts.append(f[(f["week_start"] == target) & f["demand"].notna()])
    return pd.concat(parts, ignore_index=True)


def _log_mlflow(settings: Settings, rep: dict, extra_params: dict) -> None:
    if not settings["models"].get("mlflow"):
        return
    try:
        import mlflow
    except ImportError:
        return
    try:
        mlflow.set_tracking_uri(f"file:{settings.root / 'mlruns'}")
        mlflow.set_experiment("balaji-backtest")
        overall = rep["overall"]
        for model in overall["model"].unique():
            with mlflow.start_run(run_name=model):
                mlflow.log_params({"model": model, **extra_params.get(model, {})})
                for r in overall[overall["model"] == model].itertuples():
                    mlflow.log_metrics({f"{r.split}_wape_pct": r.wape_pct, f"{r.split}_bias_pct": r.bias_pct})
    except Exception as e:  # tracking must never break the pipeline
        print(f"MLflow logging skipped: {e}")


def stage_backtest(settings: Settings) -> dict[str, pd.DataFrame]:
    bt, mcfg = settings["backtest"], settings["models"]
    n_tune = bt["tuning_origins"]
    frames = load_frames(settings)
    origins = make_origins(bt["first_origin"], bt["n_origins"], bt["step_weeks"])
    tune_origins, test_origins = origins[:n_tune], origins[n_tune:]
    t = read_staging(settings, ["dim_product", "dim_distributor"])
    panel = pd.read_parquet(settings.path("features") / "panel.parquet")

    # M2: tune ETS parameters per category on the tuning origins
    ets = DampedHoltETS(panel, t["dim_product"].set_index("sku_id")["category"].to_dict())
    ets_params = ets.tune(_tuning_rows(frames, tune_origins), mcfg["ets_grid"])
    print("ETS parameters (alpha, beta, phi) by category:", ets_params)

    models = baseline_models() | {ETS: lambda train, test: ets.predict(test)}
    results = run_backtest(frames, models, origins, n_tune)

    # M3: choose the LightGBM configuration on the tuning origins, then run it on the test origins
    print(f"Gradient boosting backend: {gbm.BACKEND}")
    tune_runs = {f"gbm_cfg{i}": gbm.gbm_model(gbm_params(settings, c))
                 for i, c in enumerate(mcfg["gbm_configs"])}
    gbm_tune = run_backtest(frames, tune_runs, tune_origins, n_tune)
    cfg_scores = gbm_tune.groupby("model")[["actual", "forecast"]].apply(
        lambda d: (d["actual"] - d["forecast"]).abs().sum() / d["actual"].sum())
    best_cfg = cfg_scores.idxmin()
    best_params = gbm_params(settings, mcfg["gbm_configs"][int(best_cfg.removeprefix("gbm_cfg"))])
    print(f"GBM tuning WAPE by config: {cfg_scores.round(4).to_dict()} -> {best_cfg}")
    gbm_test = run_backtest(frames, {GBM: gbm.gbm_model(best_params)}, test_origins, 0)
    gbm_tune = gbm_tune[gbm_tune["model"] == best_cfg].assign(model=GBM)
    results = pd.concat([results, gbm_tune, gbm_test], ignore_index=True)

    results = add_ensemble(results, [ETS, GBM], ENS)
    results = attach_truth(results, truth_by_territory(settings, t["dim_distributor"]))

    champions = choose_champions(results, settings["model_selection"]["max_abs_bias"])
    champ = champion_rows(results, champions)
    iv = interval_table(champ, tuple(mcfg["interval_quantiles"]))
    champ = apply_intervals(champ, iv)
    test_cov = coverage(champ[champ["split"] == "test"])
    results = pd.concat([results, champ.drop(columns=["lower_80", "upper_80"])], ignore_index=True)

    results.to_parquet(_backtest_dir(settings) / "backtest.parquet", index=False)
    rep = report(results)
    rep["champions"] = champions
    _write_json({k: _records(v) for k, v in rep.items()} | {"interval_coverage_test": round(test_cov, 3)},
                _dir(settings, "artifacts") / "backtest_metrics.json")

    registry = {
        "selected_at": datetime.now().isoformat(timespec="seconds"),
        "gbm_backend": gbm.BACKEND,
        "ets_params": {c: dict(zip(["alpha", "beta", "phi"], p, strict=True)) for c, p in ets_params.items()},
        "gbm_params": best_params,
        "champions": _records(champions),
        "intervals": _records(iv),
        "interval_coverage_test": round(test_cov, 3),
        "test_metrics": _records(rep["overall"].query("split == 'test'")),
    }
    _write_json(registry, _dir(settings, "artifacts") / "model_registry.json")
    _log_mlflow(settings, rep, {GBM: best_params,
                                ETS: {f"{c}_{k}": v for c, p in registry["ets_params"].items() for k, v in p.items()}})

    pd.set_option("display.width", 160)
    print("\nOverall accuracy (actual = cleaned demand):")
    print(rep["overall"].sort_values(["split", "wape_pct"]).to_string(index=False))
    print("\nChampion per category (chosen on tuning origins):")
    print(champions.to_string(index=False))
    print(f"\n80% interval coverage on test origins: {test_cov:.1%}")
    return rep


# ---------------------------------------------------------------------------
# stage: forecast (production run)
# ---------------------------------------------------------------------------
def _snapshot_id(settings: Settings) -> str:
    path = settings.path("staging") / "fact_sales_weekly.parquet"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def stage_forecast(settings: Settings) -> pd.DataFrame:
    art = _dir(settings, "artifacts")
    registry = json.loads((art / "model_registry.json").read_text())
    frames = load_frames(settings)
    t = read_staging(settings, ["dim_product"])
    panel = pd.read_parquet(settings.path("features") / "panel.parquet")

    last_week = panel.loc[panel["demand"].notna(), "week_start"].max()
    origin = last_week + pd.Timedelta(weeks=1)
    iso = origin.isocalendar()
    run_id = f"{iso.year}W{iso.week:02d}-{datetime.now():%Y%m%dT%H%M}"

    ets = DampedHoltETS(panel, t["dim_product"].set_index("sku_id")["category"].to_dict())
    ets.params = {c: (p["alpha"], p["beta"], p["phi"]) for c, p in registry["ets_params"].items()}
    champions = {r["category"]: r["champion"] for r in registry["champions"]}
    needed = set(champions.values())

    parts, importances = [], {}
    for h, f in frames.items():
        test = f[(f["week_start"] == origin + pd.Timedelta(weeks=h - 1)) & f["demand"].isna()]
        if test.empty:
            continue
        train = f[f["demand"].notna()]
        fc = {name: fn(test) for name, fn in BASELINES.items() if name in needed}
        if needed & {ETS, ENS}:
            fc[ETS] = ets.predict(test)
        if needed & {GBM, ENS}:
            model = gbm.GlobalGBM(registry["gbm_params"]).fit(train)
            fc[GBM] = model.predict(test)
            importances[f"h{h}"] = model.feature_importance().head(15).round(1).to_dict()
        if ENS in needed:
            fc[ENS] = (fc[ETS] + fc[GBM]) / 2
        cats = test["category"].astype(str).to_numpy()
        chosen = np.array([champions.get(c, "M1_moving_average_4") for c in cats])
        forecast = np.zeros(len(test))
        for name, values in fc.items():
            forecast = np.where(chosen == name, values, forecast)
        parts.append(pd.DataFrame({
            "run_id": run_id, "forecast_origin": origin, "target_week": test["week_start"].values,
            "horizon": h, "territory_id": test["territory_id"].astype(str).values,
            "sku_id": test["sku_id"].astype(str).values, "category": cats, "state": test["state"].astype(str).values,
            "model_name": chosen, "forecast": np.round(np.clip(forecast, 0, None)),
        }))

    out = pd.concat(parts, ignore_index=True)
    out = apply_intervals(out, pd.DataFrame(registry["intervals"])).rename(columns={"forecast": "forecast_units"})
    out["model_version"] = out["model_name"] + "-" + origin.strftime("%Y.%m.%d")
    out.to_parquet(art / "forecast.parquet", index=False)

    registry.update({"last_run_id": run_id, "forecast_origin": origin.date().isoformat(),
                     "trained_through_week": last_week.date().isoformat(),
                     "data_snapshot_id": _snapshot_id(settings), "feature_importance_gain": importances})
    _write_json(registry, art / "model_registry.json")

    summary = out.groupby(["target_week", "category"])["forecast_units"].sum().unstack().astype(int)
    print(f"Run {run_id}: {len(out):,} forecasts for weeks starting {origin.date()} (+1 to +{out['horizon'].max()})")
    print(summary.to_string())
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["features", "backtest", "forecast", "all"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.stage in ("features", "all"):
        stage_features(settings)
    if args.stage in ("backtest", "all"):
        stage_backtest(settings)
    if args.stage in ("forecast", "all"):
        stage_forecast(settings)


if __name__ == "__main__":
    main()
