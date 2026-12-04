"""Weekly pipeline stages after loading.

  python -m balaji_forecast.pipeline features   # clean demand, build panel and features
  python -m balaji_forecast.pipeline backtest   # tune + backtest all models, pick champions
  python -m balaji_forecast.pipeline forecast   # train on all history, forecast the next 4 weeks
  python -m balaji_forecast.pipeline replenish  # distributor orders, alerts, policy simulation
  python -m balaji_forecast.pipeline powerbi    # Excel workbook for Power BI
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
from balaji_forecast.explain.drivers import top_drivers
from balaji_forecast.export.powerbi import export_workbook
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
from balaji_forecast.replenishment.policy import (
    build_replenishment,
    distributor_error_sigma,
    distributor_shares,
)
from balaji_forecast.replenishment.simulate import simulate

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


def add_review_flags(fc: pd.DataFrame) -> pd.DataFrame:
    """Human-review triggers from the Phase 3 design (planner checks these forecasts first)."""
    reasons = pd.DataFrame({
        "change_vs_recent_over_30pct": (fc["forecast_units"] - fc["recent_4wk_avg"]).abs()
        > 0.3 * fc["recent_4wk_avg"].clip(lower=1),
        "short_history": fc["weeks_of_history"] < 12,
        "wide_interval": (fc["upper_80"] - fc["lower_80"]) > fc["forecast_units"],
        "festival_window": fc["festival_window"],
    })
    fc = fc.copy()
    fc["review_flag"] = reasons.any(axis=1)
    fc["review_reasons"] = reasons.apply(lambda r: ", ".join(r.index[r.values]), axis=1)
    return fc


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
        drivers = np.array(["[]"] * len(test), dtype=object)
        if needed & {ETS, ENS}:
            fc[ETS] = ets.predict(test)
        if needed & {GBM, ENS}:
            model = gbm.GlobalGBM(registry["gbm_params"]).fit(train)
            fc[GBM] = model.predict(test)
            importances[f"h{h}"] = model.feature_importance().head(15).round(1).to_dict()
            contrib = model.contributions(test)
            if contrib is not None:
                drivers = np.array(top_drivers(contrib, model.columns), dtype=object)
        if ENS in needed:
            fc[ENS] = (fc[ETS] + fc[GBM]) / 2
        cats = test["category"].astype(str).to_numpy()
        chosen = np.array([champions.get(c, "M1_moving_average_4") for c in cats])
        forecast = np.zeros(len(test))
        for name, values in fc.items():
            forecast = np.where(chosen == name, values, forecast)
        drivers = np.where(np.isin(chosen, [GBM, ENS]), drivers, "[]")
        parts.append(pd.DataFrame({
            "run_id": run_id, "forecast_origin": origin, "target_week": test["week_start"].values,
            "horizon": h, "territory_id": test["territory_id"].astype(str).values,
            "sku_id": test["sku_id"].astype(str).values, "category": cats, "state": test["state"].astype(str).values,
            "model_name": chosen, "forecast": np.round(np.clip(forecast, 0, None)),
            "recent_4wk_avg": test["roll_mean_4"].to_numpy(float).round(1),
            "festival_window": test["festival_window"].to_numpy(bool),
            "weeks_of_history": test["weeks_since_launch"].to_numpy(int) - (h - 1),
            "top_drivers": drivers,
        }))

    out = pd.concat(parts, ignore_index=True)
    out = apply_intervals(out, pd.DataFrame(registry["intervals"])).rename(columns={"forecast": "forecast_units"})
    out["model_version"] = out["model_name"] + "-" + origin.strftime("%Y.%m.%d")
    out = add_review_flags(out)
    out.to_parquet(art / "forecast.parquet", index=False)

    registry.update({"last_run_id": run_id, "forecast_origin": origin.date().isoformat(),
                     "trained_through_week": last_week.date().isoformat(),
                     "data_snapshot_id": _snapshot_id(settings), "feature_importance_gain": importances})
    _write_json(registry, art / "model_registry.json")

    summary = out.groupby(["target_week", "category"])["forecast_units"].sum().unstack().astype(int)
    print(f"Run {run_id}: {len(out):,} forecasts for weeks starting {origin.date()} (+1 to +{out['horizon'].max()})")
    print(summary.to_string())
    return out


# ---------------------------------------------------------------------------
# stage: replenishment + policy simulation
# ---------------------------------------------------------------------------
def stage_replenish(settings: Settings) -> pd.DataFrame:
    art = _dir(settings, "artifacts")
    cfg = settings["replenishment"]
    t = read_staging(settings, ["dim_product", "dim_territory", "dim_distributor",
                                "fact_inventory_weekly", "fact_sales_weekly"])
    dist_demand = pd.read_parquet(settings.path("features") / "distributor_demand.parquet")
    forecast = pd.read_parquet(art / "forecast.parquet")
    backtest = pd.read_parquet(_backtest_dir(settings) / "backtest.parquet")
    champ = backtest[backtest["model"] == "Champion"]
    share_weeks = settings["forecast"]["distributor_share_weeks"]

    # 1) Choose the service-level setting by simulating the TUNING period: the setting with the
    #    fewest stock-out weeks that keeps inventory within +10% of the as-is rule (the Phase 1
    #    inventory budget). The normal safety-stock formula understates real tail risk (errors are
    #    measured on cleaned demand, which smooths the biggest spikes), so the setting is calibrated
    #    by simulation rather than taken at face value.
    sim_args = dict(asis_cover=settings["generator"]["asis_order_cover_weeks"])
    levels = cfg.get("service_level_grid", [cfg["service_level"]])
    tables = {}
    for split in ["tune", "test"]:
        part = champ[champ["split"] == split]
        start = pd.Timestamp(part["week_start"].min())
        shares_at = distributor_shares(dist_demand, share_weeks, as_of=start - pd.Timedelta(weeks=1))
        sigma_src = champ[champ["split"] == "tune"]          # errors known before the test period
        sigma = distributor_error_sigma(sigma_src, dist_demand, shares_at)
        tables[split] = simulate(read_truth(settings), t["fact_sales_weekly"], part, shares_at, sigma,
                                 t["dim_product"], t["dim_territory"], t["dim_distributor"], cfg,
                                 service_levels=levels, **sim_args)
    tune_runs = [v for k, v in tables["tune"].items() if k.startswith("forecast_driven")]
    within = [v for v in tune_runs if v["inventory_change_pct"] <= 10] or tune_runs
    chosen = min(within, key=lambda v: v["stockout_week_pct"])["service_level"]
    chosen_key = f"forecast_driven_{chosen:.3f}"
    sim = {"chosen_service_level": chosen,
           "chosen_on": "tuning period: fewest stock-out weeks with inventory <= +10% vs as-is",
           "test_result": tables["test"]["as_is"] | {"policy": "as_is"},
           "test_result_forecast_driven": tables["test"][chosen_key],
           "tune": tables["tune"], "test": tables["test"]}
    _write_json(sim, art / "policy_simulation.json")

    # 2) Live recommendations with the chosen setting
    shares_now = distributor_shares(dist_demand, share_weeks)
    live_cfg = cfg | {"service_level": chosen}
    rec = build_replenishment(forecast, shares_now, distributor_error_sigma(champ, dist_demand, shares_now),
                              t["fact_inventory_weekly"], t["dim_product"], t["dim_territory"], live_cfg)
    rec.insert(0, "run_id", forecast["run_id"].iloc[0])
    rec["service_level"] = chosen
    rec.to_parquet(art / "replenishment.parquet", index=False)

    cols = ["service_level", "stockout_week_pct", "lost_sales_pct", "avg_inventory_weeks_of_demand",
            "stockout_weeks_change_pct", "inventory_change_pct", "meets_phase1_target"]
    for split in ["tune", "test"]:
        p = tables[split]["period"]
        print(f"\nPolicy simulation, {split} period {p['from']} to {p['to']} (true demand):")
        tab = pd.DataFrame({k: v for k, v in tables[split].items() if k != "period"}).T
        print(tab.reindex(columns=cols).to_string())
    print(f"\nService level chosen on the tuning period: {chosen}")
    a, f = tables["test"]["as_is"], tables["test"][chosen_key]
    print(f"Test period at {chosen}: stock-out weeks {a['stockout_week_pct']}% -> {f['stockout_week_pct']}% "
          f"({f['stockout_weeks_change_pct']:+}%), inventory {f['inventory_change_pct']:+}%")
    print(f"\nRecommendations for {len(rec):,} distributor x SKU pairs, stock as of {rec['stock_week'].iloc[0]:%Y-%m-%d}")
    print(rec["alert_status"].value_counts().to_string())
    print(f"Total recommended order: {rec['recommended_order_units'].sum():,} packs")
    write_serving_artifacts(settings, backtest)
    return rec


def write_serving_artifacts(settings: Settings, backtest: pd.DataFrame) -> None:
    """Small read-only files the API and web app need besides forecasts and orders."""
    art = _dir(settings, "artifacts")
    t = read_staging(settings, ["dim_product", "dim_territory", "dim_distributor"])
    panel = pd.read_parquet(settings.path("features") / "panel.parquet").dropna(subset=["demand"])
    last = panel["week_start"].max()
    hist = panel[panel["week_start"] > last - pd.Timedelta(weeks=78)]
    hist[["territory_id", "sku_id", "week_start", "units_sold", "demand", "promotion_flag"]].to_parquet(
        art / "history.parquet", index=False)
    bt = backtest[backtest["model"].isin(["Champion", "M1_moving_average_4"]) & (backtest["split"] == "test")]
    bt[["model", "origin", "horizon", "week_start", "territory_id", "sku_id", "category", "actual",
        "forecast"]].to_parquet(art / "backtest_test.parquet", index=False)
    meta = {
        "products": _records(t["dim_product"][["sku_id", "sku_name", "category", "flavour", "pack_size_g",
                                               "mrp_inr", "case_size", "shelf_life_days"]]),
        "territories": _records(t["dim_territory"]),
        "distributors": _records(t["dim_distributor"][["distributor_id", "distributor_name", "territory_id",
                                                       "tier"]]),
        "history_through": str(last.date()),
    }
    _write_json(meta, art / "meta.json")


def stage_powerbi(settings: Settings):
    print("Building Power BI workbook (about a minute)...")
    path = export_workbook(settings)
    print(f"Wrote {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["features", "backtest", "forecast", "replenish", "powerbi", "all"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    settings = load_settings(args.config)
    if args.stage in ("features", "all"):
        stage_features(settings)
    if args.stage in ("backtest", "all"):
        stage_backtest(settings)
    if args.stage in ("forecast", "all"):
        stage_forecast(settings)
    if args.stage in ("replenish", "all"):
        stage_replenish(settings)
    if args.stage in ("powerbi", "all"):
        stage_powerbi(settings)


if __name__ == "__main__":
    main()
