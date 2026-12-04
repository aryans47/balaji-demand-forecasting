"""Shared read layer for the API and the web app.

Both FastAPI and Streamlit call this module, so they always show the same
numbers, and the app works even if the API service is asleep. Everything is
loaded once from the read-only `artifacts/` folder produced by the pipeline;
nothing is written at runtime (Render's free tier loses local files on restart).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from balaji_forecast.replenishment.policy import recommend

ALERT_ORDER = ["Will stock out", "At risk", "Excess", "OK"]
ACCURACY_GROUPS = {"overall": "overall", "horizon": "by_horizon", "category": "by_category",
                   "state": "by_state", "festival": "festival_vs_normal"}


class NotFound(KeyError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def records(df: pd.DataFrame) -> list[dict]:
    """JSON-safe records (ISO dates, no numpy types, NaN -> null)."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


@dataclass
class ServingData:
    forecast: pd.DataFrame
    replenishment: pd.DataFrame
    history: pd.DataFrame
    backtest: pd.DataFrame
    metrics: dict
    registry: dict
    simulation: dict
    meta: dict
    replenishment_cfg: dict

    # -- loading ---------------------------------------------------------------
    @classmethod
    def from_dir(cls, artifacts: Path | str, replenishment_cfg: dict) -> ServingData:
        a = Path(artifacts)
        read_json = lambda name: json.loads((a / name).read_text()) if (a / name).exists() else {}  # noqa: E731
        return cls(
            forecast=pd.read_parquet(a / "forecast.parquet"),
            replenishment=pd.read_parquet(a / "replenishment.parquet"),
            history=pd.read_parquet(a / "history.parquet"),
            backtest=pd.read_parquet(a / "backtest_test.parquet"),
            metrics=read_json("backtest_metrics.json"),
            registry=read_json("model_registry.json"),
            simulation=read_json("policy_simulation.json"),
            meta=read_json("meta.json"),
            replenishment_cfg=replenishment_cfg,
        )

    # -- lookups ---------------------------------------------------------------
    def _check(self, sku_id: str | None = None, territory_id: str | None = None,
               distributor_id: str | None = None) -> None:
        if sku_id is not None and sku_id not in {p["sku_id"] for p in self.meta["products"]}:
            raise NotFound("unknown_sku", f"Unknown sku_id '{sku_id}'")
        if territory_id is not None and territory_id not in {t["territory_id"] for t in self.meta["territories"]}:
            raise NotFound("unknown_territory", f"Unknown territory_id '{territory_id}'")
        if distributor_id is not None and distributor_id not in {
                d["distributor_id"] for d in self.meta["distributors"]}:
            raise NotFound("unknown_distributor", f"Unknown distributor_id '{distributor_id}'")

    def run_info(self) -> dict:
        r = self.registry
        return {"run_id": r.get("last_run_id"), "forecast_origin": r.get("forecast_origin"),
                "trained_through_week": r.get("trained_through_week"), "gbm_backend": r.get("gbm_backend"),
                "data_snapshot_id": r.get("data_snapshot_id"),
                "service_level": self.simulation.get("chosen_service_level")}

    def history_rows(self, sku_id: str, territory_id: str, weeks: int = 52) -> pd.DataFrame:
        self._check(sku_id, territory_id)
        h = self.history[(self.history["sku_id"] == sku_id) & (self.history["territory_id"] == territory_id)]
        return h.sort_values("week_start").tail(weeks)

    def forecast_rows(self, sku_id: str, territory_id: str) -> pd.DataFrame:
        self._check(sku_id, territory_id)
        f = self.forecast[(self.forecast["sku_id"] == sku_id) & (self.forecast["territory_id"] == territory_id)]
        if f.empty:
            raise NotFound("no_forecast", f"No forecast for {sku_id} in {territory_id} (discontinued?)")
        return f.sort_values("horizon")

    def forecast_payload(self, sku_id: str, territory_id: str) -> dict:
        f = self.forecast_rows(sku_id, territory_id)
        rows = []
        for r in f.itertuples():
            rows.append({
                "target_week": pd.Timestamp(r.target_week).date().isoformat(), "horizon": int(r.horizon),
                "forecast_units": float(r.forecast_units), "lower_80": float(r.lower_80),
                "upper_80": float(r.upper_80), "model_name": r.model_name,
                "review_flag": bool(r.review_flag), "review_reasons": r.review_reasons,
                "top_drivers": json.loads(r.top_drivers) if isinstance(r.top_drivers, str) else [],
            })
        return {"run_id": f["run_id"].iloc[0], "model_version": f["model_version"].iloc[0],
                "sku_id": sku_id, "territory_id": territory_id, "forecasts": rows}

    def replenishment_rows(self, distributor_id: str, sku_id: str | None = None) -> pd.DataFrame:
        self._check(sku_id=sku_id, distributor_id=distributor_id)
        r = self.replenishment[self.replenishment["distributor_id"] == distributor_id]
        if sku_id:
            r = r[r["sku_id"] == sku_id]
        if r.empty:
            raise NotFound("no_recommendation", f"No recommendation for {distributor_id} {sku_id or ''}".strip())
        return r

    def alerts(self, state: str | None = None, status: list[str] | None = None,
               limit: int = 100, offset: int = 0) -> tuple[int, pd.DataFrame]:
        r = self.replenishment
        status = status or ["Will stock out", "At risk", "Excess"]
        r = r[r["alert_status"].isin(status)]
        if state:
            r = r[r["state"] == state]
        r = r.assign(_rank=r["alert_status"].map({s: i for i, s in enumerate(ALERT_ORDER)}))
        r = r.sort_values(["_rank", "projected_stock_at_arrival"]).drop(columns="_rank")
        return len(r), r.iloc[offset: offset + limit]

    def accuracy(self, group_by: str = "overall", model: str | None = None, split: str = "test") -> list[dict]:
        key = ACCURACY_GROUPS[group_by]
        rows = [r for r in self.metrics.get(key, []) if r.get("split") == split]
        if model:
            rows = [r for r in rows if r.get("model") == model]
        return rows

    def simulate_order(self, distributor_id: str, sku_id: str, on_hand: float, in_transit: float) -> dict:
        """What-if: recommended order for a stock position (BR-11 to BR-17); saves nothing."""
        row = self.replenishment_rows(distributor_id, sku_id).iloc[0]
        f = self.forecast_rows(sku_id, row["territory_id"])
        weekly = (f.sort_values("horizon")["forecast_units"].to_numpy(float) * row["share"])[None, :]
        cfg = self.replenishment_cfg
        product = next(p for p in self.meta["products"] if p["sku_id"] == sku_id)
        rec = recommend(weekly, row["sigma_weekly"], row["lead_time_days"], on_hand, in_transit,
                        row["case_size"], product["shelf_life_days"],
                        service_level=float(row.get("service_level", cfg["service_level"])),
                        review_period_weeks=cfg["review_period_weeks"],
                        shelf_cover_cap=cfg["shelf_life_cover_cap"], expiry_days=cfg["expiry_alert_days"])
        out = records(rec.round(2))[0]
        out.update({"distributor_id": distributor_id, "sku_id": sku_id, "on_hand": on_hand,
                    "in_transit": in_transit, "weekly_forecast": np.round(weekly[0], 1).tolist()})
        return out
