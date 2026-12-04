"""Ensemble, champion selection (BR-10) and prediction intervals.

Champion rule (BR-10), applied per category on the *tuning* origins only:
  the model with the lowest WAPE whose absolute bias is <= 5% and that beats
  the best baseline. Otherwise the best baseline is used.
The test origins are never used for any choice, so the test score is honest.

Intervals: the 10th and 90th percentiles of actual / forecast on the tuning
origins, per category and horizon, are applied to new forecasts:
  lower_80 = forecast x q10,  upper_80 = forecast x q90.
Coverage (share of test actuals inside the interval) should be close to 80%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from balaji_forecast.models.metrics import bias, wape

BASELINE_PREFIXES = ("M0_", "M1_")
ROW_KEYS = ["split", "origin", "horizon", "territory_id", "sku_id"]


def add_ensemble(results: pd.DataFrame, members: list[str], name: str) -> pd.DataFrame:
    """Average of member forecasts, row by row."""
    m = results[results["model"].isin(members)]
    if m["model"].nunique() < len(members):
        return results
    ens = m.groupby(ROW_KEYS, as_index=False).agg(
        {c: "first" for c in m.columns if c not in ROW_KEYS + ["forecast", "model"]} | {"forecast": "mean"})
    ens["model"] = name
    return pd.concat([results, ens[results.columns]], ignore_index=True)


def choose_champions(results: pd.DataFrame, max_abs_bias: float) -> pd.DataFrame:
    tune = results[results["split"] == "tune"]
    rows = []
    for cat, g in tune.groupby("category"):
        scores = (g.groupby("model")[["actual", "forecast"]]
                  .apply(lambda d: pd.Series({"wape": wape(d["actual"], d["forecast"]),
                                              "bias": bias(d["actual"], d["forecast"])}))
                  .sort_values("wape"))
        base = scores[scores.index.str.startswith(BASELINE_PREFIXES)]
        best_base = base.index[0]
        ok = scores[(scores["bias"].abs() <= max_abs_bias) & (scores["wape"] < base["wape"].min())]
        champ = ok.index[0] if len(ok) else best_base
        rows.append({"category": cat, "champion": champ,
                     "tune_wape_pct": round(100 * scores.loc[champ, "wape"], 2),
                     "tune_bias_pct": round(100 * scores.loc[champ, "bias"], 2),
                     "best_baseline": best_base,
                     "baseline_tune_wape_pct": round(100 * scores.loc[best_base, "wape"], 2)})
    return pd.DataFrame(rows)


def champion_rows(results: pd.DataFrame, champions: pd.DataFrame, name: str = "Champion") -> pd.DataFrame:
    pick = results.merge(champions[["category", "champion"]], on="category")
    out = pick[pick["model"] == pick["champion"]].drop(columns="champion").copy()
    out["model"] = name
    return out


def interval_table(champ: pd.DataFrame, quantiles: tuple[float, float] = (0.1, 0.9)) -> pd.DataFrame:
    tune = champ[(champ["split"] == "tune") & (champ["forecast"] > 0)]
    ratio = tune["actual"] / tune["forecast"]
    q = (ratio.groupby([tune["category"], tune["horizon"]])
         .quantile(list(quantiles)).unstack())
    q.columns = ["q_low", "q_high"]
    return q.reset_index()


def apply_intervals(df: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(table, on=["category", "horizon"], how="left")
    out["q_low"] = out["q_low"].fillna(0.8)
    out["q_high"] = out["q_high"].fillna(1.2)
    out["lower_80"] = np.round(out["forecast"] * out["q_low"])
    out["upper_80"] = np.round(out["forecast"] * out["q_high"])
    return out.drop(columns=["q_low", "q_high"])


def coverage(df: pd.DataFrame) -> float:
    inside = (df["actual"] >= df["lower_80"]) & (df["actual"] <= df["upper_80"])
    return float(inside.mean())
