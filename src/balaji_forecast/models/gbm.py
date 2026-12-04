"""M3: global gradient-boosted trees, one model per horizon (LightGBM).

* Global: one model learns from all 480 territory x SKU series at once, so
  festival, promotion and regional effects are shared across series.
* Normalised target: the model predicts demand / recent level (mean of the last
  8 known weeks), and all lag and rolling features are divided by the same
  level. A Rs 5 pack selling 5,000 a week and a Rs 50 pack selling 300 then look
  alike to the model ("1.3 x normal in Diwali week"), which is what generalises.
  The forecast is the predicted ratio x the recent level.
* If LightGBM cannot be imported (e.g. OpenMP missing on macOS), scikit-learn's
  HistGradientBoostingRegressor is used instead, with equivalent settings.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from balaji_forecast.features.build_features import feature_columns

SCALE_COL = "roll_mean_8"
SCALED_PREFIXES = ("lag_", "roll_mean", "roll_std")

try:  # pragma: no cover - depends on the machine
    import lightgbm as lgb
    BACKEND = "lightgbm"
except Exception:  # ImportError or a missing OpenMP library (OSError)
    lgb = None
    BACKEND = "sklearn"


def make_regressor(params: dict, seed: int = 42):
    if BACKEND == "lightgbm":
        return lgb.LGBMRegressor(objective="regression", random_state=seed, verbose=-1, n_jobs=-1,
                                 subsample_freq=1, **params)
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(
        loss="squared_error", random_state=seed, categorical_features="from_dtype",
        max_iter=params.get("n_estimators", 400), learning_rate=params.get("learning_rate", 0.05),
        max_leaf_nodes=params.get("num_leaves", 31), min_samples_leaf=params.get("min_child_samples", 50),
        l2_regularization=params.get("reg_lambda", 0.0))


def design_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Model inputs (normalised by the recent level) and the level itself."""
    X = frame[feature_columns(frame)].copy()
    scale = frame[SCALE_COL].clip(lower=1.0).to_numpy(dtype=float)
    for c in X.columns:
        if c.startswith(SCALED_PREFIXES):
            X[c] = X[c].to_numpy(dtype=float) / scale
        elif X[c].dtype == bool:
            X[c] = X[c].astype(int)
    return X, scale


class GlobalGBM:
    def __init__(self, params: dict, seed: int = 42):
        self.params = params
        self.seed = seed
        self.model = None
        self.columns: list[str] = []

    def fit(self, train: pd.DataFrame) -> GlobalGBM:
        train = train[train["demand"].notna() & train[SCALE_COL].notna()]
        X, scale = design_matrix(train)
        y = train["demand"].to_numpy(dtype=float) / scale
        self.columns = list(X.columns)
        self.model = make_regressor(self.params, self.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            self.model.fit(X, y)
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        X, scale = design_matrix(test)
        ratio = self.model.predict(X[self.columns])
        fc = np.clip(ratio, 0, None) * scale
        # rows without a recent level (first weeks of a new series): recent mean or zero
        fallback = test["roll_mean_4"].fillna(0).to_numpy(dtype=float)
        return np.where(test[SCALE_COL].isna().to_numpy(), fallback, fc)

    def contributions(self, test: pd.DataFrame) -> np.ndarray | None:
        """SHAP values per row and feature (ratio scale), from LightGBM's built-in TreeSHAP.

        Returns None with the scikit-learn fallback, which has no built-in SHAP.
        """
        if BACKEND != "lightgbm":
            return None
        X, _ = design_matrix(test)
        contrib = self.model.predict(X[self.columns], pred_contrib=True)
        return np.asarray(contrib)[:, :-1]          # last column is the expected value

    def feature_importance(self) -> pd.Series:
        if BACKEND == "lightgbm":
            imp = self.model.booster_.feature_importance(importance_type="gain")
            return pd.Series(imp, index=self.columns).sort_values(ascending=False)
        return pd.Series(dtype=float)


def gbm_model(params: dict, seed: int = 42):
    """Backtest adapter: train on the rows before the origin, predict the test rows."""
    def run(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        return GlobalGBM(params, seed).fit(train).predict(test)
    return run
