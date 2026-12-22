"""Modele bazate pe arbori constransi: Random Forest (Medeiros) si GBDT monotonic (LightGBM / HistGBM)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    seasonal_series_for_index,
)
from inflation_ro.models.ml._features import (
    ANCHOR_HORIZONS,
    apply_forward_to_origin_row,
    build_direct_cumulative_target,
    build_ml_feature_matrix,
    make_gbdt_regressor,
    reconstruct_monthly_from_anchors,
)


class RandomForestForecaster(BasePanelForecaster):
    """
    Random Forest regularizat (Medeiros et al., 2021) cu arbori putin adanci (`max_depth=4`,
    `min_samples_leaf=12`) pe rata lunara curatata de taxe si de-sezonata.
    """

    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 4,
        min_samples_leaf: int = 12,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.name = "ML_RF"

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 48:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")
        df_p = panel_train.reindex(idx)

        X_df, _mono = build_ml_feature_matrix(panel_train, y_sa)
        col_names = list(X_df.columns)
        X_all = X_df.to_numpy(dtype=float)
        x_orig_base = X_all[-1].copy()
        fallback_mean = float(y_sa.iloc[-12:].mean())

        anchors: Sequence[int] = [h for h in ANCHOR_HORIZONS if h <= horizon]
        if not anchors:
            anchors = [horizon]
        elif horizon > anchors[-1]:
            anchors = list(anchors) + [horizon]

        anchor_preds: Dict[int, float] = {}
        anchor_stds: Dict[int, float] = {}

        for h in anchors:
            y_cum = build_direct_cumulative_target(y_sa, h)
            valid = y_cum.notna().to_numpy()
            if valid.sum() < 30:
                continue
            X_tr = X_all[valid]
            y_tr = y_cum.to_numpy(dtype=float)[valid]
            x_orig = apply_forward_to_origin_row(x_orig_base, col_names, df_p, future_exog, h)

            rf = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=0.6,
                random_state=self.seed,
                n_jobs=1,
            )
            rf.fit(X_tr, y_tr)
            tree_preds = np.asarray([est.predict(x_orig[None, :])[0] for est in rf.estimators_], dtype=float)
            pred_h = float(np.mean(tree_preds))
            disp_std = float(np.std(tree_preds, ddof=1)) if len(tree_preds) > 1 else 0.1
            resid_std = float(np.std(y_tr - rf.predict(X_tr), ddof=1))

            anchor_preds[h] = float(np.clip(pred_h, -10.0, 15.0))
            anchor_stds[h] = float(np.hypot(resid_std * np.sqrt(min(h, 6)), disp_std))

        preds_sa = reconstruct_monthly_from_anchors(anchor_preds, horizon, fallback_mean)
        if anchor_stds:
            hs_s = np.asarray(sorted(anchor_stds.keys()), dtype=float)
            vs_s = np.asarray([anchor_stds[int(h)] for h in hs_s], dtype=float)
            std_path = np.interp(np.arange(1, horizon + 1, dtype=float), hs_s, vs_s)
        else:
            std_path = np.full(horizon, 0.4, dtype=float)
        std_path = np.maximum(std_path, 0.12)

        point = pd.Series(preds_sa, index=fut_idx, name=self.name) + seasonal_series_for_index(fut_idx, seas_eff)
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(std_path, index=fut_idx))


class ConstrainedLightGBMForecaster(BasePanelForecaster):
    """
    Gradient Boosted Trees puternic regularizat (`max_depth=3`, `min_child_samples=15`, `reg_lambda=5`)
    cu constrangeri economice de monotonie (`+1` pe Brent, EUR/RON, salarii, PPI, TVA, anticipatii CFA).
    Foloseste LightGBM Huber loss sau fallback automat pe HistGradientBoostingRegressor monotonic.
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_child_samples: int = 15,
        learning_rate: float = 0.04,
        n_estimators: int = 50,
        reg_lambda: float = 5.0,
        seed: int = 42,
    ):
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.reg_lambda = reg_lambda
        self.seed = seed
        self.name = "ML_LGBM_MONO"

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 48:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")
        df_p = panel_train.reindex(idx)

        X_df, mono_vec = build_ml_feature_matrix(panel_train, y_sa)
        col_names = list(X_df.columns)
        X_all = X_df.to_numpy(dtype=float)
        x_orig_base = X_all[-1].copy()
        fallback_mean = float(y_sa.iloc[-12:].mean())

        anchors: Sequence[int] = [h for h in ANCHOR_HORIZONS if h <= horizon]
        if not anchors:
            anchors = [horizon]
        elif horizon > anchors[-1]:
            anchors = list(anchors) + [horizon]

        anchor_preds: Dict[int, float] = {}
        anchor_stds: Dict[int, float] = {}

        for h in anchors:
            y_cum = build_direct_cumulative_target(y_sa, h)
            valid = y_cum.notna().to_numpy()
            if valid.sum() < 30:
                continue
            X_tr = X_all[valid]
            y_tr = y_cum.to_numpy(dtype=float)[valid]
            x_orig = apply_forward_to_origin_row(x_orig_base, col_names, df_p, future_exog, h)

            gbdt = make_gbdt_regressor(
                monotone_constraints=mono_vec,
                objective="huber",
                max_depth=self.max_depth,
                min_child_samples=self.min_child_samples,
                learning_rate=self.learning_rate,
                n_estimators=self.n_estimators,
                reg_lambda=self.reg_lambda,
                random_state=self.seed,
            )
            gbdt.fit(X_tr, y_tr)
            pred_h = float(gbdt.predict(x_orig[None, :])[0])
            resid_std = float(np.std(y_tr - gbdt.predict(X_tr), ddof=1))

            anchor_preds[h] = float(np.clip(pred_h, -10.0, 15.0))
            anchor_stds[h] = float(resid_std * np.sqrt(min(h, 6)))

        preds_sa = reconstruct_monthly_from_anchors(anchor_preds, horizon, fallback_mean)
        if anchor_stds:
            hs_s = np.asarray(sorted(anchor_stds.keys()), dtype=float)
            vs_s = np.asarray([anchor_stds[int(h)] for h in hs_s], dtype=float)
            std_path = np.interp(np.arange(1, horizon + 1, dtype=float), hs_s, vs_s)
        else:
            std_path = np.full(horizon, 0.35, dtype=float)
        std_path = np.maximum(std_path, 0.12)

        point = pd.Series(preds_sa, index=fut_idx, name=self.name) + seasonal_series_for_index(fut_idx, seas_eff)
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(std_path, index=fut_idx))
