"""Modele ML liniare regularizate pentru prognoza directa multi-step: Ridge, Adaptive LASSO si Elastic Net."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV, LassoCV, Ridge, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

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
    reconstruct_monthly_from_anchors,
)


class _BaseDirectLinearMLForecaster(BasePanelForecaster):
    """Clasa de baza pentru modele liniare penalizate direct multi-step cu standardizare strict in-window."""

    method: str = "elastic_net"

    def __init__(self, method: str = "elastic_net", name: str = "ML_ELASTIC_NET", gamma: float = 1.0):
        self.method = method
        self.name = name
        self.gamma = gamma

    def _fit_and_predict_anchor(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        x_orig: np.ndarray,
    ) -> tuple[float, float]:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_tr)
        xs_orig = scaler.transform(x_orig[None, :])

        n_obs = len(y_tr)
        n_splits = max(2, min(4, n_obs // 20))
        tscv = TimeSeriesSplit(n_splits=n_splits)

        if self.method == "ridge":
            model = RidgeCV(alphas=np.logspace(-1, 3, 25))
            model.fit(Xs, y_tr)
            pred_tr = model.predict(Xs)
            pred_orig = float(model.predict(xs_orig)[0])
        elif self.method == "adaptive_lasso":
            # Pasul 1: Ridge initial pentru ponderile adaptive (Zou, 2006)
            ridge_init = Ridge(alpha=15.0)
            ridge_init.fit(Xs, y_tr)
            weights = np.power(np.maximum(np.abs(ridge_init.coef_), 1e-3), self.gamma)
            weights = weights / np.maximum(np.mean(weights), 1e-6)
            Xw = Xs * weights[None, :]
            xw_orig = xs_orig * weights[None, :]
            alpha_grid = np.logspace(-2.0, 0.5, 15)
            lasso = LassoCV(cv=tscv, max_iter=2000, tol=2e-3, alphas=alpha_grid, random_state=42)
            lasso.fit(Xw, y_tr)
            pred_tr = lasso.predict(Xw)
            pred_orig = float(lasso.predict(xw_orig)[0])
        else:
            alpha_grid = np.logspace(-2.0, 0.5, 15)
            enet = ElasticNetCV(
                l1_ratio=[0.2, 0.5, 0.8],
                cv=tscv,
                max_iter=2000,
                tol=2e-3,
                alphas=alpha_grid,
                random_state=42,
            )
            enet.fit(Xs, y_tr)
            pred_tr = enet.predict(Xs)
            pred_orig = float(enet.predict(xs_orig)[0])

        resid_std = float(np.std(y_tr - pred_tr, ddof=1)) if n_obs > 4 else 0.25
        return pred_orig, max(resid_std, 0.10)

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
            pred_h, r_std = self._fit_and_predict_anchor(X_tr, y_tr, x_orig)
            anchor_preds[h] = float(np.clip(pred_h, -10.0, 15.0))
            anchor_stds[h] = float(r_std * np.sqrt(min(h, 6)))

        preds_sa = reconstruct_monthly_from_anchors(anchor_preds, horizon, fallback_mean)

        # Interpolam incertitudinea lunara pe orizontul 1..horizon
        if anchor_stds:
            hs_s = np.asarray(sorted(anchor_stds.keys()), dtype=float)
            vs_s = np.asarray([anchor_stds[int(h)] for h in hs_s], dtype=float)
            std_path = np.interp(np.arange(1, horizon + 1, dtype=float), hs_s, vs_s)
        else:
            std_path = np.full(horizon, 0.35, dtype=float)
        std_path = np.maximum(std_path, 0.12)

        point = pd.Series(preds_sa, index=fut_idx, name=self.name) + seasonal_series_for_index(fut_idx, seas_eff)
        std_s = pd.Series(std_path, index=fut_idx)
        return ForecastResult(model_name=self.name, point=point, std=std_s)


class RidgeMLForecaster(_BaseDirectLinearMLForecaster):
    """Regresie Ridge directa cu CV pe orizonturile ancora."""

    def __init__(self):
        super().__init__(method="ridge", name="ML_RIDGE")


class AdaptiveLassoForecaster(_BaseDirectLinearMLForecaster):
    """Adaptive LASSO in 2 etape (Zou, 2006) cu CV temporala."""

    def __init__(self, gamma: float = 1.0):
        super().__init__(method="adaptive_lasso", name="ML_ADAPTIVE_LASSO", gamma=gamma)


class ElasticNetForecaster(_BaseDirectLinearMLForecaster):
    """Elastic Net direct multi-step (L1 + L2) cu TimeSeriesSplit CV."""

    def __init__(self):
        super().__init__(method="elastic_net", name="ML_ELASTIC_NET")
