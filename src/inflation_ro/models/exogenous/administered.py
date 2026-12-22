"""Model dedicat pentru Preturi Administrate: regula de indexare cu inflatia realizata + sezonalitate."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    ridge_fit,
    seasonal_series_for_index,
)


class AdministeredModel(BasePanelForecaster):
    """Modeleaza preturile administrate prin indexare cu IPC_YoY din anul anterior + AR(1)."""

    def __init__(self, ridge_alpha: float = 8.0):
        self.ridge_alpha = ridge_alpha
        self.name = "EXOG_ADMIN_MODEL"

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 36:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")
        df_p = panel_train.reindex(idx)

        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)

        if "RO_CPI_YOY" in df_p.columns:
            ipc_yoy_m = pd.to_numeric(df_p["RO_CPI_YOY"], errors="coerce").ffill().fillna(3.0) / 12.0
        else:
            ipc_yoy_m = y.rolling(12, min_periods=1).mean()

        is_adj_month_tr = idx.month.isin([1, 4]).astype(float)
        is_adj_month_fut = fut_idx.month.isin([1, 4]).astype(float)

        X_df = pd.DataFrame(
            {
                "ar1": y_sa.shift(1),
                "indexation_lag12": (ipc_yoy_m.shift(12) * is_adj_month_tr),
                "ipc_trend_lag1": ipc_yoy_m.shift(1),
            },
            index=idx,
        )
        valid = X_df.notna().all(axis=1) & y_sa.notna()
        X_tr = X_df.loc[valid].to_numpy(dtype=float)
        y_tr = y_sa.loc[valid].to_numpy(dtype=float)

        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha)
        resid = y_tr - (intercept + X_tr @ beta)
        sigma = max(float(np.std(resid, ddof=1)), 0.15)

        y_prev = float(y_sa.iloc[-1])
        ipc_hist = list(ipc_yoy_m.iloc[-12:].to_numpy(dtype=float))
        last_ipc_m = float(ipc_hist[-1])
        preds_sa = []

        for h_i in range(horizon):
            lag12_val = ipc_hist[-12] if len(ipc_hist) >= 12 else last_ipc_m
            x_vec = np.array([y_prev, lag12_val * float(is_adj_month_fut[h_i]), ipc_hist[-1]], dtype=float)
            pred_sa = float(np.clip(intercept + np.dot(beta, x_vec), -5.0, 10.0))
            preds_sa.append(pred_sa)
            y_prev = pred_sa
            # Amortizam proxy-ul IPC catre medie pe parcursul prognozei
            last_ipc_m = 0.92 * last_ipc_m + 0.08 * (2.5 / 12.0)
            ipc_hist.append(last_ipc_m)

        point = pd.Series(preds_sa, index=fut_idx) + seasonal_series_for_index(fut_idx, seas_eff)
        point.name = self.name
        stds = [sigma * np.sqrt(1.0 + 0.06 * j) for j in range(horizon)]
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))
