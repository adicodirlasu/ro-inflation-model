"""Model dedicat pentru blocul exogen LFO (Legume, Fructe, Oua): termeni Fourier + Paste + EUR/RON."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from inflation_ro.features.pipeline import orthodox_easter_month_indicator
from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import forecast_ar1_driver, ridge_fit, safe_dlog_pct


def _fourier_terms(index: pd.PeriodIndex, k_harmonics: int = 3) -> np.ndarray:
    m = index.month.to_numpy(dtype=float)
    cols = []
    for k in range(1, k_harmonics + 1):
        angle = 2.0 * np.pi * k * m / 12.0
        cols.append(np.sin(angle))
        cols.append(np.cos(angle))
    return np.column_stack(cols)


class LFOModel(BasePanelForecaster):
    """Model trigonometric Fourier (k=3) + Paste Ortodox + ERPT EUR/RON + AR(1) pentru LFO."""

    def __init__(self, k_harmonics: int = 3, ridge_alpha: float = 3.0):
        self.k_harmonics = k_harmonics
        self.ridge_alpha = ridge_alpha
        self.name = "EXOG_LFO_MODEL"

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

        easter_tr = orthodox_easter_month_indicator(idx).to_numpy(dtype=float)[:, None]
        easter_fut = orthodox_easter_month_indicator(fut_idx).to_numpy(dtype=float)[:, None]
        four_tr = _fourier_terms(idx, self.k_harmonics)
        four_fut = _fourier_terms(fut_idx, self.k_harmonics)

        d_eur = (
            safe_dlog_pct(df_p["EURRON"]).fillna(0.0)
            if "EURRON" in df_p.columns
            else pd.Series(0.0, index=idx)
        )
        ov_eur = (
            safe_dlog_pct(pd.concat([df_p["EURRON"].iloc[-2:], future_exog["EURRON"]])).reindex(fut_idx)
            if (future_exog is not None and "EURRON" in future_exog.columns and "EURRON" in df_p.columns)
            else None
        )
        fut_eur = forecast_ar1_driver(d_eur, fut_idx, ov_eur)

        y_lag1 = y.shift(1).fillna(float(y.mean())).to_numpy(dtype=float)[:, None]
        eur_lag1 = d_eur.shift(1).fillna(0.0).to_numpy(dtype=float)[:, None]
        X_tr = np.hstack([four_tr, easter_tr, eur_lag1, y_lag1])
        y_tr = y.to_numpy(dtype=float)

        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha)
        resid = y_tr - (intercept + X_tr @ beta)
        sigma = max(float(np.std(resid, ddof=1)), 0.5)

        preds = []
        y_prev = float(y.iloc[-1])
        eur_prev = float(d_eur.iloc[-1])
        for h_i in range(horizon):
            x_row = np.concatenate([four_fut[h_i], easter_fut[h_i], [eur_prev, y_prev]])
            pred = float(np.clip(intercept + np.dot(beta, x_row), -15.0, 20.0))
            preds.append(pred)
            y_prev = pred
            eur_prev = float(fut_eur.iloc[h_i])

        stds = [sigma * np.sqrt(1.0 + 0.05 * j) for j in range(horizon)]
        return ForecastResult(
            model_name=self.name,
            point=pd.Series(preds, index=fut_idx, name=self.name),
            std=pd.Series(stds, index=fut_idx),
        )
