"""Model dedicat pentru Tutun si Bauturi Alcoolice: accize cu defazaj stocuri + inflatie de fundal."""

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


class TobaccoAlcoholModel(BasePanelForecaster):
    """
    Modeleaza componenta Tutun & Alcool la taxe constante (efectul calendarului de accize
    este deja izolat de backtester / adaugat ulterior, cu suport optional pentru profilul 50%/35%/15%),
    captand dinamica de fundal legata de CORE2 ajustat si sezonalitatea anuala.
    """

    def __init__(self, ridge_alpha: float = 8.0):
        self.ridge_alpha = ridge_alpha
        self.name = "EXOG_TOBACCO_MODEL"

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

        if "BNR_CORE2_AJUSTAT_AA" in df_p.columns:
            core_m = pd.to_numeric(df_p["BNR_CORE2_AJUSTAT_AA"], errors="coerce").ffill().fillna(3.0) / 12.0
        else:
            core_m = y.rolling(12, min_periods=1).mean()

        X_df = pd.DataFrame({"ar1": y_sa.shift(1), "core_m_lag1": core_m.shift(1)}, index=idx)
        valid = X_df.notna().all(axis=1) & y_sa.notna()
        X_tr = X_df.loc[valid].to_numpy(dtype=float)
        y_tr = y_sa.loc[valid].to_numpy(dtype=float)

        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha)
        resid = y_tr - (intercept + X_tr @ beta)
        sigma = max(float(np.std(resid, ddof=1)), 0.12)

        y_prev = float(y_sa.iloc[-1])
        c_prev = float(core_m.iloc[-1])
        preds_sa = []
        for _ in range(horizon):
            pred_sa = float(np.clip(intercept + beta[0] * y_prev + beta[1] * c_prev, -3.0, 8.0))
            preds_sa.append(pred_sa)
            y_prev = pred_sa
            c_prev = 0.94 * c_prev + 0.06 * (2.5 / 12.0)

        point = pd.Series(preds_sa, index=fut_idx) + seasonal_series_for_index(fut_idx, seas_eff)
        point.name = self.name
        stds = [sigma * np.sqrt(1.0 + 0.04 * j) for j in range(horizon)]
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))
