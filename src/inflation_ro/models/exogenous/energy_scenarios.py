"""Model hibrid de piata + reglementare pentru Produse Energetice (excluzand regimul plafonat 2022-2025)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    forecast_ar1_driver,
    ridge_fit,
    safe_dlog_pct,
    seasonal_series_for_index,
)


class EnergyScenarioModel(BasePanelForecaster):
    """
    Estimeaza transmisia din preturile angro TTF & EEX asupra componentei energetice
    excluzand perioada plafonata (2022-04 .. 2025-06) si pondereaza cu ponderea componentei de marfa (~0.55).
    """

    def __init__(self, commodity_share: float = 0.55, ridge_alpha: float = 10.0):
        self.commodity_share = commodity_share
        self.ridge_alpha = ridge_alpha
        self.name = "EXOG_ENERGY_MODEL"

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

        # Excludem perioada plafonarii OUG 27/2022 (2022-04..2025-06) din estimarea elasticitatii
        cap_mask = (idx >= pd.Period("2022-04", "M")) & (idx <= pd.Period("2025-06", "M"))
        clean_idx = idx[~cap_mask]
        if len(clean_idx) < 24:
            clean_idx = idx

        seas_eff = estimate_seasonal_effects(y.loc[clean_idx])
        y_sa = y - seasonal_series_for_index(idx, seas_eff)

        d_ttf = safe_dlog_pct(df_p["TTF"]).fillna(0.0) if "TTF" in df_p.columns else pd.Series(0.0, index=idx)
        d_eex = (
            safe_dlog_pct(df_p["EEX_BASE_M1"]).fillna(0.0)
            if "EEX_BASE_M1" in df_p.columns
            else pd.Series(0.0, index=idx)
        )

        X_df = pd.DataFrame(
            {
                "ar1": y_sa.shift(1),
                "d_ttf_lag1": d_ttf.shift(1),
                "d_ttf_lag2": d_ttf.shift(2),
                "d_eex_lag1": d_eex.shift(1),
            },
            index=idx,
        )
        valid = X_df.loc[clean_idx].notna().all(axis=1) & y_sa.loc[clean_idx].notna()
        valid_idx = clean_idx[valid]

        X_tr = X_df.loc[valid_idx].to_numpy(dtype=float)
        y_tr = y_sa.loc[valid_idx].to_numpy(dtype=float)
        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha)
        # Constrain pass-through coefficients to be non-negative and physically bounded
        beta[1:] = np.clip(beta[1:], 0.0, 0.25)
        resid = y_tr - (intercept + X_tr @ beta)
        sigma = max(float(np.std(resid, ddof=1)), 0.35)

        has_ttf = (
            future_exog is not None
            and "TTF" in future_exog.columns
            and "TTF" in df_p.columns
            and not df_p["TTF"].dropna().empty
        )
        ov_ttf = (
            safe_dlog_pct(pd.concat([df_p["TTF"].dropna().iloc[-2:], future_exog["TTF"]])).reindex(fut_idx)
            if has_ttf
            else None
        )
        has_eex = (
            future_exog is not None
            and "EEX_BASE_M1" in future_exog.columns
            and "EEX_BASE_M1" in df_p.columns
            and not df_p["EEX_BASE_M1"].dropna().empty
        )
        ov_eex = (
            safe_dlog_pct(
                pd.concat([df_p["EEX_BASE_M1"].dropna().iloc[-2:], future_exog["EEX_BASE_M1"]])
            ).reindex(fut_idx)
            if has_eex
            else None
        )
        fut_ttf = forecast_ar1_driver(d_ttf, fut_idx, ov_ttf)
        fut_eex = forecast_ar1_driver(d_eex, fut_idx, ov_eex)

        y_prev = float(y_sa.iloc[-1])
        ttf_hist = [float(d_ttf.iloc[-2]) if len(d_ttf) >= 2 else 0.0, float(d_ttf.iloc[-1])]
        eex_prev = float(d_eex.iloc[-1])

        preds_sa = []
        for h_i in range(horizon):
            x_vec = np.array([y_prev, ttf_hist[-1], ttf_hist[-2], eex_prev], dtype=float)
            # Scalam impulsurile de piata cu ponderea componentei de marfa (restul sunt tarife ANRE fixe)
            base_ar = intercept + beta[0] * y_prev
            mkt_push = self.commodity_share * np.dot(beta[1:], x_vec[1:])
            pred_sa = float(np.clip(base_ar + mkt_push, -10.0, 15.0))
            preds_sa.append(pred_sa)
            y_prev = pred_sa
            ttf_hist.append(float(fut_ttf.iloc[h_i]))
            eex_prev = float(fut_eex.iloc[h_i])

        point = pd.Series(preds_sa, index=fut_idx) + seasonal_series_for_index(fut_idx, seas_eff)
        point.name = self.name
        stds = [sigma * np.sqrt(1.0 + 0.1 * j) for j in range(horizon)]
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))
