"""Model NKPC dedicat pentru Servicii de piata (CORE_SERV) ancorat in salarii, anticipatii si curs."""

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


class ServicesWageNKPCForecaster(BasePanelForecaster):
    """
    Model NKPC in gap dinamic fata de anticipatiile CFA + tinta BNR pentru CORE_SERV:
    - Pastreaza omogenitatea dinamica pe termen lung (nu converge la o medie fixa joasa)
    - Capteaza inertiile din servicii (gap_ma6), dinamica salariala 12M (`RO_NET_WAGE`),
      cursul `EURRON` si sondajele din servicii (`EI_SERV_PRICE_EXP`).
    """

    def __init__(
        self,
        ridge_alpha: float = 8.0,
        bnr_target_yoy: float = 2.5,
        max_rho: float = 0.90,
        wage_weight_bounds: tuple[float, float] = (0.05, 0.45),
        fx_weight_bounds: tuple[float, float] = (0.0, 0.30),
    ):
        self.ridge_alpha = ridge_alpha
        self.bnr_target_yoy = bnr_target_yoy
        self.max_rho = max_rho
        self.wage_weight_bounds = wage_weight_bounds
        self.fx_weight_bounds = fx_weight_bounds
        self.name = "SERVICES_WAGE_NKPC"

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
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")
        df_p = panel_train.reindex(idx)

        # 1. Anticipatii lunare (CFA_INFLATION_12M / 12 sau medie mobila 12M)
        exp_fallback = y_sa.rolling(12, min_periods=3).mean().bfill().fillna(self.bnr_target_yoy / 12.0)
        if "CFA_INFLATION_12M" in df_p.columns:
            cfa_m = pd.to_numeric(df_p["CFA_INFLATION_12M"], errors="coerce") / 12.0
            exp_m = cfa_m.combine_first(exp_fallback)
        else:
            exp_m = exp_fallback

        # 2. Ritm salarial 12M centrat in jurul medianei cauzale (evita sezonalitatea bonusurilor Dec/Mar)
        if "RO_NET_WAGE" in df_p.columns:
            w_s = pd.to_numeric(df_p["RO_NET_WAGE"], errors="coerce").clip(lower=1e-6)
            if w_s.notna().sum() >= 24:
                wage_m = 100.0 * np.log(w_s / w_s.shift(12)) / 12.0
                wage_valid = wage_m.dropna()
                wage_med = float(wage_valid.median()) if not wage_valid.empty else 0.0
                wage_gap = (wage_m - wage_med).fillna(0.0)
            else:
                wage_gap = pd.Series(0.0, index=idx)
        else:
            wage_gap = pd.Series(0.0, index=idx)

        # 3. Curs valutar si sondaj servicii (strict in-window)
        if "EURRON" in df_p.columns:
            d_eur = safe_dlog_pct(df_p["EURRON"]).fillna(0.0)
        else:
            d_eur = pd.Series(0.0, index=idx)

        if "EI_SERV_PRICE_EXP" in df_p.columns:
            surv_s = pd.to_numeric(df_p["EI_SERV_PRICE_EXP"], errors="coerce")
            if surv_s.notna().sum() >= 24:
                surv_z = ((surv_s - float(surv_s.mean())) / max(float(surv_s.std(ddof=1)), 1.0)).fillna(0.0)
            else:
                surv_z = pd.Series(0.0, index=idx)
        else:
            surv_z = pd.Series(0.0, index=idx)

        # 4. Formulare in gap dinamic fata de anticipatii
        gap_y = y_sa - exp_m.shift(1)
        gap_ma6 = (y_sa - exp_m).rolling(6, min_periods=2).mean()
        dev_sr = y_sa - y_sa.rolling(6, min_periods=2).mean()

        X_df = pd.DataFrame(
            {
                "gap_ma6_lag1": gap_ma6.shift(1),
                "dev_sr_lag1": dev_sr.shift(1),
                "wage_gap_lag3": wage_gap.shift(3),
                "d_eur_lag1": d_eur.shift(1),
                "surv_z_lag1": surv_z.shift(1),
            },
            index=idx,
        )
        valid_mask = X_df.notna().all(axis=1) & gap_y.notna()
        if valid_mask.sum() < 20:
            X_df = X_df.fillna(0.0)
            gap_y = gap_y.fillna(0.0)
            valid_mask = pd.Series(True, index=idx)

        X_tr = X_df.loc[valid_mask].to_numpy(dtype=float)
        y_tr = gap_y.loc[valid_mask].to_numpy(dtype=float)

        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha, fit_intercept=True)
        beta = np.asarray(beta, dtype=float).copy()
        beta[0] = float(np.clip(beta[0], 0.35, self.max_rho))
        beta[1] = float(np.clip(beta[1], -0.25, 0.45))
        beta[2] = float(np.clip(beta[2], self.wage_weight_bounds[0], self.wage_weight_bounds[1]))
        beta[3] = float(np.clip(beta[3], self.fx_weight_bounds[0], self.fx_weight_bounds[1]))
        beta[4] = float(np.clip(beta[4], 0.0, 0.12))
        intercept = float(np.clip(intercept, -0.10, 0.15))

        resid = y_tr - (intercept + X_tr @ beta)
        sigma_resid = max(float(np.std(resid, ddof=1)), 0.08)

        # 5. Proiectie driveri exogeni pe orizontul fut_idx
        has_fut_eur = (
            future_exog is not None
            and "EURRON" in future_exog.columns
            and "EURRON" in df_p.columns
            and not pd.to_numeric(df_p["EURRON"], errors="coerce").dropna().empty
        )
        ov_eur = (
            safe_dlog_pct(
                pd.concat(
                    [
                        pd.to_numeric(df_p["EURRON"], errors="coerce").dropna().iloc[-2:],
                        future_exog["EURRON"],
                    ]
                )
            ).reindex(fut_idx)
            if has_fut_eur
            else None
        )
        ov_exp = (
            (pd.to_numeric(future_exog["CFA_INFLATION_12M"], errors="coerce").reindex(fut_idx) / 12.0)
            if (future_exog is not None and "CFA_INFLATION_12M" in future_exog.columns)
            else None
        )

        fut_d_eur = forecast_ar1_driver(d_eur, fut_idx, ov_eur)
        fut_wage_gap = forecast_ar1_driver(wage_gap, fut_idx)
        fut_surv_z = forecast_ar1_driver(surv_z, fut_idx)
        if ov_exp is not None and ov_exp.notna().any():
            fut_exp = ov_exp.reindex(fut_idx).ffill().bfill().fillna(float(exp_m.iloc[-1]))
        else:
            fut_exp = pd.Series(float(exp_m.iloc[-1]), index=fut_idx, dtype=float)

        # 6. Iterare pe orizont cu ancorare graduala pe tinta BNR in lunile 13..24
        y_hist = list(y_sa.iloc[-6:].to_numpy(dtype=float))
        exp_hist = list(exp_m.iloc[-6:].to_numpy(dtype=float))
        wage_hist = list(wage_gap.iloc[-3:].fillna(0.0).to_numpy(dtype=float))
        eur_hist = list(d_eur.iloc[-3:].fillna(0.0).to_numpy(dtype=float))
        surv_hist = list(surv_z.iloc[-3:].fillna(0.0).to_numpy(dtype=float))

        target_m = self.bnr_target_yoy / 12.0
        preds_sa = []
        for h_i in range(horizon):
            exp_step = float(fut_exp.iloc[h_i])
            if h_i >= 12:
                w_t = 0.10 * ((h_i - 11) / 12.0)
                exp_step = (1.0 - w_t) * exp_step + w_t * target_m

            cur_gap_ma6 = float(np.mean(np.array(y_hist[-6:], dtype=float) - np.array(exp_hist[-6:], dtype=float)))
            cur_dev_sr = float(y_hist[-1] - np.mean(y_hist[-6:]))
            pred_gap = float(
                intercept
                + beta[0] * cur_gap_ma6
                + beta[1] * cur_dev_sr
                + beta[2] * wage_hist[-3]
                + beta[3] * eur_hist[-1]
                + beta[4] * surv_hist[-1]
            )
            pred_sa = float(np.clip(exp_step + pred_gap, -4.0, 6.0))
            preds_sa.append(pred_sa)

            y_hist.append(pred_sa)
            exp_hist.append(exp_step)
            wage_hist.append(float(fut_wage_gap.iloc[h_i]))
            eur_hist.append(float(fut_d_eur.iloc[h_i]))
            surv_hist.append(float(fut_surv_z.iloc[h_i]))

        seas_fut = seasonal_series_for_index(fut_idx, seas_eff)
        point = pd.Series(preds_sa, index=fut_idx) + seas_fut
        point.name = self.name

        stds = [sigma_resid * np.sqrt(1.0 + 0.12 * j) for j in range(horizon)]
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))
