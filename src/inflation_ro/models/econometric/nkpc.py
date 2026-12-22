"""Curba Phillips Hibrida Deschisa (NKPC) cu non-linearitate convexa si ancora pe anticipatii."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from inflation_ro.features.pipeline import one_sided_hp_cycle
from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    forecast_ar1_driver,
    ridge_fit,
    safe_dlog_pct,
    seasonal_series_for_index,
)


class HybridNKPCForecaster(BasePanelForecaster):
    """
    Curba Phillips hibrida pentru economie mica deschisa:
    - Persistenta (AR 1..3 pe variatia ajustata sezonier)
    - Anticipatii (CFA_INFLATION_12M / medie mobila + tranzitie spre tinta BNR 2.5% la 13-24M)
    - Slack (output gap one-sided pe IPI + variatie somaj)
    - ERPT si non-linearitate convexa (ERPT x regim YoY > 4%)
    - Costuri externe si interne (salarii, PPI, Brent x USDRON, EA HICP Core)
    """

    def __init__(self, ridge_alpha: float = 6.0, bnr_target_yoy: float = 2.5):
        self.ridge_alpha = ridge_alpha
        self.bnr_target_yoy = bnr_target_yoy
        self.name = "NKPC"

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 42:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")

        df_p = panel_train.reindex(idx)

        # Pregatim seria de anticipatii lunare (CFA_INFLATION_12M / 12 sau medie mobila 12M)
        exp_monthly = y_sa.rolling(12, min_periods=3).mean().bfill()
        if "CFA_INFLATION_12M" in df_p.columns:
            cfa_m = pd.to_numeric(df_p["CFA_INFLATION_12M"], errors="coerce") / 12.0
            exp_monthly = cfa_m.combine_first(exp_monthly)

        # Driveri macro STATIONARI
        d_eur = safe_dlog_pct(df_p["EURRON"]) if "EURRON" in df_p.columns else pd.Series(0.0, index=idx)
        d_wage = safe_dlog_pct(df_p["RO_NET_WAGE"]) if "RO_NET_WAGE" in df_p.columns else pd.Series(0.0, index=idx)
        ppi_m = (
            (pd.to_numeric(df_p["RO_PPI"], errors="coerce") / 12.0)
            if "RO_PPI" in df_p.columns
            else pd.Series(0.0, index=idx)
        )

        if "BRENT" in df_p.columns and "USDRON" in df_p.columns:
            brent_ron = (
                pd.to_numeric(df_p["BRENT"], errors="coerce")
                * pd.to_numeric(df_p["USDRON"], errors="coerce")
            )
            d_brent = safe_dlog_pct(brent_ron)
        else:
            d_brent = pd.Series(0.0, index=idx)

        if "RO_IPI_INDEX" in df_p.columns:
            ipi_log = np.log(pd.to_numeric(df_p["RO_IPI_INDEX"], errors="coerce").clip(lower=1e-6)) * 100.0
            gap = one_sided_hp_cycle(ipi_log, lamb=14400.0, min_obs=24).fillna(0.0)
        else:
            gap = pd.Series(0.0, index=idx)

        if "EA_HICP_TOT_X_NRG_FOOD" in df_p.columns:
            d_ea = safe_dlog_pct(df_p["EA_HICP_TOT_X_NRG_FOOD"])
        else:
            d_ea = pd.Series(0.0, index=idx)

        # Regim inalt de inflatie (>4% YoY estimat din ultimele 12 luni SA)
        yoy_proxy = y_sa.rolling(12, min_periods=1).sum()
        high_reg = (yoy_proxy > 4.0).astype(float)

        # Construim matricea de design (toate cu lag >= 1 pentru cauzalitate)
        X_df = pd.DataFrame(
            {
                "ar1": y_sa.shift(1),
                "ar2": y_sa.shift(2),
                "ar3": y_sa.shift(3),
                "exp_lag1": exp_monthly.shift(1),
                "gap_lag2": gap.shift(2),
                "d_eur_lag1": d_eur.shift(1),
                "erpt_convex_lag1": (d_eur * high_reg).shift(1),
                "d_wage_lag2": d_wage.shift(2),
                "ppi_m_lag1": ppi_m.shift(1),
                "d_brent_lag1": d_brent.shift(1),
                "d_ea_lag1": d_ea.shift(1),
            },
            index=idx,
        )
        valid_mask = X_df.notna().all(axis=1) & y_sa.notna()
        if valid_mask.sum() < 24:
            # Fallback curat daca lipsesc prea multi driveri la inceput de esantion
            X_df = X_df.fillna(0.0)
            valid_mask = y_sa.notna() & X_df["ar3"].notna()

        X_tr = X_df.loc[valid_mask].to_numpy(dtype=float)
        y_tr = y_sa.loc[valid_mask].to_numpy(dtype=float)

        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha, fit_intercept=True)
        resid = y_tr - (intercept + X_tr @ beta)
        sigma_resid = max(float(np.std(resid, ddof=1)), 0.05)

        # Proiectam traiectoriile viitoare ale driverilor exogeni
        ov_eur = (
            safe_dlog_pct(pd.concat([df_p["EURRON"].iloc[-2:], future_exog["EURRON"]])).reindex(fut_idx)
            if (future_exog is not None and "EURRON" in future_exog.columns and "EURRON" in df_p.columns)
            else None
        )
        has_fut_brent = (
            future_exog is not None
            and "BRENT" in future_exog.columns
            and "USDRON" in future_exog.columns
            and "BRENT" in df_p.columns
            and "USDRON" in df_p.columns
        )
        if has_fut_brent:
            hist_br = (df_p["BRENT"] * df_p["USDRON"]).iloc[-2:]
            fut_br = future_exog["BRENT"] * future_exog["USDRON"]
            ov_brent = safe_dlog_pct(pd.concat([hist_br, fut_br])).reindex(fut_idx)
        else:
            ov_brent = None
        ov_exp = (
            (future_exog["CFA_INFLATION_12M"] / 12.0)
            if (future_exog is not None and "CFA_INFLATION_12M" in future_exog.columns)
            else None
        )

        fut_d_eur = forecast_ar1_driver(d_eur, fut_idx, ov_eur)
        fut_gap = forecast_ar1_driver(gap, fut_idx)
        fut_d_wage = forecast_ar1_driver(d_wage, fut_idx)
        fut_ppi_m = forecast_ar1_driver(ppi_m, fut_idx)
        fut_d_brent = forecast_ar1_driver(d_brent, fut_idx, ov_brent)
        fut_d_ea = forecast_ar1_driver(d_ea, fut_idx)
        fut_exp = forecast_ar1_driver(exp_monthly, fut_idx, ov_exp)

        # Iteram prognoza pas cu pas
        y_hist = list(y_sa.iloc[-12:].to_numpy(dtype=float))
        d_eur_hist = list(d_eur.iloc[-3:].fillna(0.0).to_numpy(dtype=float))
        gap_hist = list(gap.iloc[-3:].fillna(0.0).to_numpy(dtype=float))
        wage_hist = list(d_wage.iloc[-3:].fillna(0.0).to_numpy(dtype=float))
        ppi_hist = list(ppi_m.iloc[-3:].fillna(0.0).to_numpy(dtype=float))
        brent_hist = list(d_brent.iloc[-3:].fillna(0.0).to_numpy(dtype=float))
        ea_hist = list(d_ea.iloc[-3:].fillna(0.0).to_numpy(dtype=float))
        exp_hist = list(exp_monthly.iloc[-3:].fillna(self.bnr_target_yoy / 12.0).to_numpy(dtype=float))

        preds_sa = []
        target_m = self.bnr_target_yoy / 12.0
        for h_i in range(horizon):
            cur_yoy = float(np.sum(y_hist[-12:]))
            cur_high = 1.0 if cur_yoy > 4.0 else 0.0
            x_vec = np.array(
                [
                    y_hist[-1],
                    y_hist[-2],
                    y_hist[-3],
                    exp_hist[-1],
                    gap_hist[-2],
                    d_eur_hist[-1],
                    d_eur_hist[-1] * cur_high,
                    wage_hist[-2],
                    ppi_hist[-1],
                    brent_hist[-1],
                    ea_hist[-1],
                ],
                dtype=float,
            )
            raw_pred = float(intercept + np.dot(beta, x_vec))
            # Ancora usoara spre tinta BNR / anticipatii pe orizontul mediu 13..24M
            if h_i >= 12:
                anchor_w = 0.06 * ((h_i - 11) / 12.0)
                anchor_val = 0.5 * float(fut_exp.iloc[h_i]) + 0.5 * target_m
                raw_pred = (1.0 - anchor_w) * raw_pred + anchor_w * anchor_val

            pred_clipped = float(np.clip(raw_pred, -8.0, 12.0))
            preds_sa.append(pred_clipped)

            y_hist.append(pred_clipped)
            d_eur_hist.append(float(fut_d_eur.iloc[h_i]))
            gap_hist.append(float(fut_gap.iloc[h_i]))
            wage_hist.append(float(fut_d_wage.iloc[h_i]))
            ppi_hist.append(float(fut_ppi_m.iloc[h_i]))
            brent_hist.append(float(fut_d_brent.iloc[h_i]))
            ea_hist.append(float(fut_d_ea.iloc[h_i]))
            exp_hist.append(float(fut_exp.iloc[h_i]))

        seas_fut = seasonal_series_for_index(fut_idx, seas_eff)
        point = pd.Series(preds_sa, index=fut_idx) + seas_fut
        point.name = self.name

        # Varianta predictiva aproximata prin propagare AR(1)
        phi_eff = float(np.clip(np.sum(beta[:3]), 0.0, 0.90))
        stds = [sigma_resid * np.sqrt(sum(phi_eff ** (2 * k) for k in range(j + 1))) for j in range(horizon)]
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))
