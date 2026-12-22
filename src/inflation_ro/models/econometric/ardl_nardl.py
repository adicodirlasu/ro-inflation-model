"""Modele ARDL/ECM si NARDL asimetric (rockets & feathers) pentru componente si agregat."""

from __future__ import annotations

from typing import Optional, Sequence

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


class ARDLECMForecaster(BasePanelForecaster):
    """ARDL / Error Correction Model cu relatie de termen lung in log-nivele si dinamica pe laguri."""

    def __init__(
        self,
        driver_cols: Optional[Sequence[str]] = None,
        ridge_alpha: float = 5.0,
        name: str = "ARDL_ECM",
    ):
        self.driver_cols = list(
            driver_cols or ["EURRON", "RO_NET_WAGE", "MATIF_GRAU", "EA_HICP_FOOD_P"]
        )
        self.ridge_alpha = ridge_alpha
        self.name = name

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

        active_drivers = [c for c in self.driver_cols if c in df_p.columns and df_p[c].notna().sum() >= 24]
        d_drivers = {c: safe_dlog_pct(df_p[c]) for c in active_drivers}

        # Termen de corectie a erorii (ECM): reziduu cointegrare intre ln(P_target) si ln(driveri)
        ecm_term = pd.Series(0.0, index=idx)
        if target_col in df_p.columns and active_drivers:
            lp = 100.0 * np.log(pd.to_numeric(df_p[target_col], errors="coerce").clip(lower=1e-6))
            ld_mat = pd.DataFrame(
                {
                    c: 100.0 * np.log(pd.to_numeric(df_p[c], errors="coerce").clip(lower=1e-6))
                    for c in active_drivers
                }
            )
            valid_coint = lp.notna() & ld_mat.notna().all(axis=1)
            if valid_coint.sum() >= 24:
                c0, cb = ridge_fit(
                    ld_mat.loc[valid_coint].to_numpy(dtype=float),
                    lp.loc[valid_coint].to_numpy(dtype=float),
                    alpha=10.0,
                )
                ecm_raw = lp - (c0 + ld_mat.to_numpy(dtype=float) @ cb)
                ecm_term = ecm_raw.fillna(0.0)
                ecm_b = cb
                ecm_c0 = c0
            else:
                ecm_b = None
                ecm_c0 = 0.0
        else:
            ecm_b = None
            ecm_c0 = 0.0

        feat_dict = {
            "ar1": y_sa.shift(1),
            "ar2": y_sa.shift(2),
            "ecm_lag1": ecm_term.shift(1),
        }
        for c in active_drivers:
            feat_dict[f"d_{c}_lag1"] = d_drivers[c].shift(1)
            feat_dict[f"d_{c}_lag2"] = d_drivers[c].shift(2)

        X_df = pd.DataFrame(feat_dict, index=idx)
        valid = X_df.notna().all(axis=1) & y_sa.notna()
        if valid.sum() < 20:
            X_df = X_df.fillna(0.0)
            valid = y_sa.notna()

        X_tr = X_df.loc[valid].to_numpy(dtype=float)
        y_tr = y_sa.loc[valid].to_numpy(dtype=float)
        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha)
        resid = y_tr - (intercept + X_tr @ beta)
        sigma = max(float(np.std(resid, ddof=1)), 0.05)

        # Prognozam driverii si nivelul log pentru ECM
        fut_d = {}
        for c in active_drivers:
            ov = None
            if future_exog is not None and c in future_exog.columns:
                hist_tail = pd.to_numeric(df_p[c], errors="coerce").dropna().iloc[-2:]
                ov = safe_dlog_pct(pd.concat([hist_tail, future_exog[c]])).reindex(fut_idx)
            fut_d[c] = forecast_ar1_driver(d_drivers[c], fut_idx, ov)

        y_hist = list(y_sa.iloc[-3:].to_numpy(dtype=float))
        d_hist = {c: list(d_drivers[c].iloc[-3:].fillna(0.0).to_numpy(dtype=float)) for c in active_drivers}
        cur_lp = (
            float(100.0 * np.log(max(float(df_p[target_col].dropna().iloc[-1]), 1e-6)))
            if target_col in df_p.columns
            else 0.0
        )
        cur_ld = (
            {c: float(100.0 * np.log(max(float(df_p[c].dropna().iloc[-1]), 1e-6))) for c in active_drivers}
            if active_drivers
            else {}
        )
        cur_ecm = float(ecm_term.iloc[-1])

        preds_sa = []
        seas_fut = seasonal_series_for_index(fut_idx, seas_eff)
        for h_i in range(horizon):
            x_vals = [y_hist[-1], y_hist[-2], cur_ecm]
            for c in active_drivers:
                x_vals.extend([d_hist[c][-1], d_hist[c][-2]])
            pred_sa = float(np.clip(intercept + np.dot(beta, np.array(x_vals, dtype=float)), -10.0, 15.0))
            preds_sa.append(pred_sa)
            y_hist.append(pred_sa)

            cur_lp += pred_sa + float(seas_fut.iloc[h_i])
            for c in active_drivers:
                dc = float(fut_d[c].iloc[h_i])
                d_hist[c].append(dc)
                cur_ld[c] += dc

            if ecm_b is not None:
                ld_vec = np.array([cur_ld[c] for c in active_drivers], dtype=float)
                cur_ecm = float(np.clip(cur_lp - (ecm_c0 + np.dot(ld_vec, ecm_b)), -30.0, 30.0))
            else:
                cur_ecm *= 0.85

        point = pd.Series(preds_sa, index=fut_idx) + seas_fut
        point.name = self.name
        stds = [sigma * np.sqrt(1.0 + 0.12 * j) for j in range(horizon)]
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))


class NARDLForecaster(BasePanelForecaster):
    """NARDL asimetric (rockets and feathers): separa socurile pozitive si negative de cost."""

    def __init__(
        self,
        cost_col: str = "BRENT",
        fx_col: Optional[str] = "USDRON",
        ridge_alpha: float = 4.0,
        name: str = "NARDL",
    ):
        self.cost_col = cost_col
        self.fx_col = fx_col
        self.ridge_alpha = ridge_alpha
        self.name = name

    def _combined_cost_series(self, df: pd.DataFrame) -> pd.Series:
        c = pd.to_numeric(df[self.cost_col], errors="coerce")
        if self.fx_col and self.fx_col in df.columns:
            fx = pd.to_numeric(df[self.fx_col], errors="coerce")
            return c * fx
        return c

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 36 or self.cost_col not in panel_train.columns:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")
        df_p = panel_train.reindex(idx)

        cost_lvl = self._combined_cost_series(df_p)
        dc = safe_dlog_pct(cost_lvl).fillna(0.0)
        dc_pos = dc.clip(lower=0.0)
        dc_neg = dc.clip(upper=0.0)

        X_df = pd.DataFrame(
            {
                "ar1": y_sa.shift(1),
                "ar2": y_sa.shift(2),
                "dc_pos_0": dc_pos,
                "dc_pos_1": dc_pos.shift(1),
                "dc_neg_0": dc_neg,
                "dc_neg_1": dc_neg.shift(1),
            },
            index=idx,
        )
        valid = X_df.notna().all(axis=1) & y_sa.notna()
        X_tr = X_df.loc[valid].to_numpy(dtype=float)
        y_tr = y_sa.loc[valid].to_numpy(dtype=float)

        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha)
        resid = y_tr - (intercept + X_tr @ beta)
        sigma = max(float(np.std(resid, ddof=1)), 0.1)

        ov = None
        if future_exog is not None and self.cost_col in future_exog.columns:
            fut_cost_lvl = self._combined_cost_series(future_exog)
            hist_last = cost_lvl.dropna().iloc[-2:]
            ov = safe_dlog_pct(pd.concat([hist_last, fut_cost_lvl])).reindex(fut_idx)
        fut_dc = forecast_ar1_driver(dc, fut_idx, ov)

        y_hist = list(y_sa.iloc[-3:].to_numpy(dtype=float))
        dc_hist = [float(dc.iloc[-1])]

        preds_sa = []
        for h_i in range(horizon):
            d_cur = float(fut_dc.iloc[h_i])
            d_prev = dc_hist[-1]
            x_vec = np.array(
                [
                    y_hist[-1],
                    y_hist[-2],
                    max(d_cur, 0.0),
                    max(d_prev, 0.0),
                    min(d_cur, 0.0),
                    min(d_prev, 0.0),
                ],
                dtype=float,
            )
            pred_sa = float(np.clip(intercept + np.dot(beta, x_vec), -15.0, 20.0))
            preds_sa.append(pred_sa)
            y_hist.append(pred_sa)
            dc_hist.append(d_cur)

        point = pd.Series(preds_sa, index=fut_idx) + seasonal_series_for_index(fut_idx, seas_eff)
        point.name = self.name
        stds = [sigma * np.sqrt(1.0 + 0.15 * j) for j in range(horizon)]
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(stds, index=fut_idx))
