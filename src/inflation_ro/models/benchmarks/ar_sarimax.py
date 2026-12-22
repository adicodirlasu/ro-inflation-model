"""Modele benchmark AR(p) (selectie BIC) si SARIMAX cu variabila Paste Ortodox."""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from inflation_ro.models.benchmarks.base import BaseBenchmarkForecaster, ForecastResult


class ARForecaster(BaseBenchmarkForecaster):
    """Autoregresie AR(p) cu selectie automata a lagului p in {1..max_lag} prin BIC."""

    def __init__(self, max_lag: int = 6):
        self.max_lag = max_lag
        self.name = "AR_BIC"

    def fit_predict(
        self,
        y_mom_train: pd.Series,
        horizon: int,
        exog_train: Optional[pd.DataFrame] = None,
        exog_future: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        s = y_mom_train.dropna().astype(float)
        vals = s.to_numpy(dtype=float)
        n = len(vals)
        fut_idx = pd.period_range(s.index[-1] + 1, periods=horizon, freq="M")

        if n <= self.max_lag + 6:
            mean_val = float(np.mean(vals))
            sigma = float(np.std(vals, ddof=1)) if n > 1 else 0.5
            return ForecastResult(
                model_name=self.name,
                point=pd.Series(mean_val, index=fut_idx),
                std=pd.Series(sigma, index=fut_idx),
            )

        best_bic = np.inf
        best_p = 1
        best_beta = np.array([float(np.mean(vals)), 0.0])
        best_sigma = float(np.std(vals, ddof=1))

        max_p = min(self.max_lag, n // 4)
        for p in range(1, max_p + 1):
            y_target = vals[max_p:]
            x_cols = [np.ones(len(y_target))]
            for lag in range(1, p + 1):
                x_cols.append(vals[max_p - lag : n - lag])
            x_mat = np.column_stack(x_cols)
            beta, *_ = np.linalg.lstsq(x_mat, y_target, rcond=None)
            resid = y_target - x_mat @ beta
            sse = float(np.sum(resid**2))
            m = len(y_target)
            bic = m * np.log(max(sse / m, 1e-12)) + (p + 1) * np.log(m)
            if bic < best_bic:
                best_bic = bic
                best_p = p
                best_beta = beta
                best_sigma = float(np.sqrt(max(sse / max(m - p - 1, 1), 1e-8)))

        history = list(vals[-best_p:])
        preds = []
        phi = best_beta[1:]
        # Calculam MA(infinity) coeficienti psi_j pentru deviatia standard a prognozei la pasul h
        psi = [1.0]
        stds = []
        cum_var = best_sigma**2

        for h_step in range(horizon):
            lags_vec = np.array([history[-1 - j] for j in range(best_p)], dtype=float)
            next_val = float(best_beta[0] + np.dot(phi, lags_vec))
            preds.append(next_val)
            history.append(next_val)
            stds.append(float(np.sqrt(cum_var)))
            next_psi = sum(
                phi[j] * psi[len(psi) - 1 - j]
                for j in range(min(best_p, len(psi)))
            )
            psi.append(next_psi)
            cum_var += (best_sigma * next_psi) ** 2

        return ForecastResult(
            model_name=self.name,
            point=pd.Series(preds, index=fut_idx, name=self.name),
            std=pd.Series(stds, index=fut_idx),
        )


class SARIMAXForecaster(BaseBenchmarkForecaster):
    """SARIMAX(1,0,1)(1,0,0,12) cu fallback automat la specificatie simplificata sau AR(p)."""

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 0, 1),
        seasonal_order: tuple[int, int, int, int] = (1, 0, 0, 12),
        maxiter: int = 45,
    ):
        self.order = order
        self.seasonal_order = seasonal_order
        self.maxiter = maxiter
        self.name = "SARIMAX"

    def fit_predict(
        self,
        y_mom_train: pd.Series,
        horizon: int,
        exog_train: Optional[pd.DataFrame] = None,
        exog_future: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        s = y_mom_train.dropna().astype(float)
        fut_idx = pd.period_range(s.index[-1] + 1, periods=horizon, freq="M")

        if len(s) < 36:
            fb = ARForecaster().fit_predict(s, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        ex_tr = exog_train.reindex(s.index).to_numpy(dtype=float) if exog_train is not None else None
        ex_fu = exog_future.reindex(fut_idx).to_numpy(dtype=float) if exog_future is not None else None

        specs = [
            (self.order, self.seasonal_order),
            ((1, 0, 0), (1, 0, 0, 12)),
        ]
        for ord_c, seas_c in specs:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = SARIMAX(
                        s.to_numpy(dtype=float),
                        exog=ex_tr,
                        order=ord_c,
                        seasonal_order=seas_c,
                        trend="c",
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res = model.fit(disp=False, maxiter=self.maxiter)
                    fc = res.get_forecast(steps=horizon, exog=ex_fu)
                    mean = np.asarray(fc.predicted_mean, dtype=float)
                    se = np.asarray(fc.se_mean, dtype=float)
                    if np.all(np.isfinite(mean)) and np.max(np.abs(mean)) < 50.0:
                        return ForecastResult(
                            model_name=self.name,
                            point=pd.Series(mean, index=fut_idx, name=self.name),
                            std=pd.Series(np.maximum(se, 1e-4), index=fut_idx),
                        )
            except Exception:
                continue

        fb = ARForecaster().fit_predict(s, horizon)
        return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)
