"""Model UCSV (Unobserved Components with Stochastic Volatility — Stock & Watson, 2007)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from inflation_ro.models.benchmarks.base import BaseBenchmarkForecaster, ForecastResult


class UCSVForecaster(BaseBenchmarkForecaster):
    """
    Implementare filtru adaptiv Stock & Watson (2007):
    y_t = tau_t + eps_t,  tau_t = tau_{t-1} + eta_t,
    cu estimare adaptiva (EWMA) a volatilitatilor stochastice sigma_eps^2 si sigma_eta^2.
    """

    def __init__(self, decay_eps: float = 0.90, decay_eta: float = 0.85, init_eta_share: float = 0.25):
        self.decay_eps = decay_eps
        self.decay_eta = decay_eta
        self.init_eta_share = init_eta_share
        self.name = "UCSV"

    def fit_predict(
        self,
        y_mom_train: pd.Series,
        horizon: int,
        exog_train: Optional[pd.DataFrame] = None,
        exog_future: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        s = y_mom_train.dropna().astype(float)
        vals = s.to_numpy(dtype=float)
        fut_idx = pd.period_range(s.index[-1] + 1, periods=horizon, freq="M")

        if len(vals) < 6:
            mean_v = float(np.mean(vals))
            return ForecastResult(
                model_name=self.name,
                point=pd.Series(mean_v, index=fut_idx),
                std=pd.Series(0.5, index=fut_idx),
            )

        init_window = min(12, len(vals))
        tau = float(np.mean(vals[:init_window]))
        base_var = max(float(np.var(vals[:init_window], ddof=1)), 0.02)
        sig2_eta = max(base_var * self.init_eta_share, 1e-4)
        sig2_eps = max(base_var * (1.0 - self.init_eta_share), 1e-4)
        p_state = sig2_eta

        for y_t in vals:
            # Pas predictie Kalman
            p_pred = p_state + sig2_eta
            f_t = p_pred + sig2_eps
            k_gain = p_pred / max(f_t, 1e-8)

            innov = y_t - tau
            tau_new = tau + k_gain * innov
            delta_tau = tau_new - tau

            p_state = (1.0 - k_gain) * p_pred
            tau = tau_new

            # Actualizare adaptiva a volatilitatilor tranzitorie si permanenta
            eps_hat = y_t - tau
            sig2_eps = max(self.decay_eps * sig2_eps + (1.0 - self.decay_eps) * (eps_hat**2), 1e-4)
            sig2_eta = max(self.decay_eta * sig2_eta + (1.0 - self.decay_eta) * (delta_tau**2), 1e-5)

        steps = np.arange(1, horizon + 1, dtype=float)
        # Varianta prognozei la pasul h: P_T + h * sigma_eta^2 + sigma_eps^2
        pred_vars = p_state + steps * sig2_eta + sig2_eps
        point = pd.Series(tau, index=fut_idx, name=self.name)
        std = pd.Series(np.sqrt(pred_vars), index=fut_idx)
        return ForecastResult(model_name=self.name, point=point, std=std)
