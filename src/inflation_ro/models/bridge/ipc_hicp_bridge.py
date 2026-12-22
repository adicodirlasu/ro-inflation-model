"""Bridge Model intre IPC National (INS) si IAPC Armonizat (Eurostat ECOICOP v2)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import ridge_fit, safe_dlog_pct
from inflation_ro.models.econometric.nkpc import HybridNKPCForecaster


class IPCHICPBridgeModel(BasePanelForecaster):
    """
    Modeleaza ecartul lunar Delta_t = pi_IAPC_t - pi_IPC_t prin:
    - Diferenta de structura/ponderi (ex. turism/servicii vs alimente)
    - Sezonalitate estivala (lunile 6..8, acoperire teritoriala nerezidenti)
    - Dummy tranzitie ECOICOP ver. 2 (>= 2026-01)
    - Proces AR(1) pe reziduul de punte
    Combinat cu prognoza IPC (sau CORE2_AJUSTAT pentru IAPC_CORE_INDEX).
    """

    def __init__(self, ridge_alpha: float = 5.0):
        self.ridge_alpha = ridge_alpha
        self._ipc_model = HybridNKPCForecaster()
        self.name = "BRIDGE_IPC_HICP"

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y_iapc = target_mom_train.dropna().astype(float)
        if len(y_iapc) < 42:
            fb = AtkesonOhanianForecaster(12).fit_predict(y_iapc, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        # Alegem seria IPC corespondenta ca ancora a puntii
        if "CORE" in target_col and "CORE2_AJUSTAT_INDEX" in panel_train.columns:
            ipc_col = "CORE2_AJUSTAT_INDEX"
        elif "IPC_TOTAL_INDEX" in panel_train.columns:
            ipc_col = "IPC_TOTAL_INDEX"
        else:
            fb = self._ipc_model.fit_predict_panel(panel_train, y_iapc, target_col, horizon, future_exog)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        ipc_mom = safe_dlog_pct(panel_train[ipc_col]).reindex(y_iapc.index)
        common = y_iapc.notna() & ipc_mom.notna()
        if common.sum() < 36:
            fb = AtkesonOhanianForecaster(12).fit_predict(y_iapc, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y_iapc.index[common]
        fut_idx = pd.period_range(y_iapc.index[-1] + 1, periods=horizon, freq="M")
        gap_s = (y_iapc.loc[idx] - ipc_mom.loc[idx]).astype(float)

        # Prognozam seria IPC baza folosind HybridNKPCForecaster
        ipc_fc = self._ipc_model.fit_predict_panel(
            panel_train, ipc_mom.dropna(), ipc_col, horizon, future_exog
        )

        # Modelam ecartul gap_t = pi_IAPC - pi_IPC
        summer_tr = idx.month.isin([6, 7, 8]).astype(float)
        jan_tr = (idx.month == 1).astype(float)
        ecoicop2_tr = (idx >= pd.Period("2026-01", "M")).astype(float)

        X_df = pd.DataFrame(
            {
                "ar1": gap_s.shift(1),
                "summer": summer_tr,
                "jan_reweight": jan_tr,
                "ecoicop_v2": ecoicop2_tr,
            },
            index=idx,
        )
        valid = X_df.notna().all(axis=1)
        X_tr = X_df.loc[valid].to_numpy(dtype=float)
        y_tr = gap_s.loc[valid].to_numpy(dtype=float)

        intercept, beta = ridge_fit(X_tr, y_tr, alpha=self.ridge_alpha)
        resid = y_tr - (intercept + X_tr @ beta)
        sigma_gap = max(float(np.std(resid, ddof=1)), 0.04)

        gap_prev = float(gap_s.iloc[-1])
        gap_preds = []
        for p in fut_idx:
            is_sum = 1.0 if p.month in (6, 7, 8) else 0.0
            is_jan = 1.0 if p.month == 1 else 0.0
            is_eco2 = 1.0 if p >= pd.Period("2026-01", "M") else 0.0
            g_pred = float(
                np.clip(intercept + np.dot(beta, np.array([gap_prev, is_sum, is_jan, is_eco2])), -1.2, 1.2)
            )
            gap_preds.append(g_pred)
            gap_prev = g_pred

        gap_series = pd.Series(gap_preds, index=fut_idx)
        point = ipc_fc.point.reindex(fut_idx).fillna(0.0) + gap_series
        point.name = self.name
        base_std = (
            ipc_fc.std.reindex(fut_idx).fillna(0.25)
            if ipc_fc.std is not None
            else pd.Series(0.25, index=fut_idx)
        )
        comb_std = np.sqrt(base_std**2 + sigma_gap**2)
        return ForecastResult(model_name=self.name, point=point, std=comb_std)
