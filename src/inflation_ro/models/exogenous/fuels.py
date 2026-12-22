"""Model dedicat pentru blocul Combustibili: NARDL pe ICE Brent x USD/RON + crack spread."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.econometric._utils import safe_dlog_pct
from inflation_ro.models.econometric.ardl_nardl import NARDLForecaster


class FuelsModel(BasePanelForecaster):
    """Combina NARDL asimetric pe Brent x USD/RON cu ajustare usoara pe crack spread Gasoil-Brent."""

    def __init__(self, ridge_alpha: float = 4.0):
        self._nardl = NARDLForecaster(
            cost_col="BRENT", fx_col="USDRON", ridge_alpha=ridge_alpha, name="EXOG_FUELS_MODEL"
        )
        self.name = "EXOG_FUELS_MODEL"

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        res = self._nardl.fit_predict_panel(panel_train, target_mom_train, target_col, horizon, future_exog)
        # Daca in future_exog avem curba GASOIL_MINUS_BRENT (crack spread), adaugam un pass-through moderat
        if future_exog is not None and "GASOIL_MINUS_BRENT" in future_exog.columns:
            gs = pd.to_numeric(future_exog["GASOIL_MINUS_BRENT"], errors="coerce").reindex(res.point.index)
            d_gs = safe_dlog_pct(gs.clip(lower=1.0)).fillna(0.0)
            adj = np.clip(0.15 * d_gs, -1.5, 1.5)
            res.point = res.point + adj
        return ForecastResult(model_name=self.name, point=res.point, std=res.std)
