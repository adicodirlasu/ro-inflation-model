"""Interfete comune pentru modelele benchmark (univariate) si multivariate de panel."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd

from inflation_ro.models.benchmarks.base import BaseBenchmarkForecaster, ForecastResult


class BasePanelForecaster(ABC):
    """Interfata pentru modele econometrice/ML care folosesc panelul multivariat aliniat ragged-edge."""

    name: str = "BasePanel"

    @abstractmethod
    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        """Antreneaza modelul pe panel_train (strict <= origin) si prognozeaza pe `horizon` luni."""


__all__ = ["BaseBenchmarkForecaster", "BasePanelForecaster", "ForecastResult"]
