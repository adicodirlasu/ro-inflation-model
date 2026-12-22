"""Interfata de baza pentru modelele benchmark de prognoza."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class ForecastResult:
    model_name: str
    point: pd.Series
    std: Optional[pd.Series] = None
    quantiles: Optional[pd.DataFrame] = None


class BaseBenchmarkForecaster(ABC):
    name: str = "Base"

    @abstractmethod
    def fit_predict(
        self,
        y_mom_train: pd.Series,
        horizon: int,
        exog_train: Optional[pd.DataFrame] = None,
        exog_future: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        """Antreneaza modelul pe y_mom_train si produce prognoze pe `horizon` luni."""
