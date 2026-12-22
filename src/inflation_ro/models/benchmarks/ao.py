"""Benchmark Atkeson-Ohanian (2001): medie mobila pe ultimele 12 luni."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from inflation_ro.models.benchmarks.base import BaseBenchmarkForecaster, ForecastResult


class AtkesonOhanianForecaster(BaseBenchmarkForecaster):
    """Prognoza naiva pe 12 luni: media variatiilor lunare din ultimele 12 observatii."""

    def __init__(self, window: int = 12):
        self.window = window
        self.name = f"AO_{window}M"

    def fit_predict(
        self,
        y_mom_train: pd.Series,
        horizon: int,
        exog_train: Optional[pd.DataFrame] = None,
        exog_future: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        s = y_mom_train.dropna().astype(float)
        if s.empty:
            raise ValueError("Seria de antrenament este goala.")
        last_period = s.index[-1]
        fut_idx = pd.period_range(last_period + 1, periods=horizon, freq="M")
        tail = s.iloc[-self.window :]
        mean_val = float(tail.mean())
        sigma = float(s.std(ddof=1)) if len(s) > 2 else 0.5
        point = pd.Series(mean_val, index=fut_idx, name=self.name)
        steps = np.arange(1, horizon + 1, dtype=float)
        std = pd.Series(sigma * np.sqrt(1.0 + steps / max(len(tail), 1)), index=fut_idx)
        return ForecastResult(model_name=self.name, point=point, std=std)
