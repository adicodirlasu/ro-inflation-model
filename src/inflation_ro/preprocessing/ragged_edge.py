"""Aliniere stricta pseudo-real-time (Ragged-Edge) pentru eliminarea scurgerii de informatie."""

from __future__ import annotations

import pandas as pd

from inflation_ro.config_schemas import PublicationLagsConfig


class RaggedEdgeAligner:
    """Mascheaza cu NaN observatiile nepublicate inca la o data de referinta `as_of_date`."""

    def __init__(self, lags_config: PublicationLagsConfig):
        self.lags_config = lags_config

    def get_lag_days(self, series_name: str) -> int:
        if series_name in self.lags_config.series_lags:
            return self.lags_config.series_lags[series_name].publication_lag_days
        return self.lags_config.default_monthly_lag_days

    def mask_future_releases(self, df: pd.DataFrame, as_of_date: str | pd.Timestamp) -> pd.DataFrame:
        """
        Returneaza o copie a DataFrame-ului cu valori NaN oriunde data estimata a publicarii
        (`period.end_time + lag_days`) este strict dupa `as_of_date`.
        """
        cutoff = pd.Timestamp(as_of_date).normalize()
        out = df.copy()

        if isinstance(out.index, pd.PeriodIndex):
            period_ends = out.index.to_timestamp(how="end").normalize()
        else:
            period_ends = pd.to_datetime(out.index).normalize()

        for col in out.columns:
            lag_days = self.get_lag_days(str(col))
            release_dates = period_ends + pd.Timedelta(days=lag_days)
            unavailable_mask = release_dates > cutoff
            if unavailable_mask.any():
                out.loc[unavailable_mask, col] = float("nan")

        return out
