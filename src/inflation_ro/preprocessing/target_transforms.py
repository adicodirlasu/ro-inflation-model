"""Algebra exactă pentru transformarea variațiilor lunare (MoM) în nivel, YoY și A12."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd


def index_to_mom_log(index_series: pd.Series) -> pd.Series:
    """Calculeaza variatia logaritmica lunara: 100 * ln(P_t / P_{t-1})."""
    s = index_series.astype(float)
    mom = 100.0 * np.log(s / s.shift(1))
    mom.name = f"{s.name or 'index'}_mom_log"
    return mom


def mom_log_to_index(
    mom_series: pd.Series,
    base_value: float,
    base_period: pd.Period,
) -> pd.Series:
    """Reconstruieste nivelul indicelui P_{T+h} = P_T * exp(sum(mom)/100) plecand de la base_period."""
    fut = mom_series.loc[mom_series.index > base_period].astype(float)
    cum_levels = float(base_value) * np.exp(fut.cumsum() / 100.0)
    out = pd.concat([pd.Series([float(base_value)], index=pd.PeriodIndex([base_period], freq="M")), cum_levels])
    out.name = f"{mom_series.name or 'index'}_reconstructed"
    return out


def index_to_yoy(index_series: pd.Series) -> pd.Series:
    """Calculeaza rata anuala YoY (%): 100 * (P_t / P_{t-12} - 1)."""
    s = index_series.astype(float)
    yoy = 100.0 * (s / s.shift(12) - 1.0)
    yoy.name = f"{s.name or 'index'}_yoy"
    return yoy


def index_to_a12(index_series: pd.Series) -> pd.Series:
    """Calculeaza rata medie anuala pe ultimele 12 luni (A12 / criteriu Maastricht)."""
    s = index_series.astype(float)
    avg_curr_12 = s.rolling(window=12, min_periods=12).mean()
    avg_prev_12 = avg_curr_12.shift(12)
    a12 = 100.0 * (avg_curr_12 / avg_prev_12 - 1.0)
    a12.name = f"{s.name or 'index'}_a12"
    return a12


def reconstruct_forecast_paths(
    history_index: pd.Series,
    forecast_mom_const_tax: pd.Series,
    future_tax_wedge: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Combina seria istorica a indicelui cu prognozele MoM la taxe constante si calendarul fiscal
    viitor, derivand exact nivelurile, MoM total, YoY si A12 (preluand automat efectele de baza).
    """
    hist = history_index.dropna().astype(float).sort_index()
    if hist.empty:
        raise ValueError("Seria istorica a indicelui este goala.")
    last_hist_period = hist.index[-1]
    last_hist_value = float(hist.iloc[-1])

    fut_const = (
        forecast_mom_const_tax.loc[forecast_mom_const_tax.index > last_hist_period]
        .astype(float)
        .sort_index()
    )
    if future_tax_wedge is None:
        fut_wedge = pd.Series(0.0, index=fut_const.index)
    else:
        fut_wedge = future_tax_wedge.reindex(fut_const.index).fillna(0.0).astype(float)

    fut_mom_total = fut_const + fut_wedge
    fut_levels = mom_log_to_index(fut_mom_total, base_value=last_hist_value, base_period=last_hist_period)
    fut_levels = fut_levels.loc[fut_levels.index > last_hist_period]

    combined_index = pd.concat([hist, fut_levels]).sort_index()
    yoy_all = index_to_yoy(combined_index)
    a12_all = index_to_a12(combined_index)

    out = pd.DataFrame(
        {
            "mom_const_tax": fut_const,
            "tax_wedge": fut_wedge,
            "mom_total": fut_mom_total,
            "mom_pct": 100.0 * (np.exp(fut_mom_total / 100.0) - 1.0),
            "index_level": fut_levels,
            "yoy": yoy_all.reindex(fut_const.index),
            "a12": a12_all.reindex(fut_const.index),
        },
        index=fut_const.index,
    )
    out.index.name = "period"
    return out


def price_update_weights(
    base_weights: Dict[str, float],
    price_indices_dec_prev: Dict[str, float],
    price_indices_dec_curr: Dict[str, float],
) -> Dict[str, float]:
    """
    Actualizeaza ponderile din anul y pentru anul y+1 prin procedura standard price-updating:
    w_{k, y+1} = w_{k, y} * (P_{k, Dec(y)} / P_{k, Dec(y-1)}) renormalizat la 100.0.
    """
    updated_raw: Dict[str, float] = {}
    for comp, w in base_weights.items():
        ratio = float(price_indices_dec_curr[comp]) / float(price_indices_dec_prev[comp])
        updated_raw[comp] = float(w) * ratio
    total = sum(updated_raw.values())
    if total <= 0:
        raise ValueError("Suma ponderilor actualizate trebuie sa fie pozitiva.")
    return {comp: (val / total) * 100.0 for comp, val in updated_raw.items()}
