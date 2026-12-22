"""Izolarea efectelor fiscale de runda I (TVA, accize, plafoane energetice)."""

from __future__ import annotations

import pandas as pd

from inflation_ro.config_schemas import FiscalCalendarConfig


def build_tax_wedge_series(
    index: pd.PeriodIndex,
    fiscal_calendar: FiscalCalendarConfig,
    component_code: str,
) -> pd.Series:
    """Construieste seria lunara a impactului contabil (pp MoM) pentru o componenta."""
    wedge = pd.Series(0.0, index=index, name=f"{component_code}_tax_wedge")
    for event in fiscal_calendar.events:
        if component_code not in event.impacts_pp:
            continue
        ev_period = pd.Period(event.date, freq="M")
        if ev_period in wedge.index:
            wedge.loc[ev_period] += float(event.impacts_pp[component_code])
    return wedge


def build_headline_tax_wedge_series(
    index: pd.PeriodIndex,
    fiscal_calendar: FiscalCalendarConfig,
    annual_weights: dict[str, dict[str, float]],
) -> pd.Series:
    """Agrega impactul contabil de runda I la nivel de IPC Total folosind ponderile anuale."""
    total_wedge = pd.Series(0.0, index=index, name="IPC_tax_wedge")
    available_years = sorted(int(y) for y in annual_weights.keys())
    for event in fiscal_calendar.events:
        ev_period = pd.Period(event.date, freq="M")
        if ev_period not in total_wedge.index:
            continue
        yr = ev_period.year
        use_yr = str(yr) if str(yr) in annual_weights else str(
            min(available_years, key=lambda y: abs(y - yr))
        )
        w_map = annual_weights[use_yr]
        contrib = sum((w_map[comp] / 100.0) * imp for comp, imp in event.impacts_pp.items() if comp in w_map)
        total_wedge.loc[ev_period] += contrib
    return total_wedge


def remove_first_round_tax_effects(mom_series: pd.Series, tax_wedge: pd.Series) -> pd.Series:
    """Elimina efectul contabil de runda I: pi_tilde = pi_total - tau."""
    aligned_wedge = tax_wedge.reindex(mom_series.index).fillna(0.0)
    out = mom_series - aligned_wedge
    out.name = f"{mom_series.name or 'pi'}_const_tax"
    return out
