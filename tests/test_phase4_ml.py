"""Unit tests pentru suita Machine Learning constransa, modele hibride si cuantile (Faza 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from inflation_ro.models.econometric._utils import safe_dlog_pct
from inflation_ro.models.ml import (
    AdaptiveLassoForecaster,
    ConstrainedLightGBMForecaster,
    ElasticNetForecaster,
    MacroRandomForestForecaster,
    QuantileGBDTForecaster,
    QuantileRandomForestForecaster,
    RandomForestForecaster,
    ResidualBoostingForecaster,
    RidgeMLForecaster,
)
from inflation_ro.models.ml._features import QUANTILE_LEVELS, build_ml_feature_matrix


def _make_ml_panel(n_months: int = 132) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    idx = pd.period_range("2015-01", periods=n_months, freq="M")
    t = np.arange(n_months, dtype=float)

    brent = 60.0 * np.exp(np.cumsum(0.002 + 0.05 * rng.standard_normal(n_months)))
    usdron = 4.30 * np.exp(np.cumsum(0.001 + 0.01 * rng.standard_normal(n_months)))
    eurron = 4.70 * np.exp(np.cumsum(0.001 + 0.005 * rng.standard_normal(n_months)))
    ttf = 32.0 * np.exp(np.cumsum(0.002 + 0.06 * rng.standard_normal(n_months)))
    wage = 3400.0 * np.exp(np.cumsum(0.006 + 0.005 * rng.standard_normal(n_months)))
    ipi = 100.0 * np.exp(np.cumsum(0.001 + 0.01 * rng.standard_normal(n_months)))
    retail = 100.0 * np.exp(np.cumsum(0.004 + 0.008 * rng.standard_normal(n_months)))
    robor = np.clip(3.2 + 1.4 * np.sin(t / 15.0) + 0.2 * rng.standard_normal(n_months), 1.0, 8.5)
    unemp = np.clip(5.2 + 0.4 * np.cos(t / 12.0) + 0.1 * rng.standard_normal(n_months), 3.0, 8.0)
    ro_ppi = 4.5 * np.sin(t / 9.0) - 1.5 + 0.5 * rng.standard_normal(n_months)
    cfa = np.clip(4.2 + 0.7 * np.sin(t / 12.0), 1.5, 9.0)
    ea_core = 100.0 * np.exp(np.cumsum(0.002 + 0.001 * rng.standard_normal(n_months)))
    tax_shock = np.zeros(n_months, dtype=float)
    tax_shock[60] = 0.8
    tax_shock[96] = 1.1

    d_br = safe_dlog_pct(pd.Series(brent * usdron, index=idx)).fillna(0.0).to_numpy()
    d_eur = safe_dlog_pct(pd.Series(eurron, index=idx)).fillna(0.0).to_numpy()
    mom = 0.35 + 0.04 * d_br + 0.15 * d_eur + 0.3 * tax_shock + 0.12 * rng.standard_normal(n_months)
    ipc = 100.0 * np.exp(np.cumsum(mom / 100.0))

    return pd.DataFrame(
        {
            "IPC_TOTAL_INDEX": ipc,
            "BRENT": brent,
            "USDRON": usdron,
            "EURRON": eurron,
            "TTF": ttf,
            "RO_NET_WAGE": wage,
            "RO_IPI_INDEX": ipi,
            "RO_RETAIL_INDEX": retail,
            "ROBOR_3M": robor,
            "RO_UNEMPLOYMENT_SA": unemp,
            "RO_PPI": ro_ppi,
            "CFA_INFLATION_12M": cfa,
            "EA_HICP_TOT_X_NRG_FOOD": ea_core,
            "TAX_SHOCK_PP": tax_shock,
            "EI_INDU_PRICE_EXP": 12.0 + 3.0 * np.sin(t / 10.0),
            "EI_SERV_PRICE_EXP": 14.0 + 2.5 * np.cos(t / 11.0),
        },
        index=idx,
    )


def test_ml_feature_matrix_zero_leakage_and_ro_ppi():
    panel = _make_ml_panel(100)
    panel.loc[panel.index[20:30], "RO_PPI"] = -5.2
    origin = panel.index[79]

    y_full = safe_dlog_pct(panel["IPC_TOTAL_INDEX"]).dropna()
    y_train = y_full.loc[:origin]

    X_base, mono = build_ml_feature_matrix(panel.loc[:origin], y_train)
    assert len(mono) == X_base.shape[1]
    assert np.isfinite(X_base["ro_ppi_m"].to_numpy()).all()

    # Mutam sever datele viitoare (> origin); matricea pe fereastra <= origin trebuie sa fie identica bit-cu-bit
    panel_mut = panel.copy()
    panel_mut.loc[panel_mut.index > origin, "BRENT"] = 999.0
    panel_mut.loc[panel_mut.index > origin, "EURRON"] = 9.99
    panel_mut.loc[panel_mut.index > origin, "EI_INDU_PRICE_EXP"] = -100.0

    X_mut, _ = build_ml_feature_matrix(panel_mut.loc[:origin], y_train)
    pd.testing.assert_frame_equal(X_base, X_mut)


@pytest.mark.parametrize(
    "model_cls",
    [
        RidgeMLForecaster,
        AdaptiveLassoForecaster,
        ElasticNetForecaster,
        RandomForestForecaster,
        ConstrainedLightGBMForecaster,
        MacroRandomForestForecaster,
        ResidualBoostingForecaster,
        QuantileRandomForestForecaster,
        QuantileGBDTForecaster,
    ],
)
def test_phase4_ml_forecasters_fit_predict(model_cls):
    panel = _make_ml_panel(132)
    y_mom = safe_dlog_pct(panel["IPC_TOTAL_INDEX"]).dropna()

    model = model_cls()
    res = model.fit_predict_panel(panel, y_mom, "IPC_TOTAL_INDEX", horizon=12)
    assert len(res.point) == 12
    assert res.point.isna().sum() == 0
    assert (res.point.abs() < 20.0).all()
    assert res.std is not None and (res.std > 0).all()


def test_constrained_gbdt_economic_monotonicity():
    panel = _make_ml_panel(132)
    y_mom = safe_dlog_pct(panel["IPC_TOTAL_INDEX"]).dropna()
    model = ConstrainedLightGBMForecaster()

    res_base = model.fit_predict_panel(panel, y_mom, "IPC_TOTAL_INDEX", horizon=12)

    # Aplicam soc pozitiv la ultima luna pe Brent, EUR/RON si TVA/taxe
    panel_shock = panel.copy()
    last_p = panel_shock.index[-1]
    panel_shock.loc[last_p, "BRENT"] = float(panel_shock.loc[last_p, "BRENT"]) * 1.45
    panel_shock.loc[last_p, "EURRON"] = float(panel_shock.loc[last_p, "EURRON"]) * 1.08
    panel_shock.loc[last_p, "TAX_SHOCK_PP"] = float(panel_shock.loc[last_p, "TAX_SHOCK_PP"]) + 2.0

    res_shock = model.fit_predict_panel(panel_shock, y_mom, "IPC_TOTAL_INDEX", horizon=12)

    cum_base = np.cumsum(res_base.point.to_numpy(dtype=float))
    cum_shock = np.cumsum(res_shock.point.to_numpy(dtype=float))
    # La fiecare orizont ancora (1, 3, 6, 12), cumulul prognozat sub soc pozitiv >= baza
    for h in (1, 3, 6, 12):
        assert cum_shock[h - 1] >= cum_base[h - 1] - 1e-5


@pytest.mark.parametrize("q_cls", [QuantileRandomForestForecaster, QuantileGBDTForecaster])
def test_quantile_models_non_crossing(q_cls):
    panel = _make_ml_panel(132)
    y_mom = safe_dlog_pct(panel["IPC_TOTAL_INDEX"]).dropna()

    model = q_cls()
    res = model.fit_predict_panel(panel, y_mom, "IPC_TOTAL_INDEX", horizon=12)
    assert res.quantiles is not None
    assert list(res.quantiles.columns) == list(QUANTILE_LEVELS)

    q_vals = res.quantiles.to_numpy(dtype=float)
    assert np.isfinite(q_vals).all()
    # Non-crossing strict pe fiecare luna din orizont: q05 <= q10 <= ... <= q95
    diffs = np.diff(q_vals, axis=1)
    assert (diffs >= -1e-9).all()
