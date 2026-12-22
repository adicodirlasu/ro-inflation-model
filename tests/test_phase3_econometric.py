"""Unit tests pentru suita econometrica, exogene, bridge si agregare bottom-up (Faza 3)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from inflation_ro.config_schemas import load_and_validate_configs, load_yaml
from inflation_ro.evaluation.backtest import (
    COMPONENT_INDEX_TO_CODE,
    aggregate_bottom_up_components,
)
from inflation_ro.features.pipeline import InflationFeaturePipeline
from inflation_ro.ingestion.forward_curves import load_forward_curves
from inflation_ro.models.base import ForecastResult
from inflation_ro.models.bridge import IPCHICPBridgeModel
from inflation_ro.models.econometric import (
    ARDLECMForecaster,
    BVARSVForecaster,
    HybridNKPCForecaster,
    NARDLForecaster,
    RADFMForecaster,
    UMIDASForecaster,
)
from inflation_ro.models.econometric._utils import safe_dlog_pct
from inflation_ro.models.exogenous import (
    AdministeredModel,
    EnergyScenarioModel,
    FuelsModel,
    LFOModel,
    TobaccoAlcoholModel,
)


def _make_synthetic_panel(n_months: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    idx = pd.period_range("2016-01", periods=n_months, freq="M")
    t = np.arange(n_months, dtype=float)
    seas = 0.25 * np.sin(2.0 * np.pi * t / 12.0)

    brent = 65.0 * np.exp(np.cumsum(0.002 + 0.04 * rng.standard_normal(n_months)))
    ttf = 30.0 * np.exp(np.cumsum(0.003 + 0.05 * rng.standard_normal(n_months)))
    eex = 85.0 * np.exp(np.cumsum(0.003 + 0.04 * rng.standard_normal(n_months)))
    matif = 210.0 * np.exp(np.cumsum(0.002 + 0.03 * rng.standard_normal(n_months)))
    eurron = 4.75 * np.exp(np.cumsum(0.0008 + 0.004 * rng.standard_normal(n_months)))
    usdron = 4.35 * np.exp(np.cumsum(0.0010 + 0.008 * rng.standard_normal(n_months)))
    wage = 3500.0 * np.exp(np.cumsum(0.006 + 0.005 * rng.standard_normal(n_months)))
    ipi = 100.0 * np.exp(np.cumsum(0.001 + 0.01 * rng.standard_normal(n_months)))
    retail = 100.0 * np.exp(np.cumsum(0.004 + 0.008 * rng.standard_normal(n_months)))
    robor = np.clip(3.5 + 1.5 * np.sin(t / 18.0) + np.cumsum(0.05 * rng.standard_normal(n_months)), 1.0, 9.0)
    unemp = np.clip(5.5 + 0.4 * np.cos(t / 14.0) + 0.1 * rng.standard_normal(n_months), 3.0, 8.5)
    # RO_PPI este YoY % si poate fi negativ
    ro_ppi = 4.0 * np.sin(t / 10.0) - 1.0 + 0.5 * rng.standard_normal(n_months)
    cfa = np.clip(4.5 + 0.8 * np.sin(t / 12.0), 1.5, 9.0)
    ea_core = 100.0 * np.exp(np.cumsum(0.002 + 0.001 * rng.standard_normal(n_months)))

    # Componente si agregate
    core_food = 100.0 * np.exp(np.cumsum(0.0035 + 0.002 * rng.standard_normal(n_months)))
    core_neig = 100.0 * np.exp(np.cumsum(0.0025 + 0.0015 * rng.standard_normal(n_months)))
    core_serv = 100.0 * np.exp(np.cumsum(0.0040 + 0.0018 * rng.standard_normal(n_months)))
    exog_lfo = 100.0 * np.exp(np.cumsum((0.003 + 0.015 * seas) + 0.012 * rng.standard_normal(n_months)))
    exog_fuels = 100.0 * np.exp(np.cumsum(0.003 + 0.010 * rng.standard_normal(n_months)))
    exog_energy = 100.0 * np.exp(np.cumsum(0.004 + 0.008 * rng.standard_normal(n_months)))
    exog_admin = 100.0 * np.exp(np.cumsum(0.002 + 0.003 * rng.standard_normal(n_months)))
    exog_tob = 100.0 * np.exp(np.cumsum(0.0045 + 0.004 * rng.standard_normal(n_months)))

    core2 = 0.35 * core_food + 0.35 * core_neig + 0.30 * core_serv
    ipc = (
        0.62 * core2
        + 0.06 * exog_lfo
        + 0.08 * exog_fuels
        + 0.10 * exog_energy
        + 0.07 * exog_admin
        + 0.07 * exog_tob
    )
    ro_hicp = ipc * np.exp(0.0005 * np.arange(n_months) + 0.002 * seas)
    iapc_core = core2 * np.exp(0.0004 * np.arange(n_months))

    df = pd.DataFrame(
        {
            "IPC_TOTAL_INDEX": ipc,
            "CORE2_AJUSTAT_INDEX": core2,
            "CORE_FOOD_PROC_INDEX": core_food,
            "CORE_NEIG_INDEX": core_neig,
            "CORE_SERV_INDEX": core_serv,
            "EXOG_LFO_INDEX": exog_lfo,
            "EXOG_FUELS_INDEX": exog_fuels,
            "EXOG_ENERGY_INDEX": exog_energy,
            "EXOG_ADMIN_INDEX": exog_admin,
            "EXOG_TOB_ALC_INDEX": exog_tob,
            "RO_HICP_INDEX": ro_hicp,
            "IAPC_CORE_INDEX": iapc_core,
            "BRENT": brent,
            "TTF": ttf,
            "EEX_BASE_M1": eex,
            "MATIF_GRAU": matif,
            "EURRON": eurron,
            "USDRON": usdron,
            "RO_NET_WAGE": wage,
            "RO_IPI_INDEX": ipi,
            "RO_RETAIL_INDEX": retail,
            "ROBOR_3M": robor,
            "RO_UNEMPLOYMENT_SA": unemp,
            "RO_PPI": ro_ppi,
            "CFA_INFLATION_12M": cfa,
            "EA_HICP_TOT_X_NRG_FOOD": ea_core,
            "EI_ESI": 100.0 + 4.0 * np.sin(t / 15.0),
            "EI_INDU_PRICE_EXP": 10.0 + 3.0 * np.cos(t / 12.0),
            "EI_SERV_PRICE_EXP": 12.0 + 2.5 * np.sin(t / 10.0),
            "EI_RETA_PRICE_EXP": 15.0 + 3.0 * np.sin(t / 14.0),
        },
        index=idx,
    )
    return df


def _make_future_exog(panel: pd.DataFrame, horizon: int = 12) -> pd.DataFrame:
    last_p = panel.index[-1]
    fut_idx = pd.period_range(last_p + 1, periods=horizon, freq="M")
    last = panel.iloc[-1]
    data = {}
    for col in ["BRENT", "TTF", "EEX_BASE_M1", "MATIF_GRAU", "EURRON", "USDRON", "CFA_INFLATION_12M", "ROBOR_3M"]:
        data[col] = np.full(horizon, float(last[col]), dtype=float)
    return pd.DataFrame(data, index=fut_idx)


def test_ro_ppi_negative_safe_in_feature_pipeline():
    panel = _make_synthetic_panel(60)
    # Garantam valori negative in RO_PPI
    panel.loc[panel.index[10:20], "RO_PPI"] = -4.5
    target_mom = safe_dlog_pct(panel["IPC_TOTAL_INDEX"]).fillna(0.0)
    pipe = InflationFeaturePipeline()
    pipe.fit(panel, target_mom)
    feats = pipe.transform(panel, target_mom)
    assert "RO_PPI_lag1" in feats.columns
    assert "d_RO_PPI_lag1" in feats.columns
    assert "pipeline_pressure_lag1" in feats.columns
    assert np.isfinite(feats["RO_PPI_lag1"].iloc[-1])
    assert np.isfinite(feats["d_RO_PPI_lag1"].iloc[-1])


@pytest.mark.parametrize(
    "model_cls",
    [
        HybridNKPCForecaster,
        ARDLECMForecaster,
        NARDLForecaster,
        UMIDASForecaster,
        RADFMForecaster,
    ],
)
def test_econometric_forecasters_fit_predict(model_cls):
    panel = _make_synthetic_panel(120)
    # Simulam ragged edge (ultimele 2 luni lipsa pe serii macro/anchetă) pentru a testa robustetea RA-DFM / MIDAS
    panel_ragged = panel.copy()
    panel_ragged.iloc[-2:, panel_ragged.columns.get_indexer(["RO_NET_WAGE", "RO_IPI_INDEX", "EI_ESI"])] = np.nan

    target_mom = safe_dlog_pct(panel["CORE2_AJUSTAT_INDEX"]).dropna()
    fut_exog = _make_future_exog(panel, horizon=12)

    model = model_cls()
    res = model.fit_predict_panel(
        panel_train=panel_ragged,
        target_mom_train=target_mom,
        target_col="CORE2_AJUSTAT_INDEX",
        horizon=12,
        future_exog=fut_exog,
    )
    assert len(res.point) == 12
    assert res.point.isna().sum() == 0
    assert (res.point.abs() < 20.0).all()
    assert res.std is not None and (res.std > 0).all()


def test_bvar_sv_and_waggoner_zha_conditioning():
    panel = _make_synthetic_panel(120)
    target_mom = safe_dlog_pct(panel["IPC_TOTAL_INDEX"]).dropna()
    model = BVARSVForecaster(lags=3, n_draws=100, seed=7)

    # 1. Verificam proprietatea matematica Waggoner-Zha direct pe sistemul estimat
    y_sa = target_mom.copy()
    var_df, _ = model._prepare_var_system(panel, y_sa)
    Y_mat = var_df.to_numpy(dtype=float)
    weights = np.ones(len(var_df), dtype=float)
    B, _resid, cov_sv, _X = model._fit_minnesota_ridge(Y_mat, weights, 0.25)

    horizon = 6
    n_vars = Y_mat.shape[1]
    cond_targets = np.zeros((horizon, n_vars), dtype=float)
    cond_mask = np.zeros((horizon, n_vars), dtype=bool)
    # Impunem traiectorie explicită pentru variabila 1 (EURRON)
    imposed_path = np.array([1.2, 0.8, 0.5, 0.3, 0.2, 0.1])
    cond_targets[:, 1] = imposed_path
    cond_mask[:, 1] = True

    mean_target, std_target = model._apply_waggoner_zha_conditioning(
        B, cov_sv, Y_mat, cond_targets, cond_mask, horizon
    )
    assert len(mean_target) == horizon
    assert np.all(np.isfinite(mean_target))
    assert np.all(std_target > 0)

    # 2. Verificam ca prognoza cu soc puternic in future_exog (BRENT + EURRON) difera de cea neconditionata
    res_uncond = model.fit_predict_panel(panel, target_mom, "IPC_TOTAL_INDEX", horizon=12, future_exog=None)
    fut_shock = _make_future_exog(panel, horizon=12)
    fut_shock["BRENT"] = fut_shock["BRENT"] * np.linspace(1.15, 1.50, 12)
    fut_shock["EURRON"] = fut_shock["EURRON"] * np.linspace(1.03, 1.08, 12)
    res_cond = model.fit_predict_panel(panel, target_mom, "IPC_TOTAL_INDEX", horizon=12, future_exog=fut_shock)

    assert len(res_cond.point) == 12
    assert np.max(np.abs(res_cond.point.to_numpy() - res_uncond.point.to_numpy())) > 1e-3
    assert np.all(res_cond.std.to_numpy() > 0)
    assert res_cond.std.mean() <= res_uncond.std.mean() + 0.02


@pytest.mark.parametrize(
    "model_cls,target_col",
    [
        (LFOModel, "EXOG_LFO_INDEX"),
        (FuelsModel, "EXOG_FUELS_INDEX"),
        (EnergyScenarioModel, "EXOG_ENERGY_INDEX"),
        (AdministeredModel, "EXOG_ADMIN_INDEX"),
        (TobaccoAlcoholModel, "EXOG_TOB_ALC_INDEX"),
        (IPCHICPBridgeModel, "RO_HICP_INDEX"),
        (IPCHICPBridgeModel, "IAPC_CORE_INDEX"),
    ],
)
def test_exogenous_and_bridge_models(model_cls, target_col):
    panel = _make_synthetic_panel(120)
    target_mom = safe_dlog_pct(panel[target_col]).dropna()
    fut_exog = _make_future_exog(panel, horizon=12)

    model = model_cls()
    res = model.fit_predict_panel(panel, target_mom, target_col, horizon=12, future_exog=fut_exog)
    assert len(res.point) == 12
    assert res.point.isna().sum() == 0
    assert (res.point.abs() < 25.0).all()
    assert res.std is not None and (res.std > 0).all()


def test_bottom_up_aggregation():
    panel = _make_synthetic_panel(120)
    gemini_dir = Path(__file__).resolve().parents[1]
    configs = load_and_validate_configs(gemini_dir / "config")

    fut_idx = pd.period_range(panel.index[-1] + 1, periods=12, freq="M")
    comp_forecasts = {
        code: ForecastResult(
            model_name="TEST",
            point=pd.Series(0.5, index=fut_idx),
            std=pd.Series(0.2, index=fut_idx),
        )
        for code in COMPONENT_INDEX_TO_CODE.values()
    }
    comp_hist_map = {
        code: panel[col].dropna().astype(float) for col, code in COMPONENT_INDEX_TO_CODE.items()
    }
    res_agg = aggregate_bottom_up_components(
        comp_forecasts=comp_forecasts,
        comp_hist_indices=comp_hist_map,
        weights_history=None,
        fallback_weights=configs.hierarchy.annual_ipc_weights,
        subset_codes=list(COMPONENT_INDEX_TO_CODE.values()),
        name="BU_TEST",
    )
    assert len(res_agg.point) == 12
    assert np.allclose(res_agg.point.to_numpy(), 0.5, atol=1e-6)


def test_load_forward_curves_on_manual_data():
    gemini_dir = Path(__file__).resolve().parents[1]
    manual_dir = gemini_dir / "data" / "manual"
    if not manual_dir.exists():
        pytest.skip("Directorul Gemini/data/manual nu exista.")
    scenario_cfg = load_yaml(gemini_dir / "config" / "scenarios" / "baseline.yaml")
    fut_df = load_forward_curves(
        manual_dir=manual_dir,
        last_period=pd.Period("2026-10", "M"),
        horizon=24,
        scenario_cfg=scenario_cfg,
    )
    assert len(fut_df) == 24
    for col in ["BRENT", "TTF", "EEX_BASE_M1", "MATIF_GRAU", "CFA_INFLATION_12M"]:
        assert col in fut_df.columns
        assert fut_df[col].notna().all()
        assert (fut_df[col] > 0).all()
