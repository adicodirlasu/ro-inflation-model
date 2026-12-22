"""Teste unitare pentru cele 3 rafinari: LightGBM nativ, CORE_SERV Wage NKPC si Scenarii de stres."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from inflation_ro.config_schemas import load_yaml
from inflation_ro.ingestion.forward_curves import load_forward_curves
from inflation_ro.models.econometric import ServicesWageNKPCForecaster
from inflation_ro.models.ml._features import _check_lightgbm_available, is_lightgbm_native, make_gbdt_regressor
from inflation_ro.monthly_refresh import compute_scenario_revisions, write_monthly_refresh_summary
from inflation_ro.preprocessing.target_transforms import index_to_mom_log, index_to_yoy
from inflation_ro.reporting import select_key_forecast_dates
from inflation_ro.uncertainty import plot_scenario_comparison

GEMINI_ROOT = Path(__file__).resolve().parents[1]


def _make_services_panel() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    idx = pd.period_range("2012-01", "2026-10", freq="M")
    n = len(idx)

    # Servicii accelereaza spre ~10% YoY pe finalul esantionului, in timp ce salariul incetineste la ~4%
    serv_mom = np.full(n, 0.32, dtype=float)
    serv_mom[-36:-12] = 0.72
    serv_mom[-12:] = 0.82 + 0.05 * rng.standard_normal(12)
    serv_idx = 100.0 * np.exp(np.cumsum(serv_mom / 100.0))

    wage_mom = np.full(n, 0.70, dtype=float)
    wage_mom[-18:] = 0.33  # ~4% YoY racire salariala
    wage = 2200.0 * np.exp(np.cumsum(wage_mom / 100.0))

    cfa = np.full(n, 3.8, dtype=float)
    cfa[-36:-12] = 6.0
    cfa[-12:] = 5.0  # Anticipatii ancorate mai jos decat 10% servicii

    eurron = 4.45 * np.exp(np.cumsum(np.full(n, 0.001, dtype=float)))
    ei_serv = 10.0 + 4.0 * np.sin(np.arange(n) / 10.0)

    return pd.DataFrame(
        {
            "CORE_SERV_INDEX": serv_idx,
            "RO_NET_WAGE": wage,
            "CFA_INFLATION_12M": cfa,
            "EURRON": eurron,
            "EI_SERV_PRICE_EXP": ei_serv,
        },
        index=idx,
    )


def test_native_lightgbm_enabled():
    assert _check_lightgbm_available() is True
    assert is_lightgbm_native() is True
    gbdt = make_gbdt_regressor(monotone_constraints=[1, 0, -1])
    assert type(gbdt).__name__ == "LGBMRegressor"


def test_services_wage_nkpc_fit_predict_and_cooling():
    panel = _make_services_panel()
    hist_idx = panel["CORE_SERV_INDEX"]
    y_mom = index_to_mom_log(hist_idx).dropna()
    model = ServicesWageNKPCForecaster()

    res_base = model.fit_predict_panel(panel, y_mom, "CORE_SERV_INDEX", horizon=24)
    assert len(res_base.point) == 24
    assert res_base.point.isna().sum() == 0
    assert res_base.std is not None and (res_base.std > 0).all()

    # Reconstituim indicele si verificam dezinflatia in anul 2 fata de nivelul de start (~10%)
    fut_levels = float(hist_idx.iloc[-1]) * np.exp(np.cumsum(res_base.point.to_numpy(dtype=float) / 100.0))
    full_idx = pd.concat([hist_idx, pd.Series(fut_levels, index=res_base.point.index)])
    full_yoy = index_to_yoy(full_idx).dropna()
    start_yoy = float(full_yoy.loc[hist_idx.index[-1]])
    end_yoy = float(full_yoy.loc[res_base.point.index[-1]])
    assert end_yoy < start_yoy - 1.5

    # Soc pozitiv pe EURRON si CFA trebuie sa ridice prognoza
    fut_idx = res_base.point.index
    fut_shock = pd.DataFrame(
        {
            "EURRON": float(panel["EURRON"].iloc[-1]) * (1.05 ** (np.arange(1, 25) / 12.0)),
            "CFA_INFLATION_12M": np.full(24, 7.5),
        },
        index=fut_idx,
    )
    res_shock = model.fit_predict_panel(panel, y_mom, "CORE_SERV_INDEX", horizon=24, future_exog=fut_shock)
    assert float(res_shock.point.sum()) > float(res_base.point.sum())


def test_forward_curves_scenario_shocks_ordering():
    manual_dir = GEMINI_ROOT / "data" / "manual"
    scen_dir = GEMINI_ROOT / "config" / "scenarios"
    base_cfg = load_yaml(scen_dir / "baseline.yaml")
    adv_cfg = load_yaml(scen_dir / "adverse_energy.yaml")
    dis_cfg = load_yaml(scen_dir / "disinflation_fast.yaml")

    last_p = pd.Period("2026-10", "M")
    last_row = pd.Series({"EURRON": 5.34, "USDRON": 4.95})

    fwd_base = load_forward_curves(manual_dir, last_p, horizon=24, scenario_cfg=base_cfg, last_panel_row=last_row)
    fwd_base_plain = load_forward_curves(
        manual_dir,
        last_p,
        horizon=24,
        scenario_cfg={"exogenous_assumptions": {"eurron_annual_drift_pct": 1.0}},
        last_panel_row=last_row,
    )
    pd.testing.assert_frame_equal(fwd_base, fwd_base_plain)

    fwd_adv = load_forward_curves(manual_dir, last_p, horizon=24, scenario_cfg=adv_cfg, last_panel_row=last_row)
    fwd_dis = load_forward_curves(manual_dir, last_p, horizon=24, scenario_cfg=dis_cfg, last_panel_row=last_row)

    for col in ("BRENT", "TTF", "EEX_BASE_M1", "EURRON", "CFA_INFLATION_12M"):
        if col in fwd_base.columns:
            assert (fwd_adv[col].iloc[2:] > fwd_base[col].iloc[2:]).all(), f"{col}: adv <= base"
            assert (fwd_base[col].iloc[2:] > fwd_dis[col].iloc[2:]).all(), f"{col}: base <= dis"


def test_scenario_comparison_chart_render(tmp_path):
    idx = pd.period_range("2024-01", "2026-10", freq="M")
    panel = pd.DataFrame(
        {
            "IPC_TOTAL_INDEX": 100.0 * np.exp(np.cumsum(np.full(len(idx), 0.0045))),
            "CORE2_AJUSTAT_INDEX": 100.0 * np.exp(np.cumsum(np.full(len(idx), 0.0040))),
        },
        index=idx,
    )
    fut_p = [str(p) for p in pd.period_range("2026-11", periods=24, freq="M")]
    rows = []
    for tgt in ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX"):
        for sc, shift in (("baseline", 0.0), ("adverse_energy", 1.2), ("disinflation_fast", -0.8)):
            for i, p_str in enumerate(fut_p):
                rows.append({"target": tgt, "scenario": sc, "period": p_str, "yoy": 5.5 - 0.08 * i + shift})
    comp_df = pd.DataFrame(rows)

    out_png = tmp_path / "scenario_cmp.png"
    res = plot_scenario_comparison(panel, comp_df, out_png)
    assert res.exists() and res.stat().st_size > 10_000


def test_select_key_forecast_dates_rolling():
    p_curr = [str(p) for p in pd.period_range("2026-11", periods=24, freq="M")]
    assert select_key_forecast_dates(p_curr) == ["2026-12", "2027-06", "2027-12", "2028-06", "2028-10"]
    assert select_key_forecast_dates(p_curr, include_penultimate=True) == [
        "2026-12",
        "2027-06",
        "2027-12",
        "2028-06",
        "2028-09",
        "2028-10",
    ]

    p_future = [str(p) for p in pd.period_range("2027-04", periods=24, freq="M")]
    assert select_key_forecast_dates(p_future) == ["2027-06", "2027-12", "2028-06", "2028-12", "2029-03"]


def test_monthly_refresh_summary_and_revisions_helper(tmp_path):
    fut_p = [str(p) for p in pd.period_range("2027-01", periods=24, freq="M")]
    rows_prev, rows_curr = [], []
    for tgt, base_val in (("IPC_TOTAL_INDEX", 5.4), ("CORE2_AJUSTAT_INDEX", 5.1)):
        for sc, sc_shift in (("baseline", 0.0), ("adverse_energy", 0.6), ("disinflation_fast", -0.4)):
            for i, per in enumerate(fut_p):
                v_prev = base_val - 0.04 * i + sc_shift
                v_curr = v_prev + (0.25 if tgt == "IPC_TOTAL_INDEX" else -0.10)
                rows_prev.append({"scenario": sc, "target": tgt, "period": per, "yoy": v_prev})
                rows_curr.append({"scenario": sc, "target": tgt, "period": per, "yoy": v_curr})

    prev_df = pd.DataFrame(rows_prev)
    curr_df = pd.DataFrame(rows_curr)
    rev = compute_scenario_revisions(prev_df, curr_df, targets=("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX"))
    assert not rev.empty
    ipc_rev = rev[rev["target"] == "IPC_TOTAL_INDEX"]["revision_pp"]
    assert np.allclose(ipc_rev.to_numpy(dtype=float), 0.25)

    out_md = tmp_path / "monthly_refresh_summary.md"
    res_p = write_monthly_refresh_summary(
        out_path=out_md,
        as_of="2027-02-15",
        metadata={"run_timestamp": "2027-02-15T10:00:00", "last_ipc_period": "2027-01", "eval_end": "2026-12"},
        source_status={"OneDrive": "OK", "Eurostat": "OK"},
        comp_df=curr_df,
        revisions_df=rev,
        doc_status={"PDF": "OK", "PPTX": "OK"},
        archive_dir=tmp_path / "history" / "2027-02",
        elapsed_s=12.4,
    )
    txt = res_p.read_text(encoding="utf-8")
    assert "as-of 2027-02-15" in txt
    assert "+0.25 pp" in txt
    assert "IPC_TOTAL_INDEX" in txt
