"""Unit tests pentru Faza 6: Adaptive Conformal Inference, Fan Charts, 3-Level Explainability & NLP."""

from __future__ import annotations

import numpy as np
import pandas as pd

from inflation_ro.explainability import (
    ECONOMIC_BLOCKS,
    compute_bvar_irf_and_hd,
    compute_component_contributions,
    compute_grouped_shap_drivers,
    score_bnr_text,
)
from inflation_ro.models.econometric._utils import safe_dlog_pct
from inflation_ro.reconciliation import BOTTOM_CODES, NODE_TO_INDEX_COL
from inflation_ro.uncertainty import (
    apply_aci_bands_to_live_forecast,
    plot_fan_chart,
    run_causal_aci_backtest,
)


def _make_shifted_oos_series(n_origins: int = 85, horizon: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(314)
    origins = pd.period_range("2018-01", periods=n_origins, freq="M")
    # Schimbare de regim (distribution shift): volatilitate mica in prima jumatate, mare dupa
    scales = np.where(np.arange(n_origins) < 40, 0.4, 1.3)
    y_pred = 4.0 + 1.5 * np.sin(np.arange(n_origins) / 8.0)
    y_true = y_pred + scales * rng.standard_normal(n_origins)

    rows = []
    for i, o in enumerate(origins):
        rows.append(
            {
                "target": "IPC_TOTAL_INDEX",
                "model": "ENS_HORIZON_BLEND",
                "origin": str(o),
                "target_period": str(o + horizon),
                "horizon": horizon,
                "yoy_true": float(y_true[i]),
                "yoy_pred": float(y_pred[i]),
                "yoy_origin": float(y_true[max(0, i - 1)]),
                "yoy_std": 0.6,
            }
        )
    return pd.DataFrame(rows)


def test_causal_aci_coverage_and_non_crossing():
    oos = _make_shifted_oos_series(n_origins=85, horizon=3)
    cutoff = "2022-06"
    oos_mut = oos.copy()
    mask_fut = pd.PeriodIndex(oos_mut["target_period"], freq="M") > pd.Period(cutoff, "M")
    oos_mut.loc[mask_fut, "yoy_true"] = 95.0

    p1, s1 = run_causal_aci_backtest(oos, "IPC_TOTAL_INDEX", "ENS_HORIZON_BLEND")
    p2, _ = run_causal_aci_backtest(oos_mut, "IPC_TOTAL_INDEX", "ENS_HORIZON_BLEND")

    # Anti-leakage: intervalele emise pentru origin <= cutoff nu depind de date > cutoff
    sub1 = p1[pd.PeriodIndex(p1["origin"], freq="M") <= pd.Period(cutoff, "M")].reset_index(drop=True)
    sub2 = p2[pd.PeriodIndex(p2["origin"], freq="M") <= pd.Period(cutoff, "M")].reset_index(drop=True)
    pd.testing.assert_series_equal(sub1["lo80"], sub2["lo80"])
    pd.testing.assert_series_equal(sub1["hi90"], sub2["hi90"])

    # Acoperire empirica sub distribution shift in +-8 pp pentru serie scurta (85 obs)
    cov80 = float(s1[s1["nominal_pct"] == 80]["empirical_cov_pct"].iloc[0])
    cov90 = float(s1[s1["nominal_pct"] == 90]["empirical_cov_pct"].iloc[0])
    assert 72.0 <= cov80 <= 88.0
    assert 82.0 <= cov90 <= 97.0

    # Aplicare pe prognoza live 24M + non-crossing strict
    fut_p = pd.period_range("2026-11", periods=24, freq="M")
    live_df = pd.DataFrame(
        {
            "target": "IPC_TOTAL_INDEX",
            "model": "ENS_MINT_RECONCILED",
            "period": [str(p) for p in fut_p],
            "index_level": np.linspace(100.0, 110.0, 24),
            "mom_total": np.full(24, 0.4),
            "yoy": np.linspace(7.0, 4.8, 24),
            "a12": np.linspace(6.8, 5.2, 24),
        }
    )
    fan = apply_aci_bands_to_live_forecast(
        live_df, s1, "IPC_TOTAL_INDEX", "ENS_MINT_RECONCILED", "ENS_HORIZON_BLEND"
    )
    assert len(fan) == 24
    assert (fan["lo90"] <= fan["lo80"] + 1e-9).all()
    assert (fan["lo80"] <= fan["lo50"] + 1e-9).all()
    assert (fan["lo50"] <= fan["yoy"] + 1e-9).all()
    assert (fan["yoy"] <= fan["hi50"] + 1e-9).all()
    assert (fan["hi50"] <= fan["hi80"] + 1e-9).all()
    assert (fan["hi80"] <= fan["hi90"] + 1e-9).all()


def _make_synth_macro_panel(n_months: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(101)
    idx = pd.period_range("2016-01", periods=n_months, freq="M")
    t = np.arange(n_months, dtype=float)
    brent = 65.0 * np.exp(np.cumsum(0.002 + 0.04 * rng.standard_normal(n_months)))
    usdron = 4.40 * np.exp(np.cumsum(0.001 + 0.01 * rng.standard_normal(n_months)))
    eurron = 4.75 * np.exp(np.cumsum(0.001 + 0.005 * rng.standard_normal(n_months)))
    ttf = 30.0 * np.exp(np.cumsum(0.002 + 0.05 * rng.standard_normal(n_months)))
    wage = 3500.0 * np.exp(np.cumsum(0.006 + 0.005 * rng.standard_normal(n_months)))
    ipi = 100.0 * np.exp(np.cumsum(0.001 + 0.01 * rng.standard_normal(n_months)))
    retail = 100.0 * np.exp(np.cumsum(0.004 + 0.008 * rng.standard_normal(n_months)))
    robor = np.clip(3.5 + 1.2 * np.sin(t / 15.0) + 0.15 * rng.standard_normal(n_months), 1.0, 8.0)
    unemp = np.clip(5.3 + 0.3 * np.cos(t / 12.0), 3.0, 8.0)
    ea_core = 100.0 * np.exp(np.cumsum(0.002 + 0.001 * rng.standard_normal(n_months)))

    mom = (
        0.35
        + 0.03 * safe_dlog_pct(pd.Series(brent * usdron, index=idx)).fillna(0.0)
        + 0.12 * safe_dlog_pct(pd.Series(eurron, index=idx)).fillna(0.0)
        + 0.15 * rng.standard_normal(n_months)
    )
    ipc = 100.0 * np.exp(np.cumsum(mom.to_numpy() / 100.0))

    df = pd.DataFrame(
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
            "RO_PPI": 3.0 * np.sin(t / 9.0),
            "CFA_INFLATION_12M": np.full(n_months, 4.5),
            "EA_HICP_TOT_X_NRG_FOOD": ea_core,
            "EI_ESI": 100.0 + 3.0 * np.sin(t / 12.0),
        },
        index=idx,
    )
    for code in BOTTOM_CODES:
        df[NODE_TO_INDEX_COL[code]] = ipc * np.exp(0.001 * rng.standard_normal(n_months).cumsum())
    return df


def test_grouped_shap_and_bvar_irf_hd_efficiency():
    panel = _make_synth_macro_panel(120)
    y_mom = safe_dlog_pct(panel["IPC_TOTAL_INDEX"]).dropna()

    shap_df = compute_grouped_shap_drivers(panel, y_mom, "IPC_TOTAL_INDEX", horizons=(3, 12))
    assert not shap_df.empty
    for h_val in (3, 12):
        sub = shap_df[shap_df["horizon"] == h_val]
        assert set(sub["block"]) == set(ECONOMIC_BLOCKS.keys())
        base_v = float(sub["base_value_yoy"].iloc[0])
        pred_v = float(sub["pred_yoy"].iloc[0])
        sum_phi = float(sub["shap_yoy_pp"].sum())
        assert abs((base_v + sum_phi) - pred_v) < 1e-6

    irf_df, hd_df = compute_bvar_irf_and_hd(panel, y_mom, "IPC_TOTAL_INDEX", horizon=12, hd_months=24)
    assert not irf_df.empty and not hd_df.empty
    assert "EURRON +3%" in set(irf_df["shock_label"])
    assert np.isfinite(irf_df["yoy_impact_pp"]).all()

    shock_cols = [c for c in hd_df.columns if c.startswith("shock_")]
    reconstructed = hd_df["baseline_deterministic"] + hd_df[shock_cols].sum(axis=1)
    max_hd_err = float(np.max(np.abs(reconstructed - hd_df["target_sa_realized"])))
    assert max_hd_err < 1e-6


def test_component_contributions_and_nlp_and_plot(tmp_path):
    panel = _make_synth_macro_panel(60)
    w_map = {c: 12.5 for c in BOTTOM_CODES}
    fallback_w = {"2024": w_map, "2025": w_map, "2026": w_map}
    fut_p = pd.period_range(panel.index[-1] + 1, periods=12, freq="M")

    rows = []
    for p in fut_p:
        rows.append(
            {
                "target": "IPC_TOTAL_INDEX",
                "model": "ENS_MINT_RECONCILED",
                "period": str(p),
                "index_level": 110.0,
                "mom_total": 0.5,
                "yoy": 6.0,
                "a12": 6.0,
            }
        )
        for c in BOTTOM_CODES:
            rows.append(
                {
                    "target": NODE_TO_INDEX_COL[c],
                    "model": "ENS_MINT_RECONCILED",
                    "period": str(p),
                    "index_level": 110.0,
                    "mom_total": 0.5,
                    "yoy": 6.0,
                    "a12": 6.0,
                }
            )
    live_df = pd.DataFrame(rows)
    contrib = compute_component_contributions(live_df, panel, None, fallback_w)
    assert not contrib.empty
    sums_yoy = contrib.groupby("period")["contrib_yoy_pp"].sum()
    assert np.allclose(sums_yoy.to_numpy(), 6.0, atol=1e-6)

    hawk = score_bnr_text("Consiliul BNR constata presiuni inflationiste persistente si riscuri in sus.")
    dove = score_bnr_text("Banca centrala anticipeaza dezinflatie rapida si temperarea inflatiei.")
    assert hawk["net_inflation_tone"] > 0.5
    assert dove["net_inflation_tone"] < -0.5

    hist_yoy = pd.Series([5.2, 5.5, 5.8, 6.1], index=panel.index[-4:])
    fan_df = pd.DataFrame(
        {
            "period": [str(p) for p in fut_p],
            "yoy": np.linspace(6.0, 4.5, 12),
            "lo50": np.linspace(5.4, 3.8, 12),
            "hi50": np.linspace(6.6, 5.2, 12),
            "lo80": np.linspace(4.8, 3.1, 12),
            "hi80": np.linspace(7.2, 5.9, 12),
            "lo90": np.linspace(4.4, 2.7, 12),
            "hi90": np.linspace(7.6, 6.3, 12),
        }
    )
    png = plot_fan_chart(hist_yoy, fan_df, "Test Fan Chart", tmp_path / "fan.png")
    assert png.exists() and png.stat().st_size > 1024
