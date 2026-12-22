"""Unit tests pentru Faza 5: Ensembling, Reconciliere MinT-Shrink si Teste Statistice."""

from __future__ import annotations

import numpy as np
import pandas as pd

from inflation_ro.ensembling import (
    combine_convex_stacking,
    combine_dma,
    combine_equal_trimmed,
    combine_horizon_blend,
    combine_inverse_rmse,
    combine_prediction_pool,
    horizon_blend_weights,
)
from inflation_ro.evaluation.statistical_tests import (
    diebold_mariano_hln,
    giacomini_white_test,
    mincer_zarnowitz_test,
    model_confidence_set,
    pesaran_timmermann_test,
    pit_calibration_diagnostics,
)
from inflation_ro.reconciliation import (
    BOTTOM_CODES,
    build_summing_matrix,
    check_coherence_error,
    mint_reconcile,
    schafer_strimmer_shrinkage_cov,
)


def _make_synthetic_oos_preds(n_origins: int = 60, horizon: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(77)
    origins = pd.period_range("2019-01", periods=n_origins, freq="M")
    y_true = 5.0 + 2.0 * np.sin(np.arange(n_origins) / 6.0) + 0.3 * rng.standard_normal(n_origins)
    y_orig = np.roll(y_true, 1)
    y_orig[0] = 5.0

    rows = []
    # M1 precis, M2 mediu, M3 cu bias si zgomot
    specs = [("ML_ADAPTIVE_LASSO", 0.25, 0.0), ("NKPC", 0.45, 0.1), ("BVAR_SV_GLP", 0.65, -0.15)]
    for i, orig in enumerate(origins):
        tp = orig + horizon
        for m_name, noise_sd, bias in specs:
            pred = y_true[i] + bias + noise_sd * rng.standard_normal()
            rows.append(
                {
                    "target": "IPC_TOTAL_INDEX",
                    "model": m_name,
                    "origin": str(orig),
                    "target_period": str(tp),
                    "horizon": horizon,
                    "yoy_true": float(y_true[i]),
                    "yoy_pred": float(pred),
                    "yoy_origin": float(y_orig[i]),
                    "yoy_std": float(noise_sd),
                    "regime": "Test",
                }
            )
    return pd.DataFrame(rows)


def test_horizon_blend_weights_smooth_shift():
    cands = ["ML_ADAPTIVE_LASSO", "NKPC", "BVAR_SV_GLP"]
    w1 = horizon_blend_weights(1, cands)
    w24 = horizon_blend_weights(24, cands)
    assert np.isclose(sum(w1.values()), 1.0, atol=1e-9)
    assert np.isclose(sum(w24.values()), 1.0, atol=1e-9)
    assert w1["ML_ADAPTIVE_LASSO"] > w24["ML_ADAPTIVE_LASSO"]
    assert w24["BVAR_SV_GLP"] > w1["BVAR_SV_GLP"]


def test_ensembles_causal_anti_leakage_and_weights():
    preds = _make_synthetic_oos_preds(n_origins=60, horizon=3)
    cands = ["ML_ADAPTIVE_LASSO", "NKPC", "BVAR_SV_GLP"]

    cutoff = "2022-06"
    # Mutam realizarea y_true dupa cutoff -> predictiile la <= cutoff NU trebuie sa se schimbe
    preds_mut = preds.copy()
    mask_fut = pd.PeriodIndex(preds_mut["target_period"], freq="M") > pd.Period(cutoff, "M")
    preds_mut.loc[mask_fut, "yoy_true"] = 99.0

    dma1, w_dma = combine_dma(preds, "IPC_TOTAL_INDEX", cands)
    dma2, _ = combine_dma(preds_mut, "IPC_TOTAL_INDEX", cands)
    stk1, w_stk = combine_convex_stacking(preds, "IPC_TOTAL_INDEX", cands)
    stk2, _ = combine_convex_stacking(preds_mut, "IPC_TOTAL_INDEX", cands)
    pool1, w_pool = combine_prediction_pool(preds, "IPC_TOTAL_INDEX", cands)
    pool2, _ = combine_prediction_pool(preds_mut, "IPC_TOTAL_INDEX", cands)

    for df1, df2 in [(dma1, dma2), (stk1, stk2), (pool1, pool2)]:
        sub1 = df1[pd.PeriodIndex(df1["origin"], freq="M") <= pd.Period(cutoff, "M")].reset_index(drop=True)
        sub2 = df2[pd.PeriodIndex(df2["origin"], freq="M") <= pd.Period(cutoff, "M")].reset_index(drop=True)
        pd.testing.assert_series_equal(sub1["yoy_pred"], sub2["yoy_pred"])
        assert np.isfinite(df1["yoy_pred"]).all()
        assert (df1["yoy_std"] > 0).all()

    for w_df in (w_dma, w_stk, w_pool):
        w_cols = [c for c in w_df.columns if c.startswith("w_")]
        w_vals = w_df[w_cols].to_numpy(dtype=float)
        assert (w_vals >= -1e-9).all()
        assert np.allclose(w_vals.sum(axis=1), 1.0, atol=1e-6)

    eq_df = combine_equal_trimmed(preds, "IPC_TOTAL_INDEX", cands)
    inv_df = combine_inverse_rmse(preds, "IPC_TOTAL_INDEX", cands)
    hb_df = combine_horizon_blend(preds, "IPC_TOTAL_INDEX", cands)
    assert len(eq_df) == 60 and len(inv_df) == 60 and len(hb_df) == 60


def test_mint_shrink_reconciliation_10_and_13_nodes():
    w_map = {
        "CORE_FOOD_PROC": 25.44,
        "CORE_NEIG": 22.60,
        "CORE_SERV": 17.03,
        "EXOG_LFO": 5.82,
        "EXOG_FUELS": 8.38,
        "EXOG_ENERGY": 6.16,
        "EXOG_ADMIN": 7.49,
        "EXOG_TOB_ALC": 7.08,
    }
    rng = np.random.default_rng(11)

    for include_ins, expected_rows in [(False, 10), (True, 13)]:
        S, nodes = build_summing_matrix(w_map, include_ins_groups=include_ins)
        assert S.shape == (expected_rows, len(BOTTOM_CODES))
        assert len(nodes) == expected_rows

        # Simulam erori coerente + zgomot de baza pe randuri
        e_bottom = rng.standard_normal((50, 8)) * 0.4
        R = (S @ e_bottom.T).T + rng.standard_normal((50, expected_rows)) * 0.15
        W = schafer_strimmer_shrinkage_cov(R)
        eigs = np.linalg.eigvalsh(W)
        assert (eigs > 0).all()

        y_hat = np.full(expected_rows, 5.0, dtype=float)
        y_hat[0] = 6.2  # incoerenta artificiala de +1.2 pp pe IPC_TOTAL
        assert check_coherence_error(y_hat, S) > 1.0

        y_tilde, sig_tilde = mint_reconcile(y_hat, S, W)
        assert check_coherence_error(y_tilde, S) < 1e-10
        # Proprietatea MinT: suma variantelor reconciliate <= suma variantelor nereconciliate
        assert np.trace(sig_tilde) <= np.trace(W) + 1e-8


def test_statistical_tests_suite():
    rng = np.random.default_rng(2026)
    n = 100
    y_orig = 5.0 + np.cumsum(0.05 * rng.standard_normal(n))
    delta_true = 0.4 * rng.standard_normal(n)
    y_true = y_orig + delta_true

    pred_good = y_true + 0.20 * rng.standard_normal(n)
    pred_bad = y_true + 1.80 + 1.50 * rng.standard_normal(n)

    dm = diebold_mariano_hln(y_true, pred_good, pred_bad, horizon=6)
    assert dm.stat < -3.0 and dm.p_value < 0.01

    gw = giacomini_white_test(y_true, pred_good, pred_bad, horizon=6)
    assert gw.wald_stat > 5.0 and gw.p_value < 0.05

    # Regresie nebiasata: y_pred_unbiased + noise independent pe y_true -> alpha=0, beta=1
    y_pred_signal = 5.0 + 1.5 * rng.standard_normal(n)
    y_obs_unbiased = y_pred_signal + 0.25 * rng.standard_normal(n)
    mz = mincer_zarnowitz_test(y_obs_unbiased, y_pred_signal, horizon=1)
    assert abs(mz.beta - 1.0) < 0.15
    assert mz.p_value > 0.05

    pt = pesaran_timmermann_test(y_true, pred_good, y_orig)
    assert pt.stat > 2.0 and pt.p_value < 0.05 and pt.hit_rate > 0.65

    pit = pit_calibration_diagnostics(y_obs_unbiased, y_pred_signal, np.full(n, 0.25))
    assert 0.35 < pit.mean_pit < 0.65
    assert pit.ks_pvalue > 0.05
    assert np.isfinite(pit.crps) and np.isfinite(pit.lps)

    loss_df = pd.DataFrame(
        {
            "M_GOOD": (y_true - pred_good) ** 2,
            "M_MID": (y_true - (y_true + 0.8 * rng.standard_normal(n))) ** 2,
            "M_BAD": (y_true - pred_bad) ** 2,
        }
    )
    mcs = model_confidence_set(loss_df, alpha=0.10, n_boot=500, seed=42)
    assert "M_GOOD" in mcs.included_models
    assert "M_BAD" not in mcs.included_models
