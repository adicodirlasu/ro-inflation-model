"""Arhitecturi hibride Econometrie + ML: Macroeconomic Random Forest (MRF) si NKPC + Residual Boosting."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    ridge_fit,
    safe_dlog_pct,
    seasonal_series_for_index,
)
from inflation_ro.models.econometric.nkpc import HybridNKPCForecaster
from inflation_ro.models.ml._features import (
    ANCHOR_HORIZONS,
    apply_forward_to_origin_row,
    build_direct_cumulative_target,
    build_ml_feature_matrix,
    make_gbdt_regressor,
    reconstruct_monthly_from_anchors,
)

MACRO_LINEAR_COLS: Sequence[str] = (
    "y_sa_lag0",
    "y_sa_ma3",
    "cfa_exp_m",
    "d_eurron",
    "d_brent_ron",
    "d_wage",
)


class MacroRandomForestForecaster(BasePanelForecaster):
    """
    Macroeconomic Random Forest — MRF (Goulet Coulombe, 2024):
    Arborii partitioneaza regimul macroeconomic `S_t`, iar in fiecare frunza se estimeaza o regresie
    liniara Ridge pe ecuatia economica `X_macro`, pastrand extrapolarea liniara corecta.
    """

    def __init__(
        self,
        n_trees: int = 25,
        max_depth: int = 2,
        min_samples_leaf: int = 20,
        ridge_alpha: float = 15.0,
        seed: int = 42,
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.ridge_alpha = ridge_alpha
        self.seed = seed
        self.name = "ML_MACRO_RF"

    def _fit_predict_mrf_anchor(
        self,
        S_tr: np.ndarray,
        Xm_tr: np.ndarray,
        y_tr: np.ndarray,
        s_orig: np.ndarray,
        xm_orig: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[float, float, float]:
        n_obs = len(y_tr)
        # Regresie liniara globala ca fallback pentru frunze prea mici
        g_int, g_beta = ridge_fit(Xm_tr, y_tr, alpha=self.ridge_alpha)

        preds = []
        for _b in range(self.n_trees):
            boot_idx = rng.integers(0, n_obs, size=n_obs)
            Sb = S_tr[boot_idx]
            Xmb = Xm_tr[boot_idx]
            yb = y_tr[boot_idx]

            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=0.7,
                random_state=int(rng.integers(0, 1_000_000)),
            )
            tree.fit(Sb, yb)
            leaf_id_orig = int(tree.apply(s_orig[None, :])[0])
            leaf_ids_tr = tree.apply(Sb)
            mask = leaf_ids_tr == leaf_id_orig

            if mask.sum() >= 10:
                b0, bb = ridge_fit(Xmb[mask], yb[mask], alpha=self.ridge_alpha)
                pred_b = float(b0 + np.dot(xm_orig, bb))
            else:
                pred_b = float(g_int + np.dot(xm_orig, g_beta))
            preds.append(pred_b)

        pred_mean = float(np.clip(np.mean(preds), -10.0, 15.0))
        disp_std = float(np.std(preds, ddof=1)) if len(preds) > 1 else 0.15
        global_resid = float(np.std(y_tr - (g_int + Xm_tr @ g_beta), ddof=1))
        return pred_mean, global_resid, disp_std

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 48:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = pd.period_range(idx[-1] + 1, periods=horizon, freq="M")
        df_p = panel_train.reindex(idx)

        X_df, _mono = build_ml_feature_matrix(panel_train, y_sa)
        col_names = list(X_df.columns)
        macro_cols = [c for c in MACRO_LINEAR_COLS if c in X_df.columns]
        macro_indices = [col_names.index(c) for c in macro_cols]

        S_all = X_df.to_numpy(dtype=float)
        Xm_all = X_df[macro_cols].to_numpy(dtype=float)
        s_orig_base = S_all[-1].copy()
        fallback_mean = float(y_sa.iloc[-12:].mean())

        anchors: Sequence[int] = [h for h in ANCHOR_HORIZONS if h <= horizon]
        if not anchors:
            anchors = [horizon]
        elif horizon > anchors[-1]:
            anchors = list(anchors) + [horizon]

        rng = np.random.default_rng(self.seed)
        anchor_preds: Dict[int, float] = {}
        anchor_stds: Dict[int, float] = {}

        for h in anchors:
            y_cum = build_direct_cumulative_target(y_sa, h)
            valid = y_cum.notna().to_numpy()
            if valid.sum() < 36:
                continue
            S_tr = S_all[valid]
            Xm_tr = Xm_all[valid]
            y_tr = y_cum.to_numpy(dtype=float)[valid]
            s_orig = apply_forward_to_origin_row(s_orig_base, col_names, df_p, future_exog, h)
            xm_orig = s_orig[macro_indices]

            pred_h, r_std, d_std = self._fit_predict_mrf_anchor(S_tr, Xm_tr, y_tr, s_orig, xm_orig, rng)
            anchor_preds[h] = pred_h
            anchor_stds[h] = float(np.hypot(r_std * np.sqrt(min(h, 6)), d_std))

        preds_sa = reconstruct_monthly_from_anchors(anchor_preds, horizon, fallback_mean)
        if anchor_stds:
            hs_s = np.asarray(sorted(anchor_stds.keys()), dtype=float)
            vs_s = np.asarray([anchor_stds[int(h)] for h in hs_s], dtype=float)
            std_path = np.interp(np.arange(1, horizon + 1, dtype=float), hs_s, vs_s)
        else:
            std_path = np.full(horizon, 0.35, dtype=float)
        std_path = np.maximum(std_path, 0.12)

        point = pd.Series(preds_sa, index=fut_idx, name=self.name) + seasonal_series_for_index(fut_idx, seas_eff)
        return ForecastResult(model_name=self.name, point=point, std=pd.Series(std_path, index=fut_idx))


class ResidualBoostingForecaster(BasePanelForecaster):
    """
    Baseline Econometric (HybridNKPC) + ML Residual Boosting:
    Etapa 1: NKPC capteaza transmisia structurala si revine lin la tinta/ancora pe 13..24M.
    Etapa 2: GBDT constrans invata doar reziduul non-liniar pe orizontul tactic (1..12M),
             cu amortizare exponentiala spre zero pentru h > 6.
    """

    def __init__(
        self,
        ridge_alpha: float = 6.0,
        gbdt_reg_lambda: float = 10.0,
        seed: int = 42,
    ):
        self._nkpc = HybridNKPCForecaster(ridge_alpha=ridge_alpha)
        self.gbdt_reg_lambda = gbdt_reg_lambda
        self.seed = seed
        self.name = "ML_RESID_BOOST"

    def _in_sample_nkpc_residuals(
        self,
        panel_train: pd.DataFrame,
        y_sa: pd.Series,
    ) -> pd.Series:
        """Calculeaza rapid reziduurile lineare ale nucleului NKPC pe fereastra de training."""
        idx = y_sa.index
        df_p = panel_train.reindex(idx)
        d_eur = (
            safe_dlog_pct(df_p["EURRON"]).fillna(0.0)
            if "EURRON" in df_p.columns
            else pd.Series(0.0, index=idx)
        )
        d_wage = (
            safe_dlog_pct(df_p["RO_NET_WAGE"]).fillna(0.0)
            if "RO_NET_WAGE" in df_p.columns
            else pd.Series(0.0, index=idx)
        )
        cfa_m = (
            (pd.to_numeric(df_p["CFA_INFLATION_12M"], errors="coerce").ffill(limit=3) / 12.0)
            if "CFA_INFLATION_12M" in df_p.columns
            else y_sa.rolling(12, min_periods=1).mean()
        )
        ppi_m = (
            (pd.to_numeric(df_p["RO_PPI"], errors="coerce").ffill(limit=3) / 12.0)
            if "RO_PPI" in df_p.columns
            else pd.Series(0.0, index=idx)
        )
        yoy_proxy = y_sa.rolling(12, min_periods=1).sum()
        high_reg = (yoy_proxy > 4.0).astype(float)

        X_nk = pd.DataFrame(
            {
                "ar1": y_sa.shift(1),
                "ar2": y_sa.shift(2),
                "ar3": y_sa.shift(3),
                "exp_lag1": cfa_m.shift(1),
                "d_eur_lag1": d_eur.shift(1),
                "erpt_high": (d_eur * high_reg).shift(1),
                "d_wage_lag2": d_wage.shift(2),
                "ppi_m_lag1": ppi_m.shift(1),
            },
            index=idx,
        ).fillna(0.0)
        X_arr = X_nk.to_numpy(dtype=float)
        y_arr = y_sa.to_numpy(dtype=float)
        b0, beta = ridge_fit(X_arr, y_arr, alpha=6.0)
        resid = y_arr - (b0 + X_arr @ beta)
        return pd.Series(resid, index=idx, dtype=float)

    def fit_predict_panel(
        self,
        panel_train: pd.DataFrame,
        target_mom_train: pd.Series,
        target_col: str,
        horizon: int,
        future_exog: Optional[pd.DataFrame] = None,
    ) -> ForecastResult:
        y = target_mom_train.dropna().astype(float)
        if len(y) < 48:
            fb = AtkesonOhanianForecaster(12).fit_predict(y, horizon)
            return ForecastResult(model_name=self.name, point=fb.point, std=fb.std)

        # Etapa 1: Prognoza structurala NKPC
        nk_fc = self._nkpc.fit_predict_panel(panel_train, y, target_col, horizon, future_exog=future_exog)

        idx = y.index
        seas_eff = estimate_seasonal_effects(y)
        y_sa = y - seasonal_series_for_index(idx, seas_eff)
        fut_idx = nk_fc.point.index
        df_p = panel_train.reindex(idx)

        resid_sa = self._in_sample_nkpc_residuals(panel_train, y_sa)
        X_df, mono_vec = build_ml_feature_matrix(panel_train, y_sa)
        col_names = list(X_df.columns)
        X_all = X_df.to_numpy(dtype=float)
        x_orig_base = X_all[-1].copy()

        tactical_anchors = [h for h in (1, 3, 6, 12) if h <= horizon]
        if not tactical_anchors:
            tactical_anchors = [min(horizon, 1)]

        anchor_res_preds: Dict[int, float] = {}
        for h in tactical_anchors:
            e_cum = build_direct_cumulative_target(resid_sa, h)
            valid = e_cum.notna().to_numpy()
            if valid.sum() < 30:
                continue
            X_tr = X_all[valid]
            e_tr = e_cum.to_numpy(dtype=float)[valid]
            x_orig = apply_forward_to_origin_row(x_orig_base, col_names, df_p, future_exog, h)

            gbdt = make_gbdt_regressor(
                monotone_constraints=mono_vec,
                objective="huber",
                max_depth=2,
                min_child_samples=18,
                learning_rate=0.025,
                n_estimators=60,
                reg_lambda=self.gbdt_reg_lambda,
                random_state=self.seed,
            )
            gbdt.fit(X_tr, e_tr)
            anchor_res_preds[h] = float(np.clip(gbdt.predict(x_orig[None, :])[0], -1.5, 1.5))

        res_monthly = reconstruct_monthly_from_anchors(anchor_res_preds, min(horizon, 12), 0.0)
        adj_full = np.zeros(horizon, dtype=float)
        k_tac = len(res_monthly)
        decay = np.array([np.exp(-0.20 * max(k - 5, 0)) for k in range(k_tac)], dtype=float)
        adj_full[:k_tac] = res_monthly * decay

        point = (nk_fc.point.reindex(fut_idx).fillna(0.0) + pd.Series(adj_full, index=fut_idx)).clip(-10.0, 15.0)
        point.name = self.name
        std_s = (
            nk_fc.std.reindex(fut_idx).fillna(0.30)
            if nk_fc.std is not None
            else pd.Series(0.30, index=fut_idx)
        )
        return ForecastResult(model_name=self.name, point=point, std=std_s)
