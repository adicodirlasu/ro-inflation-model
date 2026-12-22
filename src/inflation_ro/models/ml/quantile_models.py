"""Modele de regresie cuantila pentru distributia predictiva completa: QRF (Meinshausen) si Quantile GBDT."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from inflation_ro.models.base import BasePanelForecaster, ForecastResult
from inflation_ro.models.benchmarks.ao import AtkesonOhanianForecaster
from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    seasonal_series_for_index,
)
from inflation_ro.models.ml._features import (
    ANCHOR_HORIZONS,
    QUANTILE_LEVELS,
    apply_forward_to_origin_row,
    build_direct_cumulative_target,
    build_ml_feature_matrix,
    enforce_non_crossing_quantiles,
    make_gbdt_regressor,
    reconstruct_monthly_from_anchors,
)


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: Sequence[float]) -> np.ndarray:
    """Calculeaza cuantile empirice ponderate conform algoritmului Meinshausen (2006)."""
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    w_sum = float(w_s.sum())
    if w_sum <= 1e-12:
        return np.quantile(v_s, probs)
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / w_sum
    return np.interp(probs, cdf, v_s)


def _build_quantile_paths_and_result(
    model_name: str,
    fut_idx: pd.PeriodIndex,
    seas_fut: pd.Series,
    anchor_q: Dict[int, np.ndarray],
    fallback_mean: float,
    horizon: int,
) -> ForecastResult:
    """Reconstruieste traiectoriile lunare pe toate cuantiele si impune non-crossing izotonic."""
    n_q = len(QUANTILE_LEVELS)
    monthly_q = np.zeros((horizon, n_q), dtype=float)
    for qi in range(n_q):
        ap = {h: float(vals[qi]) for h, vals in anchor_q.items()}
        monthly_q[:, qi] = reconstruct_monthly_from_anchors(ap, horizon, fallback_mean)

    # Adaugam sezonalitatea comuna, apoi aplicam reordonare izotonica Chernozhukov pe fiecare luna
    monthly_q = monthly_q + seas_fut.to_numpy(dtype=float)[:, None]
    monthly_q = enforce_non_crossing_quantiles(monthly_q)

    q_df = pd.DataFrame(monthly_q, index=fut_idx, columns=list(QUANTILE_LEVELS))
    median_idx = QUANTILE_LEVELS.index(0.50)
    q10_idx = QUANTILE_LEVELS.index(0.10)
    q90_idx = QUANTILE_LEVELS.index(0.90)

    point = pd.Series(monthly_q[:, median_idx], index=fut_idx, name=model_name)
    # 80% interval Gaussiana = 2 * z_0.90 = 2.5631 * sigma
    spread_std = (monthly_q[:, q90_idx] - monthly_q[:, q10_idx]) / 2.5631
    std_s = pd.Series(np.maximum(spread_std, 0.12), index=fut_idx)
    return ForecastResult(model_name=model_name, point=point, std=std_s, quantiles=q_df)


class QuantileRandomForestForecaster(BasePanelForecaster):
    """Quantile Random Forests (Meinshausen, 2006) cu ponderare exacta pe frunze si non-crossing izotonic."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        min_samples_leaf: int = 12,
        seed: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.name = "ML_QRF"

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
        X_all = X_df.to_numpy(dtype=float)
        x_orig_base = X_all[-1].copy()
        fallback_mean = float(y_sa.iloc[-12:].mean())

        anchors: Sequence[int] = [h for h in ANCHOR_HORIZONS if h <= horizon]
        if not anchors:
            anchors = [horizon]
        elif horizon > anchors[-1]:
            anchors = list(anchors) + [horizon]

        anchor_q: Dict[int, np.ndarray] = {}
        for h in anchors:
            y_cum = build_direct_cumulative_target(y_sa, h)
            valid = y_cum.notna().to_numpy()
            if valid.sum() < 30:
                continue
            X_tr = X_all[valid]
            y_tr = y_cum.to_numpy(dtype=float)[valid]
            x_orig = apply_forward_to_origin_row(x_orig_base, col_names, df_p, future_exog, h)

            rf = RandomForestRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=0.6,
                random_state=self.seed,
                n_jobs=1,
            )
            rf.fit(X_tr, y_tr)

            leaves_tr = rf.apply(X_tr)
            leaves_orig = rf.apply(x_orig[None, :])[0]
            weights = np.zeros(len(y_tr), dtype=float)
            for t_i in range(leaves_tr.shape[1]):
                same_leaf = leaves_tr[:, t_i] == leaves_orig[t_i]
                cnt = float(same_leaf.sum())
                if cnt > 0:
                    weights[same_leaf] += 1.0 / cnt

            q_vals = _weighted_quantiles(y_tr, weights, QUANTILE_LEVELS)
            anchor_q[h] = np.clip(q_vals, -10.0, 15.0)

        return _build_quantile_paths_and_result(
            model_name=self.name,
            fut_idx=fut_idx,
            seas_fut=seasonal_series_for_index(fut_idx, seas_eff),
            anchor_q=anchor_q,
            fallback_mean=fallback_mean,
            horizon=horizon,
        )


class QuantileGBDTForecaster(BasePanelForecaster):
    """
    Quantile Gradient Boosted Decision Trees (`objective='quantile'`, Pinball Loss) cu
    constrangeri economice de monotonie pe costuri/curs/TVA si reordonare izotonica.
    """

    def __init__(
        self,
        max_depth: int = 3,
        min_child_samples: int = 15,
        learning_rate: float = 0.045,
        n_estimators: int = 35,
        reg_lambda: float = 5.0,
        seed: int = 42,
    ):
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.reg_lambda = reg_lambda
        self.seed = seed
        self.name = "ML_QGBDT"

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

        X_df, mono_vec = build_ml_feature_matrix(panel_train, y_sa)
        col_names = list(X_df.columns)
        X_all = X_df.to_numpy(dtype=float)
        x_orig_base = X_all[-1].copy()
        fallback_mean = float(y_sa.iloc[-12:].mean())

        anchors: Sequence[int] = [h for h in ANCHOR_HORIZONS if h <= horizon]
        if not anchors:
            anchors = [horizon]
        elif horizon > anchors[-1]:
            anchors = list(anchors) + [horizon]

        anchor_q: Dict[int, np.ndarray] = {}
        for h in anchors:
            y_cum = build_direct_cumulative_target(y_sa, h)
            valid = y_cum.notna().to_numpy()
            if valid.sum() < 30:
                continue
            X_tr = X_all[valid]
            y_tr = y_cum.to_numpy(dtype=float)[valid]
            x_orig = apply_forward_to_origin_row(x_orig_base, col_names, df_p, future_exog, h)

            q_preds = []
            for tau in QUANTILE_LEVELS:
                q_m = make_gbdt_regressor(
                    monotone_constraints=mono_vec,
                    objective="quantile",
                    quantile_alpha=float(tau),
                    max_depth=self.max_depth,
                    min_child_samples=self.min_child_samples,
                    learning_rate=self.learning_rate,
                    n_estimators=self.n_estimators,
                    reg_lambda=self.reg_lambda,
                    random_state=self.seed,
                )
                q_m.fit(X_tr, y_tr)
                q_preds.append(float(q_m.predict(x_orig[None, :])[0]))
            anchor_q[h] = np.sort(np.clip(np.asarray(q_preds, dtype=float), -10.0, 15.0))

        return _build_quantile_paths_and_result(
            model_name=self.name,
            fut_idx=fut_idx,
            seas_fut=seasonal_series_for_index(fut_idx, seas_eff),
            anchor_q=anchor_q,
            fallback_mean=fallback_mean,
            horizon=horizon,
        )
