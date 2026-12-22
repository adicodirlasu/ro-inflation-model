"""Combinari liniare OOS: Equal/Trimmed Mean, Inverse-RMSE si Convex Stacking (Granger-Ramanathan)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def fit_convex_stacking_weights(
    Y_mat: np.ndarray,
    y_true: np.ndarray,
    ridge_lambda: float = 0.25,
) -> np.ndarray:
    """
    Rezolva min_{w>=0, sum(w)=1} mean((y - Y*w)^2) + ridge_lambda * ||w - w_eq||^2
    pentru stabilitate in esantioane scurte (Granger-Ramanathan regularizat).
    """
    n_obs, n_models = Y_mat.shape
    w_eq = np.full(n_models, 1.0 / n_models, dtype=float)
    if n_obs < 4 or n_models <= 1:
        return w_eq

    def _obj(w: np.ndarray) -> float:
        err = y_true - Y_mat @ w
        mse = float(np.mean(err**2))
        pen = float(ridge_lambda * np.sum((w - w_eq) ** 2))
        return mse + pen

    def _jac(w: np.ndarray) -> np.ndarray:
        err = Y_mat @ w - y_true
        grad_mse = (2.0 / n_obs) * (Y_mat.T @ err)
        grad_pen = 2.0 * ridge_lambda * (w - w_eq)
        return grad_mse + grad_pen

    res = minimize(
        _obj,
        w_eq,
        jac=_jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-8, "maxiter": 200},
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        return w_eq
    w_opt = np.clip(res.x, 0.0, 1.0)
    s = float(w_opt.sum())
    return (w_opt / s) if s > 1e-12 else w_eq


def _combine_row_stats(
    mus: np.ndarray,
    sds: np.ndarray,
    w_vec: np.ndarray,
) -> tuple[float, float]:
    mu_comb = float(np.dot(w_vec, mus))
    if np.all(np.isfinite(sds) & (sds > 0)):
        var_c = float(np.dot(w_vec, sds**2 + (mus - mu_comb) ** 2))
        sd_comb = float(np.sqrt(max(var_c, 1e-6)))
    else:
        sd_comb = float(np.std(mus, ddof=0) + 0.5)
    return mu_comb, sd_comb


def combine_equal_trimmed(
    preds_df: pd.DataFrame,
    target_col: str,
    candidate_models: Sequence[str],
    trim_k: int = 0,
    name: str = "ENS_EQUAL",
) -> pd.DataFrame:
    """Media simpla (trim_k=0) sau trimmed mean (eliminand extremitatile la fiecare origin)."""
    sub = preds_df[(preds_df["target"] == target_col) & (preds_df["model"].isin(candidate_models))].copy()
    if sub.empty:
        return pd.DataFrame()

    rows = []
    for h_val, grp_h in sub.groupby("horizon"):
        piv_mu = grp_h.pivot(index="origin", columns="model", values="yoy_pred")
        piv_sd = grp_h.pivot(index="origin", columns="model", values="yoy_std")
        meta = grp_h.drop_duplicates("origin").set_index("origin")
        avail = [m for m in candidate_models if m in piv_mu.columns]
        for origin in piv_mu.index:
            mu_s = piv_mu.loc[origin, avail].dropna()
            if mu_s.empty:
                continue
            if trim_k > 0 and len(mu_s) > 2 * trim_k:
                kept = mu_s.sort_values().iloc[trim_k:-trim_k].index.tolist()
            else:
                kept = mu_s.index.tolist()
            mus = piv_mu.loc[origin, kept].to_numpy(dtype=float)
            sds = piv_sd.loc[origin, kept].to_numpy(dtype=float)
            w_vec = np.full(len(kept), 1.0 / len(kept), dtype=float)
            mu_c, sd_c = _combine_row_stats(mus, sds, w_vec)
            m_row = meta.loc[origin]
            rows.append(
                {
                    "target": target_col,
                    "model": name,
                    "origin": str(origin),
                    "target_period": str(m_row["target_period"]),
                    "horizon": int(h_val),
                    "yoy_true": float(m_row["yoy_true"]),
                    "yoy_pred": mu_c,
                    "yoy_origin": float(m_row["yoy_origin"]),
                    "yoy_std": sd_c,
                    "regime": str(m_row["regime"]),
                }
            )
    return pd.DataFrame(rows)


def combine_inverse_rmse(
    preds_df: pd.DataFrame,
    target_col: str,
    candidate_models: Sequence[str],
    window: int = 36,
    min_obs: int = 12,
    name: str = "ENS_INV_RMSE",
) -> pd.DataFrame:
    """Ponderare inversa MSE/RMSE pe fereastra mobila cauzala (target_period <= origin)."""
    sub = preds_df[(preds_df["target"] == target_col) & (preds_df["model"].isin(candidate_models))].copy()
    if sub.empty:
        return pd.DataFrame()

    rows = []
    for h_val, grp_h in sub.groupby("horizon"):
        piv_mu = grp_h.pivot(index="origin", columns="model", values="yoy_pred")
        piv_sd = grp_h.pivot(index="origin", columns="model", values="yoy_std")
        meta = (
            grp_h.drop_duplicates("origin")
            .set_index("origin")[["target_period", "yoy_true", "yoy_origin", "regime"]]
            .copy()
        )
        meta["origin_p"] = pd.PeriodIndex(meta.index, freq="M")
        meta["target_p"] = pd.PeriodIndex(meta["target_period"], freq="M")
        order_origins = meta.sort_values("origin_p").index.tolist()
        avail = [m for m in candidate_models if m in piv_mu.columns]

        for origin in order_origins:
            origin_p = meta.loc[origin, "origin_p"]
            cur_mu = piv_mu.loc[origin, avail].dropna()
            if cur_mu.empty:
                continue
            kept = cur_mu.index.tolist()

            hist_idx = meta[meta["target_p"] <= origin_p].sort_values("target_p").tail(window).index
            if len(hist_idx) >= min_obs:
                y_h = meta.loc[hist_idx, "yoy_true"].to_numpy(dtype=float)
                inv_mses = []
                for m in kept:
                    p_m = piv_mu.loc[hist_idx, m].to_numpy(dtype=float)
                    valid = np.isfinite(p_m) & np.isfinite(y_h)
                    mse_m = float(np.mean((y_h[valid] - p_m[valid]) ** 2)) if valid.sum() >= 6 else 10.0
                    inv_mses.append(1.0 / max(mse_m, 0.05))
                w_vec = np.asarray(inv_mses, dtype=float)
                w_vec /= w_vec.sum()
            else:
                w_vec = np.full(len(kept), 1.0 / len(kept), dtype=float)

            mus = cur_mu.to_numpy(dtype=float)
            sds = piv_sd.loc[origin, kept].to_numpy(dtype=float)
            mu_c, sd_c = _combine_row_stats(mus, sds, w_vec)
            m_row = meta.loc[origin]
            rows.append(
                {
                    "target": target_col,
                    "model": name,
                    "origin": str(origin),
                    "target_period": str(m_row["target_period"]),
                    "horizon": int(h_val),
                    "yoy_true": float(m_row["yoy_true"]),
                    "yoy_pred": mu_c,
                    "yoy_origin": float(m_row["yoy_origin"]),
                    "yoy_std": sd_c,
                    "regime": str(m_row["regime"]),
                }
            )
    return pd.DataFrame(rows)


def combine_convex_stacking(
    preds_df: pd.DataFrame,
    target_col: str,
    candidate_models: Sequence[str],
    ridge_lambda: float = 0.25,
    min_obs: int = 18,
    name: str = "ENS_CONVEX_STACK",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Convex Stacking causal OOS (expanding window, w>=0, sum(w)=1) cu fallback ponderi egale."""
    sub = preds_df[(preds_df["target"] == target_col) & (preds_df["model"].isin(candidate_models))].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    rows: List[Dict[str, object]] = []
    w_rows: List[Dict[str, object]] = []
    for h_val, grp_h in sub.groupby("horizon"):
        piv_mu = grp_h.pivot(index="origin", columns="model", values="yoy_pred")
        piv_sd = grp_h.pivot(index="origin", columns="model", values="yoy_std")
        meta = (
            grp_h.drop_duplicates("origin")
            .set_index("origin")[["target_period", "yoy_true", "yoy_origin", "regime"]]
            .copy()
        )
        meta["origin_p"] = pd.PeriodIndex(meta.index, freq="M")
        meta["target_p"] = pd.PeriodIndex(meta["target_period"], freq="M")
        order_origins = meta.sort_values("origin_p").index.tolist()
        avail = [m for m in candidate_models if m in piv_mu.columns]

        for origin in order_origins:
            origin_p = meta.loc[origin, "origin_p"]
            cur_mu = piv_mu.loc[origin, avail].dropna()
            if cur_mu.empty:
                continue
            kept = cur_mu.index.tolist()

            hist_df = meta[meta["target_p"] <= origin_p].sort_values("target_p")
            Y_hist = piv_mu.loc[hist_df.index, kept].dropna(how="any")
            y_hist = hist_df.loc[Y_hist.index, "yoy_true"].to_numpy(dtype=float)

            if len(Y_hist) >= min_obs and np.all(np.isfinite(y_hist)):
                w_vec = fit_convex_stacking_weights(
                    Y_hist.to_numpy(dtype=float), y_hist, ridge_lambda=ridge_lambda
                )
            else:
                w_vec = np.full(len(kept), 1.0 / len(kept), dtype=float)

            mus = cur_mu.to_numpy(dtype=float)
            sds = piv_sd.loc[origin, kept].to_numpy(dtype=float)
            mu_c, sd_c = _combine_row_stats(mus, sds, w_vec)
            m_row = meta.loc[origin]
            rows.append(
                {
                    "target": target_col,
                    "model": name,
                    "origin": str(origin),
                    "target_period": str(m_row["target_period"]),
                    "horizon": int(h_val),
                    "yoy_true": float(m_row["yoy_true"]),
                    "yoy_pred": mu_c,
                    "yoy_origin": float(m_row["yoy_origin"]),
                    "yoy_std": sd_c,
                    "regime": str(m_row["regime"]),
                }
            )
            w_rec: Dict[str, object] = {"target": target_col, "horizon": int(h_val), "origin": str(origin)}
            for idx_m, m_name in enumerate(kept):
                w_rec[f"w_{m_name}"] = float(w_vec[idx_m])
            w_rows.append(w_rec)

    return pd.DataFrame(rows), pd.DataFrame(w_rows)
