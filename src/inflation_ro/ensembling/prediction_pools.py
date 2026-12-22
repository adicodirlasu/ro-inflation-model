"""Optimal Linear Prediction Pools (Geweke & Amisano, 2011) pentru combinarea densitatilor."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


def fit_optimal_pool_weights(
    mu_mat: np.ndarray,
    sigma_mat: np.ndarray,
    y_true: np.ndarray,
    ridge_lambda: float = 0.05,
) -> np.ndarray:
    """
    Maximizeaza Log Predictive Score al mixturii liniare:
    max_{w>=0, sum(w)=1} mean(log(sum_m w_m * N(y_i | mu_im, sigma_im))) - lambda * ||w - w_eq||^2.
    """
    n_obs, n_models = mu_mat.shape
    w_eq = np.full(n_models, 1.0 / n_models, dtype=float)
    if n_obs < 4 or n_models <= 1:
        return w_eq

    s_safe = np.maximum(sigma_mat, 0.10)
    dens = np.maximum(norm.pdf(y_true[:, None], loc=mu_mat, scale=s_safe), 1e-12)

    def _neg_lps(w: np.ndarray) -> float:
        mix = np.maximum(dens @ w, 1e-12)
        lps = float(np.mean(np.log(mix)))
        pen = float(ridge_lambda * np.sum((w - w_eq) ** 2))
        return -lps + pen

    def _grad(w: np.ndarray) -> np.ndarray:
        mix = np.maximum(dens @ w, 1e-12)
        grad_lps = (dens / mix[:, None]).mean(axis=0)
        grad_pen = 2.0 * ridge_lambda * (w - w_eq)
        return -grad_lps + grad_pen

    res = minimize(
        _neg_lps,
        w_eq,
        jac=_grad,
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


def combine_prediction_pool(
    preds_df: pd.DataFrame,
    target_col: str,
    candidate_models: Sequence[str],
    ridge_lambda: float = 0.05,
    min_obs: int = 18,
    name: str = "ENS_PRED_POOL",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Combina densitatile predictive OOS prin Optimal Prediction Pools (strict cauzal)."""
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
            M_hist = piv_mu.loc[hist_df.index, kept].dropna(how="any")
            S_hist = piv_sd.loc[M_hist.index, kept].fillna(0.5)
            y_hist = hist_df.loc[M_hist.index, "yoy_true"].to_numpy(dtype=float)

            if len(M_hist) >= min_obs and np.all(np.isfinite(y_hist)):
                w_vec = fit_optimal_pool_weights(
                    M_hist.to_numpy(dtype=float),
                    S_hist.to_numpy(dtype=float),
                    y_hist,
                    ridge_lambda=ridge_lambda,
                )
            else:
                w_vec = np.full(len(kept), 1.0 / len(kept), dtype=float)

            mus = cur_mu.to_numpy(dtype=float)
            sds = piv_sd.loc[origin, kept].to_numpy(dtype=float)
            sds = np.where(np.isfinite(sds) & (sds > 0.05), sds, 0.5)
            mu_comb = float(np.dot(w_vec, mus))
            var_c = float(np.dot(w_vec, sds**2 + (mus - mu_comb) ** 2))
            sd_comb = float(np.sqrt(max(var_c, 1e-6)))

            m_row = meta.loc[origin]
            y_true_val = float(m_row["yoy_true"])
            pit_u = float(np.dot(w_vec, norm.cdf((y_true_val - mus) / sds))) if np.isfinite(y_true_val) else np.nan
            mix_pdf = float(np.dot(w_vec, np.maximum(norm.pdf(y_true_val, loc=mus, scale=sds), 1e-12)))
            mix_lps = float(np.log(max(mix_pdf, 1e-12))) if np.isfinite(y_true_val) else np.nan

            rows.append(
                {
                    "target": target_col,
                    "model": name,
                    "origin": str(origin),
                    "target_period": str(m_row["target_period"]),
                    "horizon": int(h_val),
                    "yoy_true": y_true_val,
                    "yoy_pred": mu_comb,
                    "yoy_origin": float(m_row["yoy_origin"]),
                    "yoy_std": sd_comb,
                    "regime": str(m_row["regime"]),
                    "pit_u": pit_u,
                    "mix_lps": mix_lps,
                }
            )
            w_rec: Dict[str, object] = {"target": target_col, "horizon": int(h_val), "origin": str(origin)}
            for idx_m, m_name in enumerate(kept):
                w_rec[f"w_{m_name}"] = float(w_vec[idx_m])
            w_rows.append(w_rec)

    return pd.DataFrame(rows), pd.DataFrame(w_rows)
