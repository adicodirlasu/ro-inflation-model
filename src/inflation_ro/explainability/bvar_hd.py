"""Nivel 3 Explicabilitate: Functii de Raspuns la Impuls (IRF) si Historical Decomposition (BVAR-SV)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    seasonal_series_for_index,
)
from inflation_ro.models.econometric.bvar_sv import SHOCK_WINDOWS, BVARSVForecaster

DEFAULT_SHOCKS: Tuple[tuple[str, str, float], ...] = (
    ("EURRON", "EURRON +3%", 3.0),
    ("BRENT", "Brent +15 USD/bbl (+20%)", 20.0),
    ("RO_NET_WAGE", "Salarii nete +2%", 2.0),
    ("ROBOR_3M", "ROBOR 3M +100 bps", 1.0),
)


def compute_bvar_irf_and_hd(
    panel_train: pd.DataFrame,
    target_mom_train: pd.Series,
    target_col: str = "IPC_TOTAL_INDEX",
    horizon: int = 24,
    hd_months: int = 36,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimeaza BVAR-SV (Minnesota/GLP + Lenza-Primiceri) si calculeaza:
    1. IRF ortogonalizate Cholesky pentru socuri concrete (EURRON +3%, Brent +15 USD/bbl, Salarii, ROBOR).
    2. Historical Decomposition exacta pe ultimele `hd_months` luni (realized = baseline + sum(shocks)).
    """
    y = target_mom_train.dropna().astype(float)
    if len(y) < 48:
        return pd.DataFrame(), pd.DataFrame()

    idx = y.index
    seas_eff = estimate_seasonal_effects(y)
    y_sa = y - seasonal_series_for_index(idx, seas_eff)

    bvar = BVARSVForecaster()
    var_df, _ = bvar._prepare_var_system(panel_train, y_sa)
    if len(var_df) < 36 or var_df.shape[1] < 2:
        return pd.DataFrame(), pd.DataFrame()

    weights = np.ones(len(var_df), dtype=float)
    for s_str, e_str in SHOCK_WINDOWS:
        mask = (var_df.index >= pd.Period(s_str, "M")) & (var_df.index <= pd.Period(e_str, "M"))
        weights[mask] = 1.0 / 9.0

    Y_mat = var_df.to_numpy(dtype=float)
    lam = bvar._select_glp_lambda(Y_mat, weights)
    B, resid, cov_sv, X_mat = bvar._fit_minnesota_ridge(Y_mat, weights, lam)

    var_cols = list(var_df.columns)
    n_vars = len(var_cols)
    p = bvar.lags
    chol = np.linalg.cholesky(cov_sv)

    # Matricele VMA Psi_s pentru s = 0 .. max_s
    max_s = max(horizon + 1, hd_months)
    Psi: List[np.ndarray] = [np.eye(n_vars, dtype=float)]
    A_mats = [B[1 + lag * n_vars : 1 + (lag + 1) * n_vars, :].T for lag in range(p)]
    for s in range(1, max_s + 1):
        psi_s = np.zeros((n_vars, n_vars), dtype=float)
        for lag in range(1, min(p, s) + 1):
            psi_s += A_mats[lag - 1] @ Psi[s - lag]
        Psi.append(psi_s)

    # 1. IRF ortogonalizate Cholesky scalate la marimea socului economic
    irf_rows: List[Dict[str, object]] = []
    for var_name, label, shock_size in DEFAULT_SHOCKS:
        if var_name not in var_cols:
            continue
        v_idx = var_cols.index(var_name)
        diag_val = float(chol[v_idx, v_idx])
        if abs(diag_val) < 1e-8:
            continue
        # Soc unitar in spatiul structural u astfel incat impactul contemporan pe var_name = shock_size
        u_vec = np.zeros(n_vars, dtype=float)
        u_vec[v_idx] = shock_size / diag_val

        mom_imp = []
        for h_i in range(horizon + 1):
            resp = Psi[h_i] @ (chol @ u_vec)
            mom_h = float(resp[0])
            mom_imp.append(mom_h)
            yoy_h = float(sum(mom_imp[max(0, h_i - 11) : h_i + 1]))
            irf_rows.append(
                {
                    "target": target_col,
                    "variable": var_name,
                    "shock_label": label,
                    "shock_size": shock_size,
                    "horizon": int(h_i),
                    "mom_impact_pp": mom_h,
                    "yoy_impact_pp": yoy_h,
                }
            )

    # 2. Historical Decomposition exacta pe ultimele `hd_months` luni ale esantionului estimat
    n_res = len(resid)
    hd_n = min(hd_months, n_res)
    start_pos = n_res - hd_n
    # Inovari structurale ortogonalizate eps_t = chol^-1 * resid_t
    eps_struct = np.linalg.solve(chol, resid.T).T  # (n_res, n_vars)
    est_periods = var_df.index[p:]

    # Baseline determinist din conditia initiala de la start_pos (fara socuri in [start_pos..end])
    Y_init_hd = Y_mat[start_pos : start_pos + p]
    y_base_hd = np.zeros(hd_n, dtype=float)
    hist_b = list(Y_init_hd)
    for t_i in range(hd_n):
        lag_block = [hist_b[-lag] for lag in range(1, p + 1)]
        x_v = np.concatenate(([1.0], *lag_block))
        y_n = x_v @ B
        y_base_hd[t_i] = float(y_n[0])
        hist_b.append(y_n)

    # Contributia exacta a socurilor structurale j=0..n_vars-1 asupra TARGET (index 0)
    hd_rows: List[Dict[str, object]] = []
    for t_i in range(hd_n):
        per = est_periods[start_pos + t_i]
        realized = float(Y_mat[start_pos + p + t_i, 0])
        base_val = y_base_hd[t_i]
        row_hd: Dict[str, object] = {
            "period": str(per),
            "target_sa_realized": realized,
            "baseline_deterministic": base_val,
        }
        for j, cname in enumerate(var_cols):
            c_j = 0.0
            for s in range(t_i + 1):
                theta_0j = float((Psi[t_i - s] @ chol)[0, j])
                c_j += theta_0j * float(eps_struct[start_pos + s, j])
            row_hd[f"shock_{cname}"] = c_j
        hd_rows.append(row_hd)

    return pd.DataFrame(irf_rows), pd.DataFrame(hd_rows)
