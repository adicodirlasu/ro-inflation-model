"""Reconciliere ierarhica MinT-Shrink (Wickramasuriya et al., 2019; Schafer-Strimmer, 2005)."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from inflation_ro.preprocessing.target_transforms import price_update_weights

BOTTOM_CODES: List[str] = [
    "CORE_FOOD_PROC",
    "CORE_NEIG",
    "CORE_SERV",
    "EXOG_LFO",
    "EXOG_FUELS",
    "EXOG_ENERGY",
    "EXOG_ADMIN",
    "EXOG_TOB_ALC",
]
CORE2_CODES: Tuple[str, ...] = ("CORE_FOOD_PROC", "CORE_NEIG", "CORE_SERV")
INS_GROUP_MAP: Dict[str, Tuple[str, ...]] = {
    "INS_FOOD": ("CORE_FOOD_PROC", "EXOG_LFO"),
    "INS_NON_FOOD": ("CORE_NEIG", "EXOG_FUELS", "EXOG_ENERGY", "EXOG_TOB_ALC"),
    "INS_SERVICES": ("CORE_SERV", "EXOG_ADMIN"),
}

NODE_TO_INDEX_COL: Dict[str, str] = {
    "IPC_TOTAL": "IPC_TOTAL_INDEX",
    "CORE2_AJUSTAT": "CORE2_AJUSTAT_INDEX",
    "CORE_FOOD_PROC": "CORE_FOOD_PROC_INDEX",
    "CORE_NEIG": "CORE_NEIG_INDEX",
    "CORE_SERV": "CORE_SERV_INDEX",
    "EXOG_LFO": "EXOG_LFO_INDEX",
    "EXOG_FUELS": "EXOG_FUELS_INDEX",
    "EXOG_ENERGY": "EXOG_ENERGY_INDEX",
    "EXOG_ADMIN": "EXOG_ADMIN_INDEX",
    "EXOG_TOB_ALC": "EXOG_TOB_ALC_INDEX",
}
INDEX_COL_TO_NODE: Dict[str, str] = {v: k for k, v in NODE_TO_INDEX_COL.items()}
HIERARCHY_NODES: List[str] = ["IPC_TOTAL", "CORE2_AJUSTAT", *BOTTOM_CODES]


def build_summing_matrix(
    weights_map: Mapping[str, float],
    include_ins_groups: bool = False,
) -> Tuple[np.ndarray, List[str]]:
    """
    Construieste matricea S_{T+h} cu ponderi normalizate anual pentru cele 8 blocuri BNR:
    - Randul 0: IPC_TOTAL
    - Randul 1: CORE2_AJUSTAT (renormalizat pe cele 3 subcomponente core)
    - Optional randurile 2..4: grupele INS (Alimentare, Nealimentare, Servicii)
    - Ultimele 8 randuri: matricea identitate I_8.
    """
    w_raw = np.asarray([float(weights_map.get(c, 0.0)) for c in BOTTOM_CODES], dtype=float)
    w_tot = w_raw / max(float(w_raw.sum()), 1e-9)

    core_mask = np.asarray([1.0 if c in CORE2_CODES else 0.0 for c in BOTTOM_CODES], dtype=float)
    w_core = w_raw * core_mask
    w_core = w_core / max(float(w_core.sum()), 1e-9)

    rows = [w_tot, w_core]
    node_names = ["IPC_TOTAL", "CORE2_AJUSTAT"]

    if include_ins_groups:
        for grp_name, grp_codes in INS_GROUP_MAP.items():
            g_mask = np.asarray([1.0 if c in grp_codes else 0.0 for c in BOTTOM_CODES], dtype=float)
            w_g = w_raw * g_mask
            w_g = w_g / max(float(w_g.sum()), 1e-9)
            rows.append(w_g)
            node_names.append(grp_name)

    rows.extend(list(np.eye(len(BOTTOM_CODES), dtype=float)))
    node_names.extend(BOTTOM_CODES)
    return np.vstack(rows), node_names


def schafer_strimmer_shrinkage_cov(residuals: np.ndarray) -> np.ndarray:
    """
    Estimator analitic de contractie Schafer-Strimmer (2005) catre matricea diagonala a variantelor.
    Returneaza o matrice simetrica strict pozitiv definita W_h.
    """
    R = np.asarray(residuals, dtype=float)
    n, m = R.shape
    if n < 8:
        vars_diag = np.var(R, axis=0, ddof=1) if n >= 2 else np.ones(m, dtype=float)
        vars_diag = np.maximum(np.where(np.isfinite(vars_diag), vars_diag, 1.0), 1e-4)
        return np.diag(vars_diag)

    Rc = R - np.mean(R, axis=0, keepdims=True)
    S = (Rc.T @ Rc) / float(n - 1)
    # Asiguram diag > 0
    diag_S = np.maximum(np.diag(S), 1e-5)
    np.fill_diagonal(S, diag_S)

    # Estimam Var(s_ij) pe termenii off-diagonali: w_tij = r_ti * r_tj
    W_prod = Rc[:, :, None] * Rc[:, None, :]  # (n, m, m)
    w_bar = S * ((n - 1) / float(n))
    var_s = (n / float((n - 1) ** 3)) * np.sum((W_prod - w_bar[None, :, :]) ** 2, axis=0)

    off_mask = ~np.eye(m, dtype=bool)
    denom = float(np.sum(S[off_mask] ** 2))
    if denom <= 1e-12:
        lam = 1.0
    else:
        lam = float(np.clip(np.sum(var_s[off_mask]) / denom, 0.0, 1.0))

    W_shrink = (1.0 - lam) * S + lam * np.diag(diag_S)
    W_shrink = 0.5 * (W_shrink + W_shrink.T) + 1e-6 * np.eye(m)
    return W_shrink


def mint_reconcile(
    y_hat: np.ndarray,
    S: np.ndarray,
    W: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reconciliere MinT: y_tilde = S (S' W^-1 S)^-1 S' W^-1 y_hat.
    Returneaza (y_tilde, Sigma_tilde).
    """
    y_vec = np.asarray(y_hat, dtype=float)
    S_mat = np.asarray(S, dtype=float)
    W_mat = np.asarray(W, dtype=float)
    k_bottom = S_mat.shape[1]

    W_inv_S = np.linalg.solve(W_mat, S_mat)
    gram = S_mat.T @ W_inv_S + 1e-10 * np.eye(k_bottom)
    P = np.linalg.solve(gram, W_inv_S.T)
    y_tilde = S_mat @ (P @ y_vec)
    sigma_tilde = S_mat @ (P @ W_mat @ P.T) @ S_mat.T
    sigma_tilde = 0.5 * (sigma_tilde + sigma_tilde.T)
    return y_tilde, sigma_tilde


def check_coherence_error(y_vec: np.ndarray, S: np.ndarray) -> float:
    """Calculeaza eroarea maxima absoluta de agregare |y_upper - S_upper * y_bottom|."""
    y_arr = np.asarray(y_vec, dtype=float)
    k_bottom = S.shape[1]
    n_upper = S.shape[0] - k_bottom
    y_bottom = y_arr[n_upper:]
    y_upper = y_arr[:n_upper]
    implied_upper = S[:n_upper, :] @ y_bottom
    return float(np.max(np.abs(y_upper - implied_upper)))


def resolve_weights_for_year(
    year: int,
    weights_history: Optional[pd.DataFrame],
    fallback_weights: Dict[str, Dict[str, float]],
    comp_hist_indices: Optional[Dict[str, pd.Series]] = None,
) -> Dict[str, float]:
    """Extrage ponderile BNR pentru `year` (istorice reale, fallback YAML sau price-updating)."""
    if weights_history is not None and not weights_history.empty:
        yr_rows = weights_history[weights_history.index.year == year]
        if not yr_rows.empty:
            row = yr_rows.iloc[0]
            w_out = {c: float(row[c]) for c in BOTTOM_CODES if c in row.index and pd.notna(row[c])}
            if len(w_out) == len(BOTTOM_CODES):
                return w_out
    if str(year) in fallback_weights:
        return dict(fallback_weights[str(year)])

    # Price-updating din cel mai recent an disponibil
    avail_yrs: List[int] = [int(k) for k in fallback_weights]
    if weights_history is not None and not weights_history.empty:
        avail_yrs.extend(int(y) for y in weights_history.index.year.unique())
    base_yr = max(avail_yrs)
    if weights_history is not None and not weights_history.empty and (weights_history.index.year == base_yr).any():
        row = weights_history[weights_history.index.year == base_yr].iloc[0]
        base_w = {c: float(row[c]) for c in BOTTOM_CODES if c in row.index}
    else:
        base_w = dict(fallback_weights[str(base_yr)])

    dec_prev = pd.Period(f"{base_yr - 1}-12", freq="M")
    dec_curr = pd.Period(f"{base_yr}-12", freq="M")
    if comp_hist_indices and all(
        c in comp_hist_indices
        and dec_prev in comp_hist_indices[c].index
        and dec_curr in comp_hist_indices[c].index
        for c in BOTTOM_CODES
    ):
        return price_update_weights(
            base_w,
            {c: float(comp_hist_indices[c].loc[dec_prev]) for c in BOTTOM_CODES},
            {c: float(comp_hist_indices[c].loc[dec_curr]) for c in BOTTOM_CODES},
        )
    return base_w


def reconcile_hierarchy_dataframe(
    base_df: pd.DataFrame,
    residual_history_df: pd.DataFrame,
    weights_history: Optional[pd.DataFrame],
    fallback_weights: Dict[str, Dict[str, float]],
    comp_hist_indices: Optional[Dict[str, pd.Series]] = None,
    reconciled_model_name: str = "ENS_MINT_RECONCILED",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aplica MinT-Shrink cauzal (W_h estimata strict din erori cu target_period <= origin)
    pe intregul backtest (sau orizont live), returnand (reconciled_df, coherence_audit_df).
    """
    df = base_df.copy()
    df["node"] = df["target"].map(INDEX_COL_TO_NODE)
    df = df[df["node"].isin(HIERARCHY_NODES)].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    res_hist = residual_history_df.copy()
    res_hist["node"] = res_hist["target"].map(INDEX_COL_TO_NODE)
    res_hist = res_hist[res_hist["node"].isin(HIERARCHY_NODES)].copy()
    if not res_hist.empty and "yoy_true" in res_hist.columns:
        res_hist["err"] = res_hist["yoy_true"] - res_hist["yoy_pred"]
        res_hist["target_p"] = pd.PeriodIndex(res_hist["target_period"], freq="M")

    rec_rows: List[Dict[str, object]] = []
    audit_rows: List[Dict[str, object]] = []

    for (origin_str, h_val), grp in df.groupby(["origin", "horizon"]):
        piv = grp.pivot(index="origin", columns="node", values="yoy_pred")
        if not all(n in piv.columns for n in HIERARCHY_NODES):
            continue
        y_hat = piv.loc[origin_str, HIERARCHY_NODES].to_numpy(dtype=float)
        if not np.all(np.isfinite(y_hat)):
            continue

        tp_str = str(grp["target_period"].iloc[0])
        target_p = pd.Period(tp_str, freq="M")
        origin_p = pd.Period(origin_str, freq="M")

        w_map = resolve_weights_for_year(
            target_p.year,
            weights_history.loc[:origin_p] if weights_history is not None else None,
            fallback_weights,
            comp_hist_indices,
        )
        S, _ = build_summing_matrix(w_map, include_ins_groups=False)
        pre_err = check_coherence_error(y_hat, S)

        # Covarianta cauzala Schafer-Strimmer din reziduuri istorice la acelasi orizont h
        if not res_hist.empty and "target_p" in res_hist.columns:
            r_sub = res_hist[(res_hist["horizon"] == int(h_val)) & (res_hist["target_p"] <= origin_p)]
            r_piv = r_sub.pivot_table(index="origin", columns="node", values="err", aggfunc="mean")
            if all(n in r_piv.columns for n in HIERARCHY_NODES):
                r_mat = r_piv[HIERARCHY_NODES].dropna().to_numpy(dtype=float)
            else:
                r_mat = np.empty((0, len(HIERARCHY_NODES)), dtype=float)
        else:
            r_mat = np.empty((0, len(HIERARCHY_NODES)), dtype=float)

        if len(r_mat) >= 8:
            W_h = schafer_strimmer_shrinkage_cov(r_mat)
        else:
            sd_piv = grp.pivot(index="origin", columns="node", values="yoy_std")
            sd_vec = sd_piv.loc[origin_str, HIERARCHY_NODES].to_numpy(dtype=float)
            sd_vec = np.where(np.isfinite(sd_vec) & (sd_vec > 0.05), sd_vec, 1.0)
            W_h = np.diag(sd_vec**2)

        y_tilde, sig_tilde = mint_reconcile(y_hat, S, W_h)
        post_err = check_coherence_error(y_tilde, S)
        sd_tilde = np.sqrt(np.maximum(np.diag(sig_tilde), 1e-6))

        audit_rows.append(
            {
                "origin": origin_str,
                "target_period": tp_str,
                "horizon": int(h_val),
                "year_weights": int(target_p.year),
                "n_cov_obs": int(len(r_mat)),
                "pre_coherence_err_pp": pre_err,
                "post_coherence_err_pp": post_err,
            }
        )

        grp_by_node = grp.set_index("node")
        for idx_n, node_name in enumerate(HIERARCHY_NODES):
            orig_row = grp_by_node.loc[node_name]
            rec_rows.append(
                {
                    "target": NODE_TO_INDEX_COL[node_name],
                    "model": reconciled_model_name,
                    "origin": origin_str,
                    "target_period": tp_str,
                    "horizon": int(h_val),
                    "yoy_true": float(orig_row["yoy_true"]),
                    "yoy_pred": float(y_tilde[idx_n]),
                    "yoy_origin": float(orig_row["yoy_origin"]),
                    "yoy_std": float(sd_tilde[idx_n]),
                    "regime": str(orig_row["regime"]),
                }
            )

    return pd.DataFrame(rec_rows), pd.DataFrame(audit_rows)
