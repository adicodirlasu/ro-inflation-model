"""Motor comun de feature engineering causal si utilitare multi-step pentru suita ML (Faza 4)."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from inflation_ro.models.econometric._utils import safe_dlog_pct

ANCHOR_HORIZONS: Tuple[int, ...] = (1, 3, 6, 12, 18, 24)
QUANTILE_LEVELS: Tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

# Constrangeri economice de monotonie: +1 pentru socuri de cost, curs, taxe si anticipatii
MONOTONE_SIGNS: Dict[str, int] = {
    "d_brent_ron": 1,
    "d_eurron": 1,
    "d_eurron_high_reg": 1,
    "d_ttf": 1,
    "d_wage": 1,
    "ro_ppi_m": 1,
    "cfa_exp_m": 1,
    "ea_core_d": 1,
    "tax_shock_pp": 1,
}


@lru_cache(maxsize=1)
def _check_lightgbm_available() -> bool:
    """Verifica o singura data daca lightgbm si libomp pot fi incarcate nativ."""
    try:
        import lightgbm as lgb

        test_m = lgb.LGBMRegressor(n_estimators=2, max_depth=2, min_child_samples=2, verbose=-1)
        x_t = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.2, -0.3]], dtype=float)
        y_t = np.array([0.1, 0.9, 0.5, 1.1], dtype=float)
        test_m.fit(x_t, y_t)
        return True
    except Exception:
        return False


def is_lightgbm_native() -> bool:
    """Returneaza True daca LightGBM si libomp se incarca nativ in mediul curent."""
    return _check_lightgbm_available()


def make_gbdt_regressor(
    monotone_constraints: Optional[Sequence[int]] = None,
    objective: str = "huber",
    quantile_alpha: float = 0.5,
    max_depth: int = 3,
    min_child_samples: int = 15,
    learning_rate: float = 0.03,
    n_estimators: int = 80,
    reg_lambda: float = 5.0,
    random_state: int = 42,
):
    """Instantiere GBDT constrans (LightGBM nativ sau HistGradientBoostingRegressor fallback)."""
    cst = list(monotone_constraints) if monotone_constraints is not None else None
    if _check_lightgbm_available():
        import lightgbm as lgb

        params = {
            "objective": objective,
            "max_depth": max_depth,
            "num_leaves": max(3, min(15, (2**max_depth) - 1)),
            "min_child_samples": min_child_samples,
            "learning_rate": learning_rate,
            "n_estimators": n_estimators,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.75,
            "reg_lambda": reg_lambda,
            "monotone_constraints": cst,
            "random_state": random_state,
            "n_jobs": 1,
            "force_col_wise": True,
            "verbose": -1,
        }
        if objective == "quantile":
            params["alpha"] = float(quantile_alpha)
            params["monotone_constraints"] = None
        return lgb.LGBMRegressor(**params)

    loss = "quantile" if objective == "quantile" else "squared_error"
    kwargs = {
        "loss": loss,
        "max_depth": max_depth,
        "min_samples_leaf": min_child_samples,
        "learning_rate": learning_rate,
        "max_iter": n_estimators,
        "max_bins": 64,
        "l2_regularization": reg_lambda,
        "max_features": 0.75,
        "monotonic_cst": cst,
        "random_state": random_state,
    }
    if loss == "quantile":
        kwargs["quantile"] = float(quantile_alpha)
    return HistGradientBoostingRegressor(**kwargs)


def _causal_survey_pc1(df_p: pd.DataFrame) -> pd.Series:
    """Extrage prima componenta principala (PCA/SVD) din sondajele EI_* strict pe fereastra df_p."""
    surv_cols = [c for c in df_p.columns if str(c).startswith("EI_") and df_p[c].notna().sum() >= 12]
    if not surv_cols:
        return pd.Series(0.0, index=df_p.index)
    sub = df_p[surv_cols].apply(pd.to_numeric, errors="coerce").ffill(limit=2)
    med = sub.median().fillna(0.0)
    filled = sub.fillna(med).to_numpy(dtype=float)
    mu = filled.mean(axis=0)
    sd = np.where(filled.std(axis=0) > 1e-8, filled.std(axis=0), 1.0)
    z = (filled - mu) / sd
    _u, _s, vt = np.linalg.svd(z, full_matrices=False)
    pc1 = z @ vt[0]
    return pd.Series(pc1, index=df_p.index)


def build_ml_feature_matrix(
    panel_train: pd.DataFrame,
    y_sa: pd.Series,
    extra_tax_series: Optional[pd.Series] = None,
) -> Tuple[pd.DataFrame, List[int]]:
    """
    Construieste matricea de predictori cauzali (exclusiv <= y_sa.index[-1]) pentru modelele ML.
    Returneaza (X_df imputat in-window, lista constrangerilor de monotonie).
    """
    idx = y_sa.index
    df_p = panel_train.reindex(idx)

    feats: Dict[str, pd.Series] = {}

    # 1. Persistenta si momentum inflationist
    feats["y_sa_lag0"] = y_sa
    feats["y_sa_lag1"] = y_sa.shift(1)
    feats["y_sa_lag2"] = y_sa.shift(2)
    roll3 = y_sa.rolling(3, min_periods=1).mean()
    feats["y_sa_ma3"] = roll3
    feats["y_sa_ma12"] = y_sa.rolling(12, min_periods=3).mean()
    feats["momentum_3m_ann"] = (roll3 - roll3.shift(3)) * 4.0

    # 2. Cost-push, curs, materii prime si anticipatii (cu constrangeri +1)
    if "BRENT" in df_p.columns and "USDRON" in df_p.columns:
        brent_s = pd.to_numeric(df_p["BRENT"], errors="coerce").ffill(limit=2)
        usd_s = pd.to_numeric(df_p["USDRON"], errors="coerce").ffill(limit=2)
        feats["d_brent_ron"] = safe_dlog_pct(brent_s * usd_s)
    elif "BRENT" in df_p.columns:
        feats["d_brent_ron"] = safe_dlog_pct(pd.to_numeric(df_p["BRENT"], errors="coerce").ffill(limit=2))
    else:
        feats["d_brent_ron"] = pd.Series(0.0, index=idx)

    if "EURRON" in df_p.columns:
        eur_s = pd.to_numeric(df_p["EURRON"], errors="coerce").ffill(limit=2)
        d_eur = safe_dlog_pct(eur_s)
    else:
        d_eur = pd.Series(0.0, index=idx)
    feats["d_eurron"] = d_eur
    high_reg = (y_sa.rolling(12, min_periods=1).sum() > 4.0).astype(float)
    feats["d_eurron_high_reg"] = d_eur * high_reg

    if "TTF" in df_p.columns:
        feats["d_ttf"] = safe_dlog_pct(pd.to_numeric(df_p["TTF"], errors="coerce").ffill(limit=2))
    else:
        feats["d_ttf"] = pd.Series(0.0, index=idx)

    if "RO_NET_WAGE" in df_p.columns:
        feats["d_wage"] = safe_dlog_pct(pd.to_numeric(df_p["RO_NET_WAGE"], errors="coerce").ffill(limit=3))
    else:
        feats["d_wage"] = pd.Series(0.0, index=idx)

    # RO_PPI este YoY % (poate fi negativ) -> fara log!
    if "RO_PPI" in df_p.columns:
        feats["ro_ppi_m"] = pd.to_numeric(df_p["RO_PPI"], errors="coerce").ffill(limit=3) / 12.0
    else:
        feats["ro_ppi_m"] = pd.Series(0.0, index=idx)

    if "CFA_INFLATION_12M" in df_p.columns:
        feats["cfa_exp_m"] = pd.to_numeric(df_p["CFA_INFLATION_12M"], errors="coerce").ffill(limit=3) / 12.0
    else:
        feats["cfa_exp_m"] = y_sa.rolling(12, min_periods=1).mean()

    if "EA_HICP_TOT_X_NRG_FOOD" in df_p.columns:
        feats["ea_core_d"] = safe_dlog_pct(
            pd.to_numeric(df_p["EA_HICP_TOT_X_NRG_FOOD"], errors="coerce").ffill(limit=2)
        )
    else:
        feats["ea_core_d"] = pd.Series(0.0, index=idx)

    if "TAX_SHOCK_PP" in df_p.columns:
        feats["tax_shock_pp"] = pd.to_numeric(df_p["TAX_SHOCK_PP"], errors="coerce").fillna(0.0)
    elif extra_tax_series is not None:
        feats["tax_shock_pp"] = pd.to_numeric(extra_tax_series, errors="coerce").reindex(idx).fillna(0.0)
    else:
        feats["tax_shock_pp"] = pd.Series(0.0, index=idx)

    # 3. Cerere, piata muncii, conditii monetare si sondaje (fara constrangeri de semn)
    if "RO_IPI_INDEX" in df_p.columns:
        ipi_s = pd.to_numeric(df_p["RO_IPI_INDEX"], errors="coerce").ffill(limit=3).clip(lower=1e-6)
        ipi_log = 100.0 * np.log(ipi_s)
        feats["ipi_gap_1s"] = ipi_log - ipi_log.ewm(span=24, min_periods=6).mean()
    else:
        feats["ipi_gap_1s"] = pd.Series(0.0, index=idx)

    if "RO_RETAIL_INDEX" in df_p.columns:
        ret_d = safe_dlog_pct(pd.to_numeric(df_p["RO_RETAIL_INDEX"], errors="coerce").ffill(limit=3))
        feats["retail_d3"] = ret_d.rolling(3, min_periods=1).mean()
    else:
        feats["retail_d3"] = pd.Series(0.0, index=idx)

    if "RO_UNEMPLOYMENT_SA" in df_p.columns:
        un_s = pd.to_numeric(df_p["RO_UNEMPLOYMENT_SA"], errors="coerce").ffill(limit=3)
        feats["unemp_chg3"] = un_s.diff(3)
    else:
        feats["unemp_chg3"] = pd.Series(0.0, index=idx)

    if "ROBOR_3M" in df_p.columns:
        rob_s = pd.to_numeric(df_p["ROBOR_3M"], errors="coerce").ffill(limit=2)
        feats["robor_chg3"] = rob_s.diff(3)
    else:
        feats["robor_chg3"] = pd.Series(0.0, index=idx)

    feats["survey_pc1"] = _causal_survey_pc1(df_p)

    X_df = pd.DataFrame(feats, index=idx)
    meds = X_df.median(numeric_only=True).fillna(0.0)
    X_df = X_df.fillna(meds).fillna(0.0)

    mono_vec = [MONOTONE_SIGNS.get(col, 0) for col in X_df.columns]
    return X_df, mono_vec


def apply_forward_to_origin_row(
    x_origin: np.ndarray,
    col_names: Sequence[str],
    df_p: pd.DataFrame,
    future_exog: Optional[pd.DataFrame],
    h: int,
) -> np.ndarray:
    """Ajusteaza usor vectorul origin pentru orizontul h cu semnalul forward din LSEG/CFA daca este disponibil."""
    if future_exog is None or future_exog.empty:
        return x_origin
    out = x_origin.copy()
    col_idx = {c: i for i, c in enumerate(col_names)}
    k = min(h, len(future_exog))
    if k <= 0:
        return out

    if "d_eurron" in col_idx and "EURRON" in future_exog.columns and "EURRON" in df_p.columns:
        tail = pd.to_numeric(df_p["EURRON"], errors="coerce").dropna()
        if not tail.empty:
            seq = pd.concat([tail.iloc[-1:], pd.to_numeric(future_exog["EURRON"], errors="coerce").iloc[:k]])
            fwd_d = float(safe_dlog_pct(seq).dropna().mean()) if len(seq) > 1 else 0.0
            out[col_idx["d_eurron"]] = 0.5 * out[col_idx["d_eurron"]] + 0.5 * fwd_d

    if (
        "d_brent_ron" in col_idx
        and "BRENT" in future_exog.columns
        and "USDRON" in future_exog.columns
        and "BRENT" in df_p.columns
        and "USDRON" in df_p.columns
    ):
        tail_b = (
            pd.to_numeric(df_p["BRENT"], errors="coerce") * pd.to_numeric(df_p["USDRON"], errors="coerce")
        ).dropna()
        fut_b = (
            pd.to_numeric(future_exog["BRENT"], errors="coerce")
            * pd.to_numeric(future_exog["USDRON"], errors="coerce")
        ).iloc[:k]
        if not tail_b.empty:
            seq = pd.concat([tail_b.iloc[-1:], fut_b])
            fwd_d = float(safe_dlog_pct(seq).dropna().mean()) if len(seq) > 1 else 0.0
            out[col_idx["d_brent_ron"]] = 0.5 * out[col_idx["d_brent_ron"]] + 0.5 * fwd_d

    if "d_ttf" in col_idx and "TTF" in future_exog.columns and "TTF" in df_p.columns:
        tail_t = pd.to_numeric(df_p["TTF"], errors="coerce").dropna()
        if not tail_t.empty:
            seq = pd.concat([tail_t.iloc[-1:], pd.to_numeric(future_exog["TTF"], errors="coerce").iloc[:k]])
            fwd_d = float(safe_dlog_pct(seq).dropna().mean()) if len(seq) > 1 else 0.0
            out[col_idx["d_ttf"]] = 0.5 * out[col_idx["d_ttf"]] + 0.5 * fwd_d

    if "cfa_exp_m" in col_idx and "CFA_INFLATION_12M" in future_exog.columns:
        cfa_vals = pd.to_numeric(future_exog["CFA_INFLATION_12M"], errors="coerce").iloc[:k].dropna()
        if not cfa_vals.empty:
            out[col_idx["cfa_exp_m"]] = 0.5 * out[col_idx["cfa_exp_m"]] + 0.5 * float(cfa_vals.mean() / 12.0)

    return out


def build_direct_cumulative_target(y_sa: pd.Series, h: int) -> pd.Series:
    """Construieste tinta directa medie cumulata (1/h)*sum_{j=1..h} y_{t+j}, strict NaN pe ultimele h luni."""
    acc = pd.Series(0.0, index=y_sa.index, dtype=float)
    for j in range(1, h + 1):
        acc = acc + y_sa.shift(-j)
    return acc / float(h)


def reconstruct_monthly_from_anchors(
    anchor_preds: Dict[int, float],
    horizon: int,
    fallback_mean: float,
) -> np.ndarray:
    """
    Reconstruieste rata lunara SA pe k=1..horizon prin interpolarea sumei cumulative S_h = h * y_bar_h
    intre orizonturile ancora (1, 3, 6, 12, 18, 24). Pastreaza exact cumulul la ancore.
    """
    hs = sorted(h for h in anchor_preds if h >= 1)
    if not hs:
        return np.full(horizon, float(np.clip(fallback_mean, -10.0, 15.0)), dtype=float)

    x_pts = [0] + hs
    y_cum = [0.0] + [float(h) * float(anchor_preds[h]) for h in hs]

    # Daca horizon depaseste cel mai mare h disponibil, extrapolam panta ultimului interval
    if horizon > x_pts[-1]:
        slope = (y_cum[-1] - y_cum[-2]) / max(x_pts[-1] - x_pts[-2], 1)
        x_pts.append(horizon)
        y_cum.append(y_cum[-1] + slope * (horizon - x_pts[-2]))

    grid = np.arange(0, horizon + 1, dtype=float)
    cum_interp = np.interp(grid, np.asarray(x_pts, dtype=float), np.asarray(y_cum, dtype=float))
    monthly = np.diff(cum_interp)
    return np.clip(monthly, -10.0, 15.0)


def enforce_non_crossing_quantiles(q_matrix: np.ndarray) -> np.ndarray:
    """Reordonare izotonica (Chernozhukov et al., 2010) pe axa cuantielor pentru a elimina quantile crossing."""
    return np.sort(np.asarray(q_matrix, dtype=float), axis=1)
