"""Combinare lina dependenta de orizont (Horizon Blending) pentru 1-3M, 4-12M si 13-24M."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

# Profil de specializare pe familii: scoruri relative pe (tactic 1-3M, mediu 4-12M, strategic 13-24M)
MODEL_FAMILY_ROLES: Dict[str, tuple[float, float, float]] = {
    "ML_ADAPTIVE_LASSO": (1.50, 0.65, 0.25),
    "ML_ELASTIC_NET": (1.40, 0.70, 0.30),
    "UMIDAS": (1.30, 0.65, 0.25),
    "UCSV": (1.20, 0.85, 0.45),
    "RA_DFM": (1.15, 0.90, 1.15),
    "NKPC": (0.75, 1.45, 1.25),
    "ML_RESID_BOOST": (0.95, 1.45, 1.15),
    "ARDL_ECM": (0.85, 1.05, 0.65),
    "ML_MACRO_RF": (0.90, 1.05, 0.95),
    "ML_LGBM_MONO": (0.95, 0.95, 0.85),
    "ML_RF": (0.90, 0.90, 0.80),
    "BOTTOM_UP_ECON": (1.10, 1.25, 1.05),
    "BOTTOM_UP_CORE2": (0.90, 1.15, 1.00),
    "BVAR_SV_GLP": (0.75, 1.10, 1.55),
    "BRIDGE_IPC_HICP": (1.15, 1.35, 1.25),
}


def _regime_profile(horizon: int) -> tuple[float, float, float]:
    """Ponderi sigmoide netede intre tactic (1-3M), mediu (4-12M) si strategic (13-24M)."""
    h = float(max(horizon, 1))
    w_tac = 1.0 / (1.0 + np.exp((h - 3.5) / 1.1))
    w_str = 1.0 / (1.0 + np.exp(-(h - 12.5) / 1.8))
    w_med = max(1.0 - w_tac - w_str, 0.0)
    # In zona de mijloc 4-12M amplificam componenta medie
    if 3.0 <= h <= 14.0:
        w_med += 0.35
    total = w_tac + w_med + w_str
    return float(w_tac / total), float(w_med / total), float(w_str / total)


def horizon_blend_weights(horizon: int, available_models: Sequence[str]) -> Dict[str, float]:
    """Calculeaza ponderi normalizate (>0, suma=1) pentru modelele candidate la orizontul h."""
    if not available_models:
        return {}
    w_tac, w_med, w_str = _regime_profile(horizon)
    raw: Dict[str, float] = {}
    for m in available_models:
        r_t, r_m, r_s = MODEL_FAMILY_ROLES.get(m, (0.75, 0.75, 0.75))
        raw[m] = max(w_tac * r_t + w_med * r_m + w_str * r_s, 1e-4)
    s = sum(raw.values())
    return {m: float(v / s) for m, v in raw.items()}


def combine_horizon_blend(
    preds_df: pd.DataFrame,
    target_col: str,
    candidate_models: Sequence[str],
    name: str = "ENS_HORIZON_BLEND",
) -> pd.DataFrame:
    """Combina prognozele OOS pe `target_col` folosind ponderi smooth dependente de orizont."""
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
        )
        avail = [m for m in candidate_models if m in piv_mu.columns]
        if not avail:
            continue
        w_map = horizon_blend_weights(int(h_val), avail)

        for origin in piv_mu.index:
            mu_row = piv_mu.loc[origin, avail]
            valid_m = [m for m in avail if pd.notna(mu_row[m])]
            if not valid_m:
                continue
            w_vec = np.asarray([w_map[m] for m in valid_m], dtype=float)
            w_vec /= w_vec.sum()
            mus = mu_row[valid_m].to_numpy(dtype=float)
            mu_comb = float(np.dot(w_vec, mus))

            sds = (
                piv_sd.loc[origin, valid_m].to_numpy(dtype=float)
                if origin in piv_sd.index
                else np.full_like(mus, np.nan)
            )
            sds_clean = np.where(np.isfinite(sds) & (sds > 0), sds, np.nan)
            if np.all(np.isfinite(sds_clean)):
                var_comb = float(np.dot(w_vec, sds_clean**2 + (mus - mu_comb) ** 2))
                sd_comb = float(np.sqrt(max(var_comb, 1e-6)))
            else:
                sd_comb = float(np.std(mus, ddof=0) + 0.5)

            m_row = meta.loc[origin]
            rows.append(
                {
                    "target": target_col,
                    "model": name,
                    "origin": str(origin),
                    "target_period": str(m_row["target_period"]),
                    "horizon": int(h_val),
                    "yoy_true": float(m_row["yoy_true"]),
                    "yoy_pred": mu_comb,
                    "yoy_origin": float(m_row["yoy_origin"]),
                    "yoy_std": sd_comb,
                    "regime": str(m_row["regime"]),
                }
            )
    return pd.DataFrame(rows)
