"""Nivel 2 Explicabilitate: Grouped Shapley Values exacte pe cele 7 blocuri economice."""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from inflation_ro.models.econometric._utils import (
    estimate_seasonal_effects,
    seasonal_series_for_index,
)
from inflation_ro.models.ml._features import (
    apply_forward_to_origin_row,
    build_direct_cumulative_target,
    build_ml_feature_matrix,
    make_gbdt_regressor,
)

ECONOMIC_BLOCKS: Dict[str, Tuple[str, ...]] = {
    "Cerere interna & Output Gap": ("ipi_gap_1s", "retail_d3"),
    "Salarii & Piata muncii": ("d_wage", "unemp_chg3"),
    "Curs valutar EUR/RON": ("d_eurron", "d_eurron_high_reg"),
    "Energie & Materii prime": ("d_brent_ron", "d_ttf", "ro_ppi_m", "ea_core_d"),
    "Anticipatii & Sondaje": ("cfa_exp_m", "survey_pc1"),
    "Fiscal & Monetar": ("tax_shock_pp", "robor_chg3"),
    "Persistenta & Momentum": (
        "y_sa_lag0",
        "y_sa_lag1",
        "y_sa_lag2",
        "y_sa_ma3",
        "y_sa_ma12",
        "momentum_3m_ann",
    ),
}


def _exact_coalitional_shap(
    model,
    x_orig: np.ndarray,
    X_bg: np.ndarray,
    col_names: Sequence[str],
    blocks: Dict[str, Tuple[str, ...]] = ECONOMIC_BLOCKS,
) -> Tuple[float, Dict[str, float], float]:
    """
    Calculeaza valorile Shapley exacte pe toate cele 2^7 = 128 coalitii ale blocurilor economice,
    garantand eficienta exacta: base_value + sum(phi_g) == f(x_orig).
    """
    block_names = list(blocks.keys())
    n_blocks = len(block_names)
    col_to_idx = {c: i for i, c in enumerate(col_names)}
    block_col_idx: List[List[int]] = [
        [col_to_idx[c] for c in blocks[b] if c in col_to_idx] for b in block_names
    ]

    n_bg = len(X_bg)
    # Evaluam toate cele 2^n_blocks coalitii pe esantionul de background (batched -> un singur apel predict!)
    n_coal = 1 << n_blocks
    masked_batches = np.repeat(X_bg[None, :, :], n_coal, axis=0)  # (128, n_bg, p)
    for mask in range(n_coal):
        for b_i in range(n_blocks):
            if (mask >> b_i) & 1:
                cols_b = block_col_idx[b_i]
                if cols_b:
                    masked_batches[mask, :, cols_b] = x_orig[cols_b][:, None]

    preds_all = model.predict(masked_batches.reshape(-1, X_bg.shape[1])).reshape(n_coal, n_bg)
    v_coal = preds_all.mean(axis=1)

    base_val = float(v_coal[0])
    full_pred = float(v_coal[n_coal - 1])
    fact_n = math.factorial(n_blocks)

    shap_vals: Dict[str, float] = {}
    for b_i, b_name in enumerate(block_names):
        phi = 0.0
        bit = 1 << b_i
        others = [j for j in range(n_blocks) if j != b_i]
        for s_size in range(n_blocks):
            w = (math.factorial(s_size) * math.factorial(n_blocks - s_size - 1)) / float(fact_n)
            for subset in itertools.combinations(others, s_size):
                mask_s = sum(1 << j for j in subset)
                phi += w * float(v_coal[mask_s | bit] - v_coal[mask_s])
        shap_vals[b_name] = float(phi)

    return base_val, shap_vals, full_pred


def compute_grouped_shap_drivers(
    panel_train: pd.DataFrame,
    target_mom_train: pd.Series,
    target_col: str = "IPC_TOTAL_INDEX",
    horizons: Sequence[int] = (3, 12, 24),
    future_exog: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Calculeaza explicatia Grouped SHAP pe 7 blocuri economice pentru modelul GBDT monotonic
    la orizonturile selectate (h=3, 12, 24M).
    """
    y = target_mom_train.dropna().astype(float)
    if len(y) < 48:
        return pd.DataFrame()

    idx = y.index
    seas_eff = estimate_seasonal_effects(y)
    y_sa = y - seasonal_series_for_index(idx, seas_eff)
    df_p = panel_train.reindex(idx)

    X_df, mono_vec = build_ml_feature_matrix(panel_train, y_sa)
    col_names = list(X_df.columns)
    X_all = X_df.to_numpy(dtype=float)
    x_orig_base = X_all[-1].copy()

    rows: List[Dict[str, object]] = []
    for h in horizons:
        y_cum = build_direct_cumulative_target(y_sa, int(h))
        valid = y_cum.notna().to_numpy()
        if valid.sum() < 30:
            continue
        X_tr = X_all[valid]
        y_tr = y_cum.to_numpy(dtype=float)[valid]
        x_orig = apply_forward_to_origin_row(x_orig_base, col_names, df_p, future_exog, int(h))

        gbdt = make_gbdt_regressor(
            monotone_constraints=mono_vec,
            objective="huber",
            max_depth=3,
            min_child_samples=15,
            learning_rate=0.04,
            n_estimators=50,
            reg_lambda=5.0,
            random_state=42,
        )
        gbdt.fit(X_tr, y_tr)

        X_bg = X_tr[-min(48, len(X_tr)) :]
        base_v, phi_map, pred_v = _exact_coalitional_shap(gbdt, x_orig, X_bg, col_names)

        for b_name, phi in phi_map.items():
            rows.append(
                {
                    "target": target_col,
                    "horizon": int(h),
                    "block": b_name,
                    "shap_mom_pp": float(phi),
                    "shap_yoy_pp": float(12.0 * phi),
                    "base_value_yoy": float(12.0 * base_v),
                    "pred_yoy": float(12.0 * pred_v),
                }
            )
    return pd.DataFrame(rows)
