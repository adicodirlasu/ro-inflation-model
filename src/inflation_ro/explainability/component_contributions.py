"""Nivel 1 Explicabilitate: Decompozitie contabila exacta pe cele 8 componente BNR (pp)."""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from inflation_ro.preprocessing.target_transforms import index_to_mom_log
from inflation_ro.reconciliation import (
    BOTTOM_CODES,
    NODE_TO_INDEX_COL,
    resolve_weights_for_year,
)

BLOCK_LABELS: Dict[str, str] = {
    "CORE_FOOD_PROC": "CORE2 ajustat",
    "CORE_NEIG": "CORE2 ajustat",
    "CORE_SERV": "CORE2 ajustat",
    "EXOG_LFO": "LFO (Alimente volatile)",
    "EXOG_FUELS": "Combustibili",
    "EXOG_ENERGY": "Energie electrica & gaze",
    "EXOG_ADMIN": "Administrate",
    "EXOG_TOB_ALC": "Tutun & Alcool",
}


def compute_component_contributions(
    live_reconciled_df: pd.DataFrame,
    hist_panel: pd.DataFrame,
    weights_history: Optional[pd.DataFrame],
    fallback_weights: Dict[str, Dict[str, float]],
    model_name: str = "ENS_MINT_RECONCILED",
) -> pd.DataFrame:
    """
    Calculeaza contributiile lunare (MoM pp) si anuale (YoY pp) ale celor 8 componente BNR
    la traiectoria reconciliata IPC Total, cu suma exacta = IPC_TOTAL YoY la fiecare luna.
    """
    sub = live_reconciled_df[live_reconciled_df["model"] == model_name].copy()
    if sub.empty:
        return pd.DataFrame()

    ipc_sub = sub[sub["target"] == "IPC_TOTAL_INDEX"].copy()
    ipc_sub["period_p"] = pd.PeriodIndex(ipc_sub["period"], freq="M")
    ipc_sub = ipc_sub.sort_values("period_p").set_index("period_p")
    fut_periods = ipc_sub.index

    comp_hist_map = {
        code: hist_panel[NODE_TO_INDEX_COL[code]].dropna().astype(float)
        for code in BOTTOM_CODES
        if NODE_TO_INDEX_COL[code] in hist_panel.columns
    }

    # Construim seria MoM continua (ultimele 12 luni istorice + cele 24 luni prognozate)
    mom_cont: Dict[str, pd.Series] = {}
    for code in BOTTOM_CODES:
        t_col = NODE_TO_INDEX_COL[code]
        hist_mom = index_to_mom_log(hist_panel[t_col].dropna().astype(float)).dropna()
        c_sub = sub[sub["target"] == t_col].copy()
        c_sub["period_p"] = pd.PeriodIndex(c_sub["period"], freq="M")
        fut_mom = c_sub.set_index("period_p")["mom_total"].astype(float)
        combined = pd.concat([hist_mom.loc[hist_mom.index < fut_periods[0]], fut_mom]).sort_index()
        mom_cont[code] = combined

    rows: List[Dict[str, object]] = []
    for p in fut_periods:
        ipc_yoy_p = float(ipc_sub.loc[p, "yoy"])
        ipc_mom_p = float(ipc_sub.loc[p, "mom_total"])
        w_cur = resolve_weights_for_year(p.year, weights_history, fallback_weights, comp_hist_map)
        w_sum = max(sum(w_cur.values()), 1e-9)

        win_12 = pd.period_range(p - 11, p, freq="M")
        raw_yoy_c: Dict[str, float] = {}
        mom_c: Dict[str, float] = {}

        for code in BOTTOM_CODES:
            w_norm = w_cur[code] / w_sum
            mom_c[code] = w_norm * float(mom_cont[code].get(p, 0.0))

            c12 = 0.0
            for q_p in win_12:
                wq = resolve_weights_for_year(q_p.year, weights_history, fallback_weights, comp_hist_map)
                wq_norm = wq[code] / max(sum(wq.values()), 1e-9)
                c12 += wq_norm * float(mom_cont[code].get(q_p, 0.0))
            raw_yoy_c[code] = c12

        # Ajustam proportional diferenta fina log->YoY (100*(exp(S/100)-1) vs S) pentru identitate exacta
        sum_raw = sum(raw_yoy_c.values())
        diff_yoy = ipc_yoy_p - sum_raw
        abs_tot = sum(abs(v) for v in raw_yoy_c.values())

        for code in BOTTOM_CODES:
            adj = diff_yoy * (abs(raw_yoy_c[code]) / abs_tot) if abs_tot > 1e-8 else (diff_yoy / len(BOTTOM_CODES))
            rows.append(
                {
                    "period": str(p),
                    "component_code": code,
                    "block_label": BLOCK_LABELS[code],
                    "weight_pct": float(w_cur[code]),
                    "contrib_mom_pp": float(mom_c[code]),
                    "contrib_yoy_pp": float(raw_yoy_c[code] + adj),
                    "ipc_mom_total": ipc_mom_p,
                    "ipc_yoy_total": ipc_yoy_p,
                }
            )
    return pd.DataFrame(rows)
