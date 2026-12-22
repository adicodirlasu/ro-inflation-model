"""Loader pentru curbele forward de energie (LSEG, EEX) si materii prime agricole (MATIF)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd


def _quarter_to_months(q_start: pd.Timestamp) -> list[pd.Period]:
    p0 = q_start.to_period("M")
    return [p0, p0 + 1, p0 + 2]


def load_forward_curves(
    manual_dir: Path,
    last_period: pd.Period,
    horizon: int = 24,
    scenario_cfg: Optional[dict] = None,
    last_panel_row: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Construieste un DataFrame cu traiectorii forward lunare pe `horizon` luni dupa `last_period`,
    agregand curbele LSEG (BRENT, GASOIL, TTF, GASOIL_MINUS_BRENT), MATIF (GRAU, PORUMB, RAPITA),
    curba EEX Romania si ancora de curs EUR/RON & USD/RON (CFA + drift baseline).
    """
    fut_idx = pd.period_range(last_period + 1, periods=horizon, freq="M")
    out = pd.DataFrame(index=fut_idx)
    out.index.name = "period"

    # 1. Curba energie LSEG M+1..M+24
    lseg_path = manual_dir / "curba_energie_m1_m24_lseg.csv"
    if lseg_path.exists():
        df_l = pd.read_csv(lseg_path)
        df_l["price"] = pd.to_numeric(df_l["settlement"], errors="coerce").fillna(
            pd.to_numeric(df_l["ultimul_pret"], errors="coerce")
        )
        for prod in ("BRENT", "GASOIL", "TTF", "GASOIL_MINUS_BRENT"):
            sub = df_l[df_l["produs"] == prod].copy()
            if sub.empty:
                continue
            sub = sub.dropna(subset=["luna_livrare", "price"]).copy()
            sub["period"] = pd.PeriodIndex(sub["luna_livrare"].astype(str).str.slice(0, 7), freq="M")
            s = sub.groupby("period")["price"].last().sort_index()
            s_re = s.reindex(fut_idx).interpolate(method="linear").bfill().ffill()
            out[prod] = s_re

    # Completam eventualul M+1 la BRENT din curbe_energie_si_agricole.csv sau bfill
    agri_snap_path = manual_dir / "curbe_energie_si_agricole.csv"
    if agri_snap_path.exists():
        df_a = pd.read_csv(agri_snap_path)
        df_a["price"] = pd.to_numeric(df_a["pret"], errors="coerce")
        df_a = df_a.dropna(subset=["luna_livrare", "price"]).copy()
        df_a["period"] = pd.PeriodIndex(df_a["luna_livrare"].astype(str).str.slice(0, 7), freq="M")

        for prod, col_out in [
            ("GRAU", "MATIF_GRAU"),
            ("PORUMB", "MATIF_PORUMB"),
            ("RAPITA", "MATIF_RAPITA"),
        ]:
            sub = df_a[df_a["produs"] == prod]
            if not sub.empty:
                s = sub.groupby("period")["price"].last().sort_index()
                out[col_out] = s.reindex(fut_idx).interpolate(method="linear").bfill().ffill()

    # 2. Curba EEX Romania (din energy/istoric_eex.csv, ultima data disponibila)
    eex_path = manual_dir / "energy" / "istoric_eex.csv"
    if eex_path.exists():
        eex = pd.read_csv(eex_path, low_memory=False)
        eex["date"] = pd.to_datetime(eex["date"], errors="coerce")
        eex["close_eur_mwh"] = pd.to_numeric(eex["close_eur_mwh"], errors="coerce")
        eex = eex.dropna(subset=["date", "close_eur_mwh"])

        latest_dt = eex["date"].max()
        snap = eex[eex["date"] >= latest_dt - pd.Timedelta(days=5)].copy()
        m_curve = snap[snap["group"] == "Curve Monthly Base Load"].dropna(subset=["delivery_start"])
        q_curve = snap[snap["group"] == "Curve Quaterly Base"].dropna(subset=["delivery_start"])

        eex_map: Dict[pd.Period, float] = {}
        for _, row in q_curve.sort_values("date").iterrows():
            q_dt = pd.Timestamp(row["delivery_start"])
            for mp in _quarter_to_months(q_dt):
                eex_map[mp] = float(row["close_eur_mwh"])
        for _, row in m_curve.sort_values("date").iterrows():
            mp = pd.Timestamp(row["delivery_start"]).to_period("M")
            eex_map[mp] = float(row["close_eur_mwh"])

        if eex_map:
            eex_s = pd.Series(eex_map).sort_index()
            out["EEX_BASE_M1"] = eex_s.reindex(fut_idx).interpolate(method="linear").bfill().ffill()

    # 3. Curs EURRON si USDRON (ancorate pe CFA + drift scenariu baseline)
    exog_cfg = (scenario_cfg or {}).get("exogenous_assumptions", {})
    eur_drift_annual = float(exog_cfg.get("eurron_annual_drift_pct", 1.0)) / 100.0
    eur_monthly_rate = (1.0 + eur_drift_annual) ** (1.0 / 12.0) - 1.0

    last_eur = (
        float(last_panel_row["EURRON"])
        if (last_panel_row is not None and pd.notna(last_panel_row.get("EURRON")))
        else 5.10
    )
    last_usd = (
        float(last_panel_row["USDRON"])
        if (last_panel_row is not None and pd.notna(last_panel_row.get("USDRON")))
        else 4.75
    )

    cfa_path = manual_dir / "anticipatii_cfa_romania.csv"
    eur_6m_target = None
    eur_12m_target = None
    if cfa_path.exists():
        cfa = pd.read_csv(cfa_path).dropna(subset=["luna_sondaj"]).sort_values("luna_sondaj")
        if not cfa.empty:
            last_cfa = cfa.iloc[-1]
            if pd.notna(last_cfa.get("eurron_6l")):
                eur_6m_target = float(last_cfa["eurron_6l"])
            if pd.notna(last_cfa.get("eurron_12l")):
                eur_12m_target = float(last_cfa["eurron_12l"])

    eur_path = np.empty(horizon, dtype=float)
    for h_i in range(horizon):
        step = h_i + 1
        if eur_6m_target is not None and step <= 6:
            w = step / 6.0
            eur_path[h_i] = (1.0 - w) * last_eur + w * eur_6m_target
        elif eur_6m_target is not None and eur_12m_target is not None and step <= 12:
            w = (step - 6) / 6.0
            eur_path[h_i] = (1.0 - w) * eur_6m_target + w * eur_12m_target
        else:
            prev = eur_path[h_i - 1] if h_i > 0 else last_eur
            eur_path[h_i] = prev * (1.0 + eur_monthly_rate)

    if eurron_shock_pct := float(exog_cfg.get("eurron_shock_pct", 0.0)):
        fx_ramp = np.minimum(np.arange(1, horizon + 1, dtype=float) / float(min(12, horizon)), 1.0)
        eur_path = eur_path * (1.0 + (eurron_shock_pct / 100.0) * fx_ramp)

    out["EURRON"] = eur_path
    # Mentinem raportul EUR/USD constant la ultima valoare observata
    eurusd_ratio = last_eur / max(last_usd, 1e-6)
    out["USDRON"] = out["EURRON"] / eurusd_ratio

    # Ancorare CFA inflatie 12M daca lipsesc alte surse
    if cfa_path.exists():
        cfa = pd.read_csv(cfa_path).dropna(subset=["inflatie_12l_pct"]).sort_values("luna_sondaj")
        if not cfa.empty:
            out["CFA_INFLATION_12M"] = float(cfa.iloc[-1]["inflatie_12l_pct"])

    # 4. Aplicam eventuale socuri de scenariu (pentru baseline toate sunt 0.0 -> identic bit-cu-bit)
    shock_ramp_months = max(1, int(exog_cfg.get("shock_ramp_months", 3)))
    ramp = np.minimum(np.arange(1, horizon + 1, dtype=float) / float(shock_ramp_months), 1.0)

    brent_shock_pct = float(exog_cfg.get("brent_shock_pct", 0.0))
    if brent_shock_pct != 0.0:
        brent_mult = 1.0 + (brent_shock_pct / 100.0) * ramp
        for col in ("BRENT", "GASOIL", "GASOIL_MINUS_BRENT"):
            if col in out.columns:
                out[col] = out[col] * brent_mult

    ttf_shock_pct = float(exog_cfg.get("ttf_shock_pct", 0.0))
    if ttf_shock_pct != 0.0 and "TTF" in out.columns:
        out["TTF"] = out["TTF"] * (1.0 + (ttf_shock_pct / 100.0) * ramp)

    eex_shock_pct = float(exog_cfg.get("eex_shock_pct", 0.0))
    if eex_shock_pct != 0.0 and "EEX_BASE_M1" in out.columns:
        out["EEX_BASE_M1"] = out["EEX_BASE_M1"] * (1.0 + (eex_shock_pct / 100.0) * ramp)

    matif_shock_pct = float(exog_cfg.get("matif_shock_pct", 0.0))
    if matif_shock_pct != 0.0:
        matif_mult = 1.0 + (matif_shock_pct / 100.0) * ramp
        for col in ("MATIF_GRAU", "MATIF_PORUMB", "MATIF_RAPITA"):
            if col in out.columns:
                out[col] = out[col] * matif_mult

    cfa_shift_pp = float(exog_cfg.get("cfa_shift_pp", 0.0))
    if cfa_shift_pp != 0.0 and "CFA_INFLATION_12M" in out.columns:
        out["CFA_INFLATION_12M"] = (out["CFA_INFLATION_12M"] + cfa_shift_pp * ramp).clip(lower=1.0)

    return out
