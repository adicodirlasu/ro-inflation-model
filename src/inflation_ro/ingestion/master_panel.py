"""Constructia Master Panel-ului lunar unificat pentru prognoza inflatiei in Romania."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

from inflation_ro.ingestion.eurostat_client import (
    fetch_ea_hicp_components,
    fetch_ecb_fx_monthly,
    fetch_ppi_by_sector,
)
from inflation_ro.ingestion.local_macro import save_dataframe

SUBCOMPONENT_MAP: Dict[str, str] = {
    "INS_CALC_CORE_ALIM": "CORE_FOOD_PROC",
    "INS_CALC_CORE_NEALIM": "CORE_NEIG",
    "INS_CALC_CORE_SERV": "CORE_SERV",
    "INS_CALC_LFO": "EXOG_LFO",
    "INS_CALC_COMBUSTIBILI": "EXOG_FUELS",
    "INS_CALC_ELECTRICITATE_GAZE": "EXOG_ENERGY",
    "INS_CALC_ADMINISTRATE": "EXOG_ADMIN",
    "INS_CALC_TUTUN_ALCOOL": "EXOG_TOB_ALC",
    "INS_CALC_CORE_TOTAL": "CORE2_AJUSTAT",
}


def _read_processed(base_no_ext: Path) -> pd.DataFrame:
    pq = base_no_ext.with_suffix(".parquet")
    csv = base_no_ext.with_suffix(".csv")
    if pq.exists():
        df = pd.read_parquet(pq)
    elif csv.exists():
        df = pd.read_csv(csv, index_col=0)
    else:
        return pd.DataFrame()
    df.index = pd.PeriodIndex(df.index.astype(str), freq="M")
    df.index.name = "period"
    return df.sort_index()


def load_manual_subcomponents(manual_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Construieste indicii lunari (2009-01=100) si matricea ponderilor oficiale pentru cele 8 blocuri + CORE2."""
    path = manual_dir / "subcomponente_ipc_calculate.csv"
    df = pd.read_csv(path)
    df = df[df["serie_calculata"].isin(SUBCOMPONENT_MAP)].copy()
    df["code"] = df["serie_calculata"].map(SUBCOMPONENT_MAP)
    df["period"] = pd.PeriodIndex(df["luna"].astype(str).str.strip(), freq="M")

    mom_pct_wide = df.pivot(index="period", columns="code", values="rata_luna_luna_pct").sort_index()
    weights_wide = df.pivot(index="period", columns="code", values="coeficient_din_10000").sort_index() / 100.0
    weights_wide = weights_wide[[c for c in weights_wide.columns if c != "CORE2_AJUSTAT"]]

    indices = pd.DataFrame(index=mom_pct_wide.index)
    for col in mom_pct_wide.columns:
        factors = 1.0 + pd.to_numeric(mom_pct_wide[col], errors="coerce") / 100.0
        # Prima luna de start devine baza 100.0; pasii ulteriori acumuleaza exact variatiile lunare oficiale
        factors_clean = factors.copy()
        factors_clean.iloc[0] = 1.0
        indices[f"{col}_INDEX"] = 100.0 * factors_clean.cumprod()

    indices.index.name = "period"
    weights_wide.index.name = "period"
    return indices, weights_wide


def compute_cross_sectional_ipc_features(manual_dir: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Calculeaza trimmed mean, mediana si indicii de difuzie din cele ~106 categorii INS TEMPO."""
    path = manual_dir / "ins_ipc_tempo_detaliat.csv"
    df = pd.read_csv(path)
    df["period"] = pd.PeriodIndex(df["luna"].astype(str).str.strip(), freq="M")
    df["mom_pct"] = pd.to_numeric(df["indice_luna_anterioara_100"], errors="coerce") - 100.0
    df["yoy_pct"] = pd.to_numeric(df["indice_aceeasi_luna_an_precedent_100"], errors="coerce") - 100.0

    # Extragem rata MoM oficiala pentru TOTAL IPC (pentru completarea ultimelor luni)
    total_df = df[df["categorie_ins"].astype(str).str.strip().str.upper() == "TOTAL"].copy()
    total_mom_pct = total_df.groupby("period")["mom_pct"].first().sort_index()

    sub = df[pd.to_numeric(df["nivel_ins"], errors="coerce").fillna(0) > 0].copy()

    rows = []
    for period, grp in sub.groupby("period"):
        moms = grp["mom_pct"].dropna().to_numpy(dtype=float)
        yoys = grp["yoy_pct"].dropna().to_numpy(dtype=float)
        row = {"period": period}
        if len(moms) >= 10:
            row["IPC_TRIMMED_MEAN_15_MOM"] = float(trim_mean(moms, proportiontocut=0.15))
            row["IPC_MEDIAN_MOM"] = float(np.median(moms))
        else:
            row["IPC_TRIMMED_MEAN_15_MOM"] = float("nan")
            row["IPC_MEDIAN_MOM"] = float("nan")
        if len(yoys) >= 10:
            row["IPC_DIFFUSION_GT3"] = float(100.0 * np.mean(yoys > 3.0))
            row["IPC_DIFFUSION_GT5"] = float(100.0 * np.mean(yoys > 5.0))
        else:
            row["IPC_DIFFUSION_GT3"] = float("nan")
            row["IPC_DIFFUSION_GT5"] = float("nan")
        rows.append(row)

    cs_df = pd.DataFrame(rows).set_index("period").sort_index()
    return cs_df, total_mom_pct


def load_manual_expectations_and_commodities(manual_dir: Path) -> pd.DataFrame:
    """Incarca seriile CFA Romania, observatiile BNR CORE2, MATIF c1 si EEX Romania."""
    frames = []

    cfa_path = manual_dir / "anticipatii_cfa_romania.csv"
    if cfa_path.exists():
        cfa = pd.read_csv(cfa_path)
        cfa["period"] = pd.PeriodIndex(cfa["luna_sondaj"].astype(str).str.strip(), freq="M")
        cfa = cfa.set_index("period").sort_index()
        cfa_clean = pd.DataFrame(
            {
                "CFA_INDICATOR": pd.to_numeric(cfa["indicator_cfa_puncte"], errors="coerce"),
                "CFA_INFLATION_12M": pd.to_numeric(cfa["inflatie_12l_pct"], errors="coerce"),
                "CFA_EURRON_6M": pd.to_numeric(cfa["eurron_6l"], errors="coerce"),
                "CFA_EURRON_12M": pd.to_numeric(cfa["eurron_12l"], errors="coerce"),
            },
            index=cfa.index,
        )
        frames.append(cfa_clean)

    inf_path = manual_dir / "inflatie_lunara.csv"
    if inf_path.exists():
        inf = pd.read_csv(inf_path)
        inf["period"] = pd.PeriodIndex(inf["Luna"].astype(str).str.strip(), freq="M")
        inf = inf.set_index("period").sort_index()
        keep_cols = [
            "BNR_CORE2_AJUSTAT_AA",
            "BNR_CORE2_AJUSTAT_MOMENTUM_3M_SA",
            "BNR_CORE2_ALIM_MOMENTUM_3M_SA",
            "BNR_CORE2_NEALIM_MOMENTUM_3M_SA",
            "BNR_CORE2_SERV_MOMENTUM_3M_SA",
            "IPC_TOTAL_AA",
            "IPC_ALIMENTARE_TOTAL_AA",
            "IPC_NEALIMENTARE_TOTAL_AA",
            "IPC_SERVICII_TOTAL_AA",
        ]
        keep = [c for c in keep_cols if c in inf.columns]
        frames.append(inf[keep].apply(pd.to_numeric, errors="coerce"))

    matif_path = manual_dir / "matif_istoric_lseg.csv"
    if matif_path.exists():
        matif = pd.read_csv(matif_path)
        matif["date"] = pd.to_datetime(matif["data_cotatie"], errors="coerce")
        matif = matif.dropna(subset=["date"]).copy()
        matif["period"] = matif["date"].dt.to_period("M")
        matif["price"] = pd.to_numeric(matif["settlement"], errors="coerce").fillna(
            pd.to_numeric(matif["ultimul_pret"], errors="coerce")
        )
        matif_m = matif.groupby(["period", "produs"])["price"].mean().unstack("produs").sort_index()
        matif_m.columns = [f"MATIF_{c}" for c in matif_m.columns]
        frames.append(matif_m)

    eex_path = manual_dir / "energy" / "istoric_eex.csv"
    if eex_path.exists():
        eex = pd.read_csv(eex_path, low_memory=False)
        eex = eex[eex["ric"].isin(["FHBMc1", "FHBQc1", "FHBYc1"])].copy()
        eex["date"] = pd.to_datetime(eex["date"], errors="coerce")
        eex = eex.dropna(subset=["date"]).copy()
        eex["period"] = eex["date"].dt.to_period("M")
        eex["close_eur_mwh"] = pd.to_numeric(eex["close_eur_mwh"], errors="coerce")
        eex_m = eex.groupby(["period", "ric"])["close_eur_mwh"].mean().unstack("ric").sort_index()
        rename_eex = {"FHBMc1": "EEX_BASE_M1", "FHBQc1": "EEX_BASE_Q1", "FHBYc1": "EEX_BASE_Y1"}
        eex_m = eex_m.rename(columns=rename_eex)
        frames.append(eex_m)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1).sort_index()
    out.index.name = "period"
    return out


def build_master_panel(
    data_dir: Path,
    fetch_online_extras: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fuzioneaza toate sursele procesate si manuale intr-un singur Master Panel lunar
    plus matricea ponderilor lunare oficiale, si le salveaza in data/processed/.
    """
    processed_dir = data_dir / "processed"
    manual_dir = data_dir / "manual"

    local_m = _read_processed(processed_dir / "local_macro_monthly")
    local_hf = _read_processed(processed_dir / "local_daily_hf_monthly")
    hicp_ro = _read_processed(processed_dir / "eurostat_hicp_i25")
    surveys = _read_processed(processed_dir / "eurostat_dg_ecfin_surveys")

    if not hicp_ro.empty:
        rename_hicp = {c: f"IAPC_{c}_INDEX" for c in hicp_ro.columns}
        if "CP00" in hicp_ro.columns:
            rename_hicp["CP00"] = "IAPC_CP00_INDEX"
        if "TOT_X_NRG_FOOD" in hicp_ro.columns:
            rename_hicp["TOT_X_NRG_FOOD"] = "IAPC_CORE_INDEX"
        hicp_ro = hicp_ro.rename(columns=rename_hicp)

    parts = [df for df in (local_m, local_hf, hicp_ro, surveys) if not df.empty]

    weights_df = pd.DataFrame()
    if (manual_dir / "subcomponente_ipc_calculate.csv").exists():
        sub_idx, weights_df = load_manual_subcomponents(manual_dir)
        parts.append(sub_idx)

    total_mom_pct = pd.Series(dtype=float)
    if (manual_dir / "ins_ipc_tempo_detaliat.csv").exists():
        cs_df, total_mom_pct = compute_cross_sectional_ipc_features(manual_dir)
        parts.append(cs_df)

    man_extra = load_manual_expectations_and_commodities(manual_dir)
    if not man_extra.empty:
        parts.append(man_extra)

    if fetch_online_extras:
        for fn_name, fetcher, cache_name in [
            ("ECB FX", lambda: fetch_ecb_fx_monthly("2005-01"), "ecb_fx_monthly"),
            ("EA20 HICP", lambda: fetch_ea_hicp_components("2005-01"), "eurostat_ea_hicp_i25"),
            ("RO PPI Sector", lambda: fetch_ppi_by_sector("RO", "2005-01"), "eurostat_ro_ppi_sector"),
        ]:
            try:
                extra_df = fetcher()
                if not extra_df.empty:
                    save_dataframe(extra_df, processed_dir / cache_name)
                    parts.append(extra_df)
            except Exception as exc:
                print(f"[AVERTISMENT] {fn_name} nu a putut fi descarcat acum ({exc}); incerc cache local.")
                cached = _read_processed(processed_dir / cache_name)
                if not cached.empty:
                    parts.append(cached)
    else:
        for cache_name in ("ecb_fx_monthly", "eurostat_ea_hicp_i25", "eurostat_ro_ppi_sector"):
            cached = _read_processed(processed_dir / cache_name)
            if not cached.empty:
                parts.append(cached)

    panel = pd.concat(parts, axis=1).sort_index()
    panel = panel.loc[:, ~panel.columns.duplicated()]

    # Construim seria IPC_TOTAL_INDEX completand ultimele luni lipsa din RO_CPI_INDEX cu INS MoM oficial
    if "RO_CPI_INDEX" in panel.columns:
        ipc_total = panel["RO_CPI_INDEX"].copy()
        if not total_mom_pct.empty:
            valid_idx = ipc_total.dropna().index
            if not valid_idx.empty:
                last_p = valid_idx[-1]
                cur_val = float(ipc_total.loc[last_p])
                for p in total_mom_pct.index:
                    if p > last_p and p in ipc_total.index and pd.isna(ipc_total.loc[p]):
                        cur_val = cur_val * (1.0 + float(total_mom_pct.loc[p]) / 100.0)
                        ipc_total.loc[p] = cur_val
        panel["IPC_TOTAL_INDEX"] = ipc_total

    # Pastram fereastra standard 2007-01 .. ultima luna cu preturi observate
    panel = panel.loc[panel.index >= pd.Period("2007-01", "M")].copy()
    panel.index.name = "period"

    save_dataframe(panel, processed_dir / "master_panel_monthly")
    if not weights_df.empty:
        save_dataframe(weights_df, processed_dir / "master_weights_monthly")

    return panel, weights_df
