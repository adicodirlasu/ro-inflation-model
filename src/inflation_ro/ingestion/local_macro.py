"""Conector pentru seriile macro-financiare locale din OneDrive (Codex/Date Macro)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


def _parse_month_index(series: pd.Series) -> pd.PeriodIndex:
    return pd.PeriodIndex(series.astype(str).str.strip(), freq="M")


def load_onedrive_monthly(csv_path: Path) -> pd.DataFrame:
    """Incarca seria lunara macro-financiara si o indexeaza pe PeriodIndex('M')."""
    df = pd.read_csv(csv_path)
    date_col = "Luna" if "Luna" in df.columns else df.columns[0]
    df = df.dropna(subset=[date_col]).copy()
    df.index = _parse_month_index(df[date_col])
    df = df.drop(columns=[date_col]).sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.index.name = "period"
    return df


def load_onedrive_daily(csv_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Incarca seriile zilnice financiare si construieste agregari lunare high-frequency."""
    df = pd.read_csv(csv_path)
    date_col = "Data" if "Data" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col).sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    monthly_period = df.index.to_period("M")
    grouped = df.groupby(monthly_period)

    agg_cols: Dict[str, pd.Series] = {}
    if "EURRON_D" in df.columns:
        agg_cols["EURRON_D_MEAN"] = grouped["EURRON_D"].mean()
        agg_cols["EURRON_D_EOP"] = grouped["EURRON_D"].last()
        ret = np.log(df["EURRON_D"] / df["EURRON_D"].shift(1)) * 100.0
        agg_cols["EURRON_D_RVOL"] = ret.groupby(monthly_period).std()
    if "ROBOR_3M" in df.columns:
        agg_cols["ROBOR_3M_EOP"] = grouped["ROBOR_3M"].last()
    if "RO_YIELD_RON_10Y" in df.columns and "RO_YIELD_RON_1Y" in df.columns:
        slope = df["RO_YIELD_RON_10Y"] - df["RO_YIELD_RON_1Y"]
        agg_cols["RO_YIELD_SLOPE_10Y_1Y"] = slope.groupby(monthly_period).mean()
    if "BET" in df.columns:
        agg_cols["BET_MEAN"] = grouped["BET"].mean()
    if "SP500" in df.columns:
        agg_cols["SP500_MEAN"] = grouped["SP500"].mean()

    monthly_hf = pd.DataFrame(agg_cols)
    monthly_hf.index.name = "period"
    return df, monthly_hf


def load_onedrive_quarterly_gdp(xlsx_path: Path, sheet_name: str = "Date trimestriale") -> pd.DataFrame:
    """Extrage seriile trimestriale de PIB din workbook-ul Excel fara a modifica fisierul sursa."""
    df_raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None)
    header_idx = None
    for idx, val in enumerate(df_raw.iloc[:10, 0]):
        if isinstance(val, str) and val.strip().lower() in {"trimestru", "period", "quarter"}:
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError(f"Nu am gasit randul de antet in foaia '{sheet_name}' din {xlsx_path}.")

    headers = df_raw.iloc[header_idx].astype(str).str.strip().tolist()
    df = df_raw.iloc[header_idx + 1 :].copy()
    df.columns = headers
    q_col = headers[0]
    df = df.dropna(subset=[q_col]).copy()
    df = df[df[q_col].astype(str).str.match(r"^\d{4}-Q[1-4]$")].copy()
    df.index = pd.PeriodIndex(df[q_col].astype(str).str.strip(), freq="Q")
    df = df.drop(columns=[q_col]).sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.index.name = "quarter"
    return df


def save_dataframe(df: pd.DataFrame, base_path_no_ext: Path) -> Path:
    """Salveaza in format Parquet daca pyarrow este disponibil, altfel CSV."""
    base_path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    df_out = df.copy()
    if isinstance(df_out.index, (pd.PeriodIndex, pd.DatetimeIndex)):
        df_out.index = df_out.index.astype(str)
    try:
        out_path = base_path_no_ext.with_suffix(".parquet")
        df_out.to_parquet(out_path)
        return out_path
    except Exception:
        out_path = base_path_no_ext.with_suffix(".csv")
        df_out.to_csv(out_path)
        return out_path
