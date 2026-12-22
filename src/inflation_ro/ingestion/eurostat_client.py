"""Client pentru API-ul Eurostat Dissemination v1.0 (JSON-stat) — HICP si sondaje DG ECFIN."""

from __future__ import annotations

import io
from itertools import product
from typing import Dict, Iterable, List, Optional

import httpx
import pandas as pd

EUROSTAT_BASE_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data"
ECB_EXR_BASE_URL = "https://data-api.ecb.europa.eu/service/data/EXR"


def parse_jsonstat(payload: dict) -> pd.DataFrame:
    """Converteste un raspuns JSON-stat 2.0 intr-un DataFrame tabular."""
    dim_ids: List[str] = payload["id"]
    sizes: List[int] = payload["size"]
    dimensions: dict = payload["dimension"]

    axis_codes: List[List[str]] = []
    for dim_id in dim_ids:
        cat = dimensions[dim_id]["category"]
        idx_map: Dict[str, int] = cat["index"]
        ordered = [k for k, _ in sorted(idx_map.items(), key=lambda kv: kv[1])]
        axis_codes.append(ordered)

    raw_values = payload.get("value", {})
    rows = []
    if isinstance(raw_values, dict):
        for flat_str, val in raw_values.items():
            flat_idx = int(flat_str)
            coords = []
            rem = flat_idx
            for sz in reversed(sizes):
                coords.append(rem % sz)
                rem //= sz
            coords.reverse()
            row = {dim_ids[i]: axis_codes[i][coords[i]] for i in range(len(dim_ids))}
            row["value"] = float(val) if val is not None else float("nan")
            rows.append(row)
    elif isinstance(raw_values, list):
        for flat_idx, combo in enumerate(product(*axis_codes)):
            val = raw_values[flat_idx]
            if val is not None:
                row = {dim_ids[i]: combo[i] for i in range(len(dim_ids))}
                row["value"] = float(val)
                rows.append(row)

    return pd.DataFrame(rows)


def fetch_eurostat_dataset(
    dataset: str,
    params: Dict[str, str | Iterable[str]],
    base_url: str = EUROSTAT_BASE_URL,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Interogheaza API-ul Eurostat si returneaza un DataFrame curat."""
    query_items: List[tuple[str, str]] = [("lang", "en")]
    for key, val in params.items():
        if isinstance(val, str):
            query_items.append((key, val))
        else:
            for item in val:
                query_items.append((key, str(item)))

    url = f"{base_url.rstrip('/')}/{dataset}"
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url, params=query_items)
        resp.raise_for_status()
        payload = resp.json()
    return parse_jsonstat(payload)


def fetch_hicp_monthly(
    geo: str = "RO",
    coicop18_codes: Optional[List[str]] = None,
    unit: str = "I25",
    since_period: str = "2005-01",
) -> pd.DataFrame:
    """Descarca seriile lunare IAPC din tabelul unificat prc_hicp_minr (ECOICOP ver. 2)."""
    codes = coicop18_codes or [
        "CP00",
        "TOT_X_NRG_FOOD",
        "TOT_X_NRG_FOOD_NP",
        "IGD_NNRG",
        "SERV",
        "FOOD_P",
        "FOOD_NP",
        "NRG",
    ]
    df = fetch_eurostat_dataset(
        "prc_hicp_minr",
        {
            "freq": "M",
            "geo": geo,
            "unit": unit,
            "coicop18": codes,
            "sinceTimePeriod": since_period,
        },
    )
    if df.empty:
        return df
    wide = df.pivot(index="time", columns="coicop18", values="value").sort_index()
    wide.index = pd.PeriodIndex(wide.index, freq="M")
    wide.index.name = "period"
    return wide


def fetch_hicp_weights(
    geo: str = "RO",
    coicop18_codes: Optional[List[str]] = None,
    since_period: str = "2015",
) -> pd.DataFrame:
    """Descarca ponderile anuale IAPC din prc_hicp_inw (exprimate la 1000)."""
    codes = coicop18_codes or [
        "CP00",
        "TOT_X_NRG_FOOD",
        "TOT_X_NRG_FOOD_NP",
        "IGD_NNRG",
        "SERV",
        "FOOD_P",
        "FOOD_NP",
        "NRG",
    ]
    df = fetch_eurostat_dataset(
        "prc_hicp_inw",
        {
            "freq": "A",
            "geo": geo,
            "coicop": codes,
            "sinceTimePeriod": since_period,
        },
    )
    if df.empty:
        return df
    return df.pivot(index="time", columns="coicop", values="value").sort_index()


def fetch_dg_ecfin_surveys(
    geo: str = "RO",
    datasets: Optional[List[str]] = None,
    since_period: str = "2005-01",
) -> pd.DataFrame:
    """Descarca indicii lunari DG ECFIN de incredere si asteptari de preturi."""
    ds_list = datasets or ["ei_bsco_m", "ei_bsin_m_r2", "ei_bsrt_m_r2", "ei_bsse_m_r2"]
    frames = []
    skip_cols = {"freq", "geo", "s_adj", "time", "value", "unit"}
    for ds in ds_list:
        df = fetch_eurostat_dataset(
            ds,
            {"freq": "M", "geo": geo, "s_adj": "SA", "sinceTimePeriod": since_period},
        )
        if df.empty:
            continue
        indic_col = (
            "indic"
            if "indic" in df.columns
            else [c for c in df.columns if c not in skip_cols][0]
        )
        unit_suffix = ("__" + df["unit"].astype(str)) if "unit" in df.columns else ""
        df["series_id"] = ds.upper() + "__" + df[indic_col].astype(str) + unit_suffix
        wide = df.pivot_table(index="time", columns="series_id", values="value", aggfunc="first")
        frames.append(wide)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, axis=1).sort_index()
    combined.index = pd.PeriodIndex(combined.index, freq="M")
    combined.index.name = "period"
    return combined


def fetch_ecb_fx_monthly(since_period: str = "2005-01", timeout: float = 25.0) -> pd.DataFrame:
    """Descarca seriile lunare EUR/RON si EUR/USD din BCE Data API si calculeaza USD/RON."""
    series_keys = {
        "EURRON_ECB": "M.RON.EUR.SP00.A",
        "EURUSD": "M.USD.EUR.SP00.A",
    }
    cols: Dict[str, pd.Series] = {}
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        for col_name, key in series_keys.items():
            url = f"{ECB_EXR_BASE_URL}/{key}"
            resp = client.get(url, params={"startPeriod": since_period, "format": "csvdata"})
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            s = df.set_index("TIME_PERIOD")["OBS_VALUE"].astype(float)
            s.index = pd.PeriodIndex(s.index, freq="M")
            cols[col_name] = s.sort_index()

    fx_df = pd.DataFrame(cols)
    if "EURRON_ECB" in fx_df.columns and "EURUSD" in fx_df.columns:
        fx_df["USDRON"] = fx_df["EURRON_ECB"] / fx_df["EURUSD"]
    fx_df.index.name = "period"
    return fx_df


def fetch_ea_hicp_components(since_period: str = "2005-01") -> pd.DataFrame:
    """Descarca componentele IAPC pentru Zona Euro (EA20) din prc_hicp_minr."""
    df = fetch_hicp_monthly(
        geo="EA20",
        coicop18_codes=["CP00", "TOT_X_NRG_FOOD", "IGD_NNRG", "SERV", "FOOD_P", "NRG"],
        unit="I25",
        since_period=since_period,
    )
    if df.empty:
        return df
    df.columns = [f"EA_HICP_{c}" for c in df.columns]
    return df


def fetch_ppi_by_sector(geo: str = "RO", since_period: str = "2005-01") -> pd.DataFrame:
    """Descarca IPP piata interna pe ramuri (alimentar, bunuri de consum, energie) din sts_inppd_m."""
    codes = ["B-E36", "C10", "MIG_COG", "MIG_NRG"]
    frames: List[pd.DataFrame] = []
    for code in codes:
        try:
            df = fetch_eurostat_dataset(
                "sts_inppd_m",
                {
                    "freq": "M",
                    "geo": geo,
                    "indic_bt": "PRC_PRR",
                    "nace_r2": code,
                    "s_adj": "NSA",
                    "unit": "I21",
                    "sinceTimePeriod": since_period,
                },
            )
        except Exception:
            continue
        if not df.empty:
            s = df.set_index("time")["value"].astype(float)
            s.index = pd.PeriodIndex(s.index, freq="M")
            frames.append(s.rename(f"RO_PPI_{code.replace('-', '_')}"))
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, axis=1).sort_index()
    out.index.name = "period"
    return out
