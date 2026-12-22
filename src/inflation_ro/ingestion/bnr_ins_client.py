"""Client pentru cursurile XML BNR, API INS TEMPO si fisiere manuale BNR CORE2."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List

import httpx
import pandas as pd

BNR_NS = {"bnr": "http://www.bnr.ro/xsd"}


def parse_bnr_fx_xml(xml_bytes: bytes, currencies: tuple[str, ...] = ("EUR", "USD")) -> pd.DataFrame:
    """Parseaza fluxul XML oficial al cursurilor BNR intr-un DataFrame zilnic."""
    root = ET.fromstring(xml_bytes)
    rows: List[Dict[str, object]] = []
    for cube in root.findall(".//bnr:Cube", BNR_NS):
        date_str = cube.attrib.get("date")
        if not date_str:
            continue
        record: Dict[str, object] = {"date": date_str}
        for rate in cube.findall("bnr:Rate", BNR_NS):
            ccy = rate.attrib.get("currency")
            if ccy in currencies and rate.text:
                mult = float(rate.attrib.get("multiplier", "1"))
                record[f"{ccy}RON"] = float(rate.text) / mult
        rows.append(record)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def fetch_bnr_fx_year(
    year: int,
    currencies: tuple[str, ...] = ("EUR", "USD"),
    timeout: float = 20.0,
) -> pd.DataFrame:
    """Descarca arhiva XML anuala a cursurilor BNR."""
    url = f"https://www.bnr.ro/files/xml/years/nbrfxrates{year}.xml"
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return parse_bnr_fx_xml(resp.content, currencies=currencies)


def fetch_ins_tempo_matrix_metadata(
    matrix_code: str,
    base_url: str = "http://statistici.insse.ro:8077/tempo-ins",
) -> dict:
    """Extrage metadatele unei matrici INS TEMPO Online (ex. IPC102A)."""
    url = f"{base_url.rstrip('/')}/matrix/{matrix_code}"
    with httpx.Client(timeout=25.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()


def load_manual_core_series(manual_dir: Path) -> pd.DataFrame:
    """Incarca seriile manuale BNR CORE2 ajustat / sub-componente din data/manual/ daca exista."""
    candidates = sorted(manual_dir.glob("*core*.csv")) + sorted(manual_dir.glob("*CORE*.csv"))
    if not candidates:
        return pd.DataFrame()
    df = pd.read_csv(candidates[0])
    date_col = df.columns[0]
    df = df.dropna(subset=[date_col]).copy()
    df.index = pd.PeriodIndex(df[date_col].astype(str).str.strip().str.slice(0, 7), freq="M")
    df = df.drop(columns=[date_col]).sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.index.name = "period"
    return df
