"""Modul optional NLP: scorare ton hawkish/dovish pentru comunicatele si rapoartele BNR."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

HAWKISH_TERMS = (
    "presiuni inflationiste",
    "cresterea preturilor",
    "accelerarea inflatiei",
    "risc in sus",
    "riscuri in sus",
    "majorare accize",
    "crestere tva",
    "depreciere",
    "exces de cerere",
    "tensionare",
    "intarire",
    "restrictiva",
    "inflatie persistenta",
    "core2 ridicat",
)

DOVISH_TERMS = (
    "dezinflatie",
    "temperarea inflatiei",
    "scaderea preturilor",
    "risc in jos",
    "riscuri in jos",
    "deficit de cerere",
    "incetinire economica",
    "relaxare",
    "reducerea ratei",
    "ancorarea anticipatiilor",
    "stabilizare",
    "moderare",
)


def score_bnr_text(text: str) -> Dict[str, float]:
    """Calculeaza un scor simplu de ton hawkish vs dovish (-1..+1) pe text romanesc normalizat."""
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    norm = (
        norm.replace("ă", "a")
        .replace("â", "a")
        .replace("î", "i")
        .replace("ș", "s")
        .replace("ş", "s")
        .replace("ț", "t")
        .replace("ţ", "t")
    )
    hawk = sum(norm.count(term) for term in HAWKISH_TERMS)
    dove = sum(norm.count(term) for term in DOVISH_TERMS)
    tot = hawk + dove
    tone = float((hawk - dove) / tot) if tot > 0 else 0.0
    return {
        "hawkish_hits": float(hawk),
        "dovish_hits": float(dove),
        "net_inflation_tone": tone,
    }


def score_bnr_directory(text_dir: Path) -> pd.DataFrame:
    """Parcurge fisierele .txt/.md din `text_dir` si construieste un DataFrame cu scorurile NLP."""
    if not text_dir.exists():
        return pd.DataFrame()
    rows: List[Dict[str, object]] = []
    for p in sorted(list(text_dir.glob("*.txt")) + list(text_dir.glob("*.md"))):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        scores = score_bnr_text(txt)
        rows.append({"file": p.name, **scores})
    return pd.DataFrame(rows)
