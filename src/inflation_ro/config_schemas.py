"""Validare Pydantic v2 pentru fisierele de configurare YAML."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

YYYY_MM_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class ComponentDefinition(BaseModel):
    code: str
    name: str
    group_bnr: Literal["CORE2_AJUSTAT", "EXOGENOUS"]
    group_ins: Literal["FOOD", "NON_FOOD", "SERVICES"]
    hicp_proxy: str
    description: str = ""


class HierarchyWeightsConfig(BaseModel):
    bnr_components: List[ComponentDefinition]
    annual_ipc_weights: Dict[str, Dict[str, float]]

    @model_validator(mode="after")
    def validate_weights_and_codes(self) -> "HierarchyWeightsConfig":
        valid_codes = {c.code for c in self.bnr_components}
        if len(valid_codes) != len(self.bnr_components):
            raise ValueError("Coduri duplicate in bnr_components.")
        for year, w_map in self.annual_ipc_weights.items():
            if set(w_map.keys()) != valid_codes:
                missing = valid_codes - set(w_map.keys())
                extra = set(w_map.keys()) - valid_codes
                raise ValueError(f"Anul {year} are chei invalide. Lipsa={missing}, Extra={extra}")
            total = sum(w_map.values())
            if abs(total - 100.0) > 1e-3:
                raise ValueError(f"Suma ponderilor pentru {year} este {total:.4f}%, trebuie sa fie 100.00%.")
        return self


class FiscalEvent(BaseModel):
    id: str
    date: str
    kind: Literal["VAT", "EXCISE", "ENERGY_REGIME", "ADMINISTERED"]
    description: str
    impacts_pp: Dict[str, float] = Field(default_factory=dict)

    @field_validator("date")
    @classmethod
    def check_date_fmt(cls, v: str) -> str:
        if not YYYY_MM_RE.match(v):
            raise ValueError(f"Data '{v}' trebuie sa respecte formatul YYYY-MM.")
        return v


class FiscalCalendarConfig(BaseModel):
    events: List[FiscalEvent]


class SeriesLagRule(BaseModel):
    frequency: Literal["D", "M", "Q"]
    publication_lag_days: int = Field(ge=0, le=365)


class PublicationLagsConfig(BaseModel):
    default_monthly_lag_days: int = Field(ge=0, le=365)
    series_lags: Dict[str, SeriesLagRule]


class DataSourcesConfig(BaseModel):
    onedrive_macro_dir: str
    local_files: Dict[str, str]
    gdrive: Dict[str, object]
    eurostat: Dict[str, object]
    bnr: Dict[str, str]
    ins_tempo: Dict[str, object]
    ecb: Dict[str, str] = Field(default_factory=dict)


class AllConfigs(BaseModel):
    data_sources: DataSourcesConfig
    hierarchy: HierarchyWeightsConfig
    fiscal_calendar: FiscalCalendarConfig
    publication_lags: PublicationLagsConfig


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_and_validate_configs(config_dir: Path) -> AllConfigs:
    data_sources = DataSourcesConfig.model_validate(load_yaml(config_dir / "data_sources.yaml"))
    hierarchy = HierarchyWeightsConfig.model_validate(load_yaml(config_dir / "hierarchy_weights.yaml"))
    fiscal = FiscalCalendarConfig.model_validate(load_yaml(config_dir / "fiscal_calendar.yaml"))
    pub_lags = PublicationLagsConfig.model_validate(load_yaml(config_dir / "publication_lags.yaml"))

    valid_codes = {c.code for c in hierarchy.bnr_components}
    for ev in fiscal.events:
        unknown = set(ev.impacts_pp.keys()) - valid_codes
        if unknown:
            raise ValueError(f"Evenimentul fiscal '{ev.id}' contine componente necunoscute: {unknown}")

    return AllConfigs(
        data_sources=data_sources,
        hierarchy=hierarchy,
        fiscal_calendar=fiscal,
        publication_lags=pub_lags,
    )
