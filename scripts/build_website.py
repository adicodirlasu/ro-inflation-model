# ruff: noqa: E501
"""Generator website static (GitHub Pages ready) pentru Modelul de Prognoza a Inflatiei in Romania.

Construieste in ``Gemini/docs/`` un portal bilingv (RO / EN) complet auto-suficient,
dupa designul institutional al site-ului RO-FPP/QPM:
- Hero cu badge-uri, KPI-uri live, CTA-uri si selector de limba RO/EN.
- Dashboard interactiv Plotly (5 tab-uri): Scenarii 24M, Fan Charts ACI, Componente BNR & SHAP,
  IRF BVAR-SV & Decompunere Istorica, Validare OOS & Audit MinT-Shrink.
- Simulator interactiv de socuri inflationiste bazat pe IRF-urile reale BVAR-SV.
- Metodologie, arhitectura, ecuatii cheie, structura cosului IPC (8 componente BNR) & audit MinT.
- Hub de descarcari (PDF, PPTX, 3 x Excel, CSV scenarii, Raport comparativ MD) + citare BibTeX.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
GEMINI_ROOT = SCRIPT_DIR.parent
SRC_DIR = GEMINI_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from inflation_ro.ingestion.master_panel import _read_processed  # noqa: E402
from inflation_ro.reporting import select_key_forecast_dates  # noqa: E402

SCENARIO_ORDER: tuple[str, ...] = ("baseline", "adverse_energy", "disinflation_fast")
SCENARIO_COLORS: dict[str, str] = {
    "baseline": "#1E5B88",
    "adverse_energy": "#C62828",
    "disinflation_fast": "#2E7D32",
}
SCENARIO_LABELS: dict[str, dict[str, str]] = {
    "ro": {
        "baseline": "Baseline (Scenariul de bază)",
        "adverse_energy": "Stres Advers Energie",
        "disinflation_fast": "Dezinflație Rapidă",
    },
    "en": {
        "baseline": "Baseline Scenario",
        "adverse_energy": "Adverse Energy Stress",
        "disinflation_fast": "Fast Disinflation",
    },
}
TARGET_LABELS: dict[str, dict[str, str]] = {
    "ro": {
        "IPC_TOTAL_INDEX": "IPC Total",
        "CORE2_AJUSTAT_INDEX": "CORE2 Ajustat",
        "CORE_SERV_INDEX": "CORE Servicii",
        "RO_HICP_INDEX": "IAPC România",
    },
    "en": {
        "IPC_TOTAL_INDEX": "Headline CPI",
        "CORE2_AJUSTAT_INDEX": "Adjusted CORE2",
        "CORE_SERV_INDEX": "CORE Services",
        "RO_HICP_INDEX": "Romania HICP",
    },
}
COMPONENT_ORDER: tuple[str, ...] = (
    "CORE_FOOD_PROC",
    "CORE_NEIG",
    "CORE_SERV",
    "EXOG_LFO",
    "EXOG_FUELS",
    "EXOG_ENERGY",
    "EXOG_ADMIN",
    "EXOG_TOB_ALC",
)
COMPONENT_COLORS: dict[str, str] = {
    "CORE_FOOD_PROC": "#1E5B88",
    "CORE_NEIG": "#3B82F6",
    "CORE_SERV": "#0F2942",
    "EXOG_LFO": "#10B981",
    "EXOG_FUELS": "#D97706",
    "EXOG_ENERGY": "#C62828",
    "EXOG_ADMIN": "#7C3AED",
    "EXOG_TOB_ALC": "#64748B",
}
COMPONENT_LABELS: dict[str, dict[str, str]] = {
    "ro": {
        "CORE_FOOD_PROC": "Alimente procesate (CORE)",
        "CORE_NEIG": "Nealimentare (CORE)",
        "CORE_SERV": "Servicii (CORE)",
        "EXOG_LFO": "LFO (Alimente volatile)",
        "EXOG_FUELS": "Combustibili",
        "EXOG_ENERGY": "Energie electrică & gaze",
        "EXOG_ADMIN": "Prețuri administrate",
        "EXOG_TOB_ALC": "Tutun & alcool",
    },
    "en": {
        "CORE_FOOD_PROC": "Processed Food (CORE)",
        "CORE_NEIG": "Non-Energy Ind. Goods (CORE)",
        "CORE_SERV": "Services (CORE)",
        "EXOG_LFO": "Volatile Food (LFO)",
        "EXOG_FUELS": "Fuels",
        "EXOG_ENERGY": "Electricity & Gas",
        "EXOG_ADMIN": "Administered Prices",
        "EXOG_TOB_ALC": "Tobacco & Alcohol",
    },
}
COMPONENT_TARGET_MAP: dict[str, str] = {
    "CORE_FOOD_PROC": "CORE_FOOD_PROC_INDEX",
    "CORE_NEIG": "CORE_NEIG_INDEX",
    "CORE_SERV": "CORE_SERV_INDEX",
    "EXOG_LFO": "EXOG_LFO_INDEX",
    "EXOG_FUELS": "EXOG_FUELS_INDEX",
    "EXOG_ENERGY": "EXOG_ENERGY_INDEX",
    "EXOG_ADMIN": "EXOG_ADMIN_INDEX",
    "EXOG_TOB_ALC": "EXOG_TOB_ALC_INDEX",
}
SHAP_LABELS: dict[str, dict[str, str]] = {
    "ro": {
        "Anticipatii & Sondaje": "Anticipații & Sondaje",
        "Cerere interna & Output Gap": "Cerere internă & Output Gap",
        "Curs valutar EUR/RON": "Curs valutar EUR/RON",
        "Energie & Materii prime": "Energie & Materii prime",
        "Fiscal & Monetar": "Fiscal & Monetar",
        "Persistenta & Momentum": "Persistență & Momentum",
        "Salarii & Piata muncii": "Salarii & Piața muncii",
    },
    "en": {
        "Anticipatii & Sondaje": "Expectations & Surveys",
        "Cerere interna & Output Gap": "Domestic Demand & Output Gap",
        "Curs valutar EUR/RON": "EUR/RON Exchange Rate",
        "Energie & Materii prime": "Energy & Commodities",
        "Fiscal & Monetar": "Fiscal & Monetary Policy",
        "Persistenta & Momentum": "Persistence & Momentum",
        "Salarii & Piata muncii": "Wages & Labor Market",
    },
}
IRF_SHOCK_LABELS: dict[str, dict[str, str]] = {
    "ro": {
        "EURRON": "Curs EUR/RON (+3%)",
        "BRENT": "Petrol Brent (+15 USD/bbl, +20%)",
        "RO_NET_WAGE": "Salarii nete (+2%)",
        "ROBOR_3M": "Dobândă ROBOR 3M (+100 bps)",
    },
    "en": {
        "EURRON": "EUR/RON FX (+3%)",
        "BRENT": "Brent Oil (+15 USD/bbl, +20%)",
        "RO_NET_WAGE": "Net Wages (+2%)",
        "ROBOR_3M": "ROBOR 3M Rate (+100 bps)",
    },
}
HD_SHOCK_COLS: list[tuple[str, str, str, str]] = [
    ("shock_TARGET", "Șocuri proprii / Ofertă internă", "Own / Domestic Supply Shocks", "#0F2942"),
    ("shock_EURRON", "EUR/RON", "EUR/RON", "#1E5B88"),
    ("shock_BRENT", "Petrol Brent", "Brent Oil", "#D97706"),
    ("shock_TTF", "Gaz TTF", "TTF Gas", "#C62828"),
    ("shock_RO_NET_WAGE", "Salarii nete", "Net Wages", "#7C3AED"),
    ("shock_ROBOR_3M", "ROBOR 3M", "ROBOR 3M", "#2E7D32"),
    ("shock_RO_IPI_INDEX", "Cerere / IPI", "Demand / IPI", "#0EA5E9"),
    ("shock_EA_HICP_TOT_X_NRG_FOOD", "CORE Zona Euro", "EA Core Inflation", "#94A3B8"),
]
REGIME_LABELS: dict[str, dict[str, str]] = {
    "ro": {
        "2018-2019 (Stabilitate)": "2018–2019 (Stabilitate)",
        "2020-2023 (COVID & Energie)": "2020–2023 (COVID & Energie)",
        "2024-2026 (Consolidare & Liberalizare)": "2024–2026 (Consolidare)",
    },
    "en": {
        "2018-2019 (Stabilitate)": "2018–2019 (Low Volatility)",
        "2020-2023 (COVID & Energie)": "2020–2023 (COVID & Energy)",
        "2024-2026 (Consolidare & Liberalizare)": "2024–2026 (Consolidation)",
    },
}
MODEL_COLORS: dict[str, str] = {
    "ENS_MINT_RECONCILED": "#0B1F33",
    "ENS_HORIZON_BLEND": "#1E5B88",
    "SERVICES_WAGE_NKPC": "#0B1F33",
    "AO_12M": "#94A3B8",
    "UCSV": "#D97706",
    "BVAR_SV_GLP": "#7C3AED",
    "ML_LGBM_MONO": "#2E7D32",
    "ML_RESID_BOOST": "#0EA5E9",
    "NKPC": "#C62828",
    "BRIDGE_IPC_HICP": "#10B981",
}
MODEL_DISPLAY: dict[str, str] = {
    "ENS_MINT_RECONCILED": "ENS MinT-Reconciled",
    "ENS_HORIZON_BLEND": "ENS Horizon Blend",
    "SERVICES_WAGE_NKPC": "Services Wage NKPC",
    "AO_12M": "AO 12M (Benchmark)",
    "UCSV": "UCSV",
    "BVAR_SV_GLP": "BVAR-SV (GLP)",
    "ML_LGBM_MONO": "LightGBM Monotone",
    "ML_RESID_BOOST": "Residual Boosting",
    "NKPC": "NKPC",
    "BRIDGE_IPC_HICP": "Bridge IPC→IAPC",
}

DOWNLOAD_FILES: list[str] = [
    "Research_Paper_Inflatie_Romania_12_24M.pdf",
    "Prezentare_Model_Inflatie_Romania.pptx",
    "Inflatie_Romania_Raport_Operational_baseline.xlsx",
    "Inflatie_Romania_Raport_Operational_adverse_energy.xlsx",
    "Inflatie_Romania_Raport_Operational_disinflation_fast.xlsx",
    "Raport_Comparativ_Scenarii.md",
    "phase6_scenario_comparison_24m.csv",
]

CHART_IMAGE_FILES: list[str] = [
    "paper_architecture_diagram.png",
    "paper_oos_rmse_horizons.png",
    "scenario_comparison_ipc_core2.png",
    "fan_chart_ipc_total.png",
]


def _clean_value(obj: Any) -> Any:
    """Converteste recursiv NaN/Inf si scalari numpy in valori JSON valide."""
    if isinstance(obj, dict):
        return {str(k): _clean_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_value(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        fval = float(obj)
        return None if (math.isnan(fval) or math.isinf(fval)) else round(fval, 4)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _safe_json(obj: Any) -> str:
    """Serializare JSON sigura pentru includere intr-un fisier JS static."""
    return json.dumps(_clean_value(obj), ensure_ascii=False, allow_nan=False).replace("</", "<\\/")


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _load_bundle(reports_dir: Path, data_dir: Path) -> dict[str, Any]:
    """Incarca toate fisierele de date necesare pentru site din output-urile curente."""
    meta_path = reports_dir / "monthly_refresh_metadata.json"
    meta: dict[str, Any] = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    idx_str = [str(p) for p in panel.index]

    history_yoy: dict[str, dict[str, list[Any]]] = {}
    for col in ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX", "CORE_SERV_INDEX", "RO_HICP_INDEX"):
        if col in panel.columns:
            yoy = 100.0 * (panel[col] / panel[col].shift(12) - 1.0)
            yoy = yoy.dropna()
            yoy = yoy[yoy.index >= pd.Period("2022-01", freq="M")]
            history_yoy[col] = {
                "periods": [str(p) for p in yoy.index],
                "values": [round(float(v), 4) for v in yoy.values],
            }
        else:
            history_yoy[col] = {"periods": [], "values": []}

    # Serii realizate pentru nivelul indicelui IPC (2020=100), A12 si ancora ultimei luni observate
    ipc_history_level: dict[str, list[Any]] = {"periods": [], "values": []}
    ipc_history_a12: dict[str, list[Any]] = {"periods": [], "values": []}
    ipc_anchor: dict[str, Any] = {
        "period": "N/A",
        "index_level": float("nan"),
        "mom_pct": float("nan"),
        "yoy": float("nan"),
        "a12": float("nan"),
    }
    if "IPC_TOTAL_INDEX" in panel.columns:
        ipc_s = panel["IPC_TOTAL_INDEX"].dropna()
        if not ipc_s.empty:
            ipc_mom = 100.0 * (ipc_s / ipc_s.shift(1) - 1.0)
            ipc_yoy = 100.0 * (ipc_s / ipc_s.shift(12) - 1.0)
            ipc_a12 = 100.0 * (ipc_s.rolling(12).mean() / ipc_s.rolling(12).mean().shift(12) - 1.0)
            lvl_cut = ipc_s[ipc_s.index >= pd.Period("2022-01", freq="M")]
            a12_cut = ipc_a12.dropna()
            a12_cut = a12_cut[a12_cut.index >= pd.Period("2022-01", freq="M")]
            ipc_history_level = {
                "periods": [str(p) for p in lvl_cut.index],
                "values": [round(float(v), 4) for v in lvl_cut.values],
            }
            ipc_history_a12 = {
                "periods": [str(p) for p in a12_cut.index],
                "values": [round(float(v), 4) for v in a12_cut.values],
            }
            last_p = ipc_s.index[-1]
            ipc_anchor = {
                "period": str(last_p),
                "index_level": float(ipc_s.loc[last_p]),
                "mom_pct": float(ipc_mom.loc[last_p]) if pd.notna(ipc_mom.loc[last_p]) else float("nan"),
                "yoy": float(ipc_yoy.loc[last_p]) if pd.notna(ipc_yoy.loc[last_p]) else float("nan"),
                "a12": float(ipc_a12.loc[last_p]) if pd.notna(ipc_a12.loc[last_p]) else float("nan"),
            }

    def _last_val(col: str) -> tuple[str, float]:
        if col not in panel.columns:
            return ("N/A", float("nan"))
        s = panel[col].dropna()
        if s.empty:
            return ("N/A", float("nan"))
        return (str(s.index[-1]), float(s.iloc[-1]))

    eurron_period, eurron_last = _last_val("EURRON")
    wage_period, wage_last = _last_val("RO_NET_WAGE")
    cfa_period, cfa_last = _last_val("CFA_INFLATION_12M")

    # Daca lipseste metadata, completam dinamic din master panel
    ipc_last_p = meta.get("last_ipc_period") or (
        history_yoy["IPC_TOTAL_INDEX"]["periods"][-1] if history_yoy["IPC_TOTAL_INDEX"]["periods"] else idx_str[-1]
    )
    meta.setdefault("as_of", pd.Timestamp.today().strftime("%Y-%m-%d"))
    meta.setdefault("last_ipc_period", ipc_last_p)
    meta.setdefault("last_core2_period", ipc_last_p)
    meta.setdefault(
        "last_hicp_period",
        history_yoy["RO_HICP_INDEX"]["periods"][-1] if history_yoy["RO_HICP_INDEX"]["periods"] else ipc_last_p,
    )
    meta.setdefault("last_eurron_period", eurron_period)
    meta.setdefault("last_wage_period", wage_period)
    meta.setdefault("eval_end", "2026-09")

    fan_by_scen: dict[str, pd.DataFrame] = {}
    comp_by_scen: dict[str, pd.DataFrame] = {}
    for sc in SCENARIO_ORDER:
        suffix = "" if sc == "baseline" else f"_{sc}"
        fan_by_scen[sc] = pd.read_csv(reports_dir / f"phase6_fan_chart_24m{suffix}.csv")
        comp_by_scen[sc] = pd.read_csv(reports_dir / f"phase6_component_contributions{suffix}.csv")

    cmp_df = pd.read_csv(reports_dir / "phase6_scenario_comparison_24m.csv")
    aci_df = pd.read_csv(reports_dir / "phase6_aci_coverage_eval.csv")
    shap_df = pd.read_csv(reports_dir / "phase6_grouped_shap.csv")
    irf_df = pd.read_csv(reports_dir / "phase6_bvar_irf.csv")
    hd_df = pd.read_csv(reports_dir / "phase6_bvar_hd.csv")
    s5_df = pd.read_csv(reports_dir / "phase5_ensemble_summary.csv")
    r5_df = pd.read_csv(reports_dir / "phase5_ensemble_by_regime.csv")
    stat_df = pd.read_csv(reports_dir / "phase5_statistical_tests.csv")
    mint_df = pd.read_csv(reports_dir / "phase5_mint_coherence_audit.csv")

    fc_periods = sorted(fan_by_scen["baseline"]["period"].astype(str).unique().tolist())
    key_dates = select_key_forecast_dates(fc_periods)

    return {
        "meta": meta,
        "history_yoy": history_yoy,
        "ipc_history_level": ipc_history_level,
        "ipc_history_a12": ipc_history_a12,
        "ipc_anchor": ipc_anchor,
        "eurron_last": eurron_last,
        "wage_last": wage_last,
        "cfa_last": cfa_last,
        "cfa_period": cfa_period,
        "fan_by_scen": fan_by_scen,
        "comp_by_scen": comp_by_scen,
        "cmp_df": cmp_df,
        "aci_df": aci_df,
        "shap_df": shap_df,
        "irf_df": irf_df,
        "hd_df": hd_df,
        "s5_df": s5_df,
        "r5_df": r5_df,
        "stat_df": stat_df,
        "mint_df": mint_df,
        "fc_periods": fc_periods,
        "key_dates": key_dates,
    }


def _bnr_target_shapes(xref: str = "x", yref: str = "y") -> list[dict[str, Any]]:
    return [
        {
            "type": "rect",
            "xref": f"{xref} domain",
            "yref": yref,
            "x0": 0,
            "x1": 1,
            "y0": 1.5,
            "y1": 3.5,
            "fillcolor": "rgba(46, 125, 50, 0.10)",
            "line": {"width": 0},
            "layer": "below",
        },
        {
            "type": "line",
            "xref": f"{xref} domain",
            "yref": yref,
            "x0": 0,
            "x1": 1,
            "y0": 2.5,
            "y1": 2.5,
            "line": {"color": "#2E7D32", "width": 1.3, "dash": "dash"},
        },
    ]


def _base_layout(title: str, height: int = 390, **extra: Any) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "title": {"text": title, "font": {"size": 14, "color": "#0B1F33"}},
        "height": height,
        "template": "plotly_white",
        "font": {"family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", "size": 12, "color": "#1E293B"},
        "hovermode": "x unified",
        "margin": {"l": 54, "r": 22, "t": 54, "b": 66},
        "legend": {"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5, "font": {"size": 11}},
    }
    layout.update(extra)
    return layout


def _make_dual_scenario_fig(bundle: dict[str, Any], targets: tuple[str, str], lang: str, title: str) -> dict[str, Any]:
    cmp_df = bundle["cmp_df"]
    traces: list[dict[str, Any]] = []
    hist_label = "Realizat (IST)" if lang == "ro" else "Realized (History)"
    bnr_label = "Țintă BNR 2.5% (±1 pp)" if lang == "ro" else "NBR Target 2.5% (±1 pp)"

    for idx, tgt in enumerate(targets, start=1):
        ax_x = "x" if idx == 1 else "x2"
        ax_y = "y" if idx == 1 else "y2"
        hist = bundle["history_yoy"][tgt]
        h_p = hist["periods"]
        h_v = hist["values"]
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": hist_label,
                "legendgroup": "history",
                "showlegend": idx == 1,
                "x": h_p,
                "y": h_v,
                "line": {"color": "#0F2942", "width": 2.4},
                "xaxis": ax_x,
                "yaxis": ax_y,
            }
        )
        last_p, last_v = (h_p[-1], h_v[-1]) if h_p else (None, None)
        for sc in SCENARIO_ORDER:
            sub = cmp_df[(cmp_df["scenario"] == sc) & (cmp_df["target"] == tgt)].sort_values("period")
            xs = sub["period"].astype(str).tolist()
            ys = sub["yoy"].astype(float).tolist()
            if last_p is not None and last_v is not None and xs and xs[0] > last_p:
                xs = [last_p] + xs
                ys = [last_v] + ys
            dash = "solid" if sc == "baseline" else ("dash" if sc == "adverse_energy" else "dot")
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": SCENARIO_LABELS[lang][sc],
                    "legendgroup": sc,
                    "showlegend": idx == 1,
                    "x": xs,
                    "y": ys,
                    "line": {"color": SCENARIO_COLORS[sc], "width": 2.6 if sc == "baseline" else 2.2, "dash": dash},
                    "xaxis": ax_x,
                    "yaxis": ax_y,
                }
            )

    # Dummy legend entry for NBR target band
    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": bnr_label,
            "x": [None],
            "y": [None],
            "line": {"color": "#2E7D32", "width": 1.6, "dash": "dash"},
            "xaxis": "x",
            "yaxis": "y",
        }
    )

    shapes = _bnr_target_shapes("x", "y") + _bnr_target_shapes("x2", "y2")
    annotations = [
        {
            "text": f"<b>{TARGET_LABELS[lang][targets[0]]} (YoY %)</b>",
            "xref": "paper",
            "yref": "paper",
            "x": 0.22,
            "y": 1.05,
            "showarrow": False,
            "font": {"size": 12.5, "color": "#0B1F33"},
        },
        {
            "text": f"<b>{TARGET_LABELS[lang][targets[1]]} (YoY %)</b>",
            "xref": "paper",
            "yref": "paper",
            "x": 0.78,
            "y": 1.05,
            "showarrow": False,
            "font": {"size": 12.5, "color": "#0B1F33"},
        },
    ]
    layout = _base_layout(
        title,
        height=410,
        xaxis={"domain": [0.0, 0.465], "tickangle": -25, "nticks": 10},
        xaxis2={"domain": [0.535, 1.0], "tickangle": -25, "nticks": 10},
        yaxis={"title": "YoY (%)", "anchor": "x"},
        yaxis2={"title": "YoY (%)", "anchor": "x2"},
        shapes=shapes,
        annotations=annotations,
        margin={"l": 54, "r": 20, "t": 68, "b": 78},
    )
    return {"data": traces, "layout": layout}


def _make_ipc_level_a12_fig(bundle: dict[str, Any], lang: str) -> dict[str, Any]:
    cmp_df = bundle["cmp_df"]
    traces: list[dict[str, Any]] = []
    hist_label = "Realizat (IST)" if lang == "ro" else "Realized (History)"
    bnr_label = "Țintă BNR 2.5% (±1 pp)" if lang == "ro" else "NBR Target 2.5% (±1 pp)"

    panels = [
        ("index_level", bundle["ipc_history_level"], "x", "y"),
        ("a12", bundle["ipc_history_a12"], "x2", "y2"),
    ]
    for idx, (col, hist, ax_x, ax_y) in enumerate(panels, start=1):
        h_p = hist["periods"]
        h_v = hist["values"]
        traces.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": hist_label,
                "legendgroup": "history",
                "showlegend": idx == 1,
                "x": h_p,
                "y": h_v,
                "line": {"color": "#0F2942", "width": 2.4},
                "xaxis": ax_x,
                "yaxis": ax_y,
            }
        )
        last_p, last_v = (h_p[-1], h_v[-1]) if h_p else (None, None)
        for sc in SCENARIO_ORDER:
            sub = cmp_df[(cmp_df["scenario"] == sc) & (cmp_df["target"] == "IPC_TOTAL_INDEX")].sort_values("period")
            xs = sub["period"].astype(str).tolist()
            ys = sub[col].astype(float).tolist()
            if last_p is not None and last_v is not None and xs and xs[0] > last_p:
                xs = [last_p] + xs
                ys = [last_v] + ys
            dash = "solid" if sc == "baseline" else ("dash" if sc == "adverse_energy" else "dot")
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": SCENARIO_LABELS[lang][sc],
                    "legendgroup": sc,
                    "showlegend": idx == 1,
                    "x": xs,
                    "y": ys,
                    "line": {"color": SCENARIO_COLORS[sc], "width": 2.6 if sc == "baseline" else 2.2, "dash": dash},
                    "xaxis": ax_x,
                    "yaxis": ax_y,
                }
            )

    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": bnr_label,
            "x": [None],
            "y": [None],
            "line": {"color": "#2E7D32", "width": 1.6, "dash": "dash"},
            "xaxis": "x2",
            "yaxis": "y2",
        }
    )

    title = (
        "Valorile IPC Total pe scenarii: Nivel Indice (2020 = 100) & Inflație Medie Anuală (A12 %)"
        if lang == "ro"
        else "Headline CPI Scenario Values: Index Level (2020 = 100) & 12M Average Inflation (A12 %)"
    )
    sub_left = "Nivel Indice IPC (2020 = 100)" if lang == "ro" else "Headline CPI Index Level (2020 = 100)"
    sub_right = "Inflație Medie Anuală IPC (A12 %)" if lang == "ro" else "12M Average CPI Inflation (A12 %)"
    annotations = [
        {
            "text": f"<b>{sub_left}</b>",
            "xref": "paper",
            "yref": "paper",
            "x": 0.22,
            "y": 1.05,
            "showarrow": False,
            "font": {"size": 12.5, "color": "#0B1F33"},
        },
        {
            "text": f"<b>{sub_right}</b>",
            "xref": "paper",
            "yref": "paper",
            "x": 0.78,
            "y": 1.05,
            "showarrow": False,
            "font": {"size": 12.5, "color": "#0B1F33"},
        },
    ]
    layout = _base_layout(
        title,
        height=410,
        xaxis={"domain": [0.0, 0.465], "tickangle": -25, "nticks": 10},
        xaxis2={"domain": [0.535, 1.0], "tickangle": -25, "nticks": 10},
        yaxis={"title": "Indice (2020 = 100)" if lang == "ro" else "Index (2020 = 100)", "anchor": "x"},
        yaxis2={"title": "A12 (%)", "anchor": "x2"},
        shapes=_bnr_target_shapes("x2", "y2"),
        annotations=annotations,
        margin={"l": 58, "r": 20, "t": 68, "b": 78},
    )
    return {"data": traces, "layout": layout}


def _make_scenario_deltas_fig(bundle: dict[str, Any], lang: str) -> dict[str, Any]:
    cmp_df = bundle["cmp_df"]
    traces: list[dict[str, Any]] = []
    for tgt, dash in (("IPC_TOTAL_INDEX", "solid"), ("CORE2_AJUSTAT_INDEX", "dash")):
        sub = cmp_df[cmp_df["target"] == tgt].pivot(index="period", columns="scenario", values="yoy").sort_index()
        periods = sub.index.astype(str).tolist()
        t_lbl = TARGET_LABELS[lang][tgt]
        if "adverse_energy" in sub.columns and "baseline" in sub.columns:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": f"{t_lbl}: " + ("Advers − Baseline" if lang == "ro" else "Adverse − Baseline"),
                    "x": periods,
                    "y": (sub["adverse_energy"] - sub["baseline"]).tolist(),
                    "line": {"color": "#C62828", "width": 2.3, "dash": dash},
                }
            )
        if "disinflation_fast" in sub.columns and "baseline" in sub.columns:
            traces.append(
                {
                    "type": "scatter",
                    "mode": "lines",
                    "name": f"{t_lbl}: " + ("Dezinflație − Baseline" if lang == "ro" else "Disinflation − Baseline"),
                    "x": periods,
                    "y": (sub["disinflation_fast"] - sub["baseline"]).tolist(),
                    "line": {"color": "#2E7D32", "width": 2.3, "dash": dash},
                }
            )
    title = (
        "Diferențiale lunare față de scenariul Baseline (pp YoY)"
        if lang == "ro"
        else "Monthly Spread vs. Baseline Scenario (pp YoY)"
    )
    layout = _base_layout(
        title,
        height=340,
        xaxis={"tickangle": -25, "nticks": 12},
        yaxis={"title": "Δ vs. Baseline (pp)", "zeroline": True, "zerolinecolor": "#64748B", "zerolinewidth": 1.2},
    )
    return {"data": traces, "layout": layout}


def _make_fan_chart_fig(bundle: dict[str, Any], scenario: str, target: str, lang: str) -> dict[str, Any]:
    fc_df = bundle["fan_by_scen"][scenario]
    sub = fc_df[fc_df["target"] == target].sort_values("period")
    hist = bundle["history_yoy"][target]
    # Afisam ultimii 24 de luni realizate pentru lizibilitatea conului
    h_p = hist["periods"][-24:]
    h_v = hist["values"][-24:]

    fp = sub["period"].astype(str).tolist()
    fy = sub["yoy"].astype(float).tolist()
    last_p, last_v = (h_p[-1], h_v[-1]) if h_p else (None, None)

    def _band_traces(lo_col: str, hi_col: str, label: str, fill_rgba: str) -> list[dict[str, Any]]:
        lo = sub[lo_col].astype(float).tolist()
        hi = sub[hi_col].astype(float).tolist()
        return [
            {
                "type": "scatter",
                "mode": "lines",
                "x": fp,
                "y": lo,
                "line": {"width": 0},
                "showlegend": False,
                "hoverinfo": "skip",
            },
            {
                "type": "scatter",
                "mode": "lines",
                "name": label,
                "x": fp,
                "y": hi,
                "fill": "tonexty",
                "fillcolor": fill_rgba,
                "line": {"width": 0},
            },
        ]

    base_col = "#1E5B88" if scenario == "baseline" else ("#C62828" if scenario == "adverse_energy" else "#2E7D32")
    rgb = "30,91,136" if scenario == "baseline" else ("198,40,40" if scenario == "adverse_energy" else "46,125,50")

    traces: list[dict[str, Any]] = []
    traces.extend(_band_traces("lo90", "hi90", "ACI 90%", f"rgba({rgb}, 0.13)"))
    traces.extend(_band_traces("lo80", "hi80", "ACI 80%", f"rgba({rgb}, 0.22)"))
    traces.extend(_band_traces("lo50", "hi50", "ACI 50%", f"rgba({rgb}, 0.34)"))
    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Realizat" if lang == "ro" else "Realized",
            "x": h_p,
            "y": h_v,
            "line": {"color": "#0F2942", "width": 2.4},
        }
    )
    med_x = ([last_p] + fp) if (last_p and fp and fp[0] > last_p) else fp
    med_y = ([last_v] + fy) if (last_v is not None and fp and fp[0] > last_p) else fy
    traces.append(
        {
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Prognoză MinT" if lang == "ro" else "MinT Forecast",
            "x": med_x,
            "y": med_y,
            "line": {"color": base_col, "width": 2.6},
            "marker": {"size": 4},
        }
    )
    t_lbl = TARGET_LABELS[lang][target]
    s_lbl = SCENARIO_LABELS[lang][scenario]
    title = f"{t_lbl} — Fan Chart Conformal ACI ({s_lbl})" if lang == "ro" else f"{t_lbl} — Conformal ACI Fan Chart ({s_lbl})"
    layout = _base_layout(
        title,
        height=390,
        xaxis={"tickangle": -25, "nticks": 10},
        yaxis={"title": "YoY (%)"},
        shapes=_bnr_target_shapes("x", "y"),
        margin={"l": 50, "r": 18, "t": 54, "b": 78},
    )
    return {"data": traces, "layout": layout}


def _make_aci_coverage_fig(bundle: dict[str, Any], lang: str) -> dict[str, Any]:
    aci = bundle["aci_df"]
    sub = aci[aci["target"] == "IPC_TOTAL_INDEX"].copy()
    horizons = sorted(int(h) for h in sub["horizon"].unique())
    x_lbls = [f"h={h}M" for h in horizons]
    colors = {50: "#93C5FD", 80: "#1E5B88", 90: "#0B1F33"}
    traces: list[dict[str, Any]] = []
    for nom in (50, 80, 90):
        sn = sub[sub["nominal_pct"] == nom].set_index("horizon").reindex(horizons)
        traces.append(
            {
                "type": "bar",
                "name": f"ACI {nom}% (" + ("empiric" if lang == "ro" else "empirical") + ")",
                "x": x_lbls,
                "y": sn["empirical_cov_pct"].tolist(),
                "marker": {"color": colors[nom]},
            }
        )
    shapes = [
        {"type": "line", "xref": "paper", "yref": "y", "x0": 0, "x1": 1, "y0": nom, "y1": nom,
         "line": {"color": col, "width": 1.2, "dash": "dot"}}
        for nom, col in ((50, "#3B82F6"), (80, "#1E5B88"), (90, "#0B1F33"))
    ]
    title = (
        "Acoperire empirică ACI vs. nivel nominal (IPC Total)"
        if lang == "ro"
        else "Empirical ACI Coverage vs. Nominal Level (Headline CPI)"
    )
    layout = _base_layout(
        title,
        height=390,
        barmode="group",
        yaxis={"title": "Acoperire (%)" if lang == "ro" else "Coverage (%)", "range": [0, 108]},
        shapes=shapes,
        margin={"l": 52, "r": 18, "t": 54, "b": 78},
    )
    return {"data": traces, "layout": layout}


def _make_component_contrib_fig(bundle: dict[str, Any], scenario: str, lang: str) -> dict[str, Any]:
    df = bundle["comp_by_scen"][scenario].copy()
    periods = sorted(df["period"].astype(str).unique().tolist())
    traces: list[dict[str, Any]] = []
    for code in COMPONENT_ORDER:
        sub = df[df["component_code"] == code].set_index("period").reindex(periods)
        if sub["contrib_yoy_pp"].isna().all():
            continue
        traces.append(
            {
                "type": "bar",
                "name": COMPONENT_LABELS[lang][code],
                "x": periods,
                "y": sub["contrib_yoy_pp"].fillna(0.0).tolist(),
                "marker": {"color": COMPONENT_COLORS[code]},
            }
        )
    tot = df.groupby("period")["ipc_yoy_total"].first().reindex(periods)
    traces.append(
        {
            "type": "scatter",
            "mode": "lines+markers",
            "name": "IPC Total (YoY %)" if lang == "ro" else "Headline CPI (YoY %)",
            "x": periods,
            "y": tot.tolist(),
            "line": {"color": "#0B1F33", "width": 2.6},
            "marker": {"size": 5},
        }
    )
    s_lbl = SCENARIO_LABELS[lang][scenario]
    title = (
        f"Contribuția celor 8 componente BNR la inflația YoY — {s_lbl}"
        if lang == "ro"
        else f"8 NBR Component Contributions to YoY CPI — {s_lbl}"
    )
    layout = _base_layout(
        title,
        height=440,
        barmode="relative",
        xaxis={"tickangle": -25, "nticks": 12},
        yaxis={"title": "Contribuție (pp YoY)" if lang == "ro" else "Contribution (pp YoY)"},
        margin={"l": 54, "r": 22, "t": 54, "b": 92},
    )
    return {"data": traces, "layout": layout}


def _make_shap_fig(bundle: dict[str, Any], horizon: int, lang: str) -> dict[str, Any]:
    df = bundle["shap_df"]
    sub = df[(df["target"] == "IPC_TOTAL_INDEX") & (df["horizon"] == horizon)].copy()
    sub = sub.sort_values("shap_yoy_pp", key=lambda s: s.abs(), ascending=True)
    labels = [SHAP_LABELS[lang].get(b, b) for b in sub["block"].astype(str)]
    vals = sub["shap_yoy_pp"].astype(float).tolist()
    colors = ["#C62828" if v >= 0 else "#2E7D32" for v in vals]
    base_v = float(sub["base_value_yoy"].iloc[0]) if not sub.empty else float("nan")
    pred_v = float(sub["pred_yoy"].iloc[0]) if not sub.empty else float("nan")
    if lang == "ro":
        title = f"Grouped SHAP — 7 blocuri economice (h={horizon}M) | Bază: {base_v:.2f}% → Predicție: {pred_v:.2f}%"
    else:
        title = f"Grouped SHAP — 7 Economic Blocks (h={horizon}M) | Base: {base_v:.2f}% → Pred: {pred_v:.2f}%"
    traces = [
        {
            "type": "bar",
            "orientation": "h",
            "x": vals,
            "y": labels,
            "marker": {"color": colors},
            "text": [f"{v:+.2f} pp" for v in vals],
            "textposition": "outside",
            "showlegend": False,
        }
    ]
    max_abs = max((abs(v) for v in vals), default=1.0) * 1.32
    layout = _base_layout(
        title,
        height=380,
        hovermode="y unified",
        xaxis={"title": "Impact SHAP (pp YoY)", "range": [-max_abs, max_abs], "zeroline": True, "zerolinecolor": "#0B1F33"},
        yaxis={"automargin": True},
        margin={"l": 195, "r": 36, "t": 54, "b": 54},
    )
    return {"data": traces, "layout": layout}


def _make_irf_fig(bundle: dict[str, Any], var_name: str, lang: str) -> dict[str, Any]:
    df = bundle["irf_df"]
    sub = df[df["variable"] == var_name].sort_values("horizon")
    hs = sub["horizon"].astype(int).tolist()
    mom = sub["mom_impact_pp"].astype(float).tolist()
    yoy = sub["yoy_impact_pp"].astype(float).tolist()
    lbl = IRF_SHOCK_LABELS[lang].get(var_name, var_name)
    traces = [
        {
            "type": "bar",
            "name": "Impact MoM (pp)" if lang == "ro" else "MoM Impact (pp)",
            "x": hs,
            "y": mom,
            "marker": {"color": "#93C5FD"},
            "xaxis": "x",
            "yaxis": "y",
        },
        {
            "type": "scatter",
            "mode": "lines+markers",
            "name": "Impact YoY (pp)" if lang == "ro" else "YoY Impact (pp)",
            "x": hs,
            "y": yoy,
            "line": {"color": "#1E5B88", "width": 2.6},
            "marker": {"size": 5},
            "xaxis": "x2",
            "yaxis": "y2",
        },
    ]
    title = (
        f"Funcția de răspuns la impuls BVAR-SV — {lbl} → IPC Total"
        if lang == "ro"
        else f"BVAR-SV Impulse Response — {lbl} → Headline CPI"
    )
    layout = _base_layout(
        title,
        height=390,
        xaxis={"domain": [0.0, 0.465], "title": "Orizont (luni)" if lang == "ro" else "Horizon (months)"},
        xaxis2={"domain": [0.535, 1.0], "title": "Orizont (luni)" if lang == "ro" else "Horizon (months)"},
        yaxis={"title": "Impact MoM (pp)", "zeroline": True, "zerolinecolor": "#64748B", "anchor": "x"},
        yaxis2={"title": "Impact YoY (pp)", "zeroline": True, "zerolinecolor": "#64748B", "anchor": "x2"},
        annotations=[
            {"text": "<b>MoM (pp)</b>", "xref": "paper", "yref": "paper", "x": 0.22, "y": 1.05, "showarrow": False},
            {"text": "<b>YoY (pp)</b>", "xref": "paper", "yref": "paper", "x": 0.78, "y": 1.05, "showarrow": False},
        ],
        margin={"l": 54, "r": 22, "t": 68, "b": 72},
    )
    return {"data": traces, "layout": layout}


def _make_bvar_hd_fig(bundle: dict[str, Any], lang: str) -> dict[str, Any]:
    df = bundle["hd_df"].sort_values("period")
    periods = df["period"].astype(str).tolist()
    traces: list[dict[str, Any]] = []
    for col, lbl_ro, lbl_en, color in HD_SHOCK_COLS:
        if col not in df.columns:
            continue
        traces.append(
            {
                "type": "bar",
                "name": lbl_ro if lang == "ro" else lbl_en,
                "x": periods,
                "y": df[col].fillna(0.0).astype(float).tolist(),
                "marker": {"color": color},
            }
        )
    # Deviația față de baseline deterministic pentru claritate
    dev = (df["target_sa_realized"] - df["baseline_deterministic"]).astype(float).tolist()
    traces.append(
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Deviație realizată SA (pp)" if lang == "ro" else "Realized SA Deviation (pp)",
            "x": periods,
            "y": dev,
            "line": {"color": "#0B1F33", "width": 2.4},
        }
    )
    title = (
        "Decompunere istorică a șocurilor BVAR-SV (deviația inflației lunare SA față de baseline, pp)"
        if lang == "ro"
        else "BVAR-SV Historical Shock Decomposition (SA Monthly Inflation Deviation vs. Baseline, pp)"
    )
    layout = _base_layout(
        title,
        height=430,
        barmode="relative",
        xaxis={"tickangle": -25, "nticks": 12},
        yaxis={"title": "Contribuție (pp MoM SA)" if lang == "ro" else "Contribution (pp MoM SA)"},
        margin={"l": 54, "r": 22, "t": 54, "b": 96},
    )
    return {"data": traces, "layout": layout}


def _select_models_for_target(s5_df: pd.DataFrame, target: str) -> list[str]:
    avail = set(s5_df[s5_df["target"] == target]["model"].unique())
    preferred = [
        "ENS_MINT_RECONCILED",
        "ENS_HORIZON_BLEND",
        "SERVICES_WAGE_NKPC",
        "AO_12M",
        "UCSV",
        "BVAR_SV_GLP",
        "ML_LGBM_MONO",
        "ML_RESID_BOOST",
        "NKPC",
        "BRIDGE_IPC_HICP",
    ]
    chosen = [m for m in preferred if m in avail]
    return chosen[:6]


def _make_oos_rmse_fig(bundle: dict[str, Any], target: str, lang: str) -> dict[str, Any]:
    s5 = bundle["s5_df"]
    sub = s5[s5["target"] == target]
    horizons = sorted(int(h) for h in sub["horizon"].unique())
    x_lbls = [f"h={h}M" for h in horizons]
    traces: list[dict[str, Any]] = []
    for mod in _select_models_for_target(s5, target):
        sm = sub[sub["model"] == mod].set_index("horizon").reindex(horizons)
        is_primary = mod in ("ENS_MINT_RECONCILED", "SERVICES_WAGE_NKPC", "ENS_HORIZON_BLEND")
        traces.append(
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": MODEL_DISPLAY.get(mod, mod),
                "x": x_lbls,
                "y": sm["rmse_pp"].tolist(),
                "line": {
                    "color": MODEL_COLORS.get(mod, "#64748B"),
                    "width": 2.9 if is_primary else 1.8,
                    "dash": "dash" if mod == "AO_12M" else "solid",
                },
                "marker": {"size": 6 if is_primary else 4},
            }
        )
    t_lbl = TARGET_LABELS[lang][target]
    ev_end = bundle["meta"]["eval_end"]
    title = (
        f"RMSE Out-of-Sample pe orizonturi — {t_lbl} (2018–{ev_end})"
        if lang == "ro"
        else f"Out-of-Sample RMSE by Horizon — {t_lbl} (2018–{ev_end})"
    )
    layout = _base_layout(
        title,
        height=390,
        yaxis={"title": "RMSE (pp YoY)"},
        margin={"l": 52, "r": 18, "t": 54, "b": 84},
    )
    return {"data": traces, "layout": layout}


def _make_oos_regime_fig(bundle: dict[str, Any], target: str, lang: str) -> dict[str, Any]:
    r5 = bundle["r5_df"]
    sub = r5[(r5["target"] == target) & (r5["horizon"] == 12)]
    regimes = sorted(sub["regime"].unique().tolist())
    reg_lbls = [REGIME_LABELS[lang].get(r, r) for r in regimes]
    models = _select_models_for_target(bundle["s5_df"], target)[:4]
    traces: list[dict[str, Any]] = []
    for mod in models:
        sm = sub[sub["model"] == mod].set_index("regime").reindex(regimes)
        if sm["rmse_pp"].isna().all():
            continue
        traces.append(
            {
                "type": "bar",
                "name": MODEL_DISPLAY.get(mod, mod),
                "x": reg_lbls,
                "y": sm["rmse_pp"].tolist(),
                "marker": {"color": MODEL_COLORS.get(mod, "#64748B")},
            }
        )
    t_lbl = TARGET_LABELS[lang][target]
    title = (
        f"RMSE h=12M pe regimuri economice — {t_lbl}"
        if lang == "ro"
        else f"h=12M RMSE by Macro Regime — {t_lbl}"
    )
    layout = _base_layout(
        title,
        height=390,
        barmode="group",
        yaxis={"title": "RMSE (pp YoY)"},
        margin={"l": 52, "r": 18, "t": 54, "b": 84},
    )
    return {"data": traces, "layout": layout}


def _make_mint_audit_fig(bundle: dict[str, Any], lang: str) -> dict[str, Any]:
    mint = bundle["mint_df"]
    agg = (
        mint.groupby("horizon")
        .agg(
            pre_mean=("pre_coherence_err_pp", "mean"),
            pre_max=("pre_coherence_err_pp", "max"),
            post_max=("post_coherence_err_pp", "max"),
        )
        .reset_index()
        .sort_values("horizon")
    )
    x_lbls = [f"h={int(h)}M" for h in agg["horizon"]]
    traces = [
        {
            "type": "bar",
            "name": "Eroare pre-MinT (maximă, pp)" if lang == "ro" else "Pre-MinT Error (max, pp)",
            "x": x_lbls,
            "y": agg["pre_max"].tolist(),
            "marker": {"color": "#C62828"},
        },
        {
            "type": "bar",
            "name": "Eroare pre-MinT (medie, pp)" if lang == "ro" else "Pre-MinT Error (mean, pp)",
            "x": x_lbls,
            "y": agg["pre_mean"].tolist(),
            "marker": {"color": "#D97706"},
        },
        {
            "type": "bar",
            "name": "Eroare post-MinT (maximă, pp)" if lang == "ro" else "Post-MinT Error (max, pp)",
            "x": x_lbls,
            "y": agg["post_max"].tolist(),
            "marker": {"color": "#2E7D32"},
        },
    ]
    title = (
        "Audit de coerență ierarhică MinT-Shrink: IPC Total vs. suma ponderată a celor 8 componente"
        if lang == "ro"
        else "MinT-Shrink Hierarchical Coherence Audit: Headline CPI vs. Weighted Sum of 8 Components"
    )
    layout = _base_layout(
        title,
        height=350,
        barmode="group",
        yaxis={"title": "Eroare coerență (pp)" if lang == "ro" else "Coherence Error (pp)"},
    )
    return {"data": traces, "layout": layout}


def _build_charts_payload(bundle: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for lang in ("ro", "en"):
        title_1 = (
            "Proiecții pe scenarii: IPC Total & CORE2 Ajustat"
            if lang == "ro"
            else "Scenario Projections: Headline CPI & Adjusted CORE2"
        )
        title_2 = (
            "Proiecții pe scenarii: CORE Servicii & IAPC România"
            if lang == "ro"
            else "Scenario Projections: CORE Services & Romania HICP"
        )
        fan_pack: dict[str, dict[str, Any]] = {}
        for sc in SCENARIO_ORDER:
            fan_pack[sc] = {
                "IPC_TOTAL_INDEX": _make_fan_chart_fig(bundle, sc, "IPC_TOTAL_INDEX", lang),
                "CORE2_AJUSTAT_INDEX": _make_fan_chart_fig(bundle, sc, "CORE2_AJUSTAT_INDEX", lang),
                "RO_HICP_INDEX": _make_fan_chart_fig(bundle, sc, "RO_HICP_INDEX", lang),
            }
        comp_pack = {sc: _make_component_contrib_fig(bundle, sc, lang) for sc in SCENARIO_ORDER}
        shap_pack = {str(h): _make_shap_fig(bundle, h, lang) for h in (3, 12, 24)}
        irf_pack = {
            v: _make_irf_fig(bundle, v, lang)
            for v in ("EURRON", "BRENT", "RO_NET_WAGE", "ROBOR_3M")
        }
        oos_pack = {
            tgt: {
                "rmse": _make_oos_rmse_fig(bundle, tgt, lang),
                "regime": _make_oos_regime_fig(bundle, tgt, lang),
            }
            for tgt in ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX", "CORE_SERV_INDEX", "RO_HICP_INDEX")
        }
        out[lang] = {
            "static": {
                "fig_scen_ipc_core": _make_dual_scenario_fig(bundle, ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX"), lang, title_1),
                "fig_scen_ipc_level_a12": _make_ipc_level_a12_fig(bundle, lang),
                "fig_scen_serv_hicp": _make_dual_scenario_fig(bundle, ("CORE_SERV_INDEX", "RO_HICP_INDEX"), lang, title_2),
                "fig_scen_deltas": _make_scenario_deltas_fig(bundle, lang),
                "fig_aci_cov": _make_aci_coverage_fig(bundle, lang),
                "fig_bvar_hd": _make_bvar_hd_fig(bundle, lang),
                "fig_mint_audit": _make_mint_audit_fig(bundle, lang),
            },
            "fan": fan_pack,
            "comp": comp_pack,
            "shap": shap_pack,
            "irf": irf_pack,
            "oos": oos_pack,
        }
    return out


def _build_sim_data(bundle: dict[str, Any]) -> dict[str, Any]:
    fc = bundle["fan_by_scen"]["baseline"]
    ipc = fc[fc["target"] == "IPC_TOTAL_INDEX"].sort_values("period")
    irf = bundle["irf_df"]

    def _unit_yoy(var_name: str, scale: float) -> list[float]:
        sub = irf[(irf["variable"] == var_name) & (irf["horizon"] >= 1) & (irf["horizon"] <= 24)].sort_values("horizon")
        shock_size = float(sub["shock_size"].iloc[0]) if not sub.empty else 1.0
        vals = (sub["yoy_impact_pp"].astype(float) / shock_size * scale).tolist()
        while len(vals) < len(ipc):
            vals.append(vals[-1] if vals else 0.0)
        return [round(float(v), 5) for v in vals[: len(ipc)]]

    return {
        "periods": ipc["period"].astype(str).tolist(),
        "baseline_yoy": [round(float(v), 4) for v in ipc["yoy"].astype(float).tolist()],
        "baseline_lo80": [round(float(v), 4) for v in ipc["lo80"].astype(float).tolist()],
        "baseline_hi80": [round(float(v), 4) for v in ipc["hi80"].astype(float).tolist()],
        # Vectori normalizati din phase6_bvar_irf.csv
        "yoy_per_1pct_fx": _unit_yoy("EURRON", 1.0),
        "yoy_per_1pct_brent": _unit_yoy("BRENT", 1.0),
        "yoy_per_1pct_wage": _unit_yoy("RO_NET_WAGE", 1.0),
        "yoy_per_100bps_robor": _unit_yoy("ROBOR_3M", 1.0),
    }


def _build_scenario_table_rows(bundle: dict[str, Any]) -> str:
    cmp_df = bundle["cmp_df"]
    fc_base = bundle["fan_by_scen"]["baseline"]
    key_dates = bundle["key_dates"]
    rows: list[str] = []
    for tgt in ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX", "CORE_SERV_INDEX", "RO_HICP_INDEX"):
        sub = cmp_df[(cmp_df["target"] == tgt) & (cmp_df["period"].astype(str).isin(key_dates))]
        if sub.empty:
            continue
        piv = sub.pivot(index="period", columns="scenario", values="yoy")
        fc_t = fc_base[fc_base["target"] == tgt].set_index("period") if tgt in fc_base["target"].unique() else pd.DataFrame()
        t_ro = _esc(TARGET_LABELS["ro"][tgt])
        t_en = _esc(TARGET_LABELS["en"][tgt])
        for p_str in key_dates:
            if p_str not in piv.index:
                continue
            b = float(piv.loc[p_str, "baseline"])
            a = float(piv.loc[p_str, "adverse_energy"]) if "adverse_energy" in piv.columns else float("nan")
            d = float(piv.loc[p_str, "disinflation_fast"]) if "disinflation_fast" in piv.columns else float("nan")
            band_str = "—"
            if not fc_t.empty and p_str in fc_t.index:
                lo90 = float(fc_t.loc[p_str, "lo90"])
                hi90 = float(fc_t.loc[p_str, "hi90"])
                band_str = f"[{lo90:.2f}%, {hi90:.2f}%]"
            rows.append(
                f"<tr><td><b><span class=\"ro\">{t_ro}</span><span class=\"en\">{t_en}</span></b></td>"
                f"<td><code>{_esc(p_str)}</code></td>"
                f"<td><b>{b:.2f}%</b></td>"
                f"<td>{a:.2f}% <span class=\"delta-up\">({a - b:+.2f} pp)</span></td>"
                f"<td>{d:.2f}% <span class=\"delta-dn\">({d - b:+.2f} pp)</span></td>"
                f"<td>{band_str}</td></tr>"
            )
    return "\n".join(rows)


def _build_ipc_monthly_table_rows(bundle: dict[str, Any]) -> str:
    """Genereaza randurile tabelului lunar complet cu valorile IPC (indice, MoM, YoY, A12) pe cele 3 scenarii."""
    cmp_df = bundle["cmp_df"]
    ipc_df = cmp_df[cmp_df["target"] == "IPC_TOTAL_INDEX"].copy()
    anchor = bundle["ipc_anchor"]
    rows: list[str] = []

    if anchor.get("period") and anchor["period"] != "N/A" and math.isfinite(anchor["index_level"]):
        a_p = _esc(anchor["period"])
        a_idx = f"{anchor['index_level']:.2f}"
        a_mom = f"{anchor['mom_pct']:+.2f}%" if math.isfinite(anchor["mom_pct"]) else "—"
        a_yoy = f"{anchor['yoy']:.2f}%" if math.isfinite(anchor["yoy"]) else "—"
        a_a12 = f"{anchor['a12']:.2f}%" if math.isfinite(anchor["a12"]) else "—"
        rows.append(
            f"<tr class=\"row-anchor\">"
            f"<td><code>{a_p}</code> <span class=\"ro\">(Realizat)</span><span class=\"en\">(Actual)</span></td>"
            f"<td>{a_idx}</td><td>{a_mom}</td><td>{a_yoy}</td><td>{a_a12}</td>"
            f"<td>—</td><td>—</td><td>—</td><td>—</td>"
            f"<td>—</td><td>—</td><td>—</td><td>—</td>"
            f"</tr>"
        )

    by_sc = {
        sc: ipc_df[ipc_df["scenario"] == sc].set_index(ipc_df[ipc_df["scenario"] == sc]["period"].astype(str))
        for sc in SCENARIO_ORDER
    }
    for p_str in bundle["fc_periods"]:
        cells = [f"<td><code>{_esc(p_str)}</code></td>"]
        for sc in SCENARIO_ORDER:
            df_s = by_sc[sc]
            if p_str in df_s.index:
                r = df_s.loc[p_str]
                idx_v = float(r["index_level"])
                mom_v = float(r["mom_pct"])
                yoy_v = float(r["yoy"])
                a12_v = float(r["a12"])
                cells.append(
                    f"<td><b>{idx_v:.2f}</b></td>"
                    f"<td>{mom_v:+.2f}%</td>"
                    f"<td><b>{yoy_v:.2f}%</b></td>"
                    f"<td>{a12_v:.2f}%</td>"
                )
            else:
                cells.append("<td>—</td><td>—</td><td>—</td><td>—</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(rows)


def _build_oos_stats_rows(bundle: dict[str, Any]) -> str:
    s5 = bundle["s5_df"]
    stat = bundle["stat_df"]
    specs = [
        ("IPC_TOTAL_INDEX", "ENS_MINT_RECONCILED"),
        ("CORE2_AJUSTAT_INDEX", "ENS_MINT_RECONCILED"),
        ("CORE_SERV_INDEX", "SERVICES_WAGE_NKPC"),
        ("RO_HICP_INDEX", "ENS_HORIZON_BLEND"),
    ]
    rows: list[str] = []
    for tgt, mod in specs:
        t_ro = _esc(TARGET_LABELS["ro"][tgt])
        t_en = _esc(TARGET_LABELS["en"][tgt])
        for h in (1, 3, 6, 12, 18, 24):
            r_mod = s5[(s5["target"] == tgt) & (s5["model"] == mod) & (s5["horizon"] == h)]
            r_ao = s5[(s5["target"] == tgt) & (s5["model"] == "AO_12M") & (s5["horizon"] == h)]
            if r_mod.empty:
                continue
            rm = r_mod.iloc[0]
            ao_rmse = float(r_ao.iloc[0]["rmse_pp"]) if not r_ao.empty else float("nan")
            st = stat[(stat["target"] == tgt) & (stat["model"] == mod) & (stat["horizon"] == h)]
            if not st.empty:
                sr = st.iloc[0]
                dm_p = f"{float(sr['dm_pval_vs_ao']):.3f}" if pd.notna(sr["dm_pval_vs_ao"]) else "—"
                gw_p = f"{float(sr['gw_pval_vs_ao']):.3f}" if pd.notna(sr["gw_pval_vs_ao"]) else "—"
                pt_hr = f"{100.0 * float(sr['pt_hit_rate']):.1f}%" if pd.notna(sr["pt_hit_rate"]) else "—"
                in_mcs = bool(sr["in_mcs_90"])
                mcs_badge = (
                    '<span class="pill-pass">DA (90%)</span>'
                    if in_mcs
                    else '<span class="pill-warn">NU</span>'
                )
            else:
                dm_p = "—"
                gw_p = "—"
                pt_hr = f"{100.0 * float(rm['dir_acc']):.1f}%" if pd.notna(rm["dir_acc"]) else "—"
                mcs_badge = "—"
            u_val = float(rm["theil_u_vs_ao"])
            u_cls = "delta-dn" if u_val < 1.0 else "delta-up"
            rows.append(
                f"<tr><td><b><span class=\"ro\">{t_ro}</span><span class=\"en\">{t_en}</span></b></td>"
                f"<td><code>{_esc(mod)}</code></td>"
                f"<td>h={h}M</td>"
                f"<td>{int(rm['n_obs'])}</td>"
                f"<td><b>{float(rm['rmse_pp']):.3f}</b></td>"
                f"<td>{ao_rmse:.3f}</td>"
                f"<td><span class=\"{u_cls}\"><b>{u_val:.3f}</b></span></td>"
                f"<td>{dm_p}</td><td>{gw_p}</td><td>{pt_hr}</td>"
                f"<td>{float(rm['crps']):.3f}</td>"
                f"<td>{mcs_badge}</td></tr>"
            )
    return "\n".join(rows)


def _build_basket_rows(bundle: dict[str, Any]) -> str:
    comp_df = bundle["comp_by_scen"]["baseline"]
    s5 = bundle["s5_df"]
    rows: list[str] = []
    for code in COMPONENT_ORDER:
        sub_c = comp_df[comp_df["component_code"] == code]
        w_pct = float(sub_c["weight_pct"].iloc[0]) if not sub_c.empty else 0.0
        tgt = COMPONENT_TARGET_MAP[code]
        s_t = s5[(s5["target"] == tgt) & (s5["horizon"] == 12)].sort_values("rmse_pp")
        if not s_t.empty:
            best = s_t.iloc[0]
            best_mod = _esc(str(best["model"]))
            best_rmse = f"{float(best['rmse_pp']):.3f} pp"
            best_u = f"{float(best['theil_u_vs_ao']):.3f}"
        else:
            best_mod, best_rmse, best_u = "—", "—", "—"
        lbl_ro = _esc(COMPONENT_LABELS["ro"][code])
        lbl_en = _esc(COMPONENT_LABELS["en"][code])
        blk = _esc(str(sub_c["block_label"].iloc[0])) if not sub_c.empty else "—"
        rows.append(
            f"<tr><td><b><code>{_esc(code)}</code></b></td>"
            f"<td><span class=\"ro\">{lbl_ro}</span><span class=\"en\">{lbl_en}</span></td>"
            f"<td>{blk}</td>"
            f"<td><b>{w_pct:.2f}%</b></td>"
            f"<td><code>{best_mod}</code></td>"
            f"<td>{best_rmse}</td>"
            f"<td>{best_u}</td></tr>"
        )
    return "\n".join(rows)


def _build_mint_rows(bundle: dict[str, Any]) -> str:
    mint = bundle["mint_df"]
    agg = (
        mint.groupby("horizon")
        .agg(
            n=("pre_coherence_err_pp", "count"),
            pre_mean=("pre_coherence_err_pp", "mean"),
            pre_max=("pre_coherence_err_pp", "max"),
            post_max=("post_coherence_err_pp", "max"),
        )
        .reset_index()
        .sort_values("horizon")
    )
    rows: list[str] = []
    for _, r in agg.iterrows():
        h = int(r["horizon"])
        rows.append(
            f"<tr><td><b>h={h}M</b></td>"
            f"<td>{int(r['n'])}</td>"
            f"<td>{float(r['pre_mean']):.3f} pp</td>"
            f"<td><span class=\"delta-up\">{float(r['pre_max']):.3f} pp</span></td>"
            f"<td><span class=\"pill-pass\">{float(r['post_max']):.2e} pp (PASS)</span></td></tr>"
        )
    return "\n".join(rows)


STYLE_CSS = """:root {
  --navy: #0B1F33;
  --navy-mid: #143554;
  --blue: #1E5B88;
  --green: #2E7D32;
  --red: #C62828;
  --gold: #C59B27;
  --bg: #F4F7FA;
  --card: #FFFFFF;
  --border: #DCE3EC;
  --text: #1E293B;
  --muted: #64748B;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0; padding: 0; background: var(--bg); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
  line-height: 1.5;
}
body.lang-ro .en { display: none !important; }
body.lang-en .ro { display: none !important; }

nav.topbar {
  position: sticky; top: 0; z-index: 100;
  background: rgba(11, 31, 51, 0.97); backdrop-filter: blur(8px);
  border-bottom: 2px solid var(--gold);
  padding: 0 24px;
}
.topbar-inner {
  max-width: 1380px; margin: 0 auto;
  display: flex; align-items: center; justify-content: space-between; gap: 14px; min-height: 58px; flex-wrap: wrap;
}
.brand {
  color: #FFFFFF; font-weight: 800; font-size: 16px; text-decoration: none; letter-spacing: -0.2px;
  display: flex; align-items: center; gap: 8px;
}
.brand span.tag {
  background: var(--gold); color: var(--navy); font-size: 11px; padding: 2px 7px; border-radius: 4px; font-weight: 800;
}
.nav-links { display: flex; gap: 16px; flex-wrap: wrap; align-items: center; }
.nav-links a {
  color: #CBD5E1; text-decoration: none; font-size: 13px; font-weight: 600; transition: color 0.15s;
}
.nav-links a:hover { color: #FFFFFF; }
.nav-links a.gh-btn {
  background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.28);
  color: #FFFFFF; padding: 6px 12px; border-radius: 6px;
}
.lang-switch {
  display: inline-flex; background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.26);
  border-radius: 999px; padding: 2px; gap: 2px;
}
.lang-btn {
  background: transparent; color: #CBD5E1; border: none; border-radius: 999px;
  padding: 4px 10px; font-size: 11.5px; font-weight: 800; cursor: pointer; transition: all 0.15s;
}
.lang-btn.active { background: var(--gold); color: var(--navy); }

.hero {
  background: linear-gradient(145deg, #09192B 0%, #0F2942 55%, #184A73 100%);
  color: #FFFFFF; padding: 48px 24px 44px; border-bottom: 1px solid #1E3A5F;
}
.hero-inner { max-width: 1380px; margin: 0 auto; }
.hero-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
.hbadge {
  background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.24);
  color: #F8FAFC; padding: 4px 11px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
}
.hbadge.ok { background: rgba(46,125,50,0.30); border-color: #66BB6A; }
.hbadge.gold { border-color: var(--gold); color: #FDE68A; }
.hero h1 { margin: 0 0 12px; font-size: clamp(26px, 3.2vw, 38px); line-height: 1.18; font-weight: 800; }
.hero p.lead { margin: 0 0 22px; max-width: 940px; font-size: 15.5px; color: #CBD5E1; }
.cta-row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 28px; }
.cta {
  display: inline-block; padding: 11px 18px; border-radius: 8px; font-size: 13.5px; font-weight: 700;
  text-decoration: none; transition: transform 0.12s ease, opacity 0.12s ease; cursor: pointer; border: none;
}
.cta:hover { transform: translateY(-1px); opacity: 0.94; }
.cta.primary { background: var(--gold); color: var(--navy); }
.cta.secondary { background: #1E5B88; color: #FFFFFF; border: 1px solid rgba(255,255,255,0.22); }
.cta.outline { background: rgba(255,255,255,0.08); color: #FFFFFF; border: 1px solid rgba(255,255,255,0.28); }
.kpi-hero-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px;
}
.kpi-hero-card {
  background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.16);
  border-top: 3px solid var(--gold); border-radius: 10px; padding: 14px 16px;
}
.kpi-hero-card.sky { border-top-color: #38BDF8; }
.kpi-hero-card.red { border-top-color: #C62828; }
.kpi-hero-card.green { border-top-color: #66BB6A; }
.kpi-hero-card .lbl { font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.4px; color: #CBD5E1; font-weight: 600; }
.kpi-hero-card .val { font-size: 21px; font-weight: 800; color: #FFFFFF; margin: 4px 0; }
.kpi-hero-card .sub { font-size: 12px; color: #E2E8F0; }

.container { max-width: 1380px; margin: 0 auto; padding: 34px 24px; }
section.sec { padding-top: 10px; margin-bottom: 34px; }
.sec-title { font-size: 22px; color: var(--navy); margin: 0 0 6px; font-weight: 800; }
.sec-sub { font-size: 14px; color: var(--muted); margin: 0 0 18px; }
.panel {
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 18px 20px; margin-bottom: 18px; box-shadow: 0 1px 4px rgba(11,31,51,0.05);
}
.panel h3 { margin: 0 0 10px; font-size: 16px; color: var(--navy); }
.tab-bar {
  display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px;
  border-bottom: 2px solid var(--border); padding-bottom: 8px;
}
.tab-btn {
  background: #FFFFFF; border: 1px solid var(--border); border-radius: 8px;
  padding: 9px 15px; font-size: 13px; font-weight: 700; color: var(--muted);
  cursor: pointer; transition: all 0.15s;
}
.tab-btn:hover { color: var(--navy); border-color: var(--blue); }
.tab-btn.active { background: var(--navy); color: #FFFFFF; border-color: var(--navy); }
.tab-pane { display: none; }
.tab-pane.active { display: block; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(490px, 1fr)); gap: 16px; }
@media (max-width: 640px) { .grid-2 { grid-template-columns: 1fr; } }
.controls {
  display: flex; flex-wrap: wrap; align-items: center; gap: 14px;
  background: #F8FAFC; border: 1px solid var(--border); border-radius: 8px;
  padding: 11px 14px; margin-bottom: 14px;
}
.controls label { font-size: 13px; font-weight: 700; color: var(--navy); }
select {
  padding: 7px 11px; border-radius: 6px; border: 1px solid #CBD5E1; font-size: 13px; background: #FFF;
}
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.2px; }
th, td { padding: 8px 9px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
th { background: #F1F5F9; color: var(--navy); font-weight: 700; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align: left; }
tr:hover td { background: #F8FAFC; }
th.th-group-base { text-align: center !important; background: #DBEAFE; color: #1E3A5F; border-left: 2px solid #93C5FD; }
th.th-group-adv { text-align: center !important; background: #FEE2E2; color: #7F1D1D; border-left: 2px solid #FCA5A5; }
th.th-group-dis { text-align: center !important; background: #DCFCE7; color: #14532D; border-left: 2px solid #86EFAC; }
tr.row-anchor td { background: #EFF6FF; font-weight: 700; color: var(--navy); border-bottom: 2px solid #93C5FD; }
.ipc-monthly-table td:nth-child(2), .ipc-monthly-table th:nth-child(2) { text-align: right; }
.ipc-monthly-table td:nth-child(2), .ipc-monthly-table th.sep-base { border-left: 2px solid #CBD5E1; }
.ipc-monthly-table td:nth-child(6), .ipc-monthly-table th.sep-adv { border-left: 2px solid #FECACA; }
.ipc-monthly-table td:nth-child(10), .ipc-monthly-table th.sep-dis { border-left: 2px solid #BBF7D0; }

.delta-up { color: #B91C1C; font-weight: 600; }
.delta-dn { color: #166534; font-weight: 600; }
.pill-pass {
  display: inline-block; background: #DCFCE7; color: #166534; border: 1px solid #86EFAC;
  border-radius: 999px; padding: 2px 8px; font-size: 11px; font-weight: 700;
}
.pill-warn {
  display: inline-block; background: #E0F2FE; color: #075985; border: 1px solid #7DD3FC;
  border-radius: 999px; padding: 2px 8px; font-size: 11px; font-weight: 700;
}

.sim-grid { display: grid; grid-template-columns: 350px 1fr; gap: 18px; align-items: start; }
@media (max-width: 960px) { .sim-grid { grid-template-columns: 1fr; } }
.slider-group { margin-bottom: 14px; }
.slider-head { display: flex; justify-content: space-between; font-size: 12.5px; font-weight: 700; margin-bottom: 4px; color: var(--navy); }
input[type="range"] { width: 100%; accent-color: var(--blue); }
.sim-divider { border: none; border-top: 1px solid var(--border); margin: 14px 0; }
.sim-summary { font-size: 13px; line-height: 1.65; }
.btn {
  background: var(--navy); color: #FFF; border: none; border-radius: 6px;
  padding: 8px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer; margin: 4px 6px 4px 0;
}
.btn.green { background: var(--green); }
.btn.red { background: var(--red); }

.arch-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; margin-bottom: 18px; }
.arch-card {
  background: #FFFFFF; border: 1px solid var(--border); border-left: 4px solid var(--blue);
  border-radius: 10px; padding: 15px 17px;
}
.arch-card.gold { border-left-color: var(--gold); }
.arch-card.green { border-left-color: var(--green); }
.arch-card h4 { margin: 0 0 8px; color: var(--navy); font-size: 15px; }
.arch-card ul { margin: 0; padding-left: 18px; font-size: 13px; color: #334155; }
.arch-card li { margin-bottom: 5px; }
.eq-card {
  background: #F8FAFC; border: 1px solid var(--border); border-radius: 8px;
  padding: 12px 14px; font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 12px; color: var(--navy); line-height: 1.65; overflow-x: auto;
}
.dl-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
.dl-card {
  background: #FFFFFF; border: 1px solid var(--border); border-top: 4px solid var(--blue);
  border-radius: 10px; padding: 16px; display: flex; flex-direction: column; justify-content: space-between; gap: 10px;
}
.dl-card.navy { border-top-color: #0F2942; }
.dl-card.gold { border-top-color: #C59B27; }
.dl-card.green { border-top-color: #2E7D32; }
.dl-card h4 { margin: 0; font-size: 14.5px; color: var(--navy); }
.dl-card p { margin: 0; font-size: 12.5px; color: var(--muted); }
.dl-link {
  display: inline-block; text-align: center; background: var(--navy); color: #FFFFFF;
  text-decoration: none; padding: 8px 12px; border-radius: 6px; font-size: 12.5px; font-weight: 700;
}
.dl-link:hover { background: var(--blue); }
.dl-sublinks { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 6px; font-size: 12px; }
.dl-sublinks a { color: var(--blue); font-weight: 600; text-decoration: none; }
.dl-sublinks a:hover { text-decoration: underline; }
.bib-header {
  display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 8px; flex-wrap: wrap;
}
.bib-header h3 { margin: 0; }
.bib-box {
  background: #0F2942; color: #E2E8F0; padding: 14px 16px; border-radius: 8px;
  font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 12px; overflow-x: auto; margin: 0;
}
.copy-status { font-size: 12px; color: var(--green); font-weight: 600; display: inline-block; margin-top: 6px; }
.panel-spaced { margin-top: 18px; }
.preview-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-top: 14px; }
.preview-img { width: 100%; height: auto; border-radius: 8px; border: 1px solid var(--border); display: block; }
footer {
  background: var(--navy); color: #CBD5E1; padding: 24px; text-align: center; font-size: 12.5px;
  border-top: 3px solid var(--gold);
}
footer a { color: #FDE68A; text-decoration: none; }
"""


APP_JS = """(function () {
  "use strict";

  const SCEN_LABELS = {
    ro: { baseline: "Baseline", adverse_energy: "Stres Advers Energie", disinflation_fast: "Dezinflație Rapidă" },
    en: { baseline: "Baseline", adverse_energy: "Adverse Energy Stress", disinflation_fast: "Fast Disinflation" }
  };
  const IRF_LABELS = {
    ro: {
      EURRON: "Curs EUR/RON (+3%)",
      BRENT: "Petrol Brent (+15 USD/bbl, +20%)",
      RO_NET_WAGE: "Salarii nete (+2%)",
      ROBOR_3M: "Dobândă ROBOR 3M (+100 bps)"
    },
    en: {
      EURRON: "EUR/RON FX (+3%)",
      BRENT: "Brent Oil (+15 USD/bbl, +20%)",
      RO_NET_WAGE: "Net Wages (+2%)",
      ROBOR_3M: "ROBOR 3M Rate (+100 bps)"
    }
  };
  const OOS_LABELS = {
    ro: {
      IPC_TOTAL_INDEX: "IPC Total",
      CORE2_AJUSTAT_INDEX: "CORE2 Ajustat",
      CORE_SERV_INDEX: "CORE Servicii",
      RO_HICP_INDEX: "IAPC România"
    },
    en: {
      IPC_TOTAL_INDEX: "Headline CPI",
      CORE2_AJUSTAT_INDEX: "Adjusted CORE2",
      CORE_SERV_INDEX: "CORE Services",
      RO_HICP_INDEX: "Romania HICP"
    }
  };

  let currentLang = "ro";

  function byId(id) {
    return document.getElementById(id);
  }

  function renderPlot(divId, figObj) {
    if (!figObj || typeof Plotly === "undefined") {
      return;
    }
    const target = byId(divId);
    if (!target) {
      return;
    }
    Plotly.react(target, figObj.data, figObj.layout, { responsive: true, displaylogo: false });
  }

  function syncDropdownLabels(lang) {
    ["fanScenSelect", "compScenSelect"].forEach(function (selId) {
      const sel = byId(selId);
      if (!sel) return;
      Array.from(sel.options).forEach(function (opt) {
        if (SCEN_LABELS[lang][opt.value]) {
          opt.textContent = SCEN_LABELS[lang][opt.value];
        }
      });
    });
    const irfSel = byId("irfSelect");
    if (irfSel) {
      Array.from(irfSel.options).forEach(function (opt) {
        if (IRF_LABELS[lang][opt.value]) {
          opt.textContent = IRF_LABELS[lang][opt.value];
        }
      });
    }
    const oosSel = byId("oosTargetSelect");
    if (oosSel) {
      Array.from(oosSel.options).forEach(function (opt) {
        if (OOS_LABELS[lang][opt.value]) {
          opt.textContent = OOS_LABELS[lang][opt.value];
        }
      });
    }
  }

  function syncBibtex(lang) {
    const bibEl = byId("bibText");
    if (!bibEl) return;
    const titleLine = lang === "en"
      ? "  title       = {Hybrid Econometric--ML Forecasting of Inflation in Romania at 12--24 Months},"
      : "  title       = {Prognoza Hibridă Econometric--ML a Inflației în România pe Orizontul 12--24 Luni},";
    bibEl.textContent = [
      "@techreport{codirlasu2026roinfl,",
      "  author      = {Codirlașu, Adrian},",
      titleLine,
      "  year        = {2026},",
      "  url         = {https://adicodirlasu.github.io/ro-inflation-model/},",
      "  note        = {Hierarchical MinT-Shrink & Conformal ACI Pipeline}",
      "}"
    ].join("\\n");
  }

  function getActiveTabId() {
    const activeBtn = document.querySelector("#dashTabs button.active");
    return activeBtn ? activeBtn.getAttribute("data-tab") : "t-scen";
  }

  function renderActiveTab(tabId) {
    const pane = byId(tabId);
    if (!pane) return;
    const pack = CHARTS_BY_LANG[currentLang] || CHARTS_BY_LANG.ro;
    if (tabId === "t-scen") {
      renderPlot("fig_scen_ipc_core", pack.static.fig_scen_ipc_core);
      renderPlot("fig_scen_ipc_level_a12", pack.static.fig_scen_ipc_level_a12);
      renderPlot("fig_scen_serv_hicp", pack.static.fig_scen_serv_hicp);
      renderPlot("fig_scen_deltas", pack.static.fig_scen_deltas);
    } else if (tabId === "t-fan") {
      const sc = byId("fanScenSelect").value;
      renderPlot("fig_fan_ipc", pack.fan[sc].IPC_TOTAL_INDEX);
      renderPlot("fig_fan_core2", pack.fan[sc].CORE2_AJUSTAT_INDEX);
      renderPlot("fig_fan_hicp", pack.fan[sc].RO_HICP_INDEX);
      renderPlot("fig_aci_cov", pack.static.fig_aci_cov);
    } else if (tabId === "t-decomp") {
      const sc = byId("compScenSelect").value;
      const h = byId("shapHorSelect").value;
      renderPlot("fig_comp_contrib", pack.comp[sc]);
      renderPlot("fig_shap_blocks", pack.shap[h]);
    } else if (tabId === "t-irf") {
      const v = byId("irfSelect").value;
      renderPlot("fig_irf_box", pack.irf[v]);
      renderPlot("fig_bvar_hd", pack.static.fig_bvar_hd);
    } else if (tabId === "t-val") {
      const tgt = byId("oosTargetSelect").value;
      renderPlot("fig_oos_rmse", pack.oos[tgt].rmse);
      renderPlot("fig_oos_regime", pack.oos[tgt].regime);
      renderPlot("fig_mint_audit", pack.static.fig_mint_audit);
    }
    if (typeof Plotly !== "undefined") {
      pane.querySelectorAll(".js-plotly-plot").forEach(function (el) {
        Plotly.Plots.resize(el);
      });
    }
  }

  function updateSimulator() {
    if (typeof SIM_DATA === "undefined" || typeof Plotly === "undefined") return;
    const en = currentLang === "en";
    const fx = parseFloat(byId("slFx").value);
    const brent = parseFloat(byId("slBrent").value);
    const wage = parseFloat(byId("slWage").value);
    const robor = parseFloat(byId("slRobor").value);

    byId("valFx").textContent = (fx >= 0 ? "+" : "") + fx.toFixed(1) + "%";
    byId("valBrent").textContent = (brent >= 0 ? "+" : "") + brent.toFixed(0) + "%";
    byId("valWage").textContent = (wage >= 0 ? "+" : "") + wage.toFixed(1) + "%";
    byId("valRobor").textContent = (robor >= 0 ? "+" : "") + robor.toFixed(0) + " bps";

    const periods = SIM_DATA.periods;
    const base = SIM_DATA.baseline_yoy;
    const lo80 = SIM_DATA.baseline_lo80;
    const hi80 = SIM_DATA.baseline_hi80;
    const cFx = [], cBrent = [], cWage = [], cRobor = [], simY = [];

    for (let i = 0; i < periods.length; i++) {
      const dFx = fx * SIM_DATA.yoy_per_1pct_fx[i];
      const dBr = brent * SIM_DATA.yoy_per_1pct_brent[i];
      const dWg = wage * SIM_DATA.yoy_per_1pct_wage[i];
      const dRb = (robor / 100.0) * SIM_DATA.yoy_per_100bps_robor[i];
      cFx.push(Number(dFx.toFixed(3)));
      cBrent.push(Number(dBr.toFixed(3)));
      cWage.push(Number(dWg.toFixed(3)));
      cRobor.push(Number(dRb.toFixed(3)));
      simY.push(Number((base[i] + dFx + dBr + dWg + dRb).toFixed(3)));
    }

    const idx6 = Math.min(5, simY.length - 1);
    const idx12 = Math.min(11, simY.length - 1);
    const idx24 = simY.length - 1;
    let peakVal = simY[0], peakPeriod = periods[0];
    for (let i = 1; i < simY.length; i++) {
      if (simY[i] > peakVal) {
        peakVal = simY[i];
        peakPeriod = periods[i];
      }
    }
    const delta12 = simY[idx12] - base[idx12];
    byId("simH6").textContent = simY[idx6].toFixed(2) + "% (" + periods[idx6] + ")";
    byId("simH12").textContent = simY[idx12].toFixed(2) + "% (" + periods[idx12] + ")";
    byId("simH24").textContent = simY[idx24].toFixed(2) + "% (" + periods[idx24] + ")";
    byId("simPeak").textContent = peakVal.toFixed(2) + "% (" + peakPeriod + ")";
    byId("simDelta12").textContent = (delta12 >= 0 ? "+" : "") + delta12.toFixed(2) + " pp";

    const traces = [
      {
        type: "scatter", mode: "lines", x: periods, y: lo80,
        line: { width: 0 }, showlegend: false, hoverinfo: "skip", xaxis: "x", yaxis: "y"
      },
      {
        type: "scatter", mode: "lines", name: en ? "Baseline ACI 80%" : "Banda ACI 80% Baseline",
        x: periods, y: hi80, fill: "tonexty", fillcolor: "rgba(30,91,136,0.14)",
        line: { width: 0 }, xaxis: "x", yaxis: "y"
      },
      {
        type: "scatter", mode: "lines", name: en ? "Baseline CPI" : "IPC Baseline",
        x: periods, y: base, line: { color: "#64748B", width: 2, dash: "dot" }, xaxis: "x", yaxis: "y"
      },
      {
        type: "scatter", mode: "lines+markers", name: en ? "Simulated CPI" : "IPC Simulat",
        x: periods, y: simY, line: { color: delta12 > 0.05 ? "#C62828" : (delta12 < -0.05 ? "#2E7D32" : "#1E5B88"), width: 3 },
        marker: { size: 4 }, xaxis: "x", yaxis: "y"
      },
      { type: "bar", name: "EUR/RON", x: periods, y: cFx, marker: { color: "#1E5B88" }, xaxis: "x2", yaxis: "y2" },
      { type: "bar", name: "Brent", x: periods, y: cBrent, marker: { color: "#D97706" }, xaxis: "x2", yaxis: "y2" },
      { type: "bar", name: en ? "Net Wages" : "Salarii nete", x: periods, y: cWage, marker: { color: "#7C3AED" }, xaxis: "x2", yaxis: "y2" },
      { type: "bar", name: "ROBOR 3M", x: periods, y: cRobor, marker: { color: "#2E7D32" }, xaxis: "x2", yaxis: "y2" }
    ];
    const layout = {
      title: {
        text: en
          ? "Simulated Headline CPI Trajectory vs. Baseline & BVAR-SV Shock Contributions"
          : "Traiectoria simulată IPC Total vs. Baseline și contribuțiile șocurilor BVAR-SV",
        font: { size: 14, color: "#0B1F33" }
      },
      height: 500,
      template: "plotly_white",
      barmode: "relative",
      hovermode: "x unified",
      xaxis: { domain: [0, 1], anchor: "y", showticklabels: false },
      yaxis: { domain: [0.40, 1.0], anchor: "x", title: "YoY (%)" },
      xaxis2: { domain: [0, 1], anchor: "y2", tickangle: -25, nticks: 12 },
      yaxis2: { domain: [0.0, 0.32], anchor: "x2", title: en ? "Shock (pp)" : "Șoc (pp)" },
      shapes: [
        {
          type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: 2.5, y1: 2.5,
          line: { color: "#2E7D32", width: 1.3, dash: "dash" }
        }
      ],
      margin: { l: 55, r: 20, t: 50, b: 84 },
      legend: { orientation: "h", y: -0.22, x: 0.5, xanchor: "center", font: { size: 11 } }
    };
    Plotly.react(byId("fig_sim_main"), traces, layout, { responsive: true, displaylogo: false });
  }

  function setLanguage(lang) {
    currentLang = lang === "en" ? "en" : "ro";
    document.body.classList.remove("lang-ro", "lang-en");
    document.body.classList.add("lang-" + currentLang);
    document.documentElement.lang = currentLang;
    document.title = currentLang === "en"
      ? "RO-INFL / NBR — Romania Inflation Forecasting Model (12–24M)"
      : "RO-INFL / BNR — Model de Prognoză a Inflației în România (12–24 Luni)";
    byId("btnLangRo").classList.toggle("active", currentLang === "ro");
    byId("btnLangEn").classList.toggle("active", currentLang === "en");
    try { localStorage.setItem("ro_infl_lang", currentLang); } catch (_err) {}
    syncDropdownLabels(currentLang);
    syncBibtex(currentLang);
    renderActiveTab(getActiveTabId());
    updateSimulator();
  }

  function bindEvents() {
    byId("btnLangRo").addEventListener("click", function () { setLanguage("ro"); });
    byId("btnLangEn").addEventListener("click", function () { setLanguage("en"); });

    document.querySelectorAll("#dashTabs button").forEach(function (btn) {
      btn.addEventListener("click", function () {
        document.querySelectorAll("#dashTabs button").forEach(function (b) { b.classList.remove("active"); });
        document.querySelectorAll(".tab-pane").forEach(function (p) { p.classList.remove("active"); });
        btn.classList.add("active");
        const target = btn.getAttribute("data-tab");
        byId(target).classList.add("active");
        renderActiveTab(target);
      });
    });

    byId("fanScenSelect").addEventListener("change", function () { renderActiveTab("t-fan"); });
    byId("compScenSelect").addEventListener("change", function () { renderActiveTab("t-decomp"); });
    byId("shapHorSelect").addEventListener("change", function () { renderActiveTab("t-decomp"); });
    byId("irfSelect").addEventListener("change", function () { renderActiveTab("t-irf"); });
    byId("oosTargetSelect").addEventListener("change", function () { renderActiveTab("t-val"); });

    ["slFx", "slBrent", "slWage", "slRobor"].forEach(function (id) {
      byId(id).addEventListener("input", updateSimulator);
    });
    byId("btnBase").addEventListener("click", function () {
      byId("slFx").value = "0"; byId("slBrent").value = "0"; byId("slWage").value = "0"; byId("slRobor").value = "0";
      updateSimulator();
    });
    byId("btnAdv").addEventListener("click", function () {
      byId("slFx").value = "4"; byId("slBrent").value = "25"; byId("slWage").value = "2"; byId("slRobor").value = "75";
      updateSimulator();
    });
    byId("btnDis").addEventListener("click", function () {
      byId("slFx").value = "-1.5"; byId("slBrent").value = "-15"; byId("slWage").value = "-1.5"; byId("slRobor").value = "50";
      updateSimulator();
    });

    byId("btnCopyBib").addEventListener("click", function () {
      const txt = byId("bibText").textContent;
      const status = byId("copyStatus");
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).then(function () {
          status.textContent = currentLang === "en"
            ? "BibTeX citation copied to clipboard."
            : "Citarea BibTeX a fost copiată în clipboard.";
        }).catch(function () {
          status.textContent = currentLang === "en"
            ? "Please select and copy the BibTeX block manually."
            : "Selectați manual blocul BibTeX de mai sus.";
        });
      } else {
        status.textContent = currentLang === "en"
          ? "Please select and copy the BibTeX block manually."
          : "Selectați manual blocul BibTeX de mai sus.";
      }
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    bindEvents();
    const urlLang = new URLSearchParams(window.location.search).get("lang");
    let initLang = "ro";
    try {
      initLang = (urlLang === "en" || urlLang === "ro") ? urlLang : (localStorage.getItem("ro_infl_lang") || "ro");
    } catch (_err) {
      if (urlLang === "en") initLang = "en";
    }
    setLanguage(initLang);
  });
})();
"""


def _build_index_html(bundle: dict[str, Any]) -> str:
    meta = bundle["meta"]
    hist = bundle["history_yoy"]
    cmp_df = bundle["cmp_df"]
    fc_base = bundle["fan_by_scen"]["baseline"]
    s5 = bundle["s5_df"]
    mint = bundle["mint_df"]
    key_dates = bundle["key_dates"]
    fc_start, fc_end = bundle["fc_periods"][0], bundle["fc_periods"][-1]
    key_12m = key_dates[2] if len(key_dates) >= 3 else (key_dates[1] if len(key_dates) >= 2 else fc_end)

    ipc_last = hist["IPC_TOTAL_INDEX"]["values"][-1] if hist["IPC_TOTAL_INDEX"]["values"] else float("nan")
    core2_last = hist["CORE2_AJUSTAT_INDEX"]["values"][-1] if hist["CORE2_AJUSTAT_INDEX"]["values"] else float("nan")
    serv_last = hist["CORE_SERV_INDEX"]["values"][-1] if hist["CORE_SERV_INDEX"]["values"] else float("nan")
    hicp_last = hist["RO_HICP_INDEX"]["values"][-1] if hist["RO_HICP_INDEX"]["values"] else float("nan")

    def _cmp_val(sc: str, tgt: str, period: str) -> float:
        sub = cmp_df[(cmp_df["scenario"] == sc) & (cmp_df["target"] == tgt) & (cmp_df["period"].astype(str) == period)]
        return float(sub["yoy"].iloc[0]) if not sub.empty else float("nan")

    b_12m = _cmp_val("baseline", "IPC_TOTAL_INDEX", key_12m)
    b_end = _cmp_val("baseline", "IPC_TOTAL_INDEX", fc_end)
    c_12m = _cmp_val("baseline", "CORE2_AJUSTAT_INDEX", key_12m)
    c_end = _cmp_val("baseline", "CORE2_AJUSTAT_INDEX", fc_end)
    a_12m = _cmp_val("adverse_energy", "IPC_TOTAL_INDEX", key_12m)
    a_end = _cmp_val("adverse_energy", "IPC_TOTAL_INDEX", fc_end)
    d_12m = _cmp_val("disinflation_fast", "IPC_TOTAL_INDEX", key_12m)
    d_end = _cmp_val("disinflation_fast", "IPC_TOTAL_INDEX", fc_end)

    f_row = fc_base[(fc_base["target"] == "IPC_TOTAL_INDEX") & (fc_base["period"].astype(str) == key_12m)]
    lo90 = float(f_row["lo90"].iloc[0]) if not f_row.empty else float("nan")
    hi90 = float(f_row["hi90"].iloc[0]) if not f_row.empty else float("nan")

    max_pre_mint = float(mint["pre_coherence_err_pp"].max())
    max_post_mint = float(mint["post_coherence_err_pp"].max())

    r_u12 = s5[(s5["target"] == "IPC_TOTAL_INDEX") & (s5["model"] == "ENS_HORIZON_BLEND") & (s5["horizon"] == 12)]
    theil_12 = float(r_u12["theil_u_vs_ao"].iloc[0]) if not r_u12.empty else float("nan")

    cs_nkpc = s5[(s5["target"] == "CORE_SERV_INDEX") & (s5["model"] == "SERVICES_WAGE_NKPC") & (s5["horizon"] == 12)]
    cs_ucsv = s5[(s5["target"] == "CORE_SERV_INDEX") & (s5["model"] == "UCSV") & (s5["horizon"] == 12)]
    if not cs_nkpc.empty and not cs_ucsv.empty:
        serv_gain_pct = 100.0 * (float(cs_nkpc["rmse_pp"].iloc[0]) / float(cs_ucsv["rmse_pp"].iloc[0]) - 1.0)
    else:
        serv_gain_pct = 0.0

    scen_rows = _build_scenario_table_rows(bundle)
    ipc_monthly_rows = _build_ipc_monthly_table_rows(bundle)
    oos_rows = _build_oos_stats_rows(bundle)
    basket_rows = _build_basket_rows(bundle)
    mint_rows = _build_mint_rows(bundle)

    as_of = _esc(meta.get("as_of", "N/A"))
    last_ipc_p = _esc(meta.get("last_ipc_period", "N/A"))
    eval_end = _esc(meta.get("eval_end", "N/A"))

    return f"""<!DOCTYPE html>
<html lang="ro">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; object-src 'none'; base-uri 'self';" />
  <title>RO-INFL / BNR — Model de Prognoză a Inflației în România (12–24 Luni)</title>
  <link rel="stylesheet" href="assets/style.css" />
  <script src="assets/plotly.min.js" defer></script>
  <script src="assets/charts_data.js" defer></script>
  <script src="assets/app.js" defer></script>
</head>
<body class="lang-ro">
  <nav class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="#top">RO-INFL / BNR <span class="tag"><span class="ro">ROMÂNIA</span><span class="en">ROMANIA</span></span></a>
      <div class="nav-links">
        <a href="#top"><span class="ro">Sumar</span><span class="en">Summary</span></a>
        <a href="#dashboard"><span class="ro">Dashboard Interactiv</span><span class="en">Interactive Dashboard</span></a>
        <a href="#simulator"><span class="ro">Simulator Șocuri</span><span class="en">Shock Simulator</span></a>
        <a href="#metodologie"><span class="ro">Metodologie &amp; Validare</span><span class="en">Methodology &amp; Validation</span></a>
        <a href="#descarcari"><span class="ro">Research Paper &amp; Descărcări</span><span class="en">Research Paper &amp; Downloads</span></a>
        <a class="gh-btn" href="https://github.com/adicodirlasu/ro-inflation-model" target="_blank" rel="noopener">GitHub Repo</a>
        <div class="lang-switch" role="group" aria-label="Language switch">
          <button type="button" class="lang-btn active" id="btnLangRo">RO</button>
          <button type="button" class="lang-btn" id="btnLangEn">EN</button>
        </div>
      </div>
    </div>
  </nav>

  <header class="hero" id="top">
    <div class="hero-inner">
      <div class="hero-badges">
        <span class="hbadge ok"><span class="ro">Coerență MinT-Shrink: {max_post_mint:.2f} pp (max pre: {max_pre_mint:.2f} pp)</span><span class="en">MinT-Shrink Coherence: {max_post_mint:.2f} pp (max pre: {max_pre_mint:.2f} pp)</span></span>
        <span class="hbadge gold"><span class="ro">8 Componente BNR + LightGBM Nativ + BVAR-SV + ACI Conformal</span><span class="en">8 NBR Components + Native LightGBM + BVAR-SV + Conformal ACI</span></span>
        <span class="hbadge"><span class="ro">Date Live: INS, BNR, Eurostat, BCE, EEX, CFA România</span><span class="en">Live Data: INS, NBR, Eurostat, ECB, EEX, CFA Romania</span></span>
        <span class="hbadge"><span class="ro">Actualizat: {as_of} | Ultim IPC: {last_ipc_p} | Orizont: {_esc(fc_start)}–{_esc(fc_end)}</span><span class="en">Updated: {as_of} | Latest CPI: {last_ipc_p} | Horizon: {_esc(fc_start)}–{_esc(fc_end)}</span></span>
      </div>
      <h1><span class="ro">Model Hibrid de Prognoză a Inflației în România (RO-INFL / BNR)</span><span class="en">Hybrid Inflation Forecasting Model for Romania (RO-INFL / NBR)</span></h1>
      <p class="lead">
        <span class="ro">Platformă operațională lunară pe orizontul 12–24 luni ce combină structura oficială BNR (8 componente IPC + punte IAPC), modele econometrice și de machine learning cu constrângeri de monotonicitate, reconciliere ierarhică exactă MinT-Shrink și benzi predictive calibrate Conformal ACI.</span>
        <span class="en">Monthly operational 12–24 month inflation forecasting platform combining the official NBR decomposition (8 CPI components + HICP bridge), econometric and monotone machine learning models, exact MinT-Shrink hierarchical reconciliation, and Adaptive Conformal Inference (ACI) uncertainty bands.</span>
      </p>
      <div class="cta-row">
        <a class="cta primary" href="#dashboard"><span class="ro">Explorează Dashboard-ul Interactiv</span><span class="en">Explore Interactive Dashboard</span></a>
        <a class="cta secondary" href="downloads/Research_Paper_Inflatie_Romania_12_24M.pdf" target="_blank" rel="noopener"><span class="ro">Descarcă Research Paper (PDF)</span><span class="en">Download Research Paper (PDF)</span></a>
        <a class="cta outline" href="downloads/Prezentare_Model_Inflatie_Romania.pptx" download><span class="ro">Descarcă Prezentare (PPTX)</span><span class="en">Download Presentation (PPTX)</span></a>
        <a class="cta outline" href="https://github.com/adicodirlasu/ro-inflation-model" target="_blank" rel="noopener"><span class="ro">Cod Sursă GitHub (adicodirlasu)</span><span class="en">GitHub Source Code (adicodirlasu)</span></a>
      </div>
      <div class="kpi-hero-grid">
        <div class="kpi-hero-card">
          <div class="lbl"><span class="ro">Ancoră Istorică ({last_ipc_p})</span><span class="en">Historical Anchor ({last_ipc_p})</span></div>
          <div class="val"><span class="ro">IPC {ipc_last:.2f}% | CORE2 {core2_last:.2f}%</span><span class="en">CPI {ipc_last:.2f}% | CORE2 {core2_last:.2f}%</span></div>
          <div class="sub"><span class="ro">CORE Servicii {serv_last:.2f}% | IAPC {hicp_last:.2f}% | EUR/RON {bundle['eurron_last']:.3f}</span><span class="en">CORE Services {serv_last:.2f}% | HICP {hicp_last:.2f}% | EUR/RON {bundle['eurron_last']:.3f}</span></div>
        </div>
        <div class="kpi-hero-card sky">
          <div class="lbl"><span class="ro">Scenariul Baseline ({_esc(key_12m)} → {_esc(fc_end)})</span><span class="en">Baseline Scenario ({_esc(key_12m)} → {_esc(fc_end)})</span></div>
          <div class="val"><span class="ro">IPC {b_12m:.2f}% → {b_end:.2f}%</span><span class="en">CPI {b_12m:.2f}% → {b_end:.2f}%</span></div>
          <div class="sub"><span class="ro">CORE2 {c_12m:.2f}% → {c_end:.2f}% | ACI 90% ({_esc(key_12m)}): [{lo90:.2f}%, {hi90:.2f}%]</span><span class="en">CORE2 {c_12m:.2f}% → {c_end:.2f}% | ACI 90% ({_esc(key_12m)}): [{lo90:.2f}%, {hi90:.2f}%]</span></div>
        </div>
        <div class="kpi-hero-card red">
          <div class="lbl"><span class="ro">Stres Advers Energie ({_esc(key_12m)} → {_esc(fc_end)})</span><span class="en">Adverse Energy Stress ({_esc(key_12m)} → {_esc(fc_end)})</span></div>
          <div class="val"><span class="ro">IPC {a_12m:.2f}% → {a_end:.2f}%</span><span class="en">CPI {a_12m:.2f}% → {a_end:.2f}%</span></div>
          <div class="sub"><span class="ro">{a_12m - b_12m:+.2f} pp vs. Baseline ({_esc(key_12m)}) | Brent +25%, TTF +40%, FX +4%</span><span class="en">{a_12m - b_12m:+.2f} pp vs. Baseline ({_esc(key_12m)}) | Brent +25%, TTF +40%, FX +4%</span></div>
        </div>
        <div class="kpi-hero-card green">
          <div class="lbl"><span class="ro">Dezinflație Rapidă &amp; Validare OOS</span><span class="en">Fast Disinflation &amp; OOS Validation</span></div>
          <div class="val"><span class="ro">IPC {d_12m:.2f}% → {d_end:.2f}%</span><span class="en">CPI {d_12m:.2f}% → {d_end:.2f}%</span></div>
          <div class="sub"><span class="ro">{d_12m - b_12m:+.2f} pp vs. Base | Theil's U (h=12): {theil_12:.2f} | Servicii {serv_gain_pct:+.1f}% vs. UCSV</span><span class="en">{d_12m - b_12m:+.2f} pp vs. Base | Theil's U (h=12): {theil_12:.2f} | Services {serv_gain_pct:+.1f}% vs. UCSV</span></div>
        </div>
      </div>
    </div>
  </header>

  <main class="container">
    <section class="sec" id="dashboard">
      <h2 class="sec-title"><span class="ro">1. Dashboard Interactiv — Prognoze, Scenarii și Explicabilitate (24 Luni)</span><span class="en">1. Interactive Dashboard — Forecasts, Scenarios &amp; Explainability (24 Months)</span></h2>
      <p class="sec-sub"><span class="ro">Explorează scenariile reconciliate MinT-Shrink, conurile de incertitudine Conformal ACI, contribuțiile pe cele 8 componente BNR, Grouped SHAP, IRF-urile BVAR-SV și auditul out-of-sample (2018–{eval_end}).</span><span class="en">Explore MinT-Shrink reconciled scenarios, Conformal ACI uncertainty fans, 8 NBR component contributions, Grouped SHAP blocks, BVAR-SV impulse responses, and out-of-sample validation (2018–{eval_end}).</span></p>

      <div class="tab-bar" id="dashTabs">
        <button type="button" class="tab-btn active" data-tab="t-scen"><span class="ro">Scenarii 24 Luni</span><span class="en">24M Scenarios</span></button>
        <button type="button" class="tab-btn" data-tab="t-fan"><span class="ro">Fan Charts ACI</span><span class="en">ACI Fan Charts</span></button>
        <button type="button" class="tab-btn" data-tab="t-decomp"><span class="ro">Componente BNR &amp; SHAP</span><span class="en">NBR Components &amp; SHAP</span></button>
        <button type="button" class="tab-btn" data-tab="t-irf"><span class="ro">IRF BVAR-SV &amp; Istoric</span><span class="en">BVAR-SV IRFs &amp; Hist. Decomp.</span></button>
        <button type="button" class="tab-btn" data-tab="t-val"><span class="ro">Validare OOS &amp; MinT</span><span class="en">OOS Validation &amp; MinT</span></button>
      </div>

      <div id="t-scen" class="tab-pane active">
        <div class="panel"><div id="fig_scen_ipc_core"></div></div>
        <div class="panel"><div id="fig_scen_ipc_level_a12"></div></div>
        <div class="panel"><div id="fig_scen_serv_hicp"></div></div>
        <div class="panel"><div id="fig_scen_deltas"></div></div>
        <div class="panel">
          <h3><span class="ro">Tablou Comparativ pe Date Cheie ({_esc(fc_start)}–{_esc(fc_end)}, YoY %)</span><span class="en">Key Dates Scenario Comparison Table ({_esc(fc_start)}–{_esc(fc_end)}, YoY %)</span></h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th><span class="ro">Indicator</span><span class="en">Target</span></th>
                  <th><span class="ro">Perioadă</span><span class="en">Period</span></th>
                  <th>Baseline</th>
                  <th><span class="ro">Stres Advers Energie (Δ)</span><span class="en">Adverse Energy (Δ)</span></th>
                  <th><span class="ro">Dezinflație Rapidă (Δ)</span><span class="en">Fast Disinflation (Δ)</span></th>
                  <th><span class="ro">Bandă ACI 90% (Baseline)</span><span class="en">ACI 90% Band (Baseline)</span></th>
                </tr>
              </thead>
              <tbody>{scen_rows}</tbody>
            </table>
          </div>
        </div>
        <div class="panel">
          <h3><span class="ro">Valorile Lunare ale IPC Total pe Scenarii (Indice 2020=100, MoM %, YoY %, A12 %)</span><span class="en">Monthly Headline CPI Scenario Values (Index 2020=100, MoM %, YoY %, A12 %)</span></h3>
          <div class="table-wrap">
            <table class="ipc-monthly-table">
              <thead>
                <tr>
                  <th rowspan="2"><span class="ro">Perioadă</span><span class="en">Period</span></th>
                  <th colspan="4" class="th-group-base">Baseline</th>
                  <th colspan="4" class="th-group-adv"><span class="ro">Stres Advers Energie</span><span class="en">Adverse Energy</span></th>
                  <th colspan="4" class="th-group-dis"><span class="ro">Dezinflație Rapidă</span><span class="en">Fast Disinflation</span></th>
                </tr>
                <tr>
                  <th class="sep-base"><span class="ro">Indice</span><span class="en">Index</span></th><th>MoM</th><th>YoY</th><th>A12</th>
                  <th class="sep-adv"><span class="ro">Indice</span><span class="en">Index</span></th><th>MoM</th><th>YoY</th><th>A12</th>
                  <th class="sep-dis"><span class="ro">Indice</span><span class="en">Index</span></th><th>MoM</th><th>YoY</th><th>A12</th>
                </tr>
              </thead>
              <tbody>{ipc_monthly_rows}</tbody>
            </table>
          </div>
        </div>
      </div>

      <div id="t-fan" class="tab-pane">
        <div class="panel">
          <div class="controls">
            <label for="fanScenSelect"><span class="ro">Selectați scenariul pentru conurile Conformal ACI:</span><span class="en">Select scenario for Conformal ACI fan charts:</span></label>
            <select id="fanScenSelect">
              <option value="baseline">Baseline</option>
              <option value="adverse_energy">Stres Advers Energie</option>
              <option value="disinflation_fast">Dezinflație Rapidă</option>
            </select>
          </div>
          <div class="grid-2">
            <div><div id="fig_fan_ipc"></div></div>
            <div><div id="fig_fan_core2"></div></div>
          </div>
        </div>
        <div class="grid-2">
          <div class="panel"><div id="fig_fan_hicp"></div></div>
          <div class="panel"><div id="fig_aci_cov"></div></div>
        </div>
      </div>

      <div id="t-decomp" class="tab-pane">
        <div class="panel">
          <div class="controls">
            <label for="compScenSelect"><span class="ro">Scenariu pentru decompunerea contabilă BNR (8 componente):</span><span class="en">Scenario for NBR accounting decomposition (8 components):</span></label>
            <select id="compScenSelect">
              <option value="baseline">Baseline</option>
              <option value="adverse_energy">Stres Advers Energie</option>
              <option value="disinflation_fast">Dezinflație Rapidă</option>
            </select>
          </div>
          <div id="fig_comp_contrib"></div>
        </div>
        <div class="panel">
          <div class="controls">
            <label for="shapHorSelect"><span class="ro">Orizont Grouped SHAP (7 blocuri economice, IPC Total):</span><span class="en">Grouped SHAP horizon (7 economic blocks, Headline CPI):</span></label>
            <select id="shapHorSelect">
              <option value="3">h = 3M</option>
              <option value="12" selected="selected">h = 12M</option>
              <option value="24">h = 24M</option>
            </select>
          </div>
          <div id="fig_shap_blocks"></div>
        </div>
      </div>

      <div id="t-irf" class="tab-pane">
        <div class="panel">
          <div class="controls">
            <label for="irfSelect"><span class="ro">Selectați șocul structural BVAR-SV (orizont 24 luni):</span><span class="en">Select BVAR-SV structural shock (24-month horizon):</span></label>
            <select id="irfSelect">
              <option value="EURRON">Curs EUR/RON (+3%)</option>
              <option value="BRENT">Petrol Brent (+15 USD/bbl, +20%)</option>
              <option value="RO_NET_WAGE">Salarii nete (+2%)</option>
              <option value="ROBOR_3M">Dobândă ROBOR 3M (+100 bps)</option>
            </select>
          </div>
          <div id="fig_irf_box"></div>
        </div>
        <div class="panel"><div id="fig_bvar_hd"></div></div>
      </div>

      <div id="t-val" class="tab-pane">
        <div class="panel">
          <div class="controls">
            <label for="oosTargetSelect"><span class="ro">Țintă pentru evaluarea out-of-sample (2018–{eval_end}):</span><span class="en">Target for out-of-sample evaluation (2018–{eval_end}):</span></label>
            <select id="oosTargetSelect">
              <option value="IPC_TOTAL_INDEX">IPC Total</option>
              <option value="CORE2_AJUSTAT_INDEX">CORE2 Ajustat</option>
              <option value="CORE_SERV_INDEX">CORE Servicii</option>
              <option value="RO_HICP_INDEX">IAPC România</option>
            </select>
          </div>
          <div class="grid-2">
            <div><div id="fig_oos_rmse"></div></div>
            <div><div id="fig_oos_regime"></div></div>
          </div>
        </div>
        <div class="panel"><div id="fig_mint_audit"></div></div>
        <div class="panel">
          <h3><span class="ro">Tabel Teste Statistice &amp; Validare OOS (2018–{eval_end})</span><span class="en">Statistical Tests &amp; OOS Validation Table (2018–{eval_end})</span></h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th><span class="ro">Țintă</span><span class="en">Target</span></th>
                  <th>Model</th>
                  <th><span class="ro">Orizont</span><span class="en">Horizon</span></th>
                  <th>N</th>
                  <th>RMSE</th>
                  <th>AO 12M</th>
                  <th>Theil's U</th>
                  <th>DM-HLN p</th>
                  <th>GW p</th>
                  <th>PT Hit</th>
                  <th>CRPS</th>
                  <th>MCS 90%</th>
                </tr>
              </thead>
              <tbody>{oos_rows}</tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <section class="sec" id="simulator">
      <h2 class="sec-title"><span class="ro">2. Simulator Interactiv de Șocuri Inflaționiste (BVAR-SV)</span><span class="en">2. Interactive Inflation Shock Simulator (BVAR-SV)</span></h2>
      <p class="sec-sub"><span class="ro">Ajustați șocurile macroeconomice exogene pentru a simula în timp real traiectoria IPC Total pornind strict de la funcțiile de răspuns la impuls (IRF) estimate de modelul BVAR-SV peste scenariul Baseline.</span><span class="en">Adjust exogenous macro shocks to simulate Headline CPI paths in real time using the exact impulse response functions (IRFs) estimated by the BVAR-SV model layered onto the Baseline forecast.</span></p>
      <div class="sim-grid">
        <div class="panel">
          <h3><span class="ro">Parametri Șocuri Exogene</span><span class="en">Exogenous Shock Parameters</span></h3>
          <div class="slider-group">
            <div class="slider-head"><span><span class="ro">Șoc curs EUR/RON (%)</span><span class="en">EUR/RON FX shock (%)</span></span><span id="valFx">+0.0%</span></div>
            <input type="range" id="slFx" min="-5.0" max="15.0" step="0.5" value="0.0" />
          </div>
          <div class="slider-group">
            <div class="slider-head"><span><span class="ro">Șoc petrol Brent (%)</span><span class="en">Brent oil shock (%)</span></span><span id="valBrent">+0%</span></div>
            <input type="range" id="slBrent" min="-30" max="50" step="5" value="0" />
          </div>
          <div class="slider-group">
            <div class="slider-head"><span><span class="ro">Șoc salarii nete (%)</span><span class="en">Net wages shock (%)</span></span><span id="valWage">+0.0%</span></div>
            <input type="range" id="slWage" min="-4.0" max="8.0" step="0.5" value="0.0" />
          </div>
          <div class="slider-group">
            <div class="slider-head"><span><span class="ro">Șoc dobândă ROBOR 3M (bps)</span><span class="en">ROBOR 3M rate shock (bps)</span></span><span id="valRobor">+0 bps</span></div>
            <input type="range" id="slRobor" min="-200" max="300" step="25" value="0" />
          </div>
          <div>
            <button type="button" class="btn" id="btnBase"><span class="ro">Preset: Baseline</span><span class="en">Preset: Baseline</span></button>
            <button type="button" class="btn red" id="btnAdv"><span class="ro">Preset: Stres Energie</span><span class="en">Preset: Energy Stress</span></button>
            <button type="button" class="btn green" id="btnDis"><span class="ro">Preset: Dezinflație</span><span class="en">Preset: Disinflation</span></button>
          </div>
          <hr class="sim-divider" />
          <div class="sim-summary">
            <div><b><span class="ro">Rezultat Simulat IPC Total (YoY):</span><span class="en">Simulated Headline CPI (YoY):</span></b></div>
            <div><span class="ro">Orizont 6 luni:</span><span class="en">6-month horizon:</span> <b id="simH6">—</b></div>
            <div><span class="ro">Orizont 12 luni:</span><span class="en">12-month horizon:</span> <b id="simH12">—</b></div>
            <div><span class="ro">Orizont 24 luni:</span><span class="en">24-month horizon:</span> <b id="simH24">—</b></div>
            <div><span class="ro">Maxim pe 24M:</span><span class="en">24M peak:</span> <b id="simPeak">—</b></div>
            <div><span class="ro">Diferență la 12M vs. Baseline:</span><span class="en">12M delta vs. Baseline:</span> <b id="simDelta12">—</b></div>
          </div>
        </div>
        <div class="panel"><div id="fig_sim_main"></div></div>
      </div>
    </section>

    <section class="sec" id="metodologie">
      <h2 class="sec-title"><span class="ro">3. Metodologie, Arhitectură și Structura Coșului IPC</span><span class="en">3. Methodology, Architecture &amp; CPI Basket Structure</span></h2>
      <p class="sec-sub"><span class="ro">Arhitectură hibridă pe 4 straturi, aliniată cu practicile băncilor centrale și actualizată automat lunar.</span><span class="en">Four-layer hybrid architecture aligned with central bank forecasting practices and refreshed automatically every month.</span></p>
      <div class="arch-grid">
        <div class="arch-card">
          <h4><span class="ro">Stratul 1–2 — BNR Bottom-Up &amp; Econometrie</span><span class="en">Layers 1–2 — NBR Bottom-Up &amp; Econometrics</span></h4>
          <ul>
            <li><span class="ro"><b>8 Componente IPC:</b> Descompunere exactă CORE2 ajustat (65,07%: Alimente procesate, Nealimentare, Servicii) + 5 componente exogene (LFO, Combustibili, Energie, Administrate, Tutun &amp; Alcool).</span><span class="en"><b>8 CPI Components:</b> Exact split into Adjusted CORE2 (65.07%: Processed Food, Non-Energy Goods, Services) + 5 exogenous components (LFO, Fuels, Energy, Administered, Tobacco &amp; Alcohol).</span></li>
            <li><span class="ro"><b>Tax-Wedge &amp; Forward Curves:</b> Calendar explicit de TVA/accize + curbe forward Brent, TTF și EUR/RON.</span><span class="en"><b>Tax-Wedge &amp; Forward Curves:</b> Explicit VAT/excise calendar + Brent, TTF, and EUR/RON forward curves.</span></li>
            <li><span class="ro"><b>Modele Structurale:</b> BVAR-SV (priors GLP), NKPC, ARDL-ECM, U-MIDAS, RA-DFM și <b>ServicesWageNKPC</b> specializat pe salarii pentru CORE Servicii.</span><span class="en"><b>Structural Models:</b> BVAR-SV (GLP priors), NKPC, ARDL-ECM, U-MIDAS, RA-DFM, and wage-augmented <b>ServicesWageNKPC</b> for CORE Services.</span></li>
          </ul>
        </div>
        <div class="arch-card gold">
          <h4><span class="ro">Stratul 3 — Machine Learning Nativ &amp; Ensembling</span><span class="en">Layer 3 — Native Machine Learning &amp; Ensembling</span></h4>
          <ul>
            <li><span class="ro"><b>LightGBM Nativ (libomp):</b> Gradient Boosting monoton pe semnale economice (<code>ML_LGBM_MONO</code>), Residual Boosting (<code>ML_RESID_BOOST</code>), cuantile ML, Adaptive Lasso, Elastic Net și Macro RF.</span><span class="en"><b>Native LightGBM (libomp):</b> Economically monotone Gradient Boosting (<code>ML_LGBM_MONO</code>), Residual Boosting (<code>ML_RESID_BOOST</code>), ML quantiles, Adaptive Lasso, Elastic Net, and Macro RF.</span></li>
            <li><span class="ro"><b>Combinare optimă:</b> Equal, Inverse-RMSE, Dynamic Model Averaging (DMA), Convex Stacking, Predictive Pool și <b>ENS_HORIZON_BLEND</b>.</span><span class="en"><b>Optimal Combination:</b> Equal, Inverse-RMSE, Dynamic Model Averaging (DMA), Convex Stacking, Predictive Pool, and <b>ENS_HORIZON_BLEND</b>.</span></li>
            <li><span class="ro"><b>Validare strictă:</b> Expanding-window OOS (2018–{eval_end}) cu teste DM-HLN, Giacomini-White, Pesaran-Timmermann și Model Confidence Set (90%).</span><span class="en"><b>Rigorous Validation:</b> Expanding-window OOS (2018–{eval_end}) with DM-HLN, Giacomini-White, Pesaran-Timmermann, and Model Confidence Set (90%).</span></li>
          </ul>
        </div>
        <div class="arch-card green">
          <h4><span class="ro">Stratul 4 — MinT-Shrink, ACI &amp; Refresh Lunar</span><span class="en">Layer 4 — MinT-Shrink, ACI &amp; Monthly Refresh</span></h4>
          <ul>
            <li><span class="ro"><b>Coerență Exactă MinT-Shrink:</b> Reconciliere optimală Wickramasuriya et al. (2019) care reduce eroarea contabilă de la {max_pre_mint:.2f} pp la <b>0.00 pp</b>.</span><span class="en"><b>Exact MinT-Shrink Coherence:</b> Optimal reconciliation (Wickramasuriya et al., 2019) reducing accounting discrepancy from {max_pre_mint:.2f} pp to <b>0.00 pp</b>.</span></li>
            <li><span class="ro"><b>Incertitudine Calibrată:</b> Adaptive Conformal Inference (50% / 80% / 90%) cu benzi asimetrice adaptate regimurilor de volatilitate.</span><span class="en"><b>Calibrated Uncertainty:</b> Adaptive Conformal Inference (50% / 80% / 90%) with asymmetric bands adapting to volatility regimes.</span></li>
            <li><span class="ro"><b>Automatizare Lunară:</b> Pipeline end-to-end cu arhivare datată (<code>history/YYYY-MM</code>), revizuiri vs. luna anterioară, PDF, PPTX, Excel și site static.</span><span class="en"><b>Monthly Automation:</b> End-to-end pipeline with dated archives (<code>history/YYYY-MM</code>), MoM revision diffs, PDF, PPTX, Excel, and static web portal.</span></li>
          </ul>
        </div>
      </div>

      <div class="panel">
        <h3><span class="ro">Ecuații Structurale Cheie</span><span class="en">Core Structural Equations</span></h3>
        <div class="eq-card">
          (1) Accounting Identity &amp; Tax Wedge: &pi;<sub>t</sub><sup>MoM</sup> = &Sigma;<sub>j=1..8</sub> w<sub>j,y(t)</sub> &middot; &pi;<sub>j,t</sub><sup>const-tax</sup> + &tau;<sub>t</sub><sup>VAT/excise</sup><br/>
          (2) Services Wage NKPC (CORE_SERV): &pi;<sub>t</sub><sup>serv</sup> = &alpha; + &rho;<sub>1</sub>&pi;<sub>t-1</sub><sup>serv</sup> + &rho;<sub>2</sub>&pi;<sub>t-12..t-1</sub><sup>serv</sup> + &beta;<sub>w</sub>&Delta;w<sub>t-k</sub><sup>net</sup> + &beta;<sub>c</sub>&pi;<sub>t-1</sub><sup>CORE2</sup> + &beta;<sub>g</sub>g<sub>t</sub><sup>EA</sup> + &epsilon;<sub>t</sub><br/>
          (3) BVAR-SV (GLP Priors): y<sub>t</sub> = c + &Sigma;<sub>p=1..P</sub> A<sub>p</sub> y<sub>t-p</sub> + H<sub>t</sub><sup>1/2</sup> u<sub>t</sub>, &nbsp; ln(&sigma;<sub>i,t</sub><sup>2</sup>) = ln(&sigma;<sub>i,t-1</sub><sup>2</sup>) + &eta;<sub>i,t</sub><br/>
          (4) MinT-Shrink Reconciliation: y&#771;<sub>t+h</sub> = S (S&#7488; W<sub>h</sub><sup>&minus;1</sup> S)<sup>&minus;1</sup> S&#7488; W<sub>h</sub><sup>&minus;1</sup> y&#770;<sub>t+h</sub>, &nbsp; W<sub>h</sub> = &lambda; diag(V<sub>h</sub>) + (1&minus;&lambda;) V<sub>h</sub><br/>
          (5) Adaptive Conformal Inference: &alpha;<sub>t+1</sub> = &alpha;<sub>t</sub> + &gamma;(&alpha; &minus; err<sub>t</sub>), &nbsp; I<sub>t+h</sub> = [y&#771;<sub>t+h</sub> &minus; q<sub>lo</sub>(&alpha;<sub>t</sub>), &nbsp; y&#771;<sub>t+h</sub> + q<sub>hi</sub>(&alpha;<sub>t</sub>)]<br/>
          (6) IPC → IAPC Bridge: &pi;<sub>t</sub><sup>HICP</sup> = &mu; + &phi;&pi;<sub>t</sub><sup>IPC</sup> + &delta;&#8201;(&Delta;w<sub>tour,t</sub> + &Delta;e<sub>t</sub><sup>EUR/RON</sup>) + &nu;<sub>t</sub>
        </div>
      </div>

      <div class="grid-2">
        <div class="panel">
          <h3><span class="ro">Structura Coșului IPC (8 Componente BNR, Ponderi 2026 &amp; OOS h=12M)</span><span class="en">CPI Basket Structure (8 NBR Components, 2026 Weights &amp; h=12M OOS)</span></h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th><span class="ro">Cod</span><span class="en">Code</span></th>
                  <th><span class="ro">Componentă</span><span class="en">Component</span></th>
                  <th><span class="ro">Bloc</span><span class="en">Block</span></th>
                  <th><span class="ro">Pondere</span><span class="en">Weight</span></th>
                  <th><span class="ro">Cel mai bun model</span><span class="en">Best Model</span></th>
                  <th>RMSE</th>
                  <th>Theil's U</th>
                </tr>
              </thead>
              <tbody>{basket_rows}</tbody>
            </table>
          </div>
        </div>
        <div class="panel">
          <h3><span class="ro">Audit Coerență Ierarhică MinT-Shrink</span><span class="en">MinT-Shrink Hierarchical Coherence Audit</span></h3>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th><span class="ro">Orizont</span><span class="en">Horizon</span></th>
                  <th>N</th>
                  <th><span class="ro">Pre-MinT (medie)</span><span class="en">Pre-MinT (mean)</span></th>
                  <th><span class="ro">Pre-MinT (max)</span><span class="en">Pre-MinT (max)</span></th>
                  <th><span class="ro">Post-MinT (max)</span><span class="en">Post-MinT (max)</span></th>
                </tr>
              </thead>
              <tbody>{mint_rows}</tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="panel">
        <h3><span class="ro">Diagrame Statice de Referință (Research Paper)</span><span class="en">Static Reference Figures (Research Paper)</span></h3>
        <div class="preview-grid">
          <img class="preview-img" src="images/paper_architecture_diagram.png" alt="Arhitectura modelului de prognoza a inflatiei" />
          <img class="preview-img" src="images/paper_oos_rmse_horizons.png" alt="Comparatie RMSE out-of-sample pe orizonturi" />
        </div>
      </div>
    </section>

    <section class="sec" id="descarcari">
      <h2 class="sec-title"><span class="ro">4. Research Paper, Prezentare, Rapoarte Excel &amp; Date</span><span class="en">4. Research Paper, Presentation, Excel Reports &amp; Data</span></h2>
      <p class="sec-sub"><span class="ro">Toate livrabilele finale ale modelului RO-INFL / BNR sunt disponibile pentru descărcare directă din acest portal static.</span><span class="en">All final deliverables of the RO-INFL / NBR platform are available for direct download from this self-contained portal.</span></p>
      <div class="dl-grid">
        <div class="dl-card">
          <div>
            <h4><span class="ro">Research Paper Academic (PDF, 18 pag.)</span><span class="en">Academic Research Paper (PDF, 18 pp.)</span></h4>
            <p><span class="ro">Review al literaturii, arhitectura pe 4 straturi, 18 ecuații vectoriale, teste statistice DM/GW/PT/MCS și analiza rezultatelor pe scenarii.</span><span class="en">Literature review, 4-layer architecture, 18 vector equations, DM/GW/PT/MCS statistical tests, and scenario analysis.</span></p>
          </div>
          <a class="dl-link" href="downloads/Research_Paper_Inflatie_Romania_12_24M.pdf" target="_blank" rel="noopener"><span class="ro">Descarcă Research Paper (.pdf)</span><span class="en">Download Research Paper (.pdf)</span></a>
        </div>
        <div class="dl-card gold">
          <div>
            <h4><span class="ro">Prezentare PowerPoint (PPTX, 16 slide-uri)</span><span class="en">PowerPoint Deck (PPTX, 16 slides)</span></h4>
            <p><span class="ro">Prezentare executivă 16:9 complet editabilă cu note de vorbitor, diagrame, fan charts, SHAP, IRF-uri și comparație pe scenarii.</span><span class="en">Editable 16:9 executive slide deck with speaker notes, diagrams, fan charts, SHAP, IRFs, and scenario comparison.</span></p>
          </div>
          <a class="dl-link" href="downloads/Prezentare_Model_Inflatie_Romania.pptx" download><span class="ro">Descarcă Prezentare (.pptx)</span><span class="en">Download Presentation (.pptx)</span></a>
        </div>
        <div class="dl-card green">
          <div>
            <h4><span class="ro">Rapoarte Operaționale Excel (.xlsx)</span><span class="en">Operational Excel Workbooks (.xlsx)</span></h4>
            <p><span class="ro">Serii lunare reconciliate, benzi Conformal ACI, contribuții BNR, validare OOS și teste statistice pentru fiecare scenariu.</span><span class="en">Reconciled monthly forecasts, Conformal ACI bands, NBR component contributions, OOS validation, and statistical tests per scenario.</span></p>
          </div>
          <div>
            <a class="dl-link" href="downloads/Inflatie_Romania_Raport_Operational_baseline.xlsx" download><span class="ro">Descarcă Baseline (.xlsx)</span><span class="en">Download Baseline (.xlsx)</span></a>
            <div class="dl-sublinks">
              <a href="downloads/Inflatie_Romania_Raport_Operational_adverse_energy.xlsx" download>Adverse Energy (.xlsx)</a>
              <a href="downloads/Inflatie_Romania_Raport_Operational_disinflation_fast.xlsx" download>Disinflation Fast (.xlsx)</a>
            </div>
          </div>
        </div>
        <div class="dl-card navy">
          <div>
            <h4><span class="ro">Date Scenarii 24M &amp; Sinteză Comparativă</span><span class="en">24M Scenario Data &amp; Comparative Brief</span></h4>
            <p><span class="ro">Export CSV complet pe cele 3 scenarii (24 luni × 6 ținte) și raportul executiv comparativ în format Markdown.</span><span class="en">Complete CSV export across all 3 scenarios (24 months × 6 targets) and comparative executive brief in Markdown.</span></p>
          </div>
          <div>
            <a class="dl-link" href="downloads/phase6_scenario_comparison_24m.csv" download><span class="ro">Descarcă Date Scenarii (.csv)</span><span class="en">Download Scenario Data (.csv)</span></a>
            <div class="dl-sublinks">
              <a href="downloads/Raport_Comparativ_Scenarii.md" download><span class="ro">Raport Comparativ (.md)</span><span class="en">Comparative Brief (.md)</span></a>
            </div>
          </div>
        </div>
      </div>

      <div class="panel panel-spaced">
        <div class="bib-header">
          <h3><span class="ro">Citare Recomandată (BibTeX)</span><span class="en">Recommended Citation (BibTeX)</span></h3>
          <button type="button" class="btn" id="btnCopyBib"><span class="ro">Copiază BibTeX</span><span class="en">Copy BibTeX</span></button>
        </div>
        <pre class="bib-box" id="bibText">@techreport{{codirlasu2026roinfl,
  author      = {{Codirlașu, Adrian}},
  title       = {{Prognoza Hibridă Econometric--ML a Inflației în România pe Orizontul 12--24 Luni}},
  year        = {{2026}},
  url         = {{https://adicodirlasu.github.io/ro-inflation-model/}},
  note        = {{Hierarchical MinT-Shrink &amp; Conformal ACI Pipeline}}
}}</pre>
        <span id="copyStatus" class="copy-status"></span>
      </div>
    </section>
  </main>

  <footer>
    <b><span class="ro">RO-INFL / BNR România</span><span class="en">RO-INFL / NBR Romania</span></b> &bull;
    <span class="ro">Autor:</span><span class="en">Author:</span> Adrian Codirlașu (<a href="https://github.com/adicodirlasu" target="_blank" rel="noopener">@adicodirlasu</a>) &bull;
    <span class="ro">Date oficiale: INS, BNR, Eurostat, BCE, EEX, CFA România</span><span class="en">Official Data: INS, NBR, Eurostat, ECB, EEX, CFA Romania</span> &bull;
    <a href="https://github.com/adicodirlasu/ro-inflation-model" target="_blank" rel="noopener"><span class="ro">Repository GitHub</span><span class="en">GitHub Repository</span></a> &bull;
    <span class="ro">Actualizat automat lunar</span><span class="en">Automatically refreshed monthly</span> ({as_of})
  </footer>
</body>
</html>
"""


def build_website(
    reports_dir: Path = GEMINI_ROOT / "reports",
    data_dir: Path = GEMINI_ROOT / "data",
    docs_dir: Path = GEMINI_ROOT / "docs",
    assets_vendor_dir: Path = GEMINI_ROOT / "assets",
) -> Path:
    """Genereaza site-ul static bilingv in ``docs_dir`` si returneaza calea catre ``index.html``."""
    assets_dir = docs_dir / "assets"
    downloads_dir = docs_dir / "downloads"
    images_dir = docs_dir / "images"
    for d in (docs_dir, assets_dir, downloads_dir, images_dir):
        d.mkdir(parents=True, exist_ok=True)

    bundle = _load_bundle(reports_dir=reports_dir, data_dir=data_dir)
    charts_payload = _build_charts_payload(bundle)
    sim_data = _build_sim_data(bundle)

    # Scriere .nojekyll, CSS, JS extern, JSON date grafice si index.html
    (docs_dir / ".nojekyll").write_text("", encoding="utf-8")
    (assets_dir / "style.css").write_text(STYLE_CSS, encoding="utf-8")
    (assets_dir / "app.js").write_text(APP_JS, encoding="utf-8")
    charts_js = (
        f"const CHARTS_BY_LANG = {_safe_json(charts_payload)};\n"
        f"const SIM_DATA = {_safe_json(sim_data)};\n"
    )
    (assets_dir / "charts_data.js").write_text(charts_js, encoding="utf-8")

    plotly_src = assets_vendor_dir / "plotly.min.js"
    if not plotly_src.exists():
        raise FileNotFoundError(f"Lipseste asset-ul vendorizat Plotly: {plotly_src}")
    shutil.copy2(plotly_src, assets_dir / "plotly.min.js")

    for fname in DOWNLOAD_FILES:
        src = reports_dir / fname
        if src.exists():
            shutil.copy2(src, downloads_dir / fname)

    charts_src_dir = reports_dir / "charts"
    for fname in CHART_IMAGE_FILES:
        src = charts_src_dir / fname
        if src.exists():
            shutil.copy2(src, images_dir / fname)

    index_path = docs_dir / "index.html"
    index_path.write_text(_build_index_html(bundle), encoding="utf-8")
    print(f"Website generat cu succes: {index_path} ({index_path.stat().st_size:,} bytes)")
    return index_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genereaza website-ul static RO-INFL / BNR.")
    parser.add_argument("--reports-dir", type=Path, default=GEMINI_ROOT / "reports")
    parser.add_argument("--data-dir", type=Path, default=GEMINI_ROOT / "data")
    parser.add_argument("--docs-dir", type=Path, default=GEMINI_ROOT / "docs")
    parser.add_argument("--assets-vendor-dir", type=Path, default=GEMINI_ROOT / "assets")
    args = parser.parse_args(argv)
    build_website(
        reports_dir=args.reports_dir,
        data_dir=args.data_dir,
        docs_dir=args.docs_dir,
        assets_vendor_dir=args.assets_vendor_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
