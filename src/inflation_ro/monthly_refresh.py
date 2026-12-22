"""Orchestrator operational lunar pentru actualizarea datelor, recalibrare OOS, scenarii si rapoarte."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import pandas as pd

from inflation_ro.cli import (
    GEMINI_ROOT,
    cmd_build_master_panel,
    cmd_compare_scenarios,
    cmd_ingest_eurostat,
    cmd_ingest_local,
    cmd_run_monthly,
    cmd_run_phase5_ensemble,
    cmd_sync_gdrive_manual,
)
from inflation_ro.ingestion.master_panel import _read_processed
from inflation_ro.reporting import select_key_forecast_dates

DEFAULT_SCENARIOS: tuple[str, ...] = ("baseline", "adverse_energy", "disinflation_fast")


def compute_scenario_revisions(
    prev_df: Optional[pd.DataFrame],
    curr_df: pd.DataFrame,
    targets: Sequence[str] = ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX", "CORE_SERV_INDEX", "RO_HICP_INDEX"),
    scenario: str = "baseline",
) -> pd.DataFrame:
    """Calculeaza revizuirile (pp) intre rularea curenta si rularea anterioara pe perioadele comune."""
    if prev_df is None or prev_df.empty or curr_df.empty:
        return pd.DataFrame(columns=["target", "period", "prev_yoy", "curr_yoy", "revision_pp"])

    p_sub = prev_df[(prev_df["scenario"] == scenario) & (prev_df["target"].isin(targets))][
        ["target", "period", "yoy"]
    ].rename(columns={"yoy": "prev_yoy"})
    c_sub = curr_df[(curr_df["scenario"] == scenario) & (curr_df["target"].isin(targets))][
        ["target", "period", "yoy"]
    ].rename(columns={"yoy": "curr_yoy"})

    merged = c_sub.merge(p_sub, on=["target", "period"], how="inner")
    if merged.empty:
        return pd.DataFrame(columns=["target", "period", "prev_yoy", "curr_yoy", "revision_pp"])

    merged["revision_pp"] = merged["curr_yoy"] - merged["prev_yoy"]
    key_dates = select_key_forecast_dates(merged["period"].astype(str).tolist())
    filtered = merged[merged["period"].astype(str).isin(key_dates)].copy()
    return filtered.sort_values(["target", "period"]).reset_index(drop=True)


def write_monthly_refresh_summary(
    out_path: Path,
    as_of: str,
    metadata: Dict[str, object],
    source_status: Dict[str, str],
    comp_df: pd.DataFrame,
    revisions_df: pd.DataFrame,
    doc_status: Dict[str, str],
    archive_dir: Path,
    elapsed_s: float,
) -> Path:
    """Genereaza raportul sumar Markdown al actualizarii lunare automate."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        f"# Sumar Actualizare Lunară Model Inflație România (`as-of {as_of}`)",
        "",
        f"- **Timestamp rulare**: `{metadata.get('run_timestamp', '')}`",
        f"- **Durată totală**: `{elapsed_s:.1f}s`",
        f"- **Arhivă istorică salvată**: `{archive_dir}`",
        "",
        "## 1. Status Ingestie Date & Ultima Lună Observată",
        "",
        "| Sursă / Etapă | Status |",
        "|---|---|",
    ]
    for src_name, status in source_status.items():
        lines.append(f"| {src_name} | `{status}` |")

    lines.extend(
        [
            "",
            "| Serie / Indicator | Ultima lună observată |",
            "|---|---:|",
            f"| `IPC_TOTAL_INDEX` | `{metadata.get('last_ipc_period', 'N/A')}` |",
            f"| `CORE2_AJUSTAT_INDEX` | `{metadata.get('last_core2_period', 'N/A')}` |",
            f"| `RO_HICP_INDEX` | `{metadata.get('last_hicp_period', 'N/A')}` |",
            f"| `RO_NET_WAGE` | `{metadata.get('last_wage_period', 'N/A')}` |",
            f"| `EURRON` | `{metadata.get('last_eurron_period', 'N/A')}` |",
            f"| `CFA_INFLATION_12M` | `{metadata.get('last_cfa_period', 'N/A')}` |",
            f"| Evaluare OOS Faza 5 | `2018-01 .. {metadata.get('eval_end', 'N/A')}` |",
            "",
            "## 2. Traiectorii Prognozate pe Scenarii (YoY %)",
            "",
        ]
    )

    if not comp_df.empty:
        key_dates = select_key_forecast_dates(comp_df["period"].astype(str).tolist())
        lines.append("| Țintă | Perioadă | `baseline` | `adverse_energy` | `disinflation_fast` |")
        lines.append("|---|---:|---:|---:|---:|")
        for tgt in ("IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX", "CORE_SERV_INDEX", "RO_HICP_INDEX"):
            sub_t = comp_df[(comp_df["target"] == tgt) & (comp_df["period"].astype(str).isin(key_dates))]
            if sub_t.empty:
                continue
            piv = sub_t.pivot(index="period", columns="scenario", values="yoy")
            for p_str in key_dates:
                if p_str not in piv.index:
                    continue
                b = float(piv.loc[p_str, "baseline"])
                a = (
                    float(piv.loc[p_str, "adverse_energy"])
                    if "adverse_energy" in piv.columns
                    else float("nan")
                )
                d = (
                    float(piv.loc[p_str, "disinflation_fast"])
                    if "disinflation_fast" in piv.columns
                    else float("nan")
                )
                lines.append(
                    f"| `{tgt}` | `{p_str}` | **{b:.2f}%** | {a:.2f}% ({a - b:+.2f} pp) | "
                    f"{d:.2f}% ({d - b:+.2f} pp) |"
                )

    lines.extend(["", "## 3. Revizuiri față de Rularea Anterioară (`baseline`)", ""])
    if not revisions_df.empty:
        lines.append("| Țintă | Perioadă | Anterior (%) | Curent (%) | Revizuire (pp) |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, r in revisions_df.iterrows():
            lines.append(
                f"| `{r['target']}` | `{r['period']}` | {r['prev_yoy']:.2f}% | "
                f"{r['curr_yoy']:.2f}% | {r['revision_pp']:+.2f} pp |"
            )
    else:
        lines.append("Nu există un snapshot anterior comparabil sau perioadele nu se suprapun.")

    lines.extend(["", "## 4. Livrabile & Documente Actualizate", ""])
    for label, st_txt in doc_status.items():
        lines.append(f"- **{label}**: `{st_txt}`")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def _run_step_safe(label: str, fn: Callable[[], int], status_map: Dict[str, str]) -> bool:
    try:
        fn()
        status_map[label] = "OK"
        return True
    except Exception as exc:
        status_map[label] = f"FALLBACK_CACHE ({type(exc).__name__}: {str(exc)[:120]})"
        return False


def _last_valid_str(df: pd.DataFrame, col: str) -> str:
    if col not in df.columns:
        return "N/A"
    s = df[col].dropna()
    return str(s.index[-1]) if not s.empty else "N/A"


def run_monthly_refresh(
    config_dir: Path = GEMINI_ROOT / "config",
    data_dir: Path = GEMINI_ROOT / "data",
    reports_dir: Path = GEMINI_ROOT / "reports",
    as_of: str | None = None,
    skip_online: bool = False,
    recompute_backtest: bool = True,
    skip_docs: bool = False,
    horizon: int = 24,
) -> int:
    """Executa fluxul lunar complet: ingestie -> recalibrare -> 3 scenarii -> PDF & PPTX -> arhiva."""
    t0 = time.perf_counter()
    as_of_str = as_of or pd.Timestamp.today().strftime("%Y-%m-%d")
    source_status: Dict[str, str] = {}

    cmp_csv_path = reports_dir / "phase6_scenario_comparison_24m.csv"
    prev_cmp_df = pd.read_csv(cmp_csv_path) if cmp_csv_path.exists() else None

    # A. Ingestie multi-sursa cu toleranta la erori de retea
    _run_step_safe("OneDrive (Date Macro CSV/XLSX)", lambda: cmd_ingest_local(config_dir, data_dir), source_status)

    if not skip_online:
        _run_step_safe(
            "Google Drive (Date Inflatie/EEX)",
            lambda: cmd_sync_gdrive_manual(config_dir, data_dir),
            source_status,
        )
        _run_step_safe(
            "Eurostat (IAPC & DG ECFIN)",
            lambda: cmd_ingest_eurostat(config_dir, data_dir),
            source_status,
        )
        ok_mp = _run_step_safe(
            "Master Panel (online BNR/ECB/INS)",
            lambda: cmd_build_master_panel(data_dir, offline=False),
            source_status,
        )
        if not ok_mp:
            cmd_build_master_panel(data_dir, offline=True)
            source_status["Master Panel (fallback offline)"] = "OK"
    else:
        source_status["Google Drive (Date Inflatie/EEX)"] = "SKIPPED (--skip-online)"
        source_status["Eurostat (IAPC & DG ECFIN)"] = "SKIPPED (--skip-online)"
        cmd_build_master_panel(data_dir, offline=True)
        source_status["Master Panel (offline)"] = "OK"

    # B. Recalibrare Faza 5 OOS (cand recompute_backtest=True)
    if recompute_backtest:
        cmd_run_phase5_ensemble(config_dir, data_dir, reports_dir)
        source_status["Recalibrare OOS Faza 5 + MinT"] = "OK"
    else:
        source_status["Recalibrare OOS Faza 5 + MinT"] = "SKIPPED (--no-recompute-backtest)"

    # C. Rularea celor 3 scenarii + comparatie
    for sc in DEFAULT_SCENARIOS:
        cmd_run_monthly(
            config_dir,
            data_dir,
            reports_dir,
            as_of=as_of_str,
            scenario=sc,
            horizon=horizon,
            recompute_backtest=False,
        )
    cmd_compare_scenarios(
        config_dir,
        data_dir,
        reports_dir,
        as_of=as_of_str,
        scenarios=DEFAULT_SCENARIOS,
        horizon=horizon,
    )

    panel = _read_processed(data_dir / "processed" / "master_panel_monthly")
    ipc_valid = panel["IPC_TOTAL_INDEX"].dropna()
    eval_end_str = str(ipc_valid.index[-1] - 1) if len(ipc_valid) >= 2 else "N/A"

    elapsed_s = time.perf_counter() - t0
    metadata: Dict[str, object] = {
        "as_of": as_of_str,
        "run_timestamp": datetime.now().isoformat(timespec="seconds"),
        "last_ipc_period": _last_valid_str(panel, "IPC_TOTAL_INDEX"),
        "last_core2_period": _last_valid_str(panel, "CORE2_AJUSTAT_INDEX"),
        "last_hicp_period": _last_valid_str(panel, "RO_HICP_INDEX"),
        "last_wage_period": _last_valid_str(panel, "RO_NET_WAGE"),
        "last_eurron_period": _last_valid_str(panel, "EURRON"),
        "last_cfa_period": _last_valid_str(panel, "CFA_INFLATION_12M"),
        "eval_end": eval_end_str,
        "source_status": source_status,
        "elapsed_s": round(elapsed_s, 2),
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    meta_path = reports_dir / "monthly_refresh_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # D. Regenerare figuri academice, Research Paper PDF & PPTX
    doc_status: Dict[str, str] = {
        "Excel Operational Baseline": str(reports_dir / "Inflatie_Romania_Raport_Operational_baseline.xlsx"),
        "Raport Comparativ Scenarii": str(reports_dir / "Raport_Comparativ_Scenarii.md"),
    }
    if not skip_docs:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        scripts_dir = GEMINI_ROOT / "scripts"
        for s_name in (
            "build_paper_figures.py",
            "build_research_paper.py",
            "build_presentation.py",
            "build_website.py",
        ):
            s_path = scripts_dir / s_name
            if s_path.exists():
                subprocess.run([sys.executable, str(s_path)], check=True, env=env)
        doc_status["Research Paper PDF"] = str(reports_dir / "Research_Paper_Inflatie_Romania_12_24M.pdf")
        doc_status["Prezentare PowerPoint"] = str(reports_dir / "Prezentare_Model_Inflatie_Romania.pptx")
        doc_status["Website Static (docs/index.html)"] = str(GEMINI_ROOT / "docs" / "index.html")
    else:
        doc_status["Research Paper PDF"] = "SKIPPED (--skip-docs)"
        doc_status["Prezentare PowerPoint"] = "SKIPPED (--skip-docs)"
        doc_status["Website Static (docs/index.html)"] = "SKIPPED (--skip-docs)"

    # E. Arhiva datata + sumar Markdown
    curr_cmp_df = pd.read_csv(cmp_csv_path) if cmp_csv_path.exists() else pd.DataFrame()
    revisions_df = compute_scenario_revisions(prev_cmp_df, curr_cmp_df)

    archive_dir = reports_dir / "history" / as_of_str[:7]
    archive_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "phase6_scenario_comparison_24m.csv",
        "phase6_fan_chart_24m.csv",
        "Raport_Comparativ_Scenarii.md",
        "monthly_refresh_metadata.json",
    ):
        src_f = reports_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, archive_dir / fname)

    total_elapsed = time.perf_counter() - t0
    summary_path = reports_dir / "monthly_refresh_summary.md"
    write_monthly_refresh_summary(
        out_path=summary_path,
        as_of=as_of_str,
        metadata=metadata,
        source_status=source_status,
        comp_df=curr_cmp_df,
        revisions_df=revisions_df,
        doc_status=doc_status,
        archive_dir=archive_dir,
        elapsed_s=total_elapsed,
    )
    print(f"Monthly refresh finalizat in {total_elapsed:.1f}s | Sumar={summary_path} | Arhiva={archive_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inflation_ro.monthly_refresh",
        description="Actualizare lunara completa",
    )
    parser.add_argument("--config-dir", type=Path, default=GEMINI_ROOT / "config")
    parser.add_argument("--data-dir", type=Path, default=GEMINI_ROOT / "data")
    parser.add_argument("--reports-dir", type=Path, default=GEMINI_ROOT / "reports")
    parser.add_argument("--as-of", type=str, default=None, help="Data referinta YYYY-MM-DD (implicit azi)")
    parser.add_argument("--skip-online", action="store_true", help="Sare sincronizarea online Drive/Eurostat/ECB")
    parser.add_argument(
        "--no-recompute-backtest", action="store_true", help="Nu recalculeaza backtest-ul OOS Faza 5"
    )
    parser.add_argument("--skip-docs", action="store_true", help="Nu regenereaza Research Paper PDF si PPTX")
    parser.add_argument("--horizon", type=int, default=24)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_monthly_refresh(
        config_dir=args.config_dir,
        data_dir=args.data_dir,
        reports_dir=args.reports_dir,
        as_of=args.as_of,
        skip_online=args.skip_online,
        recompute_backtest=not args.no_recompute_backtest,
        skip_docs=args.skip_docs,
        horizon=args.horizon,
    )


if __name__ == "__main__":
    raise SystemExit(main())
