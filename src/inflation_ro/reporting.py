"""Export rapoarte institutionale (Excel multi-sheet si buletin executiv Markdown)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def select_key_forecast_dates(periods: Sequence[str], include_penultimate: bool = False) -> List[str]:
    """Selecteaza dinamic datele reper (-06, -12 si ultima perioada) din orizontul prognozat."""
    ordered = sorted({str(p) for p in periods})
    if not ordered:
        return []
    picked = [p for p in ordered if p.endswith("-06") or p.endswith("-12")]
    if include_penultimate and len(ordered) >= 2 and ordered[-2] not in picked:
        picked.append(ordered[-2])
    if ordered[-1] not in picked:
        picked.append(ordered[-1])
    return sorted(set(picked))


def export_executive_excel(out_path: Path, tables: Dict[str, pd.DataFrame]) -> Path:
    """Genereaza un workbook Excel formatat institutional cu tabelele de prognoza si explicabilitate."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    # Eliminam foaia goala implicita dupa adaugarea foilor reale
    default_ws = wb.active

    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=10)
    num_fmt = "0.00"

    for sheet_name, df in tables.items():
        if df is None or df.empty:
            continue
        safe_title = sheet_name[:31]
        ws = wb.create_sheet(title=safe_title)
        cols = list(df.columns)
        ws.append(cols)

        for col_idx in range(1, len(cols) + 1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")

        for row_vals in df.itertuples(index=False, name=None):
            ws.append(list(row_vals))

        for r_idx in range(2, ws.max_row + 1):
            for c_idx in range(1, len(cols) + 1):
                c = ws.cell(row=r_idx, column=c_idx)
                if isinstance(c.value, float):
                    c.number_format = num_fmt

        for c_idx, col_name in enumerate(cols, start=1):
            row_lens = [
                len(str(ws.cell(row=r, column=c_idx).value or ""))
                for r in range(2, min(40, ws.max_row + 1))
            ]
            max_len = max([len(str(col_name))] + row_lens)
            ws.column_dimensions[get_column_letter(c_idx)].width = min(max(max_len + 3, 11), 36)

        ws.freeze_panes = "A2"

    if len(wb.sheetnames) > 1 and default_ws is not None:
        wb.remove(default_ws)
    wb.save(out_path)
    return out_path


def write_executive_markdown_report(
    out_path: Path,
    as_of: str,
    scenario: str,
    fan_df: pd.DataFrame,
    contrib_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    irf_df: pd.DataFrame,
    aci_summary_df: pd.DataFrame,
    chart_paths: Dict[str, Path],
    elapsed_s: float,
) -> Path:
    """Genereaza raportul narativ executiv lunar in format Markdown."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Raport Executiv Prognoza Inflatie Romania ({scenario.upper()})",
        "",
        f"- **Data de referinta (`as-of`)**: `{as_of}`",
        f"- **Scenariu exogen**: `{scenario}` (curbe forward ICE Brent, TTF, EEX, MATIF, CFA)",
        f"- **Timp executie pipeline**: `{elapsed_s:.1f}s`",
        "",
        "---",
        "",
        "## 1. Traiectorii Reconciliate MinT & Benzi Conformal ACI (YoY %)",
        "",
        "| Tinta | Model | Perioada | Central (%) | Banda 80% [lo; hi] | Banda 90% [lo; hi] |",
        "|---|---|---:|---:|---:|---:|",
    ]

    key_dates = select_key_forecast_dates(fan_df["period"].astype(str).tolist(), include_penultimate=True)
    sub_f = fan_df[fan_df["period"].astype(str).isin(key_dates)].copy()
    for _, r in sub_f.iterrows():
        lines.append(
            f"| `{r['target']}` | `{r['model']}` | {r['period']} | **{r['yoy']:.2f}%** | "
            f"[{r['lo80']:.2f}%; {r['hi80']:.2f}%] | [{r['lo90']:.2f}%; {r['hi90']:.2f}%] |"
        )

    lines.extend(["", "## 2. Calibrare Empirica Adaptive Conformal Inference (OOS 2018-2026)", ""])
    if not aci_summary_df.empty:
        sub_aci = aci_summary_df[
            aci_summary_df["horizon"].isin([1, 6, 12, 24]) & aci_summary_df["nominal_pct"].isin([80, 90])
        ]
        lines.append(
            "| Tinta | Orizont | Nominal (%) | Acoperire Empirica (%) | Eroare (pp) | Latime medie (pp) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|")
        for _, r in sub_aci.iterrows():
            lines.append(
                f"| `{r['target']}` | h={int(r['horizon'])} | {int(r['nominal_pct'])}% | "
                f"{r['empirical_cov_pct']:.1f}% | {r['cov_error_pp']:+.1f} | {r['avg_width_pp']:.2f} |"
            )

    lines.extend(
        ["", "## 3. Explicabilitate pe 3 Niveluri", "", "### Nivel 1: Decompozitie Contabila (pp la IPC YoY)", ""]
    )
    if not contrib_df.empty:
        c_piv = contrib_df.pivot_table(
            index="block_label", columns="period", values="contrib_yoy_pp", aggfunc="sum"
        )
        all_cols = sorted(str(c) for c in c_piv.columns)
        sel_cols = [c for c in all_cols if c.endswith("-12")]
        if all_cols and all_cols[-1] not in sel_cols:
            sel_cols.append(all_cols[-1])
        if sel_cols:
            lines.append("| Bloc BNR | " + " | ".join(sel_cols) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(sel_cols)) + "|")
            for blk, row in c_piv[sel_cols].iterrows():
                vals = " | ".join(f"{float(row[c]):+.2f} pp" for c in sel_cols)
                lines.append(f"| {blk} | {vals} |")

    lines.extend(["", "### Nivel 2: Grouped SHAP pe 7 Blocuri Economice (h=12M)", ""])
    if not shap_df.empty:
        s12 = shap_df[shap_df["horizon"] == 12].sort_values("shap_yoy_pp", ascending=False)
        lines.append("| Bloc Economic | Contributie SHAP YoY (pp) |")
        lines.append("|---|---:|")
        for _, r in s12.iterrows():
            lines.append(f"| {r['block']} | {r['shap_yoy_pp']:+.2f} pp |")

    lines.extend(["", "### Nivel 3: BVAR-SV Functii de Raspuns la Impuls (Impact Cumulat YoY)", ""])
    if not irf_df.empty:
        i_piv = irf_df[irf_df["horizon"].isin([6, 12, 24])].pivot(
            index="shock_label", columns="horizon", values="yoy_impact_pp"
        )
        lines.append("| Soc Economic | h=6M (pp) | h=12M (pp) | h=24M (pp) |")
        lines.append("|---|---:|---:|---:|")
        for sh_lbl, row in i_piv.iterrows():
            v6 = float(row.get(6, 0.0))
            v12 = float(row.get(12, 0.0))
            v24 = float(row.get(24, 0.0))
            lines.append(f"| {sh_lbl} | {v6:+.2f} | {v12:+.2f} | {v24:+.2f} |")

    lines.extend(["", "## 4. Grafice Generate", ""])
    for label, cpath in chart_paths.items():
        lines.append(f"- **{label}**: `{cpath}`")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path
