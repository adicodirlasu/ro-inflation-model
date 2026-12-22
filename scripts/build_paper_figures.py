"""Genereaza figurile dedicate pentru research paper si prezentarea executiva."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

GEMINI_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = GEMINI_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"


def build_architecture_diagram(out_path: Path) -> Path:
    """Genereaza diagrama institutionala pe 4 straturi a arhitecturii sistemului."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.2, 7.6), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    navy = "#1B365D"
    blue = "#1A73E8"
    emerald = "#137333"
    amber = "#B06000"
    purple = "#6A1B9A"
    slate = "#334155"

    # Titlu diagrama
    ax.text(
        50,
        96.5,
        "Arhitectura Modulara de Prognoza a Inflatiei in Romania (1-24 Luni)",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color=navy,
    )
    ax.text(
        50,
        93.0,
        "Anti-Leakage Pseudo-Real-Time  |  Econometrie + ML Constrans  |  MinT-Shrink + Conformal ACI",
        ha="center",
        va="center",
        fontsize=9.5,
        color=slate,
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_c: str):
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=title_c
        )
        ax.text(
            x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=7.9, color="#1E293B", linespacing=1.35
        )

    def draw_arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#475569"):
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.6",
            linewidth=1.4,
            color=color,
            shrinkA=2,
            shrinkB=2,
        )
        ax.add_patch(arr)

    # Stratul 1: Date & Preprocesare
    draw_box(
        3.0,
        74.0,
        29.5,
        15.0,
        "1A. Ingestie Multi-Sursa (240 x 114)",
        (
            "INS TEMPO (IPC, salarii, IPI, somaj)\n"
            "BNR (CORE2, curs, ROBOR, sentiment)\n"
            "Eurostat (IAPC, DG ECFIN) & Google Drive\n"
            "Curbe Forward: ICE Brent, TTF, EEX, MATIF, CFA"
        ),
        "#EFF6FF",
        navy,
        navy,
    )
    draw_box(
        35.5,
        74.0,
        29.0,
        15.0,
        "1B. Aliniere Ragged-Edge",
        (
            "Calendar real de publicare (lag-uri D/M/Q)\n"
            "Masca stricta la data simulata (as-of)\n"
            "Fara imputare future-looking in ferestre\n"
            "One-sided HP gap & PCA sondaje in-window"
        ),
        "#EFF6FF",
        navy,
        navy,
    )
    draw_box(
        67.5,
        74.0,
        29.5,
        15.0,
        "1C. Curatare Fiscala & Transformari",
        (
            "Calendar TVA / accize / energie (2010-2026)\n"
            "MoM la taxe constante (eliminare runda I)\n"
            "Sezonalitate cauzala + Paste ortodox mobil\n"
            "Reconstructie exacta MoM -> IPC -> YoY / A12"
        ),
        "#EFF6FF",
        navy,
        navy,
    )

    draw_arrow(32.8, 81.5, 35.2, 81.5, navy)
    draw_arrow(64.8, 81.5, 67.2, 81.5, navy)

    # Stratul 2: 3 Coloane de Modelare
    draw_box(
        3.0,
        46.5,
        29.5,
        21.5,
        "2A. 8 Componente BNR (Bottom-Up)",
        (
            "CORE2: Alimente proc. (ARDL-ECM), Nealimentare\n"
            "(NKPC), Servicii (ServicesWageNKPC)\n"
            "Exogene: LFO (sezonier+MATIF), Combustibili\n"
            "(NARDL Brent+crack), Energie (TTF/EEX ex-plafon),\n"
            "Administrate (trend+paliere), Tutun & Alcool\n"
            "Bridge IPC <-> IAPC armonizat"
        ),
        "#F0FDF4",
        emerald,
        emerald,
    )
    draw_box(
        35.5,
        46.5,
        29.0,
        21.5,
        "2B. Suita Econometrica & Bayesiana",
        (
            "Benchmarks: AO 12M, AR(p), SARIMAX, UCSV\n"
            "HybridNKPC deschis (ERPT convex > 4% YoY)\n"
            "ARDL-ECM & NARDL asimetric (rockets/feathers)\n"
            "Large BVAR-SV cu Minnesota/GLP prior,\n"
            "Lenza-Primiceri & Waggoner-Zha conditionat\n"
            "RA-DFM (Kalman) & U-MIDAS mixt-frecventa"
        ),
        "#F0F9FF",
        blue,
        blue,
    )
    draw_box(
        67.5,
        46.5,
        29.5,
        21.5,
        "2C. Machine Learning Constrans & Hibrizi",
        (
            "Predictie directa cumulata (h=1,3,6,12,18,24)\n"
            "Adaptive LASSO, Elastic Net & Ridge regularizat\n"
            "LightGBM nativ Huber + constrangeri monotonie (+1)\n"
            "Random Forest (Medeiros) & Macro-RF (pante beta_t)\n"
            "Residual Boosting (Ancora BVAR/NKPC + LGBM)\n"
            "Distributii: QRF & Quantile GBDT (non-crossing)"
        ),
        "#FAF5FF",
        purple,
        purple,
    )

    draw_arrow(50.0, 73.5, 17.8, 68.8, slate)
    draw_arrow(50.0, 73.5, 50.0, 68.8, slate)
    draw_arrow(50.0, 73.5, 82.2, 68.8, slate)

    # Stratul 3: Ensembling & Reconciliere
    draw_box(
        3.0,
        24.5,
        45.5,
        15.5,
        "3A. Ensembling Adaptiv pe Orizont",
        (
            "Horizon Blend: tranziție lină de la ML/nowcast (h=1-6) la ancore econometrice (h=12-24)\n"
            "Dynamic Model Averaging (DMA, alpha=0.95) pe erori recursive\n"
            "Convex Stacking (Granger-Ramanathan) & Optimal Prediction Pools (Log-Score)\n"
            "Validare statistica: DM-HLN (HAC lag h-1), GW, MZ, PT, MCS 90%, CRPS, PIT"
        ),
        "#FFFBEB",
        amber,
        amber,
    )
    draw_box(
        51.5,
        24.5,
        45.5,
        15.5,
        "3B. Reconciliere Ierarhica MinT-Shrink",
        (
            "Matrice S (10 noduri BNR / 13 noduri BNR+INS) cu ponderi variabile anual\n"
            "Covarianta erorilor OOS estimata prin contractie Schafer-Strimmer (W_h)\n"
            "Solutie analitica GLS cu trace minim: y_tilde = S (S' W^-1 S)^-1 S' W^-1 y_hat\n"
            "Audit coerenta pe 572 perechi origine-orizont: eroare max 3.05 pp -> 0.00e+00 pp"
        ),
        "#FEF2F2",
        "#B91C1C",
        "#B91C1C",
    )

    draw_arrow(17.8, 46.0, 25.0, 40.6, slate)
    draw_arrow(50.0, 46.0, 34.0, 40.6, slate)
    draw_arrow(82.2, 46.0, 38.0, 40.6, slate)
    draw_arrow(48.8, 32.2, 51.2, 32.2, "#B91C1C")
    draw_arrow(17.8, 46.0, 68.0, 40.6, emerald)

    # Stratul 4: Incertitudine, Explicabilitate & Raportare
    draw_box(
        3.0,
        3.5,
        29.5,
        15.0,
        "4A. Fan Charts Conformal ACI",
        (
            "EnbPI + Adaptive Conformal Inference\n"
            "Intervale distribution-free 50% / 80% / 90%\n"
            "Scalare cu volatilitatea real-time & non-crossing\n"
            "Acoperire calibrata pe OOS 2018-2026"
        ),
        "#F8FAFC",
        navy,
        navy,
    )
    draw_box(
        35.5,
        3.5,
        29.0,
        15.0,
        "4B. Explicabilitate pe 3 Niveluri",
        (
            "Nivel 1: Decompozitie contabila BNR (pp)\n"
            "Nivel 2: Grouped SHAP exact (2^7 = 128 coalitii)\n"
            "Nivel 3: BVAR-SV IRF (Brent, EURRON, ROBOR,\n"
            "salarii) & Historical Decomposition (err ~ 1e-16)"
        ),
        "#F8FAFC",
        navy,
        navy,
    )
    draw_box(
        67.5,
        3.5,
        29.5,
        15.0,
        "4C. Scenarii Stres & Productie T+0",
        (
            "Baseline vs. Adverse Energy vs. Disinflation Fast\n"
            "Pipeline CLI lunar automat in ~4.3 secunde\n"
            "Export Excel multi-sheet, grafice PNG, Markdown\n"
            "Suite 53/53 teste pytest & linter ruff curate"
        ),
        "#F8FAFC",
        navy,
        navy,
    )

    draw_arrow(74.0, 24.0, 17.8, 19.2, slate)
    draw_arrow(74.0, 24.0, 50.0, 19.2, slate)
    draw_arrow(74.0, 24.0, 82.2, 19.2, slate)

    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_oos_rmse_figure(out_path: Path) -> Path:
    """Genereaza figura cu RMSE OOS pe orizonturi si Theil's U pe regimuri economice."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    p5 = pd.read_csv(REPORTS_DIR / "phase5_ensemble_summary.csv")
    reg = pd.read_csv(REPORTS_DIR / "phase5_ensemble_by_regime.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)

    # Panou stanga: RMSE pe orizonturi IPC_TOTAL_INDEX
    models_spec = [
        ("AO_12M", "AO 12M (Benchmark)", "#64748B", "--", "s", 1.8),
        ("NKPC", "Hybrid NKPC", "#137333", "-", "^", 2.0),
        ("BVAR_SV_GLP", "BVAR-SV (GLP)", "#0284C7", "-", "v", 2.0),
        ("ML_LGBM_MONO", "LightGBM Monotonic", "#7C3AED", "-.", "d", 1.9),
        ("ML_RESID_BOOST", "Residual Boosting", "#D97706", "-.", "P", 2.0),
        ("ENS_HORIZON_BLEND", "Ensemble Horizon Blend", "#1B365D", "-", "o", 2.5),
        ("ENS_MINT_RECONCILED", "Ensemble MinT-Shrink", "#C5221F", "-", "X", 2.2),
    ]
    sub_ipc = p5[p5["target"] == "IPC_TOTAL_INDEX"].copy()
    horizons = sorted(sub_ipc["horizon"].unique())

    for m_key, m_lbl, col, ls, mk, lw in models_spec:
        s_m = sub_ipc[sub_ipc["model"] == m_key].set_index("horizon").reindex(horizons)
        ax1.plot(
            horizons,
            s_m["rmse_pp"].to_numpy(dtype=float),
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=5.2,
            linewidth=lw,
            label=m_lbl,
        )

    ax1.set_xticks(horizons)
    ax1.set_xticklabels([f"h={h}" for h in horizons], fontsize=9)
    ax1.set_xlabel("Orizont de prognoza (luni)", fontsize=9.5)
    ax1.set_ylabel("RMSE Out-of-Sample (pp)", fontsize=9.5)
    ax1.set_title(
        "A. Acuratete Punctuala OOS IPC Total (2018-2026)", fontsize=11, fontweight="bold", color="#1B365D"
    )
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panou dreapta: Theil's U la h=12 pe cele 3 regimuri
    reg_order = [
        "2018-2019 (Stabilitate)",
        "2020-2023 (COVID & Energie)",
        "2024-2026 (Consolidare & Liberalizare)",
    ]
    reg_short = ["2018-2019\nStabilitate", "2020-2023\nCOVID & Energie", "2024-2026\nConsolidare/Lib."]
    bar_models = [
        ("NKPC", "Hybrid NKPC", "#137333"),
        ("BVAR_SV_GLP", "BVAR-SV (GLP)", "#0284C7"),
        ("ML_RESID_BOOST", "Residual Boosting", "#D97706"),
        ("ENS_HORIZON_BLEND", "ENS Horizon Blend", "#1B365D"),
        ("ENS_MINT_RECONCILED", "ENS MinT-Shrink", "#C5221F"),
    ]

    sub_h12 = reg[(reg["target"] == "IPC_TOTAL_INDEX") & (reg["horizon"] == 12)]
    x_pos = np.arange(len(reg_order), dtype=float)
    width = 0.15
    offsets = np.linspace(-2 * width, 2 * width, len(bar_models))

    for off, (m_key, m_lbl, col) in zip(offsets, bar_models):
        vals = []
        for r_name in reg_order:
            row = sub_h12[(sub_h12["regime"] == r_name) & (sub_h12["model"] == m_key)]
            vals.append(float(row["theil_u_vs_ao"].iloc[0]) if not row.empty else np.nan)
        bars = ax2.bar(x_pos + off, vals, width=width, color=col, alpha=0.9, label=m_lbl)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax2.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 0.02,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    color="#1E293B",
                    rotation=90,
                )

    ax2.axhline(1.0, color="#0F172A", linestyle="--", linewidth=1.2, label="AO 12M = 1.00")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(reg_short, fontsize=8.8)
    ax2.set_ylim(0.0, 1.42)
    ax2.set_ylabel("Theil's U vs. AO 12M (< 1.0 = superior)", fontsize=9.5)
    ax2.set_title(
        "B. Performanta Relativa pe Regimuri Economice (h=12M)", fontsize=11, fontweight="bold", color="#1B365D"
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.5, frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> int:
    arch_p = build_architecture_diagram(CHARTS_DIR / "paper_architecture_diagram.png")
    oos_p = build_oos_rmse_figure(CHARTS_DIR / "paper_oos_rmse_horizons.png")
    print(f"Generated figures: {arch_p} ({arch_p.stat().st_size} B), {oos_p} ({oos_p.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
