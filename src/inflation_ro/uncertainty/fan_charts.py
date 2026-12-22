"""Generare grafica Fan Charts (BNR/BoE style), contributii componente, Grouped SHAP si IRF."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_fan_chart(
    hist_yoy: pd.Series,
    fan_df: pd.DataFrame,
    title: str,
    out_path: Path,
    bnr_target: float = 2.5,
    tolerance: float = 1.0,
    hist_tail_months: int = 36,
) -> Path:
    """Deseneaza si salveaza un Fan Chart institutional cu benzile 50%, 80%, 90% si tinta BNR."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=160)

    hist_clean = hist_yoy.dropna().iloc[-hist_tail_months:]
    fut_periods = pd.PeriodIndex(fan_df["period"], freq="M")

    # Conectam ultimul punct istoric cu prima luna prognozata pentru continuitate vizuala
    x_hist = np.arange(len(hist_clean))
    x_fut = np.arange(len(hist_clean), len(hist_clean) + len(fut_periods))

    ax.axhspan(
        bnr_target - tolerance,
        bnr_target + tolerance,
        color="#e6f4ea",
        alpha=0.65,
        label="Interval tinta BNR (1.5%-3.5%)",
    )
    ax.axhline(bnr_target, color="#137333", linestyle="--", linewidth=1.2, label=f"Tinta BNR ({bnr_target:.1f}%)")

    # Istoric realizat
    ax.plot(
        x_hist,
        hist_clean.to_numpy(dtype=float),
        color="#202124",
        linewidth=2.2,
        label="Realizat (INS/Eurostat)",
    )

    # Benzi fan chart 90% -> 80% -> 50%
    if {"lo90", "hi90"}.issubset(fan_df.columns):
        ax.fill_between(x_fut, fan_df["lo90"], fan_df["hi90"], color="#1a73e8", alpha=0.14, label="Banda ACI 90%")
    if {"lo80", "hi80"}.issubset(fan_df.columns):
        ax.fill_between(x_fut, fan_df["lo80"], fan_df["hi80"], color="#1a73e8", alpha=0.22, label="Banda ACI 80%")
    if {"lo50", "hi50"}.issubset(fan_df.columns):
        ax.fill_between(x_fut, fan_df["lo50"], fan_df["hi50"], color="#1a73e8", alpha=0.35, label="Banda ACI 50%")

    # Linie centrala prognozata conectata la ultimul punct istoric
    x_conn = np.concatenate([[x_hist[-1]], x_fut])
    y_conn = np.concatenate([[float(hist_clean.iloc[-1])], fan_df["yoy"].to_numpy(dtype=float)])
    ax.plot(x_conn, y_conn, color="#0d47a1", linewidth=2.4, label="Prognoza centrala")
    ax.axvline(x_hist[-1] + 0.5, color="#5f6368", linestyle=":", linewidth=1.1)

    all_labels = [str(p) for p in hist_clean.index] + [str(p) for p in fut_periods]
    tick_pos = np.arange(0, len(all_labels), max(1, len(all_labels) // 10))
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([all_labels[i] for i in tick_pos], rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Rata anuala (%)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_component_contributions(contrib_df: pd.DataFrame, out_path: Path) -> Path:
    """Genereaza grafic cu bare stivuite pentru contributiile anuale (pp) la IPC Total."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    piv = contrib_df.pivot_table(
        index="period", columns="block_label", values="contrib_yoy_pp", aggfunc="sum"
    ).fillna(0.0)
    piv = piv.reindex(sorted(piv.index))

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=160)
    x = np.arange(len(piv))
    pos_bottom = np.zeros(len(piv), dtype=float)
    neg_bottom = np.zeros(len(piv), dtype=float)
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#8c564b"]

    for idx_c, col in enumerate(piv.columns):
        vals = piv[col].to_numpy(dtype=float)
        pos_v = np.maximum(vals, 0.0)
        neg_v = np.minimum(vals, 0.0)
        color = palette[idx_c % len(palette)]
        ax.bar(x, pos_v, bottom=pos_bottom, color=color, width=0.72, label=col, alpha=0.88)
        if np.any(neg_v < 0):
            ax.bar(x, neg_v, bottom=neg_bottom, color=color, width=0.72, alpha=0.88)
        pos_bottom += pos_v
        neg_bottom += neg_v

    total_yoy = contrib_df.groupby("period")["ipc_yoy_total"].first().reindex(piv.index).to_numpy(dtype=float)
    ax.plot(x, total_yoy, color="#111111", marker="o", markersize=3.5, linewidth=2.0, label="IPC Total YoY (%)")

    tick_pos = np.arange(0, len(piv), max(1, len(piv) // 8))
    ax.set_xticks(tick_pos)
    ax.set_xticklabels([piv.index[i] for i in tick_pos], rotation=30, ha="right", fontsize=8.5)
    ax.set_ylabel("Contributie la IPC YoY (pp)", fontsize=10)
    ax.set_title("Decompozitia Contabila a Inflatiei IPC Prognozate (24M)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_grouped_shap(shap_df: pd.DataFrame, out_path: Path, horizon: int = 12) -> Path:
    """Genereaza grafic diverging bar pentru cele 7 blocuri economice SHAP la orizontul selectat."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub = shap_df[shap_df["horizon"] == horizon].sort_values("shap_yoy_pp")
    if sub.empty:
        sub = shap_df.sort_values("shap_yoy_pp")

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=160)
    colors = ["#c5221f" if v >= 0 else "#1a73e8" for v in sub["shap_yoy_pp"]]
    ax.barh(sub["block"], sub["shap_yoy_pp"], color=colors, height=0.62, alpha=0.88)
    ax.axvline(0.0, color="#202124", linewidth=1.0)
    ax.set_xlabel("Contributie SHAP vs. media istorica (pp anualizat)", fontsize=9.5)
    ax.set_title(f"Grouped SHAP pe 7 Blocuri Economice (Orizont h={horizon}M)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_bvar_irf(irf_df: pd.DataFrame, out_path: Path) -> Path:
    """Deseneaza functiile de raspuns la impuls (impact cumulat YoY in pp) din BVAR-SV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shocks = list(irf_df["shock_label"].unique())
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=160)
    palette = ["#d93025", "#1a73e8", "#e37400", "#1e8e3e"]
    for idx_s, sh in enumerate(shocks):
        sub = irf_df[irf_df["shock_label"] == sh].sort_values("horizon")
        ax.plot(
            sub["horizon"],
            sub["yoy_impact_pp"],
            marker="o",
            markersize=3.2,
            linewidth=2.1,
            color=palette[idx_s % len(palette)],
            label=sh,
        )
    ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Orizont (luni de la soc)", fontsize=10)
    ax.set_ylabel("Impact cumulat pe IPC YoY (pp)", fontsize=10)
    ax.set_title("Functii de Raspuns la Impuls (BVAR-SV Cholesky IRF)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", fontsize=8.8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_scenario_comparison(
    panel: pd.DataFrame,
    comp_df: pd.DataFrame,
    out_path: Path,
    bnr_target: float = 2.5,
    tolerance: float = 1.0,
    hist_tail_months: int = 24,
) -> Path:
    """Genereaza grafic comparativ side-by-side (IPC Total vs. CORE2 Ajustat) pe scenarii."""
    from inflation_ro.preprocessing.target_transforms import index_to_yoy

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=160, sharey=False)

    styles = {
        "baseline": {"color": "#0d47a1", "linestyle": "-", "linewidth": 2.4, "label": "Baseline"},
        "adverse_energy": {"color": "#c5221f", "linestyle": "--", "linewidth": 2.1, "label": "Adverse Energy"},
        "disinflation_fast": {
            "color": "#137333",
            "linestyle": "-.",
            "linewidth": 2.1,
            "label": "Disinflation Fast",
        },
    }
    fallback_colors = ["#6a1b9a", "#ef6c00", "#00838f"]

    panels_spec = [
        ("IPC_TOTAL_INDEX", "IPC Total YoY (%)"),
        ("CORE2_AJUSTAT_INDEX", "CORE2 Ajustat YoY (%)"),
    ]
    for ax, (t_col, panel_title) in zip(axes, panels_spec):
        ax.axhspan(
            bnr_target - tolerance,
            bnr_target + tolerance,
            color="#e6f4ea",
            alpha=0.6,
            label="Interval tinta BNR (1.5%-3.5%)",
        )
        ax.axhline(bnr_target, color="#137333", linestyle=":", linewidth=1.1)

        if t_col in panel.columns:
            hist_yoy = index_to_yoy(panel[t_col].dropna().astype(float)).dropna().iloc[-hist_tail_months:]
        else:
            hist_yoy = pd.Series(dtype=float)

        sub_t = comp_df[comp_df["target"] == t_col].copy()
        if sub_t.empty or hist_yoy.empty:
            ax.set_title(panel_title)
            continue

        scen_order = list(dict.fromkeys(sub_t["scenario"].tolist()))
        fut_periods = sorted(sub_t["period"].unique())
        x_hist = np.arange(len(hist_yoy))
        x_fut = np.arange(len(hist_yoy), len(hist_yoy) + len(fut_periods))

        ax.plot(
            x_hist,
            hist_yoy.to_numpy(dtype=float),
            color="#202124",
            linewidth=2.2,
            label="Realizat",
        )

        scen_paths = []
        for idx_s, sc in enumerate(scen_order):
            s_sub = sub_t[sub_t["scenario"] == sc].set_index("period").reindex(fut_periods)
            y_vals = s_sub["yoy"].to_numpy(dtype=float)
            scen_paths.append(y_vals)
            st = styles.get(
                sc,
                {
                    "color": fallback_colors[idx_s % len(fallback_colors)],
                    "linestyle": "--",
                    "linewidth": 1.9,
                    "label": sc,
                },
            )
            x_conn = np.concatenate([[x_hist[-1]], x_fut])
            y_conn = np.concatenate([[float(hist_yoy.iloc[-1])], y_vals])
            ax.plot(
                x_conn,
                y_conn,
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                label=st["label"],
            )

        if len(scen_paths) >= 2:
            mat = np.vstack(scen_paths)
            ax.fill_between(x_fut, np.nanmin(mat, axis=0), np.nanmax(mat, axis=0), color="#9aa0a6", alpha=0.16)

        ax.axvline(x_hist[-1] + 0.5, color="#5f6368", linestyle=":", linewidth=1.0)
        all_labels = [str(p) for p in hist_yoy.index] + [str(p) for p in fut_periods]
        tick_pos = np.arange(0, len(all_labels), max(1, len(all_labels) // 8))
        ax.set_xticks(tick_pos)
        ax.set_xticklabels([all_labels[i] for i in tick_pos], rotation=30, ha="right", fontsize=8.0)
        ax.set_title(panel_title, fontsize=11.5, fontweight="bold")
        ax.set_ylabel("Rata anuala (%)", fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle("Comparatie Scenarii Macroeconomice — Prognoza 24L", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
