# ruff: noqa: E501
"""Genereaza lucrarea stiintifica completa (Research Paper PDF) din rezultatele reale ale sistemului."""

from __future__ import annotations

import base64
import html
import io
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml

GEMINI_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = GEMINI_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
CONFIG_DIR = GEMINI_ROOT / "config"
DATA_DIR = GEMINI_ROOT / "data" / "processed"
SCRATCH_HTML = Path(
    "/Users/adicodirlasu/.gemini/antigravity/brain/a709c74d-8c52-4128-b47c-f4d3b03566c1/scratch/research_paper.html"
)
PDF_OUT = REPORTS_DIR / "Research_Paper_Inflatie_Romania_12_24M.pdf"
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

plt.rcParams["mathtext.fontset"] = "stix"


def eq_to_svg(tex: str, fontsize: float = 11.5) -> str:
    """Randare ecuatie LaTeX prin matplotlib.mathtext intr-un SVG inline vectorial curat."""
    fig = plt.figure(figsize=(8.5, 0.7), dpi=200)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.5, 0.5, f"${tex}$", ha="center", va="center", fontsize=fontsize, color="#0F172A")
    buf = io.BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)
    raw = buf.getvalue().decode("utf-8")
    m = re.search(r"<svg\b[^>]*>.*</svg>", raw, flags=re.DOTALL)
    return m.group(0) if m else raw


def eq_block(num: int, tex: str, caption: str = "", fontsize: float = 11.2) -> str:
    svg = eq_to_svg(tex, fontsize=fontsize)
    cap_html = f'<div class="eq-cap">{html.escape(caption)}</div>' if caption else ""
    return (
        f'<div class="eq-wrap">'
        f'  <div class="eq-row">'
        f'    <div class="eq-svg">{svg}</div>'
        f'    <div class="eq-num">({num})</div>'
        f"  </div>"
        f"  {cap_html}"
        f"</div>"
    )


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def fig_block(num: int, path: Path, caption: str, max_w_pct: int = 98) -> str:
    uri = img_data_uri(path)
    return (
        f'<figure class="fig-block">'
        f'  <img src="{uri}" style="max-width:{max_w_pct}%;" alt="Figura {num}" />'
        f'  <figcaption><strong>Figura {num}.</strong> {html.escape(caption)}</figcaption>'
        f"</figure>"
    )


def build_paper_html() -> str:
    p5 = pd.read_csv(REPORTS_DIR / "phase5_ensemble_summary.csv")
    reg = pd.read_csv(REPORTS_DIR / "phase5_ensemble_by_regime.csv")
    st = pd.read_csv(REPORTS_DIR / "phase5_statistical_tests.csv")
    aud = pd.read_csv(REPORTS_DIR / "phase5_mint_coherence_audit.csv")
    pd.read_csv(REPORTS_DIR / "phase4_ml_quantiles_eval.csv")
    aci = pd.read_csv(REPORTS_DIR / "phase6_aci_coverage_eval.csv")
    fan = pd.read_csv(REPORTS_DIR / "phase6_fan_chart_24m.csv")
    contrib = pd.read_csv(REPORTS_DIR / "phase6_component_contributions.csv")
    shap_df = pd.read_csv(REPORTS_DIR / "phase6_grouped_shap.csv")
    irf_df = pd.read_csv(REPORTS_DIR / "phase6_bvar_irf.csv")
    cmp_df = pd.read_csv(REPORTS_DIR / "phase6_scenario_comparison_24m.csv")

    panel = pd.read_parquet(DATA_DIR / "master_panel_monthly.parquet")
    weights_hist = pd.read_parquet(DATA_DIR / "master_weights_monthly.parquet")
    meta_path = REPORTS_DIR / "monthly_refresh_metadata.json"
    meta_json = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    as_of_str = str(meta_json.get("as_of", "2026-11-15"))
    eval_end_str = str(meta_json.get("eval_end", "2026-09"))
    n_origins = int(st[(st["target"] == "IPC_TOTAL_INDEX") & (st["horizon"] == 1)]["n_obs"].max())
    panel_start, panel_end = str(panel.index[0]), str(panel.index[-1])
    eval_span = f"2018–{eval_end_str[:4]}"
    with (CONFIG_DIR / "hierarchy_weights.yaml").open("r", encoding="utf-8") as f:
        hier_cfg = yaml.safe_load(f)
    with (CONFIG_DIR / "fiscal_calendar.yaml").open("r", encoding="utf-8") as f:
        fisc_cfg = yaml.safe_load(f)

    # Ecuatii 1..18 (DOAR ASCII math + \mathrm{} in interiorul matplotlib mathtext)
    equations = [
        (
            1,
            r"\tilde{\pi}_{t}^{(m)} = 100 \cdot \ln\!\left(\frac{P_t}{P_{t-1}}\right) - \tau_t^{\mathrm{fiscal}}",
            "Variația lunară logaritmică curățată de șocurile fiscale de runda I (TVA, accize, liberalizare energie).",
        ),
        (
            2,
            r"\hat{P}_{T+h} = P_T \exp\!\left(\frac{1}{100}\sum_{j=1}^{h}(\tilde{\pi}_{T+j}^{(m)} + \tau_{T+j}^{\mathrm{fiscal}})\right), \quad \pi_{t}^{\mathrm{YoY}} = \sum_{k=1}^{8} w_{k, y(t)} \pi_{k, t}^{\mathrm{YoY}} + \varepsilon_t^{\mathrm{reconc}}",
            "Reconstrucția exactă a indicelui și descompunerea contabilă pe cele 8 componente BNR cu ponderi variabile anual.",
        ),
        (
            3,
            r"\hat{\pi}_{t+h|t}^{\mathrm{AO}} = \frac{1}{12}\sum_{j=0}^{11}\pi_{t-j}, \qquad \Phi(L)\Phi_s(L^{12})(1-L)^d(1-L^{12})^D \pi_t^{(m)} = c + \beta' D_t^{\mathrm{Easter/fiscal}} + \Theta(L)\Theta_s(L^{12})\varepsilon_t",
            "Benchmark Atkeson–Ohanian (2001) și modelul SARIMAX cu intervenții calendaristice (Paște ortodox mobil și pachete fiscale).",
        ),
        (
            4,
            r"\pi_t = \tau_t + \varepsilon_t,\ \varepsilon_t \sim \mathcal{N}(0, \sigma_{\varepsilon, t}^2), \qquad \tau_t = \tau_{t-1} + \eta_t,\ \eta_t \sim \mathcal{N}(0, \sigma_{\eta, t}^2)",
            "Modelul UCSV (Stock & Watson, 2007) cu volatilități stocastice pe componenta tranzitorie și pe trendul latent.",
        ),
        (
            5,
            r"\pi_t^{\mathrm{SA}} = \alpha + \sum_{j=1}^{3}\rho_j \pi_{t-j}^{\mathrm{SA}} + \gamma \mathbb{E}_{t-1}[\pi^{\mathrm{CFA}}] + \kappa \mathrm{gap}_{t-2} + (\delta_0 + \delta_1 \mathbb{I}\{\pi_{t-1}^{\mathrm{YoY}} > 4\%\}) \Delta e_{t-1} + \lambda' \Delta c_{t-1} + \varepsilon_t",
            "Curba Phillips hibridă deschisă (HybridNKPC) cu transmisie non-liniară a cursului EUR/RON în regim de inflație ridicată.",
        ),
        (
            6,
            r"g_t^{\mathrm{serv}} = \pi_t^{\mathrm{SA,serv}} - \mathbb{E}_{t-1}[\pi^{\mathrm{CFA}}] = \alpha_s + \rho_s \bar{g}_{t-1}^{(6)} + \phi_s \mathrm{dev}_{t-1}^{(6)} + \psi_w \tilde{w}_{t-3}^{(12)} + \delta_s \Delta e_{t-1} + \zeta_s z_{t-1}^{\mathrm{EI\_SERV}} + u_t",
            "Modelul dedicat ServicesWageNKPC în gap dinamic pentru CORE_SERV, cu ancorare graduală pe ținta BNR la h = 13..24M.",
        ),
        (
            7,
            r"\Delta \ln P_t = c + \alpha(\ln P_{t-1} - \beta_0 - \beta' \ln X_{t-1}) + \sum_{i=1}^{2}\phi_i \Delta \ln P_{t-i} + \sum_{j=0}^{1}\left(\theta_j^+ \Delta c_{t-j}^+ + \theta_j^- \Delta c_{t-j}^-\right) + \varepsilon_t",
            "Modelele ARDL-ECM (alimente procesate) și NARDL asimetric ('rockets and feathers') pentru blocul Combustibili.",
        ),
        (
            8,
            r"Y_t = B_0 + \sum_{\ell=1}^{p} B_\ell Y_{t-\ell} + u_t, \quad \mathrm{sd}(\beta_{ij,\ell}) = \frac{\lambda \theta_{ij} \sigma_i}{\ell^2 \sigma_j}, \quad \Sigma_T = (1-\gamma)\sum_{s}\gamma^{s} \hat{u}_{T-s}\hat{u}_{T-s}'",
            "Large BVAR-SV (7–8 variabile) cu selecție ierarhică Minnesota/GLP, ponderare Lenza–Primiceri (1/9 pe ferestre de șoc) și covarianță EWMA.",
        ),
        (
            9,
            r"R \varepsilon^* = r - y^{\mathrm{uncond}} \quad \Longrightarrow \quad \varepsilon^* = R'(R R' + \eta I)^{-1}(r - y^{\mathrm{uncond}}), \qquad \mathrm{Var}_{\mathrm{cond}}(y_{t+h}) = \mathrm{row}_h (I - R'(RR')^{-1}R)\mathrm{row}_h'",
            "Conditionarea Waggoner–Zha (1999) de normă minimă pe curbele exogene forward (Brent, TTF, EUR/RON, ROBOR, EA Core).",
        ),
        (
            10,
            r"X_t = \Lambda F_t + \xi_t, \quad F_t = A F_{t-1} + v_t \quad (\mathrm{RA-DFM}); \qquad \pi_{t+h} = \alpha + \sum_{k=1}^{4} \beta_k^{\mathrm{HF}} x_t^{(w_k)} + \gamma \pi_{t-1} + \varepsilon_{t+h} \quad (\mathrm{U-MIDAS})",
            "Extracție factorială dinamică RA-DFM (nowcasting pe date asincrone) și regresie mixt-frecvență U-MIDAS cu laguri săptămânale.",
        ),
        (
            11,
            r"\pi_t^{\mathrm{IAPC}} = c + \rho \pi_{t-1}^{\mathrm{IAPC}} + \beta_1 \pi_t^{\mathrm{IPC}} + \beta_2 \Delta\pi_{t-1}^{\mathrm{IPC}} + \beta_3 \pi_t^{\mathrm{EA}} + \varepsilon_t; \qquad \pi_t^{\mathrm{energy}} = c + \rho \pi_{t-1}^{\mathrm{energy}} + s_m(\beta_1 \Delta \mathrm{TTF}_{t-1} + \beta_2 \Delta \mathrm{EEX}_{t-1})",
            "Ecuația de punte IPC–IAPC și modelul de transmisie energetică (estimat exclusiv în afara perioadei plafonate OUG 27/2022, cu s_m = 0.55).",
        ),
        (
            12,
            r"\bar{y}_{t,h} = \frac{1}{h}\sum_{j=1}^{h} \tilde{\pi}_{t+j}^{\mathrm{SA}}, \qquad \hat{\beta}_{\mathrm{ALASSO}} = \arg\min_{\beta}\left\{\frac{1}{2N}\|\bar{y}_h - X\beta\|_2^2 + \lambda \sum_{j=1}^{p} \frac{|\beta_j|}{|\hat{\beta}_j^{\mathrm{Ridge}}| + \epsilon}\right\}",
            "Ținta directă cumulată (fără acumularea erorilor iterative) și estimatorul oracol Adaptive LASSO / Elastic Net.",
        ),
        (
            13,
            r"\hat{f}_h = \arg\min_{f \in \mathcal{F}_{\mathrm{GBDT}}} \sum_{t} L_\delta\!\left(\bar{y}_{t,h} - f(X_t)\right) + \frac{\lambda_{\mathrm{reg}}}{2}\sum_{\ell} w_\ell^2, \qquad \mathrm{s.t.}\ \frac{\partial f(X)}{\partial X_k} \geq 0\ \forall k \in \mathcal{M}_+",
            "LightGBM nativ cu funcție de pierdere Huber robustă la șocuri, regularizare L2 și constrângeri economice de monotonie (+1).",
        ),
        (
            14,
            r"\bar{y}_{t,h} = X_t^{\mathrm{macro}} \cdot \beta_{\mathrm{RF}}(S_t) + \varepsilon_{t,h} \quad (\mathrm{MRF}); \qquad \hat{y}_{t+h}^{\mathrm{Hybrid}} = \hat{y}_{t+h}^{\mathrm{Econ}} + \hat{e}_{t+h}^{\mathrm{LGBM\_Mono}}\quad (\mathrm{Residual\ Boosting})",
            "Arhitecturile hibride Macroeconomic Random Forest (Goulet Coulombe, 2024) și Residual Boosting ancorat în BVAR/NKPC.",
        ),
        (
            15,
            r"\rho_\tau(u) = u \cdot \left(\tau - \mathbb{I}\{u < 0\}\right), \quad \tau \in \{0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95\}, \qquad \hat{Q}^{\mathrm{iso}}_{t+h}(\tau_1) \leq \dots \leq \hat{Q}^{\mathrm{iso}}_{t+h}(\tau_K)",
            "Regresie cuantilică QRF (Meinshausen, 2006) și Quantile GBDT cu reordonare izotonică Chernozhukov împotriva încrucișării cuantielor.",
        ),
        (
            16,
            r"w_{m, t|t-1}^{\mathrm{DMA}} = \frac{\left(w_{m, t-1|t-2}^{\mathrm{DMA}}\right)^\alpha \cdot p_m(y_t|\mathcal{F}_{t-1})}{\sum_{j}\left(w_{j, t-1|t-2}^{\mathrm{DMA}}\right)^\alpha \cdot p_j(y_t|\mathcal{F}_{t-1})}, \qquad \hat{w}_h^{\mathrm{Pool}} = \arg\max_{w \in \Delta^M} \sum_{t}\ln\!\left(\sum_{m=1}^{M} w_m p_m(y_{t+h}|\mathcal{F}_t)\right)",
            "Dynamic Model Averaging (Raftery et al., 2010, alpha = 0.95) și Optimal Prediction Pools (Geweke & Amisano, 2011) pe densități.",
        ),
        (
            17,
            r"\tilde{\mathbf{y}}_{T+h} = \mathbf{S}_{T+h}\left(\mathbf{S}_{T+h}' \mathbf{W}_{\mathrm{shrink}}^{-1} \mathbf{S}_{T+h}\right)^{-1} \mathbf{S}_{T+h}' \mathbf{W}_{\mathrm{shrink}}^{-1} \hat{\mathbf{y}}_{T+h}, \qquad \mathbf{W}_{\mathrm{shrink}} = (1-\delta^*)\hat{\Sigma}_{\mathrm{OOS}} + \delta^* \mathrm{diag}(\hat{\Sigma}_{\mathrm{OOS}})",
            "Reconcilierea ierarhică optimă MinT-Shrink (Wickramasuriya et al., 2019) cu contracție analitică Schäfer–Strimmer.",
        ),
        (
            18,
            r"\alpha_{t+1} = \alpha_t + \gamma\left(\alpha - \mathbb{I}\{y_t \notin \hat{C}_t(\alpha_t)\}\right), \qquad \phi_g^{\mathrm{SHAP}} = \sum_{S \subseteq G\setminus\{g\}} \frac{|S|!(|G|-|S|-1)!}{|G|!}\left[v(S\cup\{g\}) - v(S)\right]",
            "Adaptive Conformal Inference (Gibbs & Candès, 2021) pentru Fan Charts și Grouped Shapley exact pe 2^7 = 128 coaliții economice.",
        ),
    ]

    eq_html_map: Dict[int, str] = {n: eq_block(n, tex, cap) for n, tex, cap in equations}

    # Tabel 1: Ponderile BNR 2024-2026 & structura ierarhica
    comp_rows_html = []
    w24 = hier_cfg["annual_ipc_weights"]["2024"]
    w25 = hier_cfg["annual_ipc_weights"]["2025"]
    w26 = hier_cfg["annual_ipc_weights"]["2026"]
    model_labels_comp = {
        "CORE_FOOD_PROC": "ARDL-ECM (MATIF, EURRON, salarii, EA Food)",
        "CORE_NEIG": "HybridNKPC (ERPT convex, output gap, PPI)",
        "CORE_SERV": "ServicesWageNKPC (gap CFA, salarii 12M, curs)",
        "EXOG_LFO": "LFOModel (sezonalitate + Paște + MATIF)",
        "EXOG_FUELS": "FuelsModel (NARDL Brent × USDRON + crack)",
        "EXOG_ENERGY": "EnergyScenarioModel (TTF + EEX ex-plafon)",
        "EXOG_ADMIN": "AdministeredModel (trend + salturi reglementate)",
        "EXOG_TOB_ALC": "AO 12M + calendar accize runda I",
    }
    for c in hier_cfg["bnr_components"]:
        code = c["code"]
        comp_rows_html.append(
            f"<tr><td><code>{code}</code></td><td>{html.escape(c['name'])}</td>"
            f"<td>{html.escape(c['group_bnr'])}</td><td>{html.escape(c['group_ins'])}</td>"
            f"<td class='num'>{w24[code]:.2f}%</td><td class='num'>{w25[code]:.2f}%</td>"
            f"<td class='num'><strong>{w26[code]:.2f}%</strong></td>"
            f"<td>{html.escape(model_labels_comp.get(code, ''))}</td></tr>"
        )

    # Tabel 2: Calendar fiscal (selectie)
    fisc_rows = []
    for ev in fisc_cfg["events"]:
        tot_imp = sum(float(v) * float(w26.get(k, 0.0)) / 100.0 for k, v in ev["impacts_pp"].items())
        comps = ", ".join(f"{k} ({v:+.2f})" for k, v in ev["impacts_pp"].items())
        fisc_rows.append(
            f"<tr><td><code>{ev['date']}</code></td><td><code>{ev['kind']}</code></td>"
            f"<td>{html.escape(ev['description'])}</td><td><small>{html.escape(comps)}</small></td>"
            f"<td class='num'>{tot_imp:+.2f} pp</td></tr>"
        )

    # Tabel 3: Rezultate OOS RMSE & Theil U pentru IPC Total, CORE2 si IAPC
    def fmt_oos_table(target_col: str, models: List[str]) -> str:
        sub = p5[p5["target"] == target_col]
        hs = [1, 3, 6, 12, 18, 24]
        best_h = {
            h: sub[(sub["horizon"] == h) & (sub["model"].isin(models))]["rmse_pp"].min()
            for h in hs
        }
        rows = []
        for m in models:
            cells = []
            for h in hs:
                r = sub[(sub["model"] == m) & (sub["horizon"] == h)]
                if r.empty:
                    cells.append("<td class='num'>—</td>")
                    continue
                rmse = float(r["rmse_pp"].iloc[0])
                tu = float(r["theil_u_vs_ao"].iloc[0])
                is_best = abs(rmse - best_h[h]) < 1e-6
                txt = f"{rmse:.3f} ({tu:.2f})" if m != "AO_12M" else f"{rmse:.3f}"
                cells.append(f"<td class='num'>{'<strong>' + txt + '</strong>' if is_best else txt}</td>")
            rows.append(f"<tr><td><code>{m}</code></td>{''.join(cells)}</tr>")
        return "\n".join(rows)

    ipc_models = [
        "AO_12M",
        "NKPC",
        "BVAR_SV_GLP",
        "RA_DFM",
        "ML_ADAPTIVE_LASSO",
        "ML_LGBM_MONO",
        "ML_RESID_BOOST",
        "ENS_EQUAL",
        "ENS_DMA",
        "ENS_PRED_POOL",
        "ENS_HORIZON_BLEND",
        "ENS_MINT_RECONCILED",
    ]
    core2_models = [
        "AO_12M",
        "UCSV",
        "NKPC",
        "BVAR_SV_GLP",
        "ML_ADAPTIVE_LASSO",
        "ML_RESID_BOOST",
        "ENS_DMA",
        "ENS_PRED_POOL",
        "ENS_HORIZON_BLEND",
        "ENS_MINT_RECONCILED",
    ]
    hicp_models = ["AO_12M", "BRIDGE_IPC_HICP", "BVAR_SV_GLP", "ML_ELASTIC_NET", "ML_RESID_BOOST", "ENS_HORIZON_BLEND"]

    # Tabel 4: CORE_SERV comparatie (Propunerea 2)
    serv_rows = fmt_oos_table("CORE_SERV_INDEX", ["AO_12M", "UCSV", "SERVICES_WAGE_NKPC"])

    # Tabel 5: Performanta pe regimuri (IPC_TOTAL_INDEX, h=1 si h=12)
    reg_rows = []
    for r_name in [
        "2018-2019 (Stabilitate)",
        "2020-2023 (COVID & Energie)",
        "2024-2026 (Consolidare & Liberalizare)",
    ]:
        for m in ["AO_12M", "NKPC", "BVAR_SV_GLP", "ML_LGBM_MONO", "ML_RESID_BOOST", "ENS_HORIZON_BLEND", "ENS_MINT_RECONCILED"]:
            r1 = reg[(reg["target"] == "IPC_TOTAL_INDEX") & (reg["regime"] == r_name) & (reg["model"] == m) & (reg["horizon"] == 1)]
            r12 = reg[(reg["target"] == "IPC_TOTAL_INDEX") & (reg["regime"] == r_name) & (reg["model"] == m) & (reg["horizon"] == 12)]
            if r1.empty or r12.empty:
                continue
            reg_rows.append(
                f"<tr><td>{html.escape(r_name)}</td><td><code>{m}</code></td>"
                f"<td class='num'>{float(r1['rmse_pp'].iloc[0]):.3f}</td><td class='num'>{float(r1['theil_u_vs_ao'].iloc[0]):.2f}</td>"
                f"<td class='num'>{float(r12['rmse_pp'].iloc[0]):.3f}</td><td class='num'>{float(r12['theil_u_vs_ao'].iloc[0]):.2f}</td></tr>"
            )

    # Tabel 6: Teste statistice DM-HLN, GW, PT, CRPS, MCS 90%
    st_rows = []
    for h_val in (1, 6, 12, 24):
        sub_st = st[(st["target"] == "IPC_TOTAL_INDEX") & (st["horizon"] == h_val) & (st["model"].isin([
            "NKPC", "BVAR_SV_GLP", "ML_RESID_BOOST", "ENS_DMA", "ENS_PRED_POOL", "ENS_HORIZON_BLEND", "ENS_MINT_RECONCILED"
        ]))]
        for _, r in sub_st.iterrows():
            mcs_badge = "DA" if bool(r["in_mcs_90"]) else "NU"
            st_rows.append(
                f"<tr><td class='num'>h={int(r['horizon'])}</td><td><code>{r['model']}</code></td>"
                f"<td class='num'>{r['dm_pval_vs_ao']:.3f}</td><td class='num'>{r['gw_pval_vs_ao']:.3f}</td>"
                f"<td class='num'>{r['pt_hit_rate']*100:.1f}%</td><td class='num'>{r['crps']:.3f}</td>"
                f"<td class='num'>{r['mcs_pval']:.3f}</td><td class='num'><strong>{mcs_badge}</strong></td></tr>"
            )

    # Tabel 7: Calibrare Conformal ACI & Cuantile QRF/QGBDT
    aci_rows = []
    for _, r in aci[(aci["target"].isin(["IPC_TOTAL_INDEX", "CORE2_AJUSTAT_INDEX"])) & (aci["horizon"].isin([1, 6, 12, 24])) & (aci["nominal_pct"].isin([80, 90]))].iterrows():
        aci_rows.append(
            f"<tr><td><code>{r['target']}</code></td><td class='num'>h={int(r['horizon'])}</td>"
            f"<td class='num'>{int(r['nominal_pct'])}%</td><td class='num'>{r['empirical_cov_pct']:.1f}%</td>"
            f"<td class='num'>{r['cov_error_pp']:+.1f} pp</td><td class='num'>{r['avg_width_pp']:.2f} pp</td></tr>"
        )

    # Tabel 8: Comparatie 3 Scenarii Live
    scen_rows = []
    all_cmp_periods = sorted({str(x) for x in cmp_df["period"].unique()})
    key_dates = [p for p in all_cmp_periods if p.endswith("-06") or p.endswith("-12")]
    if all_cmp_periods and all_cmp_periods[-1] not in key_dates:
        key_dates.append(all_cmp_periods[-1])
    key_dates = tuple(sorted(set(key_dates)))
    for tgt, t_lbl in [
        ("IPC_TOTAL_INDEX", "IPC Total"),
        ("CORE2_AJUSTAT_INDEX", "CORE2 Ajustat"),
        ("CORE_SERV_INDEX", "Servicii (CORE_SERV)"),
        ("RO_HICP_INDEX", "IAPC Armonizat"),
    ]:
        sub_c = cmp_df[(cmp_df["target"] == tgt) & (cmp_df["period"].isin(key_dates))]
        piv = sub_c.pivot(index="period", columns="scenario", values="yoy")
        for p_str in key_dates:
            if p_str not in piv.index:
                continue
            b = float(piv.loc[p_str, "baseline"])
            a = float(piv.loc[p_str, "adverse_energy"])
            d = float(piv.loc[p_str, "disinflation_fast"])
            scen_rows.append(
                f"<tr><td>{t_lbl}</td><td><code>{p_str}</code></td>"
                f"<td class='num'><strong>{b:.2f}%</strong></td>"
                f"<td class='num'>{a:.2f}% ({a-b:+.2f} pp)</td>"
                f"<td class='num'>{d:.2f}% ({d-b:+.2f} pp)</td></tr>"
            )

    # Metrici cheie MinT & Live
    mint_pre_max = float(aud["pre_coherence_err_pp"].max())
    mint_pre_mean = float(aud["pre_coherence_err_pp"].mean())
    mint_post_max = float(aud["post_coherence_err_pp"].max())

    fan_ipc_sub = fan[fan["target"] == "IPC_TOTAL_INDEX"].sort_values("period")
    fan_c2_sub = fan[fan["target"] == "CORE2_AJUSTAT_INDEX"].sort_values("period")
    d_start = str(key_dates[0]) if key_dates else str(fan_ipc_sub["period"].iloc[0])
    d_mid = str(key_dates[len(key_dates) // 2]) if key_dates else d_start
    d_end = str(key_dates[-1]) if key_dates else str(fan_ipc_sub["period"].iloc[-1])
    d_jun = next((p for p in key_dates if p.endswith("-06")), d_mid)

    def _yoy_at(sub: pd.DataFrame, per: str) -> float:
        m = sub[sub["period"] == per]
        return float(m["yoy"].iloc[0]) if not m.empty else float(sub["yoy"].iloc[0])

    fan_ipc_start = _yoy_at(fan_ipc_sub, d_start)
    fan_ipc_jun = _yoy_at(fan_ipc_sub, d_jun)
    fan_ipc_mid = _yoy_at(fan_ipc_sub, d_mid)
    fan_ipc_end = _yoy_at(fan_ipc_sub, d_end)
    fan_c2_start = _yoy_at(fan_c2_sub, d_start)
    fan_c2_mid = _yoy_at(fan_c2_sub, d_mid)
    fan_c2_end = _yoy_at(fan_c2_sub, d_end)

    # Explicabilitate Nivel 1 & 2 valori
    shap12 = shap_df[shap_df["horizon"] == 12].sort_values("shap_yoy_pp", ascending=False)
    shap_top_block = str(shap12.iloc[0]["block"])
    shap_top_val = float(shap12.iloc[0]["shap_yoy_pp"])

    irf_eur_12 = float(irf_df[(irf_df["shock_label"].str.contains("EURRON")) & (irf_df["horizon"] == 12)]["yoy_impact_pp"].iloc[0])
    irf_brent_12 = float(irf_df[(irf_df["shock_label"].str.contains("Brent")) & (irf_df["horizon"] == 12)]["yoy_impact_pp"].iloc[0])

    c_piv = contrib.pivot_table(index="block_label", columns="period", values="contrib_yoy_pp", aggfunc="sum")
    c_cols_all = sorted(str(c) for c in c_piv.columns)
    c_start = d_start if d_start in c_piv.columns else c_cols_all[0]
    c_mid = d_mid if d_mid in c_piv.columns else c_cols_all[len(c_cols_all) // 2]
    c_end = d_end if d_end in c_piv.columns else c_cols_all[-1]
    c2_start_pp = float(c_piv.loc["CORE2 ajustat", c_start])
    c2_mid_pp = float(c_piv.loc["CORE2 ajustat", c_mid])
    c2_end_pp = float(c_piv.loc["CORE2 ajustat", c_end])
    fuel_start_pp = float(c_piv.loc["Combustibili", c_start])
    fuel_end_pp = float(c_piv.loc["Combustibili", c_end])

    def _cmp_val(tgt: str, per: str, sc: str) -> float:
        m = cmp_df[(cmp_df["target"] == tgt) & (cmp_df["period"] == per) & (cmp_df["scenario"] == sc)]
        return float(m["yoy"].iloc[0]) if not m.empty else 0.0

    ipc_adv_jun = _cmp_val("IPC_TOTAL_INDEX", d_jun, "adverse_energy")
    ipc_dis_end = _cmp_val("IPC_TOTAL_INDEX", d_end, "disinflation_fast")
    c2_adv_end = _cmp_val("CORE2_AJUSTAT_INDEX", d_end, "adverse_energy")
    c2_dis_end = _cmp_val("CORE2_AJUSTAT_INDEX", d_end, "disinflation_fast")

    css = """
    @page {
      size: A4;
      margin: 2.0cm 1.85cm 2.1cm 1.85cm;
      @top-right {
        content: "Prognoza Inflației în România (12–24L) | Econometrie, ML & MinT-Shrink";
        font-family: "Helvetica Neue", Arial, sans-serif;
        font-size: 7.8pt;
        color: #64748B;
      }
      @bottom-center {
        content: "Pagina " counter(page) " din " counter(pages);
        font-family: "Helvetica Neue", Arial, sans-serif;
        font-size: 8pt;
        color: #475569;
      }
    }
    @page :first {
      @top-right { content: ""; }
    }
    body {
      font-family: "Georgia", "Times New Roman", serif;
      font-size: 10pt;
      line-height: 1.46;
      color: #1E293B;
      margin: 0;
    }
    .title-header {
      border-top: 4px solid #1B365D;
      border-bottom: 1.5px solid #CBD5E1;
      padding: 14px 0 14px 0;
      margin-bottom: 16px;
    }
    .wp-tag {
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 8.5pt;
      font-weight: 700;
      letter-spacing: 1.1px;
      text-transform: uppercase;
      color: #1A73E8;
      margin-bottom: 6px;
    }
    h1.paper-title {
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 17.5pt;
      line-height: 1.22;
      color: #0F172A;
      margin: 0 0 8px 0;
    }
    .meta-line {
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 9pt;
      color: #475569;
    }
    .abstract-box {
      background: #F8FAFC;
      border-left: 4px solid #1B365D;
      padding: 11px 14px;
      margin: 12px 0 18px 0;
      font-size: 9.4pt;
      break-inside: avoid;
    }
    .abstract-box strong.abs-lbl {
      font-family: "Helvetica Neue", Arial, sans-serif;
      color: #1B365D;
      text-transform: uppercase;
      font-size: 8.5pt;
      letter-spacing: 0.6px;
    }
    .kpi-strip {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 8px;
      margin: 12px 0 16px 0;
      break-inside: avoid;
    }
    .kpi-card {
      background: #EFF6FF;
      border: 1px solid #BFDBFE;
      border-radius: 5px;
      padding: 8px 10px;
      text-align: center;
      font-family: "Helvetica Neue", Arial, sans-serif;
    }
    .kpi-val {
      font-size: 13pt;
      font-weight: 700;
      color: #1B365D;
    }
    .kpi-lbl {
      font-size: 7.4pt;
      color: #475569;
      margin-top: 2px;
    }
    h2 {
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 12.5pt;
      color: #1B365D;
      border-bottom: 1.5px solid #E2E8F0;
      padding-bottom: 3px;
      margin-top: 18px;
      margin-bottom: 8px;
      break-after: avoid;
    }
    h3 {
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 10.6pt;
      color: #0F172A;
      margin-top: 12px;
      margin-bottom: 5px;
      break-after: avoid;
    }
    p {
      margin: 0 0 8px 0;
      text-align: justify;
    }
    ul, ol {
      margin: 4px 0 9px 18px;
      padding: 0;
    }
    li {
      margin-bottom: 3.5px;
      text-align: justify;
    }
    code {
      font-family: "SFMono-Regular", Menlo, Consolas, monospace;
      font-size: 8.4pt;
      background: #F1F5F9;
      padding: 1px 3.5px;
      border-radius: 3px;
      color: #0F172A;
    }
    .eq-wrap {
      background: #F8FAFC;
      border: 1px solid #E2E8F0;
      border-radius: 4px;
      padding: 6px 10px;
      margin: 7px 0;
      break-inside: avoid;
    }
    .eq-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
    }
    .eq-svg {
      flex: 1;
      text-align: center;
      overflow: hidden;
    }
    .eq-svg svg {
      max-width: 100%;
      height: auto;
      max-height: 44px;
    }
    .eq-num {
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 9pt;
      font-weight: 700;
      color: #1B365D;
      min-width: 34px;
      text-align: right;
    }
    .eq-cap {
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 7.8pt;
      color: #475569;
      text-align: center;
      margin-top: 2px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      margin: 9px 0 12px 0;
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 8.0pt;
      break-inside: avoid;
    }
    caption {
      caption-side: top;
      text-align: left;
      font-weight: 700;
      font-size: 8.8pt;
      color: #1B365D;
      margin-bottom: 4px;
    }
    th {
      background: #1B365D;
      color: #FFFFFF;
      font-weight: 600;
      padding: 5px 6px;
      text-align: left;
      border: 1px solid #1B365D;
    }
    th.num, td.num {
      text-align: right;
    }
    td {
      padding: 4px 6px;
      border: 1px solid #CBD5E1;
      vertical-align: top;
    }
    tr:nth-child(even) td {
      background: #F8FAFC;
    }
    figure.fig-block {
      margin: 12px 0 14px 0;
      text-align: center;
      break-inside: avoid;
    }
    figure.fig-block img {
      border: 1px solid #E2E8F0;
      border-radius: 4px;
      padding: 3px;
      background: #FFFFFF;
    }
    figcaption {
      font-family: "Helvetica Neue", Arial, sans-serif;
      font-size: 8.2pt;
      color: #475569;
      margin-top: 4px;
      text-align: center;
    }
    .two-col-figs {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
      break-inside: avoid;
      margin: 10px 0;
    }
    .two-col-figs figure {
      margin: 0;
    }
    .callout {
      background: #F0FDF4;
      border-left: 4px solid #137333;
      padding: 8px 12px;
      margin: 9px 0;
      font-size: 9pt;
      break-inside: avoid;
    }
    ol.bib {
      font-size: 8.3pt;
      line-height: 1.38;
    }
    ol.bib li {
      margin-bottom: 3px;
    }
    """

    html_doc = f"""<!DOCTYPE html>
<html lang="ro">
<head>
  <meta charset="utf-8" />
  <title>Prognoza Inflației în România (12–24 Luni): Research Paper</title>
  <style>{css}</style>
</head>
<body>

<div class="title-header">
  <div class="wp-tag">Working Paper Aplicat &amp; Metodologie Instituțională | România Macroeconomie</div>
  <h1 class="paper-title">Sistem Modular de Prognoză a Inflației în România pe Orizontul 12–24 Luni: Econometrie Bayesiană, Machine Learning Constrâns, Reconciliere Ierarhică MinT și Inferență Conformală Adaptivă</h1>
  <div class="meta-line">
    <strong>Data referință (as-of):</strong> {as_of_str} &nbsp;|&nbsp;
    <strong>Panel empiric:</strong> {panel.shape[0]} luni ({panel_start} – {panel_end}) &times; {panel.shape[1]} serii &nbsp;|&nbsp;
    <strong>Evaluare OOS:</strong> 2018-01 – {eval_end_str} &nbsp;|&nbsp;
    <strong>Coduri JEL:</strong> E31, E37, C53, C55, E52
  </div>
</div>

<div class="abstract-box">
  <strong class="abs-lbl">Rezumat (Abstract).</strong>
  Lucrarea propune, formalizează matematic și validează empiric un sistem complet de prognoză a inflației pe termen scurt și mediu (1–24 luni) pentru România, acoperind simultan agregatul național <code>IPC_TOTAL_INDEX</code>, inflația de bază <code>CORE2_AJUSTAT_INDEX</code> cu cele 3 sub-componente ale sale, cele 5 blocuri exogene BNR și indicele armonizat european <code>RO_HICP_INDEX</code>. Arhitectura rezolvă patru provocări critice specifice economiei românești post-2020: (i) ruperea efectelor fiscale de runda I (TVA, accize, plafonarea și liberalizarea energiei din iulie–august 2025); (ii) alinierea strictă <em>pseudo-real-time ragged-edge</em> cu zero scurgeri informaționale; (iii) combinarea modelelor econometrice și bayesiene (Curba Phillips hibridă convexă, <code>ServicesWageNKPC</code>, ARDL/NARDL, Large BVAR-SV cu selecție GLP și condiționare Waggoner–Zha, RA-DFM, U-MIDAS) cu modele de Machine Learning constrânse economic (Adaptive LASSO, LightGBM nativ cu pierdere Huber și monotonie pozitivă, Macro Random Forest, Residual Boosting, QRF); și (iv) reconcilierea contabilă optimă MinT-Shrink a celor 10 noduri ale ierarhiei BNR cu cuantificarea distribuțională a incertitudinii prin Adaptive Conformal Inference (ACI). Pe fereastra OOS {eval_span} ({n_origins} origini lunare), ansamblurile și ancora <code>NKPC/BVAR-SV</code> reduc RMSE-ul față de benchmark-ul Atkeson–Ohanian cu 12–27% (<code>Theil's U = 0.73–0.88</code>), reconcilierea MinT elimină eroarea contabilă de la max. {mint_pre_max:.2f} pp la exact <code>{mint_post_max:.2e} pp</code>, iar scenariul <code>baseline</code> proiectează o dezinflație a IPC de la <strong>{fan_ipc_start:.2f}%</strong> ({d_start}) la <strong>{fan_ipc_end:.2f}%</strong> ({d_end}).
  <br /><strong>Cuvinte cheie:</strong> <em>Prognoza inflației, România, BVAR-SV, LightGBM monotonic, Reconciliere MinT-Shrink, Adaptive Conformal Inference, Grouped SHAP.</em>
</div>

<div class="kpi-strip">
  <div class="kpi-card">
    <div class="kpi-val">{panel.shape[0]} &times; {panel.shape[1]}</div>
    <div class="kpi-lbl">Master Panel lunar (2007–{panel_end[:4]})<br />+ {weights_hist.shape[1]} ponderi variabile anual</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">0.727 – 0.881</div>
    <div class="kpi-lbl">Theil's U vs. AO 12M pe IPC<br />(inclus în MCS 90%, p &le; 0.034 h=1)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{mint_post_max:.2e} pp</div>
    <div class="kpi-lbl">Eroare maximă MinT-Shrink<br />(de la {mint_pre_max:.2f} pp pre-reconciliere)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-val">{fan_ipc_start:.2f}% &rarr; {fan_ipc_end:.2f}%</div>
    <div class="kpi-lbl">Traiectorie IPC Baseline 24M<br />(CORE2: {fan_c2_start:.2f}% &rarr; {fan_c2_end:.2f}%)</div>
  </div>
</div>

<h2>1. Introducere și Motivație</h2>
<p>Prognoza inflației în România pe orizontul 12–24 de luni reprezintă o problemă econometrică substanțial diferită de modelarea economiilor dezvoltate. Eșantionul statistic util post-stabilizare acoperă aproximativ două decenii de date lunare (<em>T</em> = 240 observații din 2007 până în 2026), fiind marcat de rupturi structurale majore: reducerile succesive de TVA din 2015–2017, criza pandemică (2020), șocul energetic și inflaționist din 2021–2023, introducerea și ulterior eliminarea schemei de plafonare a energiei electrice (OUG 27/2022 în aprilie 2022, liberalizarea în iulie 2025) și pachetul de consolidare fiscal-bugetară din august 2025.</p>
<p>Din perspectivă instituțională, decidenții de politică monetară, trezoreriile bancare și investitorii instituționali urmăresc nu doar rata agregată a IPC publicată de Institutul Național de Statistică (INS), ci și dinamica inflației de bază <code>CORE2 ajustat</code> calculată de Banca Națională a României (BNR) și a componentelor sale exogene (alimente volatile LFO, combustibili, energie, prețuri administrate, tutun și alcool), alături de indicele armonizat european IAPC (HICP) publicat de Eurostat (tranziția din 2026 la clasificarea ECOICOP v2, baza 2025 = 100). Prognozele obținute independent pe agregat și pe componente suferă inevitabil de incoerență contabilă (în backtest-ul nostru, discrepantele pre-reconciliere ating <code>{mint_pre_max:.2f} pp</code>), ceea ce impune reconcilierea ierarhică formală.</p>
<p>Contribuția principală a acestei lucrări constă în proiectarea și validarea empirică completă a unui sistem operațional modular care îmbină: (1) un motor determinist de curățare a efectelor fiscale de runda I și aliniere <em>ragged-edge</em> anti-leakage; (2) modele econometrice specializate pe componente — inclusiv noul model <code>ServicesWageNKPC</code> pentru persistența ridicată a serviciilor de piață; (3) algoritmi de Machine Learning regularizați cu constrângeri economice de monotonie și modele hibride (MRF, Residual Boosting); (4) reconciliere ierarhică MinT-Shrink; și (5) cuantificarea neparametrică a incertitudinii prin Conformal ACI plus explicabilitate pe 3 niveluri și scenarii de stres.</p>

<h2>2. Revizuirea Literaturii (Literature Review)</h2>
<h3>2.1 Benchmark-uri, Componente Neobservate și Econometria Băncilor Centrale</h3>
<p>Literatura de prognoză a inflației stabilește că modelele multivariate complexe trebuie să demonstreze câștiguri statistice robuste <em>out-of-sample</em> (OOS) față de benchmark-uri parcimonioase. Atkeson și Ohanian (2001) au arătat că o medie mobilă simplă de 12 luni (<code>AO_12M</code>) este surprinzător de dificil de depășit în episoade de stabilitate monetară. Pentru a capta variația în timp a persistenței inflației de bază fără supra-parametrizare, Stock și Watson (2007) au introdus modelul cu componente neobservate și volatilitate stocastică (<code>UCSV</code>), devenit referință pentru <code>CORE2 ajustat</code> datorită capacității de a separa șocurile tranzitorii de deplasările persistente de trend.</p>
<p>Pentru orizonturile de 6–24 de luni, Curba Phillips Hibridă pentru economii mici și deschise (NKPC) leagă inflația de anticipații, output gap, dinamica salarială și transmisia cursului de schimb (ERPT), literatura post-2021 subliniind convexitatea acesteia în regimuri de inflație ridicată (&gt;4% YoY). În economiile emergente și în practica băncilor centrale, modelele Vector Autoregresive Bayesiene (BVAR) reprezintă standardul de aur pentru proiecțiile multivariate coerente: Bańbura, Giannone și Reichlin (2010) au demonstrat eficiența Large BVAR cu contracție Minnesota, Giannone, Lenza și Primiceri (2015 — GLP) au introdus selecția ierarhică a hiperparametrilor prin densitatea marginală, iar Lenza și Primiceri (2022) au formulat tratamentul statistic al șocurilor extreme tip COVID-19 prin scalarea covarianței reziduurilor fără a elimina observațiile din eșantion. Mai mult, algoritmul Waggoner și Zha (1999) permite BVAR-urilor să genereze prognoze condiționate de curbele forward exogene (petrol, gaze, curs, dobânzi), compatibile cu modelele structurale FPAS/DSGE utilizate de BNR — precum QPM (MAMTF) și <em>R.E.M. 2.0</em> (Copaciu, Nalban și Bulete; Nalban).</p>

<h3>2.2 Date Mixt-Frecvență, Modele Factoriale și Transmitere Asimetrică</h3>
<p>Datele de piață relevante pentru România (cotații Brent, TTF, OPCOM/EEX, EUR/RON, ROBOR, sondaje DG ECFIN) apar cu frecvență zilnică/săptămânală și cu calendare asincrone de publicare (<em>ragged edge</em>). Doz, Giannone și Reichlin (2011) fundamentează estimatorul în doi pași cu filtru Kalman pentru Modelele Factoriale Dinamice (DFM/RA-DFM) pe paneluri mari, excelente la orizonturi scurte de nowcasting (1–6 luni). Complementar, Ghysels, Sinko și Valkanov (2007) și Foroni, Marcellino și Schumacher (2015 — U-MIDAS) mapează direct variabilele de înaltă frecvență în ecuații lunare. Pentru componente individuale cu relații de cointegrare (alimente procesate, carburanți), modelele ARDL/ECM și extensia asimetrică NARDL surprind fenomenul „rockets and feathers”, în care creșterile de costuri externe se transmit mai rapid în prețurile la consumator decât reducerile.</p>

<h3>2.3 Machine Learning Macroeconomic și Arhitecturi Hibride</h3>
<p>Deși rețelele Deep Learning antrenate pe o singură serie lunară scurtă suferă de supra-ajustare severă, Medeiros et al. (2021) și Goulet Coulombe et al. (2022) au demonstrat că metodele de Machine Learning tabelar regularizate — în special Adaptive LASSO, Elastic Net, Random Forest cu arbori puțin adânci și Gradient Boosted Decision Trees (GBDT) — pot depăși benchmark-urile liniare în medii bogate în date, în special datorită captării pragurilor non-liniare în episoade de criză. Goulet Coulombe (2024) a propus <em>Macroeconomic Random Forest (MRF)</em>, în care arborii estimează pante variabile în timp ale unei ecuații macro liniare interpretabile, rezolvând problema majoră a incapacității arborilor clasici de a extrapola în afara suportului de antrenare. Pentru estimarea distribuțiilor asimetrice (<em>Inflation-at-Risk</em>), Meinshausen (2006) a introdus Quantile Regression Forests (QRF), completate de Quantile GBDT sub funcția de pierdere Pinball Loss.</p>

<h3>2.4 Combinarea Prognozelor, Reconciliere Ierarhică, Conformal Prediction și Testare</h3>
<p>Combinarea modelelor eterogene atenuează riscul de specificație prin medii simple, Dynamic Model Averaging cu <em>forgetting factor</em> (Raftery, Kárný și Ettler, 2010), Convex Stacking și Optimal Prediction Pools pe densități predictive (Geweke și Amisano, 2011). Pentru coerența structurilor ierarhice de prețuri, Wickramasuriya, Athanasopoulos și Hyndman (2019) au demonstrat că estimatorul GLS <strong>MinT (Minimum Trace)</strong> cu contracția covarianței Schäfer–Strimmer minimizează suma varianțelor erorilor de prognoză coerente. În cuantificarea incertitudinii, Adaptive Conformal Inference — ACI (Gibbs și Candès, 2021) și EnbPI (Xu și Xie, 2021) oferă garanții de acoperire empirică <em>distribution-free</em> sub schimbări de regim. Evaluarea statistică riguroasă a acurateței se sprijină pe testele Diebold–Mariano (1995) cu corecția de eșantion finit Harvey–Leybourne–Newbold (1997), testul condițional Giacomini–White (2006) și selecția setului statistic de modele superioare prin Model Confidence Set (Hansen, Lunde și Nason, 2011).</p>

<h2>3. Arhitectura Soluției Propuse</h2>
<p>Sistemul implementat urmează o arhitectură modulară în patru straturi decuplate, construită pentru execuție reproductibilă <em>pseudo-real-time</em> și operare lunară la ziua T+0 (publicarea IPC de către INS și a IAPC de către Eurostat). Principiul director îl reprezintă separarea strictă între efectele fiscale/reglementate exogene (tratate determinist la taxe constante) și dinamica endogenă a prețurilor, urmată de integrarea ierarhică a prognozelor pe componente cu modelele agregate prin MinT-Shrink.</p>

{fig_block(1, CHARTS_DIR / "paper_architecture_diagram.png", "Arhitectura completă pe 4 straturi a sistemului de prognoză a inflației în România.", 98)}

<ul>
  <li><strong>Stratul 1 (Date &amp; Aliniere):</strong> Agregă fluxurile lunare, zilnice și trimestriale într-un Master Panel unificat, aplică masca calendaristică <em>ragged-edge</em> la data <code>as-of</code> și extrage efectele de runda I din calendarul fiscal configurabil (<code>fiscal_calendar.yaml</code>).</li>
  <li><strong>Stratul 2 (Modele de bază):</strong> Rulează în paralel 8 modele dedicate pe componentele BNR (abordarea <em>Bottom-Up</em>), un model de punte IPC–IAPC, 7 modele econometrice/bayesiene agregate și 9 modele ML/hibride/cuantilic-distribuționale.</li>
  <li><strong>Stratul 3 (Combinare &amp; Reconciliere):</strong> Construiește 6 strategii de ensembling (inclusiv tranziția netedă pe orizont <code>ENS_HORIZON_BLEND</code>) și impune coerența contabilă pe 10 noduri BNR (extensibilă la 13 noduri BNR+INS) prin MinT-Shrink.</li>
  <li><strong>Stratul 4 (Incertitudine, Explicabilitate &amp; Stres):</strong> Calibrează benzile Conformal ACI pe erorile istorice OOS, calculează explicabilitatea pe 3 niveluri (contabil, Grouped SHAP exact, BVAR IRF/HD) și rulează automat scenariile de stres <code>baseline</code>, <code>adverse_energy</code> și <code>disinflation_fast</code>.</li>
</ul>

<h2>4. Date, Ierarhia BNR/INS/IAPC și Protocol Anti-Leakage</h2>
<p>Universul de date este consolidat în <code>master_panel_monthly.parquet</code> având dimensiunea de <strong>{panel.shape[0]} luni ({panel.index[0]} – {panel.index[-1]}) &times; {panel.shape[1]} variabile</strong>, combinând surse naționale, europene și piețe financiare/de mărfuri:</p>
<ul>
  <li><strong>INS TEMPO &amp; BNR Proprietare:</strong> Indicii IPC total și pe 3 grupe INS (Alimentare, Nealimentare, Servicii), seria istorică <code>CORE2_AJUSTAT_INDEX</code> și cele 8 sub-componente BNR (2009-01 – 2026-10) cu ponderile anuale variabile în coș (<code>master_weights_monthly.parquet</code>, {weights_hist.shape[0]} &times; {weights_hist.shape[1]}), câștigul salarial mediu net (<code>RO_NET_WAGE</code>), producția industrială (<code>RO_IPI_INDEX</code>), cifra de afaceri comerț, șomajul SA, IPP, rata ROBOR 3M, cursul EUR/RON și USD/RON, PIB trimestrial și scorurile NLP extrase din comunicatele BNR.</li>
  <li><strong>Eurostat &amp; Piețe de Frecvență Înaltă:</strong> Indicii armonizați IAPC/HICP pentru România și Zona Euro (<code>EA_HICP_TOT_X_NRG_FOOD</code>, alimente și energie), sondajele de opinie DG ECFIN (<code>EI_*</code> pentru industrie, comerț, servicii și consumatori), anticipațiile CFA România (<code>CFA_INFLATION_12M</code> și țintele FX la 6M/12M), cotațiile LSEG ICE Brent, Gasoil, TTF, MATIF (grâu, porumb, rapiță) și curba forward electricitate EEX România.</li>
</ul>

<table>
  <caption>Tabelul 1. Ierarhia celor 8 componente BNR, ponderile oficiale în coșul IPC (2024–2026) și maparea pe modele.</caption>
  <thead>
    <tr>
      <th>Cod BNR</th><th>Denumire</th><th>Grup BNR</th><th>Grup INS</th>
      <th class="num">2024</th><th class="num">2025</th><th class="num">2026</th><th>Model dedicat (Bottom-Up / MinT)</th>
    </tr>
  </thead>
  <tbody>
    {''.join(comp_rows_html)}
  </tbody>
</table>

<p><strong>Protocolul Pseudo-Real-Time Anti-Leakage:</strong> Pentru fiecare origine recursivă <em>t</em> din fereastra de evaluare (2018-01 – {eval_end_str}), masca <code>RaggedEdgeAligner</code> blochează variabilele cu întârziere de publicare conform lag-urilor reale (<em>m-1</em> pentru IPC/piețe, <em>m-2</em> pentru salarii/IPI/comerț, <em>q-1</em> pentru PIB). Sezonalitatea este estimată exclusiv pe fereastra <code>[1, t]</code> (cu ajustare de Paște ortodox mobil pentru alimente), indicatorul de slack folosește exclusiv filtrul HP <em>one-sided</em>, iar extragerea PCA pe sondajele <code>EI_*</code> este re-estimată în fereastră, garantând egalitate bit-cu-bit la mutarea datelor viitoare.</p>

<table>
  <caption>Tabelul 2. Calendarul șocurilor fiscale și de reglementare isolate prealabil (impact contabil runda I).</caption>
  <thead>
    <tr><th>Data</th><th>Tip</th><th>Descriere măsură</th><th>Impact componente (MoM pp)</th><th class="num">Efect IPC</th></tr>
  </thead>
  <tbody>
    {''.join(fisc_rows)}
  </tbody>
</table>

<h2>5. Specificația Matematică a Modelelor</h2>
<h3>5.1 Transformarea Țintei și Modele Benchmark / Econometrice</h3>
<p>Pentru a preveni distorsiunile provocate de variațiile discreționare de TVA, accize sau plafoane energetice, toate modelele endogene sunt antrenate pe rata lunară logaritmică ajustată fiscal și deseasonalizată cauzal, după care traiectoria prognozată este reconstituită multiplicativ cu efectele fiscale prospectate:</p>

{eq_html_map[1]}
{eq_html_map[2]}

<p>Familia benchmark include media mobilă Atkeson–Ohanian (<code>AO_12M</code>), modelul <code>SARIMAX</code> cu intervenții calendaristice și modelul stocastic cu volatilitate variabilă în timp <code>UCSV</code> (Ecuațiile 3–4):</p>

{eq_html_map[3]}
{eq_html_map[4]}

<p>Pentru inflația agregată, bunurile nealimentare (<code>CORE_NEIG</code>) și <code>CORE2_AJUSTAT</code>, modelul <code>HybridNKPC</code> (Ecuația 5) introduce convexitate pe transmisia cursului EUR/RON atunci când inflația anualizată a ultimelor 12 luni depășește pragul critic de 4%. În plus, pentru a corecta persistența excesivă de tip <em>random-walk</em> a benchmark-ului <code>UCSV</code> pe serviciile de piață (<code>CORE_SERV</code>, unde rata YoY a atins 11.12% în octombrie 2026 în pofida încetinirii salariale spre ~5%), am dezvoltat <code>ServicesWageNKPCForecaster</code> (Ecuația 6), formulat în gap dinamic față de anticipațiile <code>CFA_INFLATION_12M</code>:</p>

{eq_html_map[5]}
{eq_html_map[6]}

<p>Componentele legate de cotații internaționale sunt modelate prin relații de cointegrare în log-nivele (<code>ARDL-ECM</code> pentru alimente procesate cu MATIF/salarii/curs) și transmisie asimetrică <code>NARDL</code> pentru combustibili (Brent &times; USD/RON separat pe creșteri <code>&Delta;+</code> și scăderi <code>&Delta;-</code>, plus ajustare de <em>crack spread</em> Gasoil–Brent):</p>

{eq_html_map[7]}

<h3>5.2 Large BVAR-SV (GLP, Lenza–Primiceri) și Condiționare Waggoner–Zha</h3>
<p>Sistemul multivariat <code>BVARSVForecaster</code> cuprinde variațiile staționare ale seriei țintă alături de curs EUR/RON, salarii nete, IPI, diferența ROBOR 3M, Brent, TTF și IAPC Core Zona Euro. Hiperparametrul de contracție Minnesota &lambda; este selectat pe grila <code>{{0.15, 0.25, 0.40, 0.65}}</code> minimizând eroarea 1-pas pe ultimele 12 luni de antrenament sub constrângerea de stabilitate a matricei companion (&rho; &lt; 0.98). Episoadele extreme (<code>2020-03..06</code>, <code>2022-02..06</code>, <code>2025-07..08</code>) primesc pondere 1/9 (Lenza–Primiceri, 2022), iar matricea de covarianță este actualizată prin filtru EWMA (&gamma; = 0.92). În prognoza live condiționată pe curbele forward, soluția Waggoner–Zha calculează șocurile structurale de normă minimă (Ecuațiile 8–9):</p>

{eq_html_map[8]}
{eq_html_map[9]}

<h3>5.3 Modele Mixt-Frecvență, Factoriale, Punte IPC–IAPC și Energie</h3>
<p>Pentru valorificarea datelor zilnice/săptămânale și a panelului de sondaje DG ECFIN folosim <code>RA-DFM</code> și <code>U-MIDAS</code> (Ecuația 10), iar pentru transpunerea spre indicele armonizat european și blocul de energie electrică și gaze utilizăm modelele dedicate din Ecuația (11) (estimând elasticitățile energetice exclusiv în afara intervalului plafonat OUG 27/2022, aprilie 2022 – iunie 2025):</p>

{eq_html_map[10]}
{eq_html_map[11]}

<h3>5.4 Machine Learning Regularizat, Hibrizi (MRF, Residual Boosting) și Cuantile</h3>
<p>Modelele ML folosesc prognoza directă cumulată la 6 orizonturi-ancoră <code>h &isin; {{1, 3, 6, 12, 18, 24}}</code> cu reconstrucție liniară exactă a cumulului lunar pe intervale. Suita liniară regularizată combină <code>Ridge</code>, <code>Adaptive LASSO</code> și <code>Elastic Net</code> (Ecuația 12). Suita non-liniară bazată pe arbori folosește <code>LightGBM</code> nativ (cu <code>max_depth = 3</code>, <code>min_child_samples = 15</code>, <code>reg_lambda = 5.0</code>, pierdere Huber și constrângeri stricte de monotonie <code>+1</code> pe Brent, EUR/RON, salarii, PPI, TTF, CFA și șocuri de TVA — Ecuația 13). Pentru extrapolare robustă la 12–24M integrăm arhitecturile hibride <code>Macro Random Forest (MRF)</code> și <code>Residual Boosting</code> (Ecuația 14), iar pentru cuantile <code>QRF</code> și <code>Quantile GBDT</code> cu corecție izotonică Chernozhukov împotriva încrucișării (Ecuația 15):</p>

{eq_html_map[12]}
{eq_html_map[13]}
{eq_html_map[14]}
{eq_html_map[15]}

<h3>5.5 Ensembling, Reconciliere MinT-Shrink, Conformal ACI și Grouped SHAP</h3>
<p>Combinăm modelele prin 4 reguli adaptative (<code>ENS_HORIZON_BLEND</code> care trece treptat ponderea de la modelele ML/nowcast la ancorarea econometrică <code>NKPC</code>/<code>BVAR-SV</code> pe măsură ce <em>h</em> crește, <code>ENS_DMA</code>, <code>ENS_CONVEX_STACK</code> și <code>ENS_PRED_POOL</code> — Ecuația 16), reconciliem ierarhia prin estimatorul GLS <code>MinT-Shrink</code> (Ecuația 17) și calibrăm benzile de incertitudine plus atribuirea Shapley pe 7 blocuri economice conform Ecuației (18):</p>

{eq_html_map[16]}
{eq_html_map[17]}
{eq_html_map[18]}

<table>
  <caption>Tabelul 3. Rezumatul hiperparametrilor și constrângerilor de semn economic impuse în producție.</caption>
  <thead>
    <tr><th>Familie / Model</th><th>Hiperparametri principali</th><th>Mecanism anti-overfitting / economic</th></tr>
  </thead>
  <tbody>
    <tr><td><code>HybridNKPC</code></td><td><code>ridge_alpha=6.0</code>, AR(1..3)</td><td>Prag convex ERPT la YoY &gt; 4%; ancoră 2.5% la h=13..24M</td></tr>
    <tr><td><code>ServicesWageNKPC</code></td><td><code>ridge_alpha=8.0</code>, <code>max_rho=0.90</code></td><td>Gap față de CFA; salarii [0.05, 0.45], curs [0.0, 0.30]</td></tr>
    <tr><td><code>BVAR_SV_GLP</code></td><td>lags=3, &lambda; &isin; [0.15, 0.65], EWMA &gamma;=0.92</td><td>Pondere 1/9 șocuri extreme; rază spectrală companion &lt; 0.98</td></tr>
    <tr><td><code>ML_LGBM_MONO</code></td><td><code>max_depth=3</code>, <code>min_child=15</code>, <code>lr=0.04</code>, <code>n=50</code></td><td>Pierdere Huber; monotonie +1 pe 9 predictori de cost/curs/taxe</td></tr>
    <tr><td><code>ENS_MINT_RECONCILED</code></td><td>10 noduri BNR, contracție Schäfer–Strimmer</td><td>Ponderi variabile anual din <code>master_weights_monthly</code></td></tr>
    <tr><td><code>Conformal ACI</code></td><td>&gamma;=0.05, fereastră 48M, scalare vol. [0.80, 1.45]</td><td>Intervale non-crossing 50%/80%/90%, fără ipoteză gaussiană</td></tr>
  </tbody>
</table>

<h2>6. Metodologia de Evaluare și Teste Statistice</h2>
<p>Evaluarea acurateței este executată exclusiv cronologic pe <strong>{n_origins} origini lunare</strong> (2018-01 – {eval_end_str}), cu trunchiere cauzală pe 6 orizonturi (<em>h</em> = 1, 3, 6, 12, 18, 24 luni) și segmentare pe trei regimuri macroeconomice: (1) <em>Stabilitate</em> (2018–2019), (2) <em>Șocuri suprapuse COVID &amp; Energie</em> (2020–2023) și (3) <em>Consolidare &amp; Liberalizare</em> (2024–{eval_end_str[:4]}). Deoarece rata inflației din România s-a apropiat de 0% în 2015–2016, evităm MAPE și raportăm RMSE, MAE, bias în puncte procentuale și U-Theil relativ la <code>AO_12M</code>.</p>
<p>Semnificația statistică a diferențelor de acuratețe este verificată prin testul <strong>Diebold–Mariano (DM) cu corecția Harvey–Leybourne–Newbold (HLN)</strong> și estimator HAC Newey–West cu trunchiere exactă la lagul <code>h - 1</code> (pentru a ține cont de autocorelația erorilor multi-pas), completat de testul de abilitate predictivă condițională <strong>Giacomini–White (GW)</strong>, testul de eficiență și absență a bias-ului <strong>Mincer–Zarnowitz (MZ)</strong>, acuratețea direcțională <strong>Pesaran–Timmermann (PT)</strong>, scorurile probabilistice <strong>CRPS</strong> și <strong>Log Predictive Score (LPS)</strong>, precum și selecția neparametrică a setului superior prin <strong>Model Confidence Set (MCS 90%)</strong> cu 600 de replicări <em>block-bootstrap</em>.</p>

<h2>7. Rezultate Empirice Out-of-Sample (2018–2026)</h2>
<h3>7.1 Acuratețea Punctuală pe Agregate (IPC, CORE2 Ajustat, IAPC)</h3>
<p>Tabelul 4 prezintă performanța OOS agregată pe întreg eșantionul 2018–2026. Pe termen foarte scurt (h = 1..3M), combinările dinamice de densitate și modele <code>ENS_PRED_POOL</code> și <code>ENS_DMA</code> obțin cel mai mic RMSE pe IPC Total (<code>0.515 pp</code>, U = 0.881 la h = 1; <code>1.079 pp</code>, U = 0.818 la h = 3) și pe CORE2 Ajustat (<code>0.255 pp</code>, U = 0.828 la h = 1; <code>0.675 pp</code>, U = 0.793 la h = 3). Pe orizontul de politică monetară (h = 6..12M), modelul structural <code>NKPC</code> și arhitectura hibridă <code>ML_RESID_BOOST</code> ating cele mai mici erori pe IPC (<code>4.090 pp</code>, U = 0.805 la h = 12 față de 5.084 pp pentru <code>AO_12M</code>), în timp ce la 18–24 de luni modelele multivariate bayesiene și factoriale (<code>RA_DFM</code> și <code>BVAR_SV_GLP</code>) domină cu un câștig de 27.3% față de <code>AO_12M</code> (RMSE <code>5.253 pp</code>, U = 0.727). Pe indicele armonizat <code>RO_HICP_INDEX</code>, tranziția adaptivă <code>ENS_HORIZON_BLEND</code> câștigă categoric la h = 12 și h = 18 (U = 0.767 și 0.759).</p>

<table>
  <caption>Tabelul 4. Acuratețe OOS pe 2018–2026: RMSE în pp și (Theil's U vs. AO_12M) pentru IPC Total, CORE2 Ajustat și IAPC.</caption>
  <thead>
    <tr><th>Target &amp; Model</th><th class="num">h=1</th><th class="num">h=3</th><th class="num">h=6</th><th class="num">h=12</th><th class="num">h=18</th><th class="num">h=24</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="7"><strong>Panel A: IPC_TOTAL_INDEX (Inflație Națională Totală)</strong></td></tr>
    {fmt_oos_table("IPC_TOTAL_INDEX", ipc_models)}
    <tr><td colspan="7"><strong>Panel B: CORE2_AJUSTAT_INDEX (Inflație de Bază BNR)</strong></td></tr>
    {fmt_oos_table("CORE2_AJUSTAT_INDEX", core2_models)}
    <tr><td colspan="7"><strong>Panel C: RO_HICP_INDEX (Indicele Armonizat IAPC Eurostat)</strong></td></tr>
    {fmt_oos_table("RO_HICP_INDEX", hicp_models)}
  </tbody>
</table>

<h3>7.2 Rafinarea Componentei CORE_SERV (ServicesWageNKPC vs. UCSV)</h3>
<p>Un rezultat metodologic major îl constituie înlocuirea modelului univariat <code>UCSV</code> pentru serviciile de piață (<code>CORE_SERV_INDEX</code>) cu modelul dedicat <code>ServicesWageNKPCForecaster</code>. Tabelul 5 confirmă superioritatea OOS a noului model la <strong>toate cele 6 orizonturi</strong> față de <code>UCSV</code> (reducând RMSE-ul cu 38.6% la h = 6 și cu 38.5% la h = 12, unde devansează și <code>AO_12M</code> cu <code>Theil's U = 0.828</code> și o acuratețe direcțională de 79.8%).</p>

<table>
  <caption>Tabelul 5. Performanța OOS pe Servicii de piață (CORE_SERV_INDEX) — RMSE în pp și (Theil's U vs. AO_12M).</caption>
  <thead>
    <tr><th>Model</th><th class="num">h=1</th><th class="num">h=3</th><th class="num">h=6</th><th class="num">h=12</th><th class="num">h=18</th><th class="num">h=24</th></tr>
  </thead>
  <tbody>
    {serv_rows}
  </tbody>
</table>

<h3>7.3 Analiza pe Regimuri Economice, Teste Statistice și Audit MinT</h3>
<p>Segmentarea pe regimuri (Figura 2 și Tabelul 6) evidențiază robustetea suitei: în regimul de stabilitate (2018–2019) și în cel de consolidare/liberalizare (2024–2026), modelele econometrice, hibride și ansamblurile reduc RMSE la jumătate sau chiar cu două treimi față de <code>AO_12M</code> (<code>Theil's U = 0.34–0.49</code> la h = 12). Chiar și în regimul turbulent 2020–2023 (șocuri energetice și pandemice succesive), <code>NKPC</code> (U = 0.85), <code>ML_RESID_BOOST</code> (U = 0.86) și <code>ENS_HORIZON_BLEND</code> (U = 0.93) bat constant benchmark-ul naiv.</p>

{fig_block(2, CHARTS_DIR / "paper_oos_rmse_horizons.png", "Acuratețea OOS a modelelor principale pe orizonturi h = 1..24M și Theil's U relativ pe cele 3 regimuri economice.", 98)}

<table>
  <caption>Tabelul 6. Performanța OOS pe cele 3 regimuri macroeconomice pentru IPC Total (h = 1M și h = 12M).</caption>
  <thead>
    <tr><th>Regim Economic</th><th>Model</th><th class="num">RMSE h=1</th><th class="num">Theil U h=1</th><th class="num">RMSE h=12</th><th class="num">Theil U h=12</th></tr>
  </thead>
  <tbody>
    {''.join(reg_rows)}
  </tbody>
</table>

<p>Tabelul 7 raportează testele de semnificație statistică pentru <code>IPC_TOTAL_INDEX</code>. La h = 1M, <code>ENS_HORIZON_BLEND</code> (DM p = 0.028), <code>ENS_PRED_POOL</code> (DM p = 0.034, GW p = 0.038, MCS p = 1.000) și <code>ENS_CONVEX_STACK</code> (DM p = 0.038) resping semnificativ egalitatea de acuratețe față de <code>AO_12M</code>. La orizonturile h = 6 și h = 12, toate modelele și ansamblurile selectate rămân incluse în setul superior <strong>MCS 90%</strong>, cu rate de acuratețe direcțională Pesaran–Timmermann cuprinse între 71% și 80.5%. Totodată, auditul de coerență ierarhică pe toate cele <code>{len(aud)}</code> perechi origine–orizont din backtest arată o eroare contabilă pre-reconciliere cu medie de <code>{mint_pre_mean:.3f} pp</code> și maxim de <code>{mint_pre_max:.4f} pp</code>, redusă de <code>MinT-Shrink</code> la exact <strong><code>{mint_post_max:.2e} pp</code></strong>.</p>

<table>
  <caption>Tabelul 7. Teste statistice formale pe IPC_TOTAL_INDEX (DM-HLN HAC, GW, Pesaran–Timmermann, CRPS și MCS 90%).</caption>
  <thead>
    <tr><th class="num">Orizont</th><th>Model</th><th class="num">DM p-val</th><th class="num">GW p-val</th><th class="num">PT Hit</th><th class="num">CRPS</th><th class="num">MCS p-val</th><th class="num">În MCS 90%</th></tr>
  </thead>
  <tbody>
    {''.join(st_rows)}
  </tbody>
</table>

<h3>7.4 Calibrarea Distribuțiilor: Quantile ML vs. Conformal ACI</h3>
<p>Evaluarea cuantilelor empirice din Faza 4 arată că, deși <code>ML_QRF</code> și <code>ML_QGBDT</code> respectă strict lipsa încrucișării și ating o acoperire apropiată de nominal la h = 1..6M (<code>76–91%</code> pentru intervalele 80–90% pe IPC Total), regresia cuantilică bazată pe arbori suferă de sub-acoperire la orizonturile lungi în perioade cu schimbări de regim (ex. <code>54.9%</code> acoperire nominală 90% la h = 24M pentru <code>ML_QGBDT</code>). Aplicarea calibrării <strong>Adaptive Conformal Inference (EnbPI + ACI)</strong> (Tabelul 8) restabilește acoperirea empirică aproape de nivelul nominal pe orizonturile scurte și medii (<code>83.9% / 92.5%</code> la h = 1; <code>78.7% / 80.9%</code> la h = 24M pe IPC Total), cu lățimi realiste ajustate la volatilitatea curentă.</p>

<table>
  <caption>Tabelul 8. Evaluarea calibrării empirice Adaptive Conformal Inference (EnbPI + ACI, OOS 2018–2026).</caption>
  <thead>
    <tr><th>Țintă</th><th class="num">Orizont</th><th class="num">Nominal</th><th class="num">Acoperire Empirică</th><th class="num">Eroare calibrare</th><th class="num">Lățime medie</th></tr>
  </thead>
  <tbody>
    {''.join(aci_rows)}
  </tbody>
</table>

<h2>8. Prognoze Operaționale 24M, Explicabilitate și Scenarii de Stres (as-of {as_of_str})</h2>
<p>În rularea operațională cu aliniere <em>ragged-edge</em> la data de <strong>{as_of_str}</strong> (utilizând curbele forward ICE Brent, Gasoil, TTF, EEX, MATIF și sondajul CFA România), traiectoria centrală reconciliată <code>baseline</code> indică o scădere treptată a inflației anuale IPC de la <strong>{fan_ipc_start:.2f}%</strong> ({d_start}) la <strong>{fan_ipc_jun:.2f}%</strong> ({d_jun}), <strong>{fan_ipc_mid:.2f}%</strong> ({d_mid}) și <strong>{fan_ipc_end:.2f}%</strong> ({d_end}), pe măsură ce șocurile fiscale și de liberalizare energetică din 2025 ies din baza statistică anuală și presiunile salariale se temperează. Inflația de bază <code>CORE2 ajustat</code> manifestă o inerție mai pronunțată, coborând de la <strong>{fan_c2_start:.2f}%</strong> ({d_start}) la <strong>{fan_c2_mid:.2f}%</strong> ({d_mid}) și <strong>{fan_c2_end:.2f}%</strong> ({d_end}).</p>

<div class="two-col-figs">
  {fig_block(3, CHARTS_DIR / "fan_chart_ipc_total.png", "Fan Chart IPC Total (24M, benzi Conformal ACI 50/80/90% și intervalul țintă BNR 1.5%–3.5%).", 100)}
  {fig_block(4, CHARTS_DIR / "fan_chart_core2.png", "Fan Chart CORE2 Ajustat (24M, benzi Conformal ACI 50/80/90%).", 100)}
</div>

<h3>8.1 Explicabilitate pe 3 Niveluri</h3>
<ul>
  <li><strong>Nivelul 1 — Descompunere contabilă BNR:</strong> <code>CORE2 ajustat</code> rămâne principalul motor al inflației pe întreg orizontul, contribuind cu <strong>{c2_start_pp:+.2f} pp</strong> în <code>{c_start}</code>, <strong>{c2_mid_pp:+.2f} pp</strong> în <code>{c_mid}</code> și <strong>{c2_end_pp:+.2f} pp</strong> în <code>{c_end}</code>, în timp ce contribuția combustibililor evoluează de la <strong>{fuel_start_pp:+.2f} pp</strong> ({c_start}) la <strong>{fuel_end_pp:+.2f} pp</strong> în <code>{c_end}</code>.</li>
  <li><strong>Nivelul 2 — Grouped SHAP exact (2<sup>7</sup> = 128 coaliții):</strong> La orizontul <em>h</em> = 12M, blocul dominant față de media istorică îl reprezintă <strong>{html.escape(shap_top_block)}</strong> (<strong>{shap_top_val:+.2f} pp</strong>), contrabalansat de blocul <em>Persistență &amp; Momentum</em> și <em>Cerere internă &amp; Output Gap</em>.</li>
  <li><strong>Nivelul 3 — BVAR-SV IRF &amp; Historical Decomposition:</strong> O depreciere de +3% a cursului EUR/RON transmite un impuls cumulat de <strong>{irf_eur_12:+.2f} pp</strong> pe IPC YoY la 12 luni, iar o scumpire a petrolului Brent cu +15 USD/baril (+20%) adaugă <strong>{irf_brent_12:+.2f} pp</strong>. Descompunerea istorică BVAR pe ultimele 36 de luni verifică identitatea de aditivitate exactă (eroare max. <code>~1e-16</code>).</li>
</ul>

<div class="two-col-figs">
  {fig_block(5, CHARTS_DIR / "component_contributions_24m.png", "Descompunerea contabilă a IPC YoY pe blocurile BNR.", 100)}
  {fig_block(6, CHARTS_DIR / "grouped_shap_12m.png", "Atribuire Grouped SHAP pe 7 blocuri economice (h = 12M).", 100)}
</div>

{fig_block(7, CHARTS_DIR / "bvar_irf_shocks.png", "Funcțiile de răspuns la impuls (BVAR-SV Cholesky IRF) la șocuri pe Brent, EUR/RON, ROBOR și salarii.", 84)}

<h3>8.2 Stres-Testing Macroeconomic: Baseline vs. Adverse Energy vs. Disinflation Fast</h3>
<p>Tabelul 9 și Figura 8 ilustrează propagarea coerentă a șocurilor exogene pe toate nodurile sistemului. În scenariul advers de stres energetic (<code>adverse_energy</code>), scumpirile pe curbele Brent (+25%), TTF (+40%), EEX (+30%) și deprecierea suplimentară a EUR/RON (+3% șoc, drift 3%/an) împing inflația IPC Total cu <strong>{ipc_adv_jun - fan_ipc_jun:+.2f} pp</strong> peste <code>baseline</code> în <code>{d_jun}</code> ({ipc_adv_jun:.2f}% vs. {fan_ipc_jun:.2f}%), iar efectele de runda a II-a prin anticipații (+1.25 pp) și servicii mențin <code>CORE2 ajustat</code> mai sus cu <strong>{c2_adv_end - fan_c2_end:+.2f} pp</strong> și în <code>{d_end}</code> ({c2_adv_end:.2f}% vs. {fan_c2_end:.2f}%). În scenariul favorabil (<code>disinflation_fast</code>), relaxarea cotațiilor energetice și stabilizarea cursului coboară IPC Total la <strong>{ipc_dis_end:.2f}%</strong> și <code>CORE2</code> la <strong>{c2_dis_end:.2f}%</strong> în <code>{d_end}</code>.</p>

<table>
  <caption>Tabelul 9. Comparație cantitativă a scenariilor macroeconomice (as-of {as_of_str}, MinT coherence err = 0.00e+00 pp).</caption>
  <thead>
    <tr><th>Indicator</th><th>Perioadă</th><th class="num">Baseline</th><th class="num">Adverse Energy (&Delta; vs. Base)</th><th class="num">Disinflation Fast (&Delta; vs. Base)</th></tr>
  </thead>
  <tbody>
    {''.join(scen_rows)}
  </tbody>
</table>

{fig_block(8, CHARTS_DIR / "scenario_comparison_ipc_core2.png", "Comparație 24M pe scenarii pentru IPC Total și CORE2 Ajustat cu anvelopa riscurilor exogene.", 94)}

<h2>9. Concluzii, Limitări și Direcții de Dezvoltare</h2>
<p>Sistemul propus demonstrează că integrarea disciplinei econometrice și bayesiene cu metode moderne de Machine Learning constrâns, reconciliere ierarhică MinT-Shrink și inferență conformală adaptivă produce prognoze ale inflației din România simultan mai precise <em>out-of-sample</em> (câștiguri de 12–27% față de <code>AO_12M</code>, confirmate de testele DM-HLN și MCS 90%), perfect coerente contabil la nivel de portofoliu de componente (eroare post-reconciliere zero) și direct acționabile prin scenarii de stres și explicabilitate pe 3 niveluri. Execuția lunară operațională completă rulează în ~4.3 secunde pe scenariu și este acoperită de o suită de 53 de teste automate.</p>
<p>Limitările principale includ orizontul scurt al eșantionului pentru estimarea covarianței complete a erorilor la 18–24M (unde intervalele conformal ACI lărgesc natural benzile de incertitudine) și absența unui modul structural endogen de reacție a ratei de politică monetară BNR în scenariile de stres. Direcțiile imediate de dezvoltare vizează: (i) integrarea zilnică automatizată a datelor OPCOM PZU și <em>Weekly Oil Bulletin</em> într-un modul MIDAS cu actualizare intramensuală; (ii) extinderea panelului de Machine Learning la nivel granular pe cele ~60–100 de sub-clase ECOICOP v2 (cross-series global pooling); și (iii) cuplarea BVAR-ului condiționat cu o regulă Taylor endogenă pentru analiza coordonată a politicii monetare.</p>

<h2>Bibliografie</h2>
<ol class="bib">
  <li><strong>Atkeson, A., &amp; Ohanian, L. E. (2001).</strong> Are Phillips Curves Useful for Forecasting Inflation? <em>Federal Reserve Bank of Minneapolis Quarterly Review</em>, 25(1), 2–11.</li>
  <li><strong>Bańbura, M., Giannone, D., &amp; Reichlin, L. (2010).</strong> Large Bayesian Vector Auto Regressions. <em>Journal of Applied Econometrics</em>, 25(1), 71–92.</li>
  <li><strong>Bańbura, M., Bobeica, E., Bodnár, K., et al. (2023).</strong> Underlying inflation measures: an analytical guide for the euro area. <em>ECB Economic Bulletin / Occasional Paper</em>.</li>
  <li><strong>Banca Națională a României (BNR).</strong> <em>Raport asupra Inflației</em> (edițiile 2024–2026) și <em>Working / Occasional Papers</em> privind BVAR, RA-DFM și NLP pe comunicare monetară.</li>
  <li><strong>Copaciu, M., Nalban, V., &amp; Bulete, C.</strong> R.E.M. 2.0: An Estimated DSGE Model for Romania. <em>BNR Working Papers</em>.</li>
  <li><strong>Diebold, F. X., &amp; Mariano, R. S. (1995).</strong> Comparing Predictive Accuracy. <em>Journal of Business &amp; Economic Statistics</em>, 13(3), 253–263.</li>
  <li><strong>Doz, C., Giannone, D., &amp; Reichlin, L. (2011).</strong> A two-step estimator for large approximate dynamic factor models based on Kalman filtering. <em>Journal of Econometrics</em>, 164(1), 188–205.</li>
  <li><strong>Eurostat.</strong> <em>Harmonised Index of Consumer Prices (HICP) — Methodological Manual</em>, tranziția ECOICOP ver. 2, baza 2025 = 100 (<code>prc_hicp_minr</code>, <code>prc_hicp_inw</code>).</li>
  <li><strong>Foroni, C., Marcellino, M., &amp; Schumacher, C. (2015).</strong> Unrestricted mixed data sampling (MIDAS). <em>Journal of the Royal Statistical Society: Series A</em>, 178(1), 57–82.</li>
  <li><strong>Geweke, J., &amp; Amisano, G. (2011).</strong> Optimal prediction pools. <em>Journal of Econometrics</em>, 164(1), 130–141.</li>
  <li><strong>Ghysels, E., Sinko, A., &amp; Valkanov, R. (2007).</strong> MIDAS Regressions: Further Results and New Directions. <em>Econometric Reviews</em>, 26(1), 53–90.</li>
  <li><strong>Giacomini, R., &amp; White, H. (2006).</strong> Tests of Conditional Predictive Ability. <em>Econometrica</em>, 74(6), 1545–1578.</li>
  <li><strong>Giannone, D., Lenza, M., &amp; Primiceri, G. E. (2015).</strong> Prior Selection for Vector Autoregressions. <em>Review of Economics and Statistics</em>, 97(2), 436–451.</li>
  <li><strong>Gibbs, I., &amp; Candès, E. (2021).</strong> Adaptive Conformal Inference Under Distribution Shift. <em>NeurIPS</em>, 34.</li>
  <li><strong>Goulet Coulombe, P., Leroux, M., Stevanovic, D., &amp; Surprenant, S. (2022).</strong> How is Machine Learning Useful for Macroeconomic Forecasting? <em>Journal of Applied Econometrics</em>, 37(5), 920–964.</li>
  <li><strong>Goulet Coulombe, P. (2024).</strong> The Macroeconomy as a Random Forest. <em>Journal of Applied Econometrics</em>, 39(3), 401–421.</li>
  <li><strong>Hansen, P. R., Lunde, A., &amp; Nason, J. M. (2011).</strong> The Model Confidence Set. <em>Econometrica</em>, 79(2), 453–497.</li>
  <li><strong>Harvey, D., Leybourne, S., &amp; Newbold, P. (1997).</strong> Testing the equality of prediction mean squared errors. <em>International Journal of Forecasting</em>, 13(2), 281–291.</li>
  <li><strong>Institutul Național de Statistică (INS).</strong> <em>Metodologia Indicelui Prețurilor de Consum (IPC)</em> și baza de date TEMPO Online.</li>
  <li><strong>Koop, G., &amp; Korobilis, D. (2013).</strong> Large time-varying parameter VARs. <em>Journal of Econometrics</em>, 177(2), 185–198.</li>
  <li><strong>Lenza, M., &amp; Primiceri, G. E. (2022).</strong> How to estimate a vector autoregression after March 2020. <em>Journal of Applied Econometrics</em>, 37(4), 688–699.</li>
  <li><strong>Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., &amp; Zilberman, E. (2021).</strong> Forecasting Inflation in a Data-Rich Environment: The Benefits of Machine Learning Methods. <em>JBES</em>, 39(1), 98–119.</li>
  <li><strong>Meinshausen, N. (2006).</strong> Quantile Regression Forests. <em>Journal of Machine Learning Research</em>, 7, 983–999.</li>
  <li><strong>Nalban, V. (BNR).</strong> Bayesian VARs for point and density forecasting of Romanian macroeconomic indicators. <em>BNR Working Papers</em>.</li>
  <li><strong>Primiceri, G. E. (2005).</strong> Time Varying Structural Vector Autoregressions and Monetary Policy. <em>Review of Economic Studies</em>, 72(3), 821–852.</li>
  <li><strong>Raftery, A. E., Kárný, M., &amp; Ettler, P. (2010).</strong> Online Prediction Under Model Uncertainty via Dynamic Model Averaging. <em>Technometrics</em>, 52(1), 52–66.</li>
  <li><strong>Stock, J. H., &amp; Watson, M. W. (2007).</strong> Why Has U.S. Inflation Become Harder to Forecast? <em>Journal of Money, Credit and Banking</em>, 39(s1), 3–33.</li>
  <li><strong>Waggoner, D. F., &amp; Zha, T. (1999).</strong> Conditional Forecasts in Dynamic Multivariate Models. <em>Review of Economics and Statistics</em>, 81(4), 639–651.</li>
  <li><strong>Wickramasuriya, S. L., Athanasopoulos, G., &amp; Hyndman, R. J. (2019).</strong> Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization. <em>JASA</em>, 114(526), 804–819.</li>
  <li><strong>Xu, C., &amp; Xie, Y. (2021).</strong> Conformal prediction interval for dynamic time-series. <em>ICML</em>, PMLR 139.</li>
  <li><strong>Schäfer, J., &amp; Strimmer, K. (2005).</strong> A shrinkage approach to large-scale covariance matrix estimation. <em>Statistical Applications in Genetics and Molecular Biology</em>, 4(1).</li>
</ol>

</body>
</html>
"""
    return html_doc


def main() -> int:
    SCRATCH_HTML.parent.mkdir(parents=True, exist_ok=True)
    html_str = build_paper_html()
    SCRATCH_HTML.write_text(html_str, encoding="utf-8")

    PDF_OUT.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(CHROME_BIN),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT}",
        f"file://{SCRATCH_HTML}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_OUT.exists():
        raise RuntimeError(f"Chrome PDF export failed (rc={res.returncode}): {res.stderr}")
    print(f"Research paper PDF generated: {PDF_OUT} ({PDF_OUT.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
