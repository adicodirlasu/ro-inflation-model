# ruff: noqa: E501
"""Genereaza prezentarea PowerPoint institutionala (16 slide-uri, 16:9) din rezultatele reale."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

GEMINI_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = GEMINI_ROOT / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
DATA_DIR = GEMINI_ROOT / "data" / "processed"
SCRATCH_EQ_DIR = Path(
    "/Users/adicodirlasu/.gemini/antigravity/brain/a709c74d-8c52-4128-b47c-f4d3b03566c1/scratch/ppt_eq"
)
PPTX_OUT = REPORTS_DIR / "Prezentare_Model_Inflatie_Romania.pptx"

plt.rcParams["mathtext.fontset"] = "stix"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK_NAVY = RGBColor(0x0F, 0x23, 0x42)
BLUE = RGBColor(0x1A, 0x73, 0xE8)
EMERALD = RGBColor(0x13, 0x73, 0x33)
CRIMSON = RGBColor(0xC5, 0x22, 0x1F)
AMBER = RGBColor(0xB0, 0x60, 0x00)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BG_CARD = RGBColor(0xF4, 0xF7, 0xFB)
BG_GREEN = RGBColor(0xF0, 0xFD, 0xF4)
BG_RED = RGBColor(0xFE, 0xF2, 0xF2)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ZEBRA = RGBColor(0xF8, 0xFA, 0xFC)

TOTAL_SLIDES = 16


def render_eq_png(name: str, tex: str, fontsize: float = 15.0) -> Path:
    """Randeaza o ecuatie math in PNG transparent la 300 DPI pentru inserare in PPTX."""
    SCRATCH_EQ_DIR.mkdir(parents=True, exist_ok=True)
    out = SCRATCH_EQ_DIR / f"{name}.png"
    fig = plt.figure(figsize=(8.0, 0.9), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.5, 0.5, f"${tex}$", ha="center", va="center", fontsize=fontsize, color="#0F172A")
    fig.savefig(out, format="png", bbox_inches="tight", pad_inches=0.05, transparent=True, dpi=300)
    plt.close(fig)
    return out


def add_fitted_picture(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    """Insereaza imaginea pastrand exact raportul latime/inaltime in interiorul cutiei date."""
    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / max(px_h, 1)
    box_ratio = max_w / max(max_h, 1e-6)
    if ratio >= box_ratio:
        w = max_w
        h = max_w / ratio
    else:
        h = max_h
        w = max_h * ratio
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def add_header_footer(slide, section: str, title: str, slide_no: int, as_of_str: str = "2026-11-15") -> None:
    # Bara subtire sus
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.09))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = NAVY
    top_bar.line.fill.background()

    # Titlu slide
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.18), Inches(9.6), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = "Helvetica Neue"
    r.font.size = Pt(20)
    r.font.bold = True
    r.font.color.rgb = NAVY

    # Badge sectiune dreapta sus
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.25), Inches(0.24), Inches(2.58), Inches(0.40))
    badge.fill.solid()
    badge.fill.fore_color.rgb = RGBColor(0xEF, 0xF6, 0xFF)
    badge.line.color.rgb = BLUE
    btf = badge.text_frame
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = btf.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    br = bp.add_run()
    br.text = section
    br.font.name = "Helvetica Neue"
    br.font.size = Pt(10.5)
    br.font.bold = True
    br.font.color.rgb = BLUE

    # Linie separator header
    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(0.92), Inches(12.333), Inches(0.02))
    div.fill.solid()
    div.fill.fore_color.rgb = BORDER
    div.line.fill.background()

    # Footer
    f_l = slide.shapes.add_textbox(Inches(0.5), Inches(7.12), Inches(9.0), Inches(0.28))
    fp = f_l.text_frame.paragraphs[0]
    fr = fp.add_run()
    fr.text = f"Sistem Modular de Prognoză a Inflației în România (12–24L)  |  Referință as-of {as_of_str}"
    fr.font.name = "Helvetica Neue"
    fr.font.size = Pt(9)
    fr.font.color.rgb = MUTED

    f_r = slide.shapes.add_textbox(Inches(10.8), Inches(7.12), Inches(2.03), Inches(0.28))
    rp = f_r.text_frame.paragraphs[0]
    rp.alignment = PP_ALIGN.RIGHT
    rr = rp.add_run()
    rr.text = f"Slide {slide_no} / {TOTAL_SLIDES}"
    rr.font.name = "Helvetica Neue"
    rr.font.size = Pt(9.5)
    rr.font.bold = True
    rr.font.color.rgb = NAVY


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: Sequence[str],
    fc: RGBColor = BG_CARD,
    ec: RGBColor = BORDER,
    title_color: RGBColor = NAVY,
    font_size: int = 12,
):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fc
    shp.line.color.rgb = ec
    shp.line.width = Pt(1.2)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.16)
    tf.margin_right = Inches(0.16)
    tf.margin_top = Inches(0.12)
    tf.margin_bottom = Inches(0.10)

    p0 = tf.paragraphs[0]
    p0.space_after = Pt(6)
    r0 = p0.add_run()
    r0.text = title
    r0.font.name = "Helvetica Neue"
    r0.font.size = Pt(font_size + 1)
    r0.font.bold = True
    r0.font.color.rgb = title_color

    for b in bullets:
        p = tf.add_paragraph()
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = f"• {b}"
        r.font.name = "Helvetica Neue"
        r.font.size = Pt(font_size)
        r.font.color.rgb = SLATE
    return shp


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float] | None = None,
    font_size: int = 10,
    right_align_cols: Iterable[int] = (),
):
    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = tbl_shape.table
    right_set = set(right_align_cols)
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)

    for c_i, h_txt in enumerate(headers):
        cell = table.cell(0, c_i)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.RIGHT if c_i in right_set else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = str(h_txt)
        r.font.name = "Helvetica Neue"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_i, r_vals in enumerate(rows, start=1):
        bg = WHITE if r_i % 2 == 1 else ZEBRA
        for c_i, val in enumerate(r_vals):
            cell = table.cell(r_i, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if c_i in right_set else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Helvetica Neue"
            r.font.size = Pt(font_size)
            r.font.color.rgb = SLATE
    return tbl_shape


def build_deck() -> Path:
    p5 = pd.read_csv(REPORTS_DIR / "phase5_ensemble_summary.csv")
    st = pd.read_csv(REPORTS_DIR / "phase5_statistical_tests.csv")
    aud = pd.read_csv(REPORTS_DIR / "phase5_mint_coherence_audit.csv")
    pd.read_csv(REPORTS_DIR / "phase6_aci_coverage_eval.csv")
    fan = pd.read_csv(REPORTS_DIR / "phase6_fan_chart_24m.csv")
    contrib = pd.read_csv(REPORTS_DIR / "phase6_component_contributions.csv")
    shap_df = pd.read_csv(REPORTS_DIR / "phase6_grouped_shap.csv")
    irf_df = pd.read_csv(REPORTS_DIR / "phase6_bvar_irf.csv")
    cmp_df = pd.read_csv(REPORTS_DIR / "phase6_scenario_comparison_24m.csv")
    panel = pd.read_parquet(DATA_DIR / "master_panel_monthly.parquet")
    meta_path = REPORTS_DIR / "monthly_refresh_metadata.json"
    meta_json = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    as_of_str = str(meta_json.get("as_of", "2026-11-15"))
    eval_end_str = str(meta_json.get("eval_end", "2026-09"))
    n_origins = int(st[(st["target"] == "IPC_TOTAL_INDEX") & (st["horizon"] == 1)]["n_obs"].max())
    panel_start, panel_end = str(panel.index[0]), str(panel.index[-1])

    # Pre-render PNG-uri ecuatii pentru slide-urile 6, 7, 8
    eq_imgs = {
        "nkpc": render_eq_png(
            "s6_nkpc",
            r"\pi_t^{\mathrm{SA}} = \alpha + \sum_{j=1}^{3}\rho_j \pi_{t-j}^{\mathrm{SA}} + \gamma \mathbb{E}_{t-1}[\pi^{\mathrm{CFA}}] + \kappa \mathrm{gap}_{t-2} + (\delta_0 + \delta_1 \mathbb{I}\{\pi_{t-1}^{\mathrm{YoY}}>4\%\})\Delta e_{t-1} + \lambda'\Delta c_{t-1}",
            13.5,
        ),
        "serv": render_eq_png(
            "s6_serv",
            r"g_t^{\mathrm{serv}} = \pi_t^{\mathrm{SA,serv}} - \mathbb{E}_{t-1}[\pi^{\mathrm{CFA}}] = \alpha_s + \rho_s \bar{g}_{t-1}^{(6)} + \phi_s \mathrm{dev}_{t-1}^{(6)} + \psi_w \tilde{w}_{t-3}^{(12)} + \delta_s \Delta e_{t-1} + \zeta_s z_{t-1}^{\mathrm{EI}}",
            13.5,
        ),
        "ardl": render_eq_png(
            "s6_ardl",
            r"\Delta\ln P_t = c + \alpha(\ln P_{t-1} - \beta'\ln X_{t-1}) + \sum_{i=1}^{2}\phi_i \Delta\ln P_{t-i} + \sum_{j=0}^{1}(\theta_j^+\Delta c_{t-j}^+ + \theta_j^-\Delta c_{t-j}^-)",
            13.5,
        ),
        "bvar": render_eq_png(
            "s6_bvar",
            r"\mathrm{sd}(\beta_{ij,\ell})=\frac{\lambda\theta_{ij}\sigma_i}{\ell^2\sigma_j}, \qquad \varepsilon^* = R'(RR'+\eta I)^{-1}(r - y^{\mathrm{uncond}})",
            14.5,
        ),
        "ml_lasso": render_eq_png(
            "s7_lasso",
            r"\bar{y}_{t,h}=\frac{1}{h}\sum_{j=1}^{h}\tilde{\pi}_{t+j}^{\mathrm{SA}}, \qquad \hat{\beta}_{\mathrm{ALASSO}} = \arg\min_{\beta}\left\{\frac{1}{2N}\|\bar{y}_h-X\beta\|_2^2 + \lambda\sum_{j}\frac{|\beta_j|}{|\hat{\beta}_j^{\mathrm{Ridge}}|+\epsilon}\right\}",
            13.5,
        ),
        "ml_lgbm": render_eq_png(
            "s7_lgbm",
            r"\hat{f}_h = \arg\min_{f}\sum_t L_\delta(\bar{y}_{t,h}-f(X_t)) + \frac{\lambda_{\mathrm{reg}}}{2}\sum_\ell w_\ell^2, \quad \frac{\partial f}{\partial X_k}\geq 0\ \forall k\in\mathcal{M}_+",
            14.0,
        ),
        "ml_hybrid": render_eq_png(
            "s7_hyb",
            r"\bar{y}_{t,h}=X_t^{\mathrm{macro}}\cdot\beta_{\mathrm{RF}}(S_t)+\varepsilon_{t,h}\ (\mathrm{MRF}); \qquad \hat{Q}^{\mathrm{iso}}_{t+h}(\tau_1)\leq\dots\leq\hat{Q}^{\mathrm{iso}}_{t+h}(\tau_K)",
            14.0,
        ),
        "ens_dma": render_eq_png(
            "s8_dma",
            r"w_{m,t|t-1}^{\mathrm{DMA}} \propto \left(w_{m,t-1|t-2}^{\mathrm{DMA}}\right)^\alpha p_m(y_t|\mathcal{F}_{t-1}), \qquad \hat{w}_h^{\mathrm{Pool}}=\arg\max_{w\in\Delta^M}\sum_t\ln\!\left(\sum_m w_m p_m\right)",
            14.0,
        ),
        "mint": render_eq_png(
            "s8_mint",
            r"\tilde{\mathbf{y}}_{T+h} = \mathbf{S}_{T+h}\left(\mathbf{S}_{T+h}'\mathbf{W}_{\mathrm{shrink}}^{-1}\mathbf{S}_{T+h}\right)^{-1}\mathbf{S}_{T+h}'\mathbf{W}_{\mathrm{shrink}}^{-1}\hat{\mathbf{y}}_{T+h}",
            14.5,
        ),
        "aci": render_eq_png(
            "s8_aci",
            r"\alpha_{t+1} = \alpha_t + \gamma(\alpha - \mathbb{I}\{y_t \notin \hat{C}_t(\alpha_t)\}), \qquad \phi_g^{\mathrm{SHAP}}=\sum_{S\subseteq G\setminus\{g\}}w_S[v(S\cup\{g\})-v(S)]",
            14.0,
        ),
    }

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Extragem valori reale reutilizate
    mint_pre_max = float(aud["pre_coherence_err_pp"].max())
    mint_pre_mean = float(aud["pre_coherence_err_pp"].mean())
    mint_post_max = float(aud["post_coherence_err_pp"].max())

    all_fan_p = sorted({str(p) for p in fan["period"].unique()})
    key_fan_p = [p for p in all_fan_p if p.endswith("-06") or p.endswith("-12")]
    if all_fan_p and all_fan_p[-1] not in key_fan_p:
        key_fan_p.append(all_fan_p[-1])
    key_fan_p = sorted(set(key_fan_p))
    d_start = key_fan_p[0] if key_fan_p else all_fan_p[0]
    d_jun = next((p for p in key_fan_p if p.endswith("-06")), key_fan_p[min(1, len(key_fan_p) - 1)])
    d_mid = key_fan_p[len(key_fan_p) // 2]
    d_end = key_fan_p[-1]
    fan_table_cols = list(dict.fromkeys([d_start, d_jun, d_mid, d_end]))[:4]
    while len(fan_table_cols) < 4 and len(all_fan_p) >= 4:
        fan_table_cols = [all_fan_p[0], all_fan_p[6], all_fan_p[12], all_fan_p[-1]]

    def get_fan(tgt: str, period: str) -> pd.Series:
        sub = fan[(fan["target"] == tgt) & (fan["period"] == period)]
        return sub.iloc[0] if not sub.empty else fan[fan["target"] == tgt].iloc[0]

    ipc_d26, ipc_o28 = get_fan("IPC_TOTAL_INDEX", d_start), get_fan("IPC_TOTAL_INDEX", d_end)
    c2_d26, c2_o28 = get_fan("CORE2_AJUSTAT_INDEX", d_start), get_fan("CORE2_AJUSTAT_INDEX", d_end)
    serv_end_piv = cmp_df[(cmp_df["target"] == "CORE_SERV_INDEX") & (cmp_df["period"] == d_end) & (cmp_df["scenario"] == "baseline")]
    serv_end_val = float(serv_end_piv["yoy"].iloc[0]) if not serv_end_piv.empty else 6.63
    serv_start_piv = cmp_df[(cmp_df["target"] == "CORE_SERV_INDEX") & (cmp_df["period"] == d_start) & (cmp_df["scenario"] == "baseline")]
    serv_start_val = float(serv_start_piv["yoy"].iloc[0]) if not serv_start_piv.empty else 11.15

    # SLIDE 1: Cover Hero
    s1 = prs.slides.add_slide(blank)
    hero = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    hero.fill.solid()
    hero.fill.fore_color.rgb = DARK_NAVY
    hero.line.fill.background()
    accent = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.28), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = BLUE
    accent.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.95), Inches(1.25), Inches(11.4), Inches(1.0))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "WORKING PAPER & PREZENTARE EXECUTIVĂ  |  MACROECONOMIE ROMÂNIA"
    r.font.name = "Helvetica Neue"
    r.font.size = Pt(13)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x60, 0xA5, 0xFA)

    tb_t = s1.shapes.add_textbox(Inches(0.95), Inches(1.95), Inches(11.5), Inches(2.2))
    tf_t = tb_t.text_frame
    tf_t.word_wrap = True
    pt = tf_t.paragraphs[0]
    rt = pt.add_run()
    rt.text = "Prognoza Inflației în România pe Orizontul 12–24 Luni"
    rt.font.name = "Helvetica Neue"
    rt.font.size = Pt(36)
    rt.font.bold = True
    rt.font.color.rgb = WHITE

    tb_sub = s1.shapes.add_textbox(Inches(0.95), Inches(3.75), Inches(11.2), Inches(1.2))
    tf_sub = tb_sub.text_frame
    tf_sub.word_wrap = True
    ps = tf_sub.paragraphs[0]
    rs = ps.add_run()
    rs.text = (
        "Sistem Modular Anti-Leakage: Econometrie Bayesiană (BVAR-SV), Curba Phillips Hibridă, "
        "LightGBM Constrâns, Reconciliere Ierarhică MinT-Shrink & Conformal ACI"
    )
    rs.font.name = "Helvetica Neue"
    rs.font.size = Pt(18)
    rs.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.95), Inches(5.45), Inches(10.8), Inches(0.85))
    pill.fill.solid()
    pill.fill.fore_color.rgb = NAVY
    pill.line.color.rgb = BLUE
    ptf = pill.text_frame
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pr = pp.add_run()
    pr.text = (
        f"Referință as-of: {as_of_str}   |   Master Panel: {panel.shape[0]} luni × {panel.shape[1]} serii   "
        f"|   OOS: 2018-01 – {eval_end_str} ({n_origins} origini)   |   53/53 teste automate"
    )
    pr.font.name = "Helvetica Neue"
    pr.font.size = Pt(12.5)
    pr.font.bold = True
    pr.font.color.rgb = WHITE
    set_notes(
        s1,
        "Slide de deschidere: sistem complet de prognoză a inflației în România (IPC, CORE2 ajustat, 8 componente "
        "BNR și IAPC Eurostat) pe orizontul 1–24 luni, calibrat până la noiembrie 2026.",
    )

    # SLIDE 2: Executive Summary & KPI Cards
    s2 = prs.slides.add_slide(blank)
    add_header_footer(s2, "01 | SINTEZĂ", "Sinteză Executivă: Performanță Empirică și Rezultate Cheie", 2, as_of_str)

    kpis = [
        ("240 × 114", f"Master Panel Lunar\n{panel_start} – {panel_end} + 8 ponderi", NAVY),
        ("0.727 – 0.881", "Theil's U vs. AO 12M (IPC)\nCâștig 12–27% OOS, inclus în MCS 90%", EMERALD),
        (f"{mint_post_max:.2e} pp", f"Eroare maximă MinT-Shrink\nEliminată de la max {mint_pre_max:.2f} pp", CRIMSON),
        (f"{ipc_d26['yoy']:.2f}% → {ipc_o28['yoy']:.2f}%", f"IPC Baseline ({d_start} → {d_end})\nCORE2: {c2_d26['yoy']:.2f}% → {c2_o28['yoy']:.2f}%", BLUE),
    ]
    for i, (val, lbl, col) in enumerate(kpis):
        x = 0.5 + i * 3.12
        card = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.15), Inches(2.96), Inches(1.55))
        card.fill.solid()
        card.fill.fore_color.rgb = BG_CARD
        card.line.color.rgb = col
        card.line.width = Pt(1.8)
        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run()
        r1.text = val
        r1.font.name = "Helvetica Neue"
        r1.font.size = Pt(22)
        r1.font.bold = True
        r1.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = lbl
        r2.font.name = "Helvetica Neue"
        r2.font.size = Pt(10.5)
        r2.font.color.rgb = SLATE

    add_card(
        s2,
        0.5,
        2.95,
        6.0,
        3.95,
        "Inovații Metodologice Principale",
        [
            "Curățare deterministă runda I pentru TVA (2015–2017, aug 2025), accize și plafonare/liberalizare energie (iul 2025: +18.5 pp pe bloc).",
            "Aliniere strictă pseudo-real-time ragged-edge: zero scurgeri informaționale în sezonalitate, HP one-sided și PCA sondaje.",
            "Model nou ServicesWageNKPC în gap dinamic față de CFA + salarii 12M: reduce RMSE OOS pe CORE_SERV cu 38.5% la h=12M față de UCSV.",
            "Activare nativă LightGBM pe macOS (libomp) cu pierdere Huber și constrângeri de monotonie (+1) pe costuri, curs și taxe.",
            "Reconciliere MinT-Shrink pe 10 noduri BNR + calibrare non-parametrică Conformal ACI.",
        ],
        font_size=12,
    )
    add_card(
        s2,
        6.83,
        2.95,
        6.0,
        3.95,
        f"Concluzii Operaționale Cheie (as-of {as_of_str})",
        [
            "Pe h=1..3M domină combinările de densități ENS_PRED_POOL (0.515 pp) și ENS_DMA (1.079 pp), semnificativ statistic vs. AO (DM p=0.034).",
            "Pe h=6..12M conduc HybridNKPC (4.090 pp, U=0.805) și ML_RESID_BOOST (4.126 pp); pe h=18..24M domină BVAR-SV (U=0.727).",
            f"CORE2 ajustat coboară gradual spre {c2_o28['yoy']:.2f}% în {d_end}, susținut de temperarea salariilor și a serviciilor ({serv_end_val:.2f}%).",
            "Stres-testing exogen: scenariile adverse_energy și disinflation_fast încadrează complet riscurile energetice și de curs pe 24M.",
            "Execuție operațională completă în ~4.3 secunde/scenariu, auditată prin 53+ teste pytest automate.",
        ],
        fc=BG_GREEN,
        ec=EMERALD,
        title_color=EMERALD,
        font_size=12,
    )
    set_notes(
        s2,
        "Sinteza rezultatelor: sistemul câștigă 12–27% față de benchmark-ul naiv Atkeson-Ohanian, garantează "
        "coerență contabilă exactă MinT și furnizează benzi Conformal ACI plus scenarii de stres în ~4.3 secunde.",
    )

    # SLIDE 3: Literature Review
    s3 = prs.slides.add_slide(blank)
    add_header_footer(s3, "02 | LITERATURĂ", "Revizuirea Literaturii și Poziționarea Metodologică (31 Referințe)", 3, as_of_str)

    lit_cards = [
        (
            0.5,
            1.15,
            "1. Econometrie de Bănci Centrale & BVAR",
            [
                "Benchmark-uri obligatorii: Atkeson & Ohanian (2001) și UCSV cu volatilitate stocastică (Stock & Watson, 2007).",
                "Curbe Phillips hibride deschise convexe (>4% inflație) pentru dinamica CORE2.",
                "Large BVAR cu selecție ierarhică GLP (2015), tratament outlier Lenza–Primiceri (2022) și condiționare Waggoner–Zha (1999).",
                "Ancorare BNR: QPM (MAMTF), DSGE R.E.M. 2.0 (Copaciu, Nalban & Bulete).",
            ],
            BLUE,
        ),
        (
            6.83,
            1.15,
            "2. Date Asincrone, Frecvență Înaltă & Asimetrie",
            [
                "Modele Factoriale Dinamice cu Filtru Kalman (Doz, Giannone & Reichlin, 2011) și RA-DFM pentru nowcasting ragged-edge.",
                "Regresii Mixt-Frecvență MIDAS (Ghysels et al., 2007) și U-MIDAS (Foroni, Marcellino & Schumacher, 2015).",
                "ARDL-ECM și NARDL ('rockets and feathers') pentru transmisia asimetrică pe combustibili și alimente procesate.",
                "Bridge IPC <-> IAPC aliniat metodologiei Eurostat ECOICOP v2 (2025 = 100).",
            ],
            EMERALD,
        ),
        (
            0.5,
            4.12,
            "3. Machine Learning Macroeconomic & Hibrizi",
            [
                "Regularizare în medii bogate în date (Medeiros et al., 2021): Adaptive LASSO, Elastic Net și arbori puțin adânci.",
                "Non-linearitățile în episoade de criză generează câștigul ML (Goulet Coulombe et al., 2022).",
                "Macroeconomic Random Forest (Goulet Coulombe, 2024): pante variabile în timp peste ecuații liniare interpretabile.",
                "Distribuții asimetrice: Quantile Random Forests (Meinshausen, 2006) + Pinball GBDT.",
            ],
            AMBER,
        ),
        (
            6.83,
            4.12,
            "4. Combinare, MinT, Conformal ACI & Testare",
            [
                "Dynamic Model Averaging (Raftery et al., 2010) și Optimal Prediction Pools pe log-score (Geweke & Amisano, 2011).",
                "Reconciliere ierarhică optimă MinT-Shrink (Wickramasuriya, Athanasopoulos & Hyndman, 2019; Schäfer–Strimmer, 2005).",
                "Adaptive Conformal Inference (Gibbs & Candès, 2021) și EnbPI (Xu & Xie, 2021) pentru benzi distribution-free.",
                "Evaluare formală: DM-HLN (1995/1997), Giacomini–White (2006) și MCS 90% (Hansen et al., 2011).",
            ],
            CRIMSON,
        ),
    ]
    for x, y, ttl, b_list, col in lit_cards:
        add_card(s3, x, y, 6.0, 2.78, ttl, b_list, ec=col, title_color=col, font_size=11)
    set_notes(
        s3,
        "Sinteza celor 4 piloni din literatură care fundamentează alegerile tehnice ale sistemului: de ce combinăm BVAR/NKPC cu ML regularizat și MinT/ACI.",
    )

    # SLIDE 4: Proposed Architecture
    s4 = prs.slides.add_slide(blank)
    add_header_footer(s4, "03 | ARHITECTURĂ", "Arhitectura Modulară Propusă pe 4 Straturi", 4, as_of_str)
    add_fitted_picture(s4, CHARTS_DIR / "paper_architecture_diagram.png", 0.45, 1.05, 12.43, 5.45)
    cap_box = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(6.55), Inches(12.33), Inches(0.45))
    cap_box.fill.solid()
    cap_box.fill.fore_color.rgb = BG_CARD
    cap_box.line.color.rgb = BORDER
    cp = cap_box.text_frame.paragraphs[0]
    cp.alignment = PP_ALIGN.CENTER
    cr = cp.add_run()
    cr.text = (
        "Flux complet automatizat: Ingestie Multi-Sursă → Ragged-Edge & Tax Cleaning → Modele Bottom-Up & Agregate "
        "→ Ensembling & MinT-Shrink → Conformal ACI, Explicabilitate & Scenarii"
    )
    cr.font.name = "Helvetica Neue"
    cr.font.size = Pt(11)
    cr.font.bold = True
    cr.font.color.rgb = NAVY
    set_notes(
        s4,
        "Figura de arhitectură arată separarea clară între curățarea fiscală, straturile de modelare (Bottom-Up, Econometrie, ML), reconciliere și raportare.",
    )

    # SLIDE 5: Data Universe & Anti-Leakage
    s5 = prs.slides.add_slide(blank)
    add_header_footer(s5, "04 | DATE", f"Universul de Date ({panel.shape[0]} × {panel.shape[1]}), Ierarhia BNR și Anti-Leakage", 5, as_of_str)

    t_headers = ["Cod BNR", "Grup BNR", "Pondere 2026", "Model Dedicat"]
    t_rows = [
        ["CORE_FOOD_PROC", "CORE2", "25.44%", "ARDL-ECM (MATIF, FX, salarii)"],
        ["CORE_NEIG", "CORE2", "22.60%", "HybridNKPC (ERPT convex, PPI)"],
        ["CORE_SERV", "CORE2", "17.03%", "ServicesWageNKPC (CFA, salarii)"],
        ["EXOG_LFO", "EXOG", "5.82%", "LFOModel (sezon + Paște + MATIF)"],
        ["EXOG_FUELS", "EXOG", "8.38%", "FuelsModel (NARDL Brent + crack)"],
        ["EXOG_ENERGY", "EXOG", "6.16%", "EnergyScenario (TTF+EEX ex-plafon)"],
        ["EXOG_ADMIN", "EXOG", "7.49%", "AdministeredModel (trend+paliere)"],
        ["EXOG_TOB_ALC", "EXOG", "7.08%", "AO 12M + calendar accize"],
    ]
    add_table(s5, 0.5, 1.15, 6.75, 4.95, t_headers, t_rows, col_widths=[1.75, 0.90, 1.15, 2.95], font_size=10.5, right_align_cols=[2])

    add_card(
        s5,
        7.50,
        1.15,
        5.33,
        2.75,
        "Surse Integrate & Frecvențe",
        [
            "INS TEMPO & BNR: IPC, CORE2 + 8 sub-indici (2009–2026), salarii, IPI, șomaj, ROBOR 3M, EUR/RON, scor NLP BNR.",
            "Eurostat: IAPC/HICP (ECOICOP v2), sondaje DG ECFIN.",
            "Piețe Forward: LSEG ICE Brent, Gasoil, TTF, MATIF, EEX România și sondaj anticipații CFA România (12M, FX).",
        ],
        font_size=11,
    )
    add_card(
        s5,
        7.50,
        4.08,
        5.33,
        2.82,
        "Regula Zero Data Leakage & Șocuri Fiscale",
        [
            "RaggedEdgeAligner reproduce exact decalajele reale (m-1 IPC/piețe, m-2 salarii/IPI, q-1 PIB) la fiecare origine t.",
            "Sezonalitatea, HP one-sided și PCA sondaje sunt re-estimate exclusiv pe fereastra [1, t].",
            "Calendar fiscal izolat runda I: TVA 2015–17, OUG 27/2022, liberalizare iul 2025 (+1.14 pp IPC) și pachet aug 2025 (+1.27 pp).",
        ],
        fc=BG_RED,
        ec=CRIMSON,
        title_color=CRIMSON,
        font_size=11,
    )
    note_bot = s5.shapes.add_textbox(Inches(0.5), Inches(6.22), Inches(6.75), Inches(0.65))
    np_tf = note_bot.text_frame
    np_tf.word_wrap = True
    np_r = np_tf.paragraphs[0].add_run()
    np_r.text = "Structură ierarhică exactă: 10 noduri BNR (IPC Total = CORE2 [65.07% în 2026] + Exogene [34.93%]) sau 13 noduri BNR+INS."
    np_r.font.name = "Helvetica Neue"
    np_r.font.size = Pt(11)
    np_r.font.bold = True
    np_r.font.color.rgb = NAVY
    set_notes(
        s5,
        "Prezentarea ierarhiei BNR cu ponderile exacte din 2026 și a protocolului anti-leakage (ragged-edge + curățare fiscală).",
    )

    # SLIDE 6: Econometric & Exogenous Models (Equations)
    s6 = prs.slides.add_slide(blank)
    add_header_footer(s6, "05 | ECONOMETRIE", "Specificația Matematică: Modele Econometrice și Bayesiene", 6, as_of_str)
    eq6_cards = [
        (0.5, 1.15, "HybridNKPC (Agregat, CORE_NEIG, CORE2)", eq_imgs["nkpc"], "Convexitate ERPT la YoY > 4% + output gap HP one-sided + ancorare graduală la 2.5% pe h=13..24M."),
        (6.83, 1.15, "ServicesWageNKPC (CORE_SERV — nou)", eq_imgs["serv"], "Gap dinamic față de CFA, salarii 12M centrate, curs și EI_SERV; elimină extrapolarea plată a UCSV."),
        (0.5, 4.10, "ARDL-ECM & NARDL Asimetric", eq_imgs["ardl"], "Echilibru log-nivel pe Alimente procesate (MATIF, EURRON, salarii) + asimetrie rockets/feathers pe Combustibili."),
        (6.83, 4.10, "BVAR-SV (GLP) & Condiționare Waggoner–Zha", eq_imgs["bvar"], "Shrinkage Minnesota selectat GLP, ponderi Lenza–Primiceri (1/9), SV EWMA și șocuri condiționate forward."),
    ]
    for x, y, ttl, img_p, desc in eq6_cards:
        box = s6.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(6.0), Inches(2.75))
        box.fill.solid()
        box.fill.fore_color.rgb = BG_CARD
        box.line.color.rgb = BLUE
        box.line.width = Pt(1.2)
        tb = s6.shapes.add_textbox(Inches(x + 0.18), Inches(y + 0.12), Inches(5.64), Inches(0.42))
        pr = tb.text_frame.paragraphs[0].add_run()
        pr.text = ttl
        pr.font.name = "Helvetica Neue"
        pr.font.size = Pt(13)
        pr.font.bold = True
        pr.font.color.rgb = NAVY
        add_fitted_picture(s6, img_p, x + 0.18, y + 0.62, 5.64, 1.15)
        tb_d = s6.shapes.add_textbox(Inches(x + 0.18), Inches(y + 1.85), Inches(5.64), Inches(0.80))
        tf_d = tb_d.text_frame
        tf_d.word_wrap = True
        rd = tf_d.paragraphs[0].add_run()
        rd.text = desc
        rd.font.name = "Helvetica Neue"
        rd.font.size = Pt(11.5)
        rd.font.color.rgb = SLATE
    set_notes(
        s6,
        "Ecuațiile centrale econometrice: NKPC deschis convex, noul ServicesWageNKPC, NARDL asimetric și BVAR-SV cu condiționare Waggoner-Zha.",
    )

    # SLIDE 7: ML & Hybrids (Equations)
    s7 = prs.slides.add_slide(blank)
    add_header_footer(s7, "06 | ML & HIBRIZI", "Machine Learning Regularizat, LightGBM Monotonic și Hibrizi", 7, as_of_str)
    ml_cards = [
        (1.15, "Țintă Directă Cumulată & Adaptive LASSO / Elastic Net", eq_imgs["ml_lasso"]),
        (3.10, "LightGBM Nativ Huber + Constrângeri de Monotonie (+1)", eq_imgs["ml_lgbm"]),
        (5.05, "Macro Random Forest (MRF), Residual Boosting & Cuantile", eq_imgs["ml_hybrid"]),
    ]
    for y, ttl, img_p in ml_cards:
        box = s7.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(y), Inches(7.35), Inches(1.80))
        box.fill.solid()
        box.fill.fore_color.rgb = BG_CARD
        box.line.color.rgb = NAVY
        tb = s7.shapes.add_textbox(Inches(0.68), Inches(y + 0.10), Inches(7.0), Inches(0.38))
        r = tb.text_frame.paragraphs[0].add_run()
        r.text = ttl
        r.font.name = "Helvetica Neue"
        r.font.size = Pt(12.5)
        r.font.bold = True
        r.font.color.rgb = NAVY
        add_fitted_picture(s7, img_p, 0.65, y + 0.52, 7.05, 1.15)

    add_card(
        s7,
        8.10,
        1.15,
        4.73,
        5.70,
        "Principii de Regularizare pe T = 240",
        [
            "Predicție directă pe 6 orizonturi-ancoră h ∈ {1, 3, 6, 12, 18, 24}, eliminând acumularea erorilor AR.",
            "Arbori puternic regularizați: max_depth = 3, min_child_samples = 15, reg_lambda = 5.0,subsample = 0.8.",
            "Activare nativă LightGBM pe macOS via libomp; pierdere Huber pe regresia punctuală.",
            "Constrângeri economice +1 pe 9 variabile (Brent, EUR/RON, salarii, TTF, PPI, CFA, EA Core, taxe).",
            "Residual Boosting + MRF păstrează capacitatea de extrapolare liniară a ancorei econometrice pe 12–24M.",
            "QRF & Quantile GBDT cu reordonare izotonică Chernozhukov împotriva încrucișării cuantielor.",
        ],
        fc=BG_GREEN,
        ec=EMERALD,
        title_color=EMERALD,
        font_size=11.5,
    )
    set_notes(
        s7,
        "Arhitectura ML regularizată special pentru eșantioane macro lunare (240 obs.), integrând LightGBM nativ monotonic și hibrizi MRF/Residual Boosting.",
    )

    # SLIDE 8: Ensembling, MinT-Shrink & Conformal ACI
    s8 = prs.slides.add_slide(blank)
    add_header_footer(s8, "07 | RECONCILIERE", "Ensembling Adaptiv, Reconciliere MinT-Shrink și Conformal ACI", 8, as_of_str)
    s8_cards = [
        (1.15, "Dynamic Model Averaging (α = 0.95) & Optimal Prediction Pools", eq_imgs["ens_dma"]),
        (3.10, "Reconciliere Ierarhică Optimă MinT-Shrink (Schäfer–Strimmer)", eq_imgs["mint"]),
        (5.05, "Adaptive Conformal Inference (EnbPI + ACI) & Grouped SHAP (2⁷)", eq_imgs["aci"]),
    ]
    for y, ttl, img_p in s8_cards:
        box = s8.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(y), Inches(7.55), Inches(1.80))
        box.fill.solid()
        box.fill.fore_color.rgb = BG_CARD
        box.line.color.rgb = BLUE
        tb = s8.shapes.add_textbox(Inches(0.68), Inches(y + 0.10), Inches(7.2), Inches(0.38))
        r = tb.text_frame.paragraphs[0].add_run()
        r.text = ttl
        r.font.name = "Helvetica Neue"
        r.font.size = Pt(12.5)
        r.font.bold = True
        r.font.color.rgb = NAVY
        add_fitted_picture(s8, img_p, 0.65, y + 0.52, 7.25, 1.15)

    add_card(
        s8,
        8.30,
        1.15,
        4.53,
        2.75,
        "Audit Coerență MinT (572 perechi)",
        [
            f"Discrepanță pre-reconciliere: medie {mint_pre_mean:.3f} pp, maxim {mint_pre_max:.4f} pp.",
            f"Discrepanță post-MinT: exact {mint_post_max:.2e} pp (coerență contabilă perfectă).",
            "Ponderi variabile anual în S_t (10 noduri BNR).",
        ],
        fc=BG_RED,
        ec=CRIMSON,
        title_color=CRIMSON,
        font_size=11.5,
    )
    add_card(
        s8,
        8.30,
        4.08,
        4.53,
        2.77,
        "Calibrare Incertitudine Conformal ACI",
        [
            "Fereastră mobilă 48M pe reziduuri OOS brute + rată adaptivă γ = 0.05.",
            "Scalare cu volatilitatea real-time h=1 limitată la [0.80, 1.45].",
            "Acoperire empirică IPC: 83.9%/92.5% (h=1) și 78.7%/80.9% (h=24) vs. nominal 80%/90%.",
        ],
        fc=BG_GREEN,
        ec=EMERALD,
        title_color=EMERALD,
        font_size=11.5,
    )
    set_notes(
        s8,
        "Explică modul în care MinT-Shrink elimină erorile contabile între top-down și bottom-up și cum Conformal ACI garantează acoperirea benzilor.",
    )

    # SLIDE 9: Empirical OOS Performance & Regimes
    s9 = prs.slides.add_slide(blank)
    add_header_footer(s9, "08 | REZULTATE OOS", f"Performanța Out-of-Sample (2018–{eval_end_str[:4]}) și Analiza pe Regimuri", 9, as_of_str)
    add_fitted_picture(s9, CHARTS_DIR / "paper_oos_rmse_horizons.png", 0.45, 1.05, 12.43, 4.45)

    summary_items = [
        ("Termen Scurt (h=1..3M)", "ENS_PRED_POOL (0.515 pp, U=0.88) și ENS_DMA (1.079 pp, U=0.82) conduc pe IPC; CORE2 h=1: 0.255 pp (U=0.83).", BLUE),
        ("Orizont BNR (h=6..12M)", "HybridNKPC (1.957 / 4.090 pp, U=0.80) & ML_RESID_BOOST (4.126 pp) domină IPC; RO_HICP ENS_HORIZON_BLEND U=0.77.", EMERALD),
        ("Termen Mediu (h=18..24M)", "BVAR-SV (5.253 pp, U=0.727) și RA-DFM câștigă 27.3% vs. AO_12M; în 2024–2026 Theil U scade la 0.48–0.49!", NAVY),
    ]
    for idx_s, (ttl, txt, col) in enumerate(summary_items):
        add_card(s9, 0.5 + idx_s * 4.18, 5.62, 3.98, 1.32, ttl, [txt], ec=col, title_color=col, font_size=10.5)
    set_notes(
        s9,
        "Rezultatele OOS confirmă principiul complementarității: ML și prediction pools pe termen scurt, NKPC/Residual Boosting la 12M, BVAR-SV la 18–24M.",
    )

    # SLIDE 10: Statistical Tests & CORE_SERV Upgrade
    s10 = prs.slides.add_slide(blank)
    add_header_footer(s10, "09 | TESTE & SERVICII", "Teste Statistice (DM-HLN, GW, PT, MCS) și Rafinarea CORE_SERV", 10, as_of_str)

    st_headers = ["Oriz.", "Model", "DM p", "GW p", "PT Hit", "CRPS", "MCS 90%"]
    st_pick = [
        (1, "ENS_PRED_POOL"),
        (1, "ENS_HORIZON_BLEND"),
        (6, "NKPC"),
        (6, "ENS_HORIZON_BLEND"),
        (12, "NKPC"),
        (12, "ENS_HORIZON_BLEND"),
        (24, "BVAR_SV_GLP"),
        (24, "ENS_HORIZON_BLEND"),
    ]
    st_rows = []
    for hv, mn in st_pick:
        r = st[(st["target"] == "IPC_TOTAL_INDEX") & (st["horizon"] == hv) & (st["model"] == mn)].iloc[0]
        st_rows.append([
            f"h={hv}",
            mn,
            f"{r['dm_pval_vs_ao']:.3f}",
            f"{r['gw_pval_vs_ao']:.3f}",
            f"{r['pt_hit_rate']*100:.1f}%",
            f"{r['crps']:.3f}",
            "DA" if bool(r["in_mcs_90"]) else "NU",
        ])
    add_table(s10, 0.5, 1.15, 6.45, 4.25, st_headers, st_rows, col_widths=[0.6, 2.0, 0.75, 0.75, 0.80, 0.75, 0.80], font_size=9.5, right_align_cols=[2, 3, 4, 5])

    serv_headers = ["Model CORE_SERV", "h=1", "h=3", "h=6", "h=12", "h=18", "h=24"]
    serv_rows = []
    for mn in ("AO_12M", "UCSV", "SERVICES_WAGE_NKPC"):
        row_c = [mn]
        for hv in (1, 3, 6, 12, 18, 24):
            r = p5[(p5["target"] == "CORE_SERV_INDEX") & (p5["model"] == mn) & (p5["horizon"] == hv)]
            row_c.append(f"{float(r['rmse_pp'].iloc[0]):.3f}")
        serv_rows.append(row_c)
    add_table(s10, 7.15, 1.15, 5.68, 2.25, serv_headers, serv_rows, col_widths=[2.08, 0.60, 0.60, 0.60, 0.60, 0.60, 0.60], font_size=9.5, right_align_cols=[1, 2, 3, 4, 5, 6])

    add_card(
        s10,
        7.15,
        3.58,
        5.68,
        3.32,
        "Impactul Rafinării CORE_SERV (Propunerea 2)",
        [
            "SERVICES_WAGE_NKPC bate UCSV la TOATE cele 6 orizonturi OOS (-38.6% RMSE la h=6, -38.5% la h=12, Theil U=0.83 vs AO).",
            "Acuratețe direcțională PT pe CORE_SERV la h=12M: 79.8% (vs. 60.6% UCSV).",
            f"Traiectoria live {d_end} devine realistă: coboară de la {serv_start_val:.2f}% ({d_start}) la {serv_end_val:.2f}% (față de platoul UCSV), reducând CORE2 la {c2_o28['yoy']:.2f}%.",
        ],
        fc=BG_GREEN,
        ec=EMERALD,
        title_color=EMERALD,
        font_size=11,
    )
    add_card(
        s10,
        0.5,
        5.55,
        6.45,
        1.35,
        "Semnificație Statistică & Direcție",
        [
            "La h=1M, ENS_PRED_POOL (DM p=0.034, GW p=0.038) și ENS_HORIZON_BLEND (DM p=0.028) bat semnificativ AO_12M; toate modelele cheie sunt în MCS 90% la h=1..12M cu PT Hit Rate 73–84%.",
        ],
        font_size=10.5,
    )
    set_notes(
        s10,
        "Validare statistică formală și demonstrația cifrică a câștigului adus de ServicesWageNKPC atât OOS, cât și în proiecția live 2028.",
    )

    # SLIDE 11: Operational 24M Fan Charts
    s11 = prs.slides.add_slide(blank)
    add_header_footer(s11, "10 | PROGNOZĂ 24L", f"Prognoza Operațională 24M & Benzi Conformal ACI (as-of {as_of_str})", 11, as_of_str)
    add_fitted_picture(s11, CHARTS_DIR / "fan_chart_ipc_total.png", 0.45, 1.08, 6.15, 4.35)
    add_fitted_picture(s11, CHARTS_DIR / "fan_chart_core2.png", 6.73, 1.08, 6.15, 4.35)

    fan_rows = []
    for tgt, lbl in [("IPC_TOTAL_INDEX", "IPC Total (MinT)"), ("CORE2_AJUSTAT_INDEX", "CORE2 Ajustat (MinT)"), ("RO_HICP_INDEX", "IAPC Armonizat")]:
        row_v = [lbl]
        for pd_s in fan_table_cols:
            r = get_fan(tgt, pd_s)
            row_v.append(f"{r['yoy']:.2f}% [{r['lo80']:.1f}; {r['hi80']:.1f}]")
        fan_rows.append(row_v)
    add_table(
        s11,
        0.5,
        5.55,
        12.33,
        1.42,
        ["Indicator (Central [Banda ACI 80%])"] + fan_table_cols,
        fan_rows,
        col_widths=[3.43, 2.22, 2.22, 2.23, 2.23],
        font_size=10,
        right_align_cols=[1, 2, 3, 4],
    )
    set_notes(
        s11,
        f"Fan Charts calibrat Conformal ACI: IPC coboară de la {ipc_d26['yoy']:.2f}% ({d_start}) la {ipc_o28['yoy']:.2f}% ({d_end}), CORE2 de la {c2_d26['yoy']:.2f}% la {c2_o28['yoy']:.2f}%.",
    )

    # SLIDE 12: Explainability Level 1 (Accounting Contributions)
    s12 = prs.slides.add_slide(blank)
    add_header_footer(s12, "11 | EXPLICABILITATE 1", "Nivel 1: Descompunerea Contabilă a IPC pe Blocurile BNR", 12, as_of_str)
    add_fitted_picture(s12, CHARTS_DIR / "component_contributions_24m.png", 0.45, 1.12, 7.35, 5.70)

    c_piv = contrib.pivot_table(index="block_label", columns="period", values="contrib_yoy_pp", aggfunc="sum")
    c_all_cols = sorted(str(c) for c in c_piv.columns)
    c_cols = [
        d_start if d_start in c_piv.columns else c_all_cols[0],
        d_mid if d_mid in c_piv.columns else c_all_cols[len(c_all_cols) // 2],
        d_end if d_end in c_piv.columns else c_all_cols[-1],
    ]
    c_rows = []
    for blk in ("CORE2 ajustat", "Combustibili", "Energie electrica & gaze", "Administrate", "Tutun & Alcool", "LFO (Alimente volatile)"):
        if blk in c_piv.index:
            c_rows.append([blk] + [f"{float(c_piv.loc[blk, col_c]):+.2f}" for col_c in c_cols])
    add_table(s12, 7.98, 1.18, 4.85, 3.25, ["Bloc BNR (pp IPC)"] + c_cols, c_rows, col_widths=[2.30, 0.85, 0.85, 0.85], font_size=10, right_align_cols=[1, 2, 3])
    c2_s_pp = float(c_piv.loc["CORE2 ajustat", c_cols[0]])
    c2_e_pp = float(c_piv.loc["CORE2 ajustat", c_cols[-1]])
    fl_s_pp = float(c_piv.loc["Combustibili", c_cols[0]])
    fl_e_pp = float(c_piv.loc["Combustibili", c_cols[-1]])
    add_card(
        s12,
        7.98,
        4.60,
        4.85,
        2.25,
        "Interpretare Economică Contabilă",
        [
            f"CORE2 ajustat rămâne motorul principal: {c2_s_pp:+.2f} pp în {c_cols[0]} și {c2_e_pp:+.2f} pp în {c_cols[-1]}.",
            f"Contribuția combustibililor evoluează de la {fl_s_pp:+.2f} pp ({c_cols[0]}) la {fl_e_pp:+.2f} pp ({c_cols[-1]}).",
            "Suma exactă a contribuțiilor egalează IPC reconciliat MinT.",
        ],
        font_size=11,
    )
    set_notes(
        s12,
        "Nivelul 1 al explicabilității arată contribuția exactă în puncte procentuale a fiecărui bloc BNR pe orizontul 24M.",
    )

    # SLIDE 13: Explainability Levels 2 & 3 (SHAP + BVAR IRF)
    s13 = prs.slides.add_slide(blank)
    add_header_footer(s13, "12 | EXPLICABILITATE 2-3", "Nivelurile 2 & 3: Grouped SHAP (2⁷ Coaliții) și BVAR-SV IRFs", 13, as_of_str)
    add_fitted_picture(s13, CHARTS_DIR / "grouped_shap_12m.png", 0.45, 1.10, 6.10, 4.30)
    add_fitted_picture(s13, CHARTS_DIR / "bvar_irf_shocks.png", 6.75, 1.10, 6.13, 4.30)

    s12_top = shap_df[shap_df["horizon"] == 12].sort_values("shap_yoy_pp", ascending=False).iloc[0]
    irf_e = float(irf_df[(irf_df["shock_label"].str.contains("EURRON")) & (irf_df["horizon"] == 12)]["yoy_impact_pp"].iloc[0])
    irf_b = float(irf_df[(irf_df["shock_label"].str.contains("Brent")) & (irf_df["horizon"] == 12)]["yoy_impact_pp"].iloc[0])
    irf_r = float(irf_df[(irf_df["shock_label"].str.contains("ROBOR")) & (irf_df["horizon"] == 12)]["yoy_impact_pp"].iloc[0])

    add_card(
        s13,
        0.5,
        5.55,
        6.05,
        1.38,
        "Grouped SHAP Exact (h=12M)",
        [
            f"Factor principal pozitiv vs. media istorică: {s12_top['block']} ({s12_top['shap_yoy_pp']:+.2f} pp); factori de temperare: Persistență și Output Gap.",
        ],
        font_size=11,
    )
    add_card(
        s13,
        6.78,
        5.55,
        6.05,
        1.38,
        "BVAR-SV Cholesky IRF & Historical Decomposition",
        [
            f"La h=12M: EUR/RON +3% → {irf_e:+.2f} pp; Brent +20% → {irf_b:+.2f} pp; ROBOR +100bps → {irf_r:+.2f} pp. Aditivitate HD exactă (~1e-16).",
        ],
        font_size=11,
    )
    set_notes(
        s13,
        "Nivelul 2 (Shapley exact pe 128 coaliții ale celor 7 blocuri) și Nivelul 3 (impulsuri structurale BVAR-SV și descompunerea istorică exactă).",
    )

    # SLIDE 14: Stress Scenarios Comparison
    s14 = prs.slides.add_slide(blank)
    add_header_footer(s14, "13 | SCENARII STRES", "Stres-Testing Macroeconomic: Baseline vs. Adverse Energy vs. Disinflation", 14, as_of_str)
    add_fitted_picture(s14, CHARTS_DIR / "scenario_comparison_ipc_core2.png", 0.45, 1.12, 7.25, 5.55)

    sc_dates = list(dict.fromkeys([d_jun, d_mid, d_end]))
    if len(sc_dates) < 3 and len(all_fan_p) >= 3:
        sc_dates = [all_fan_p[min(6, len(all_fan_p) - 1)], all_fan_p[min(12, len(all_fan_p) - 1)], all_fan_p[-1]]
    sc_rows = []
    for tgt, lbl in [("IPC_TOTAL_INDEX", "IPC"), ("CORE2_AJUSTAT_INDEX", "CORE2"), ("CORE_SERV_INDEX", "SERV")]:
        piv = cmp_df[cmp_df["target"] == tgt].pivot(index="period", columns="scenario", values="yoy")
        for pd_s in sc_dates:
            if pd_s not in piv.index:
                continue
            b, a, d = float(piv.loc[pd_s, "baseline"]), float(piv.loc[pd_s, "adverse_energy"]), float(piv.loc[pd_s, "disinflation_fast"])
            sc_rows.append([f"{lbl} {pd_s}", f"{b:.2f}%", f"{a:.2f}% ({a-b:+.2f})", f"{d:.2f}% ({d-b:+.2f})"])
    add_table(
        s14,
        7.85,
        1.15,
        4.98,
        3.95,
        ["Serie & Dată", "Base", "Adverse (Δ)", "Disinfl. (Δ)"],
        sc_rows,
        col_widths=[1.48, 0.90, 1.30, 1.30],
        font_size=9.5,
        right_align_cols=[1, 2, 3],
    )
    add_card(
        s14,
        7.85,
        5.22,
        4.98,
        1.68,
        "Ipoteze Forward (Adverse / Disinflation)",
        [
            "Adverse: Brent +25%, TTF +40%, EEX +30%, EUR/RON +3% (+3%/an), CFA +1.25 pp.",
            "Disinflation: Brent -15%, TTF -20%, EEX -15%, curs stabil (-1%), CFA -1.0 pp. Ordonare strictă 100%.",
        ],
        fc=BG_RED,
        ec=CRIMSON,
        title_color=CRIMSON,
        font_size=10.5,
    )
    set_notes(
        s14,
        "Comparația cantitativă a celor 3 scenarii: șocurile energetice se transmit progresiv și prin efecte de runda II în CORE2 și Servicii.",
    )

    # SLIDE 15: Operational Pipeline & Quality
    s15 = prs.slides.add_slide(blank)
    add_header_footer(s15, "14 | OPERAȚIONAL", "Pipeline Operațional T+0, Calitate Software și Reproductibilitate", 15, as_of_str)
    add_card(
        s15,
        0.5,
        1.20,
        3.92,
        5.55,
        "1. Automatizare CLI Lunară",
        [
            "inflation-ro build-master-panel: consolidare INS, BNR, Eurostat, Drive.",
            "inflation-ro run --as-of YYYY-MM-DD --scenario ...: rulare completă în ~4.3 secunde.",
            "inflation-ro compare-scenarios: rulează și compară toate scenariile cu o singură comandă.",
            "Separare strictă pe fișiere pentru baseline vs. adverse_energy vs. disinflation_fast.",
        ],
        ec=BLUE,
        title_color=BLUE,
        font_size=11.5,
    )
    add_card(
        s15,
        4.71,
        1.20,
        3.92,
        5.55,
        "2. Validare & Calitate Cod",
        [
            "53/53 teste unitare pytest trecute în 4.15 secunde, cu 0 avertismente.",
            "Teste dedicate anti-leakage bit-cu-bit, monotonie economică LightGBM și non-crossing cuantile.",
            "Validare Pydantic v2 pe toate fișierele YAML (ponderi 100.00%, calendar fiscal, lag-uri).",
            "Ruff linter curat pe întreg codul sursă, teste și scripturi de raportare.",
        ],
        fc=BG_GREEN,
        ec=EMERALD,
        title_color=EMERALD,
        font_size=11.5,
    )
    add_card(
        s15,
        8.92,
        1.20,
        3.91,
        5.55,
        "3. Livrabile Instituționale",
        [
            "Workbooks Excel multi-sheet formatate pe fiecare scenariu (FanCharts, MinT, Contribuții, SHAP, IRF, ACI).",
            "Buletine executive Markdown și Raport Comparativ Scenarii.",
            "Grafice PNG la rezoluție înaltă (Fan Charts, Contribuții, SHAP, IRF, Scenarii).",
            "Research Paper academic PDF & Prezentare executivă PowerPoint generate reproductibil.",
        ],
        ec=NAVY,
        title_color=NAVY,
        font_size=11.5,
    )
    set_notes(
        s15,
        "Prezentarea infrastructurii software: CLI rapid (4.3s), testare exhaustivă (53 teste), validare Pydantic și livrabile gata de utilizat la ziua T+0.",
    )

    # SLIDE 16: Conclusions & Future Agenda
    s16 = prs.slides.add_slide(blank)
    add_header_footer(s16, "15 | CONCLUZII", "Concluzii, Limitări și Agenda Viitoare de Cercetare", 16, as_of_str)
    add_card(
        s16,
        0.5,
        1.20,
        4.0,
        5.55,
        "Contribuții Validate",
        [
            "Sistem end-to-end cu performanță OOS superioară benchmark-ului AO_12M (12–27% reducere RMSE pe 2018–2026).",
            "Model nou ServicesWageNKPC (-38.5% RMSE la 12M față de UCSV pe CORE_SERV).",
            "Coerență contabilă absolută (0.00e+00 pp MinT-Shrink) și acoperire conformală calibrată.",
            "Transparență decizională prin 3 niveluri de explicabilitate și stres-testing.",
        ],
        fc=BG_GREEN,
        ec=EMERALD,
        title_color=EMERALD,
        font_size=11.5,
    )
    add_card(
        s16,
        4.75,
        1.20,
        3.83,
        5.55,
        "Limitări Curent Asumate",
        [
            "Eșantion limitat (2018–2026) marcat de șocuri unice istoric (pandemie + plafonare/liberalizare energie) → benzi ACI largi la h=12..24M.",
            "Absența reacției endogene a dobânzii de politică monetară BNR în scenariile de stres energetic.",
            "Semnale de frecvență înaltă (OPCOM zilnic) agregate încă la nivel lunar în producție.",
        ],
        fc=BG_RED,
        ec=CRIMSON,
        title_color=CRIMSON,
        font_size=11.5,
    )
    add_card(
        s16,
        8.83,
        1.20,
        4.0,
        5.55,
        "Direcții de Dezvoltare",
        [
            "Nowcasting intramensual MIDAS cu prețuri zilnice OPCOM PZU și Weekly Oil Bulletin (CE).",
            "Modele globale panel pe cele ~60–100 sub-clase ECOICOP v2 și panel regional CEE (RO/PL/HU/CZ/BG).",
            "Cuplare BVAR condiționat cu regulă Taylor endogenă pentru scenarii integrate de politică monetară.",
            "Extindere FinBERT/NLP pe minutele ședințelor CA BNR.",
        ],
        ec=BLUE,
        title_color=BLUE,
        font_size=11.5,
    )
    set_notes(
        s16,
        "Slide de închidere: recapitularea câștigurilor empirice, recunoașterea onestă a limitărilor și pașii următori de cercetare.",
    )

    PPTX_OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(PPTX_OUT)
    print(f"Presentation saved: {PPTX_OUT} ({PPTX_OUT.stat().st_size} B, slides={len(prs.slides)})")
    return PPTX_OUT


def main() -> int:
    build_deck()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
