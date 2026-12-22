"""Teste automate pentru generatorul website-ului static RO-INFL / BNR."""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

GEMINI_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = GEMINI_ROOT / "scripts" / "build_website.py"


def _load_build_website_module():
    spec = importlib.util.spec_from_file_location("build_website", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_website"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_website_outputs_and_security(tmp_path: Path) -> None:
    mod = _load_build_website_module()
    docs_dir = tmp_path / "docs"
    index_path = mod.build_website(
        reports_dir=GEMINI_ROOT / "reports",
        data_dir=GEMINI_ROOT / "data",
        docs_dir=docs_dir,
        assets_vendor_dir=GEMINI_ROOT / "assets",
    )

    assert index_path.exists() and index_path.stat().st_size > 10_000
    assert (docs_dir / ".nojekyll").exists()
    for rel in ("assets/style.css", "assets/app.js", "assets/charts_data.js", "assets/plotly.min.js"):
        p = docs_dir / rel
        assert p.exists() and p.stat().st_size > 0, f"Lipseste asset-ul {rel}"

    html_text = index_path.read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html_text
    assert "script-src 'self'" in html_text
    # Nu trebuie sa existe script-uri inline (toate tag-urile <script> trebuie sa aiba src= si corp gol)
    inline_scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", html_text, flags=re.DOTALL | re.IGNORECASE)
    assert len(inline_scripts) >= 3
    for attrs, body in inline_scripts:
        assert "src=" in attrs, f"Script inline detectat: {attrs}"
        assert body.strip() == "", f"Continut neasteptat intr-un tag <script>: {body[:80]}"

    # Nu trebuie sa apara NaN sau undefined ca tokeni izolati in HTML
    assert not re.search(r"\bNaN\b", html_text)
    assert not re.search(r"\bundefined\b", html_text)

    # Toate link-urile locale catre downloads/ si images/ trebuie sa existe si sa fie ne-goale
    dl_links = re.findall(r'href="(downloads/[^"]+)"', html_text)
    assert len(dl_links) >= 5
    for rel in dl_links:
        target = docs_dir / rel
        assert target.exists() and target.stat().st_size > 0, f"Link de descarcare rupt: {rel}"

    img_links = re.findall(r'src="(images/[^"]+)"', html_text)
    assert len(img_links) >= 2
    for rel in img_links:
        target = docs_dir / rel
        assert target.exists() and target.stat().st_size > 0, f"Imagine lipsa: {rel}"

    # Audit static de securitate pe app.js
    app_js = (docs_dir / "assets" / "app.js").read_text(encoding="utf-8")
    for forbidden in (
        "innerHTML",
        "outerHTML",
        "document.write",
        "insertAdjacentHTML",
        "eval(",
        "alert(",
        "confirm(",
        "prompt(",
    ):
        assert forbidden not in app_js, f"Constructie interzisa in app.js: {forbidden}"


def test_charts_data_json_valid(tmp_path: Path) -> None:
    mod = _load_build_website_module()
    docs_dir = tmp_path / "docs"
    mod.build_website(
        reports_dir=GEMINI_ROOT / "reports",
        data_dir=GEMINI_ROOT / "data",
        docs_dir=docs_dir,
        assets_vendor_dir=GEMINI_ROOT / "assets",
    )

    raw_js = (docs_dir / "assets" / "charts_data.js").read_text(encoding="utf-8")
    m_charts = re.search(r"const CHARTS_BY_LANG = (\{.*\});\s*const SIM_DATA = (\{.*\});", raw_js, flags=re.DOTALL)
    assert m_charts is not None, "Format invalid pentru charts_data.js"

    charts = json.loads(m_charts.group(1))
    sim_data = json.loads(m_charts.group(2))

    for lang in ("ro", "en"):
        assert lang in charts
        pack = charts[lang]
        assert set(pack["static"].keys()) == {
            "fig_scen_ipc_core",
            "fig_scen_ipc_level_a12",
            "fig_scen_serv_hicp",
            "fig_scen_deltas",
            "fig_aci_cov",
            "fig_bvar_hd",
            "fig_mint_audit",
        }
        assert set(pack["fan"].keys()) == {"baseline", "adverse_energy", "disinflation_fast"}
        assert set(pack["comp"].keys()) == {"baseline", "adverse_energy", "disinflation_fast"}
        assert set(pack["shap"].keys()) == {"3", "12", "24"}
        assert set(pack["irf"].keys()) == {"EURRON", "BRENT", "RO_NET_WAGE", "ROBOR_3M"}
        assert set(pack["oos"].keys()) == {
            "IPC_TOTAL_INDEX",
            "CORE2_AJUSTAT_INDEX",
            "CORE_SERV_INDEX",
            "RO_HICP_INDEX",
        }

    # Verifica pastrarea boolean-urilor JSON reale (nu int 0/1) pentru Plotly
    dual_fig = charts["ro"]["static"]["fig_scen_ipc_core"]
    assert all(ann.get("showarrow") is False for ann in dual_fig["layout"]["annotations"])
    assert any(tr.get("showlegend") is False for tr in dual_fig["data"])

    # Verifica prezenta graficului de nivel IPC/A12 si a tuturor celor 24 de luni in tabelul lunar
    html_text = (docs_dir / "index.html").read_text(encoding="utf-8")
    assert 'id="fig_scen_ipc_level_a12"' in html_text
    assert "165.62" in html_text
    for period in sim_data["periods"]:
        assert period in html_text, f"Lipseste luna {period} din tabelul IPC lunar"

    n_periods = len(sim_data["periods"])
    assert n_periods == 24
    for key in (
        "baseline_yoy",
        "baseline_lo80",
        "baseline_hi80",
        "yoy_per_1pct_fx",
        "yoy_per_1pct_brent",
        "yoy_per_1pct_wage",
        "yoy_per_100bps_robor",
    ):
        arr = sim_data[key]
        assert len(arr) == n_periods
        assert all(isinstance(v, (int, float)) and math.isfinite(v) for v in arr), f"Valori nefinite in {key}"
