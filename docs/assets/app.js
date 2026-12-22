(function () {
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
    ].join("\n");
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
