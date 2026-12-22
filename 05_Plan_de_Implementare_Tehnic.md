# Plan de Implementare Tehnică și Inventarul Datelor (România, 12–24 Luni)

> [!NOTE]
> Acest document transpune cercetarea metodologică (`00`–`04`) într-un plan ingineresc complet, executabil în folderul `Gemini/`, incluzând inventarul exact al datelor existente în OneDrive și Google Drive și lista prioritizată a datelor proprietare necesare.

---

## 1. Arhitectura Proiectului Software (`Gemini/`)

Pentru a evita sincronizarea inutilă în OneDrive a zecilor de mii de fișiere din mediul virtual Python, mediul `.venv` este izolat extern (`$HOME/.venvs/inflation-model-ro` prin variabila `UV_PROJECT_ENVIRONMENT`), în timp ce codul, configurațiile YAML, testele și datele procesate rezidă în `Gemini/`:

```text
Gemini/
├── 05_Plan_de_Implementare_Tehnic.md
├── Metodologie_Forecast_Inflatie_Romania_12_24M.pdf
├── pyproject.toml                       # Dependențe gestionate cu uv (Python >=3.12,<3.14)
├── .gitignore
├── README.md
├── config/
│   ├── data_sources.yaml                # Căi OneDrive, ID-uri Google Drive, endpoint-uri API
│   ├── hierarchy_weights.yaml           # Cele 8 blocuri BNR, mapare INS (3 grupe) & IAPC ECOICOP v2
│   ├── fiscal_calendar.yaml             # TVA, accize, salariu minim, plafoane OUG 27/2022 & liberalizare
│   ├── publication_lags.yaml            # Calendar ragged-edge real-time (INS / BNR / Eurostat / Piețe)
│   └── scenarios/
│       └── baseline.yaml                # Ipoteze exogene pe 1–24M
├── data/
│   ├── raw/                             # Snapshot-uri brute (exclus din git)
│   ├── vintages/                        # Snapshot-uri YYYY-MM-DD pentru backtesting real-time
│   ├── manual/                          # CSV/Excel manuale (anexe BNR CORE2, tarife ANRE, curbe forward)
│   └── processed/                       # Serii aliniate, MoM la taxe constante
├── src/inflation_ro/
│   ├── __init__.py
│   ├── config_schemas.py                # Validare Pydantic v2 (sumă ponderi = 100%, calendar, laguri)
│   ├── ingestion/                       # local_macro.py, eurostat_client.py, bnr_ins_client.py, gdrive_sync.py
│   ├── preprocessing/                   # tax_adjust.py, target_transforms.py, ragged_edge.py
│   ├── features/                        # (Faza 2) STL/X-13 in-window, Kalman gap, Block-PCA, momentum, difuzie
│   ├── models/
│   │   ├── benchmarks/                  # (Faza 2) ao.py, sarimax.py, ucsv.py
│   │   ├── econometric/                 # (Faza 3) nkpc.py, ardl_nardl.py, bvar_sv.py, midas_radfm.py
│   │   ├── ml/                          # (Faza 4) elastic_net.py, tree_models.py, macro_rf.py, quantile_models.py
│   │   ├── exogenous/                   # (Faza 3) lfo.py, fuels.py, energy_scenarios.py, administered.py, tobacco.py
│   │   └── bridge/                      # (Faza 3) ipc_hicp_bridge.py
│   ├── reconciliation/                  # (Faza 5) mint_reconciler.py (MinT-Shrink cu ponderi variabile anual)
│   ├── ensembling/                      # (Faza 5) horizon_blend.py, dma.py, convex_stacking.py, prediction_pools.py
│   ├── evaluation/                      # (Faza 2 & 5) backtest.py, metrics.py, DM-HLN, GW, MCS, CRPS, PIT
│   ├── uncertainty/                     # (Faza 6) conformal_aci.py, fan_charts.py
│   ├── explainability/                  # (Faza 6) grouped_shap.py, bvar_hd.py, component_contributions.py
│   └── cli.py                           # Orchestrator CLI (`inflation-ro`)
├── tests/                               # Teste unitare anti-leakage, algebră MoM->YoY, validare config
└── reports/                             # Output lunar: tabele Excel/CSV, Fan Charts, raport narativ
```

---

## 2. Inventarul Verificat al Datelor Existente

### 2.1 OneDrive (`Codex/Date Macro`)
Cale locală: `/Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My Work/Professional/AI/Codex/Date Macro`

* **`Date_macro_financiare.csv`** (239 observații lunare, `2007-01` – `2026-11`, 26 coloane):
  - Inflație & prețuri: `RO_HICP`, `RO_CORE` *(definiție Eurostat `TOT_X_NRG_FOOD_NP`, nu `CORE2 ajustat` BNR)*, `RO_PPI`, `RO_CPI_YOY`, `RO_CPI_INDEX`, `RO_HICP_INDEX`, `EA_HICP`, `EA_HICP_INDEX`.
  - Economie reală & piața muncii: `RO_NET_WAGE`, `RO_IPI_INDEX`, `RO_RETAIL_INDEX`, `RO_SERVICES_POP_INDEX`, `RO_CONSTRUCTION_INDEX`, `RO_UNEMPLOYMENT_SA`.
  - Monetar, curs & mărfuri: `RO_POLICY`, `ROBOR_3M`, `EURRON`, `RO_REER`, `ECB_POLICY`, `EURIBOR_3M`, `BRENT`, `TTF`.
  - Imobiliar: `RO_IMO_ASK_PRICE`, `RO_RE_TX_BUC`, `RO_RE_TX_IF`.
* **`Date_macro_financiare.xlsx`**: tab-urile `Serii lunare`, `Date zilnice`, `Date trimestriale` (PIB trimestrial pe ramuri din `2007-Q1`), `Metadate` (dicționar cu URL-urile API Eurostat `prc_hicp_minr` cu dimensiunea `coicop18`, BCE `EXR`, BNR).
* **`Date_macro_financiare_zilnic.csv`** (5.162 zile, `2007-01-02` – `2026-11-17`, 36 coloane): `EURRON_D`, curbele complete `ROBOR`/`ROBID`, `ESTR_EONIA`, `BET`, `SP500`, `EURIBOR`, curbele randamentelor `RO_YIELD_RON/EUR/USD` (`1Y`, `3Y`, `5Y`, `10Y`).
* **`Preturi_zilnice_energie_OPCOM.xlsx`** (spot PZU) & **`Preturi_zilnice_contracte_termen_OPCOM.xlsx`** (`weekly`, `monthly`, `quaterly`, `yearly` forward OPCOM).
* **`Preturi_zilnice_titluri_stat_BNR.xlsx`**: cotații zilnice titluri de stat.

### 2.2 Google Drive (`Ai/Data`)
Folder ID rădăcină: `1MObkfOEdRVbw3wzDjiyPqAiFX-PdIOQ_`

* **`Data EEX`** (`11vzPD3m8m59v8gVDNUlJXR7xfYsDsP8p`): `Continuation Base`, `Continuation Peak`, `Curve Monthly Base Load`, `Curve Quaterly Base`, `Curve Yearly Base` *(în curs de actualizare)*.
* **`Data Opcom`** (`1OQFxK-LEQ6CUjGis-UkL_cyf6MEMMIJZ`): `OPCOM_PCCB_NC_agregat_all_v0.2.1.csv`, `preturi_zilnice_contracte_termen_OPCOM.xlsx`, `preturi_zilnice_energie_OPCOM.xlsx` *(în curs de actualizare)*.
* **`Sector bancar`** (`1vVO3h6U9ZYw2yzt2KXK7fOYuNtgY-dzz`): `Agregate_monetare_credit_depozite.xlsx` (M1/M2/M3, credit neguvernamental), `Dobanzi_si_operatiuni_bancare.xlsx`.
* **`Executie bugetara`** (`1HrvuvuYhW0_iwr9ekoEcubKoO29OVQ_B`): `Executie_bugetara_2006_prezent.xlsx`.
* **`Sector extern`** (`1hjxCgGV06RzUW8X323u1AY9oDWOu_x15`): `Balanta_de_plati_si_PII.xlsx`, `Comert_exterior.xlsx`, `Datorie_rezerve_si_cursuri.xlsx`.

---

## 3. Date Proprietare Necesare vs. Surse Publice Automatizabile

### 3.1 Ce date proprietare sau speciale merită procurate
| Prioritate | Set de date | De ce este critic (și ce lipsește acum) | Sursă recomandată |
| :---: | :--- | :--- | :--- |
| **P1** | **Serii oficiale BNR dezagregate: `CORE2 ajustat`, cele 3 sub-componente și cele 5 blocuri exogene + ponderi IPC** | În `Date_macro_financiare.csv`, `RO_CORE` este definiția Eurostat `TOT_X_NRG_FOOD_NP`, nu `CORE2 ajustat` BNR. Fără sub-seriile BNR (alimente procesate, mărfuri nealimentare core, servicii core, LFO, combustibili, energie, administrate, tutun), nu se poate calibra exact ținta internă a BNR. | Baza de date interactivă BNR / Anexele *Raportului asupra Inflației* / export intern |
| **P2** | **Curbe Forward (1–24M) Petrol, Motorină și Gaze Naturale** | Există doar seriile spot lunare `BRENT` și `TTF`. Pentru orizontul 4–24M (Combustibili & Energie), modelele necesită curbele forward **ICE Brent** (`M+1..M+24`), **ICE Gasoil / crack spread** și **TTF Natural Gas** (`M+1..M+24` / `Q+1..Q+8`). | Bloomberg / LSEG / ICE / EEX |
| **P3** | **Sondaje de Anticipații Inflaționiste România** | Așteptările pe 12 luni ancorează Curba Phillips hibridă (NKPC) și BVAR-ul pe orizontul 13–24M. Necesar: seria lunară **CFA România** (anticipații inflație 12M & EUR/RON 6M/12M) și, opțional, **Consensus Economics / Bloomberg Survey**. | Asociația CFA România / Consensus / Bloomberg |
| **P4** | **Materii prime agricole europene (opțional)** | Îmbunătățește prognoza pe *Alimente procesate* și *LFO* cu lag de 2–6M: futures **Euronext MATIF** (Grâu, Porumb, Rapiță). | Bloomberg / LSEG / Euronext |
| **P5** | **Tarife reglementate ANRE și oferte FUI (dacă nu sunt în actualizarea curentă)** | Necesar pentru modulul de scenarii energetice post-liberalizare (iulie 2025): tarife rețea distribuție/transport electricitate și gaze. | ANRE / furnizori |

### 3.2 Ce surse publice NU trebuie cumpărate (se automatizează prin API)
* **Eurostat API (`prc_hicp_minr`, `prc_hicp_inw`)**: toate sub-componentele IAPC ECOICOP ver. 2 (`CP00`, `TOT_X_NRG_FOOD`, `TOT_X_NRG_FOOD_NP`, `IGD_NNRG`, `SERV`, `FOOD_P`, `FOOD_NP`, `NRG`) și ponderile anuale.
* **Eurostat DG ECFIN (`ei_bsco_m`, `ei_bsin_m`, `ei_bsrt_m`, `ei_bsse_m`)**: așteptările de prețuri ale firmelor și consumatorilor (disponibile la `T+0`, înainte de publicarea IPC!).
* **BNR XML & BCE SDMX**: EUR/RON și USD/RON zilnic.
* **INS TEMPO Online (`IPC101A`–`IPC105A`, `IPP`, `FOM`, `AMG`)**: indici parțiali IPC și pe grupe.
* **Alte surse deschise**: EC *Weekly Oil Bulletin* (prețuri săptămânale pompă România), FAO Food Price Index, NY Fed GSCPI, Copernicus ERA5 (anomalii meteo).

---

## 4. Planul de Implementare în 6 Faze (cu Criterii de Acceptanță)

### Faza 0 — Structură Proiect, Mediu `uv` & Configurații Declarative (Zilele 1–2)
* **Livrabile**: `pyproject.toml`, `.gitignore`, `README.md`, 5 fișiere YAML în `config/` și validatorul Pydantic v2 (`config_schemas.py`).
* **Acceptanță**: Suma ponderilor $= 100{,}00\% \pm 10^{-4}$ pe fiecare an; validarea strictă a schemelor YAML trece în `pytest`.

### Faza 1 — Pipeline de Ingestie, Motor `MoM` Taxe Constante & `RaggedEdgeAligner` (Săptămânile 1–2)
* **Livrabile**: Conectori `local_macro.py`, `eurostat_client.py`, `bnr_ins_client.py`, `gdrive_sync.py`; modulul `tax_adjust.py` ($\tilde{\pi}_{k,t}^{(m)} = \pi_{k,t}^{(m)} - \tau_{k,t}$); modulul `target_transforms.py` (conversii exacte `Index` $\leftrightarrow$ `MoM` $\to$ `YoY` / `A12` și *price-updating* pentru ponderi); `ragged_edge.py`; `cli.py`.
* **Acceptanță**: Reconstrucția `MoM` $\to$ `YoY` pe seria `RO_CPI_INDEX` reproduce rata anuală oficială fără erori de rotunjire; `RaggedEdgeAligner` trece testele anti-leakage bit-cu-bit.

### Faza 2 — Engine de Backtesting Anti-Leakage, Feature Pipeline & Benchmarks (Săptămânile 3–4)
* **Livrabile**: `features/pipeline.py` (STL/X-13, output gap *one-sided*, Block-PCA, *Inflation Momentum* 3M/3M, *Trimmed Mean*, indici de difuzie, ERPT $\times$ regim); `evaluation/backtest.py` (Expanding + Rolling `120M`, *slice-based* pe `2018–2019`, `2020–2023`, `2024–2026`); benchmarks `AO`, `AR(p)`, `SARIMAX`, `UCSV`.
* **Acceptanță**: Nicio transformare nu accesează date din $t+1\dots T$; tabel baseline RMSE/MAE (pp) generat pe $h \in \{1, 3, 6, 12, 18, 24\}$.

### Faza 3 — Nucleul Econometric, Modelele Exogene & Bridge IPC–IAPC (Săptămânile 5–7)
* **Livrabile**: `nkpc.py` (Curba Phillips hibridă / convexă), `ardl_nardl.py` (asimetrie *rockets & feathers*), `bvar_sv.py` (Minnesota/GLP, Lenza–Primiceri 2022, Conditional Forecasting Waggoner–Zha 1999), `midas_radfm.py` (1–3M), cele 5 module exogene (`lfo.py`, `fuels.py`, `energy_scenarios.py`, `administered.py`, `tobacco_alcohol.py`) și `ipc_hicp_bridge.py`.
* **Acceptanță**: Relative RMSE $< 1{,}0$ față de `SARIMA`/`AO` pe `CORE2 ajustat` și IPC; scenarii condiționate BVAR funcționale la 12–24M.

### Faza 4 — Suita Machine Learning Constrânsă & Modele Hibride (Săptămânile 8–10)
* **Livrabile**: `elastic_net.py` (Ridge, Adaptive LASSO, Elastic Net), `tree_models.py` (RF, LightGBM/XGBoost cu `max_depth` 2–4, `min_child_samples` 12–25, Huber loss, *monotonicity constraints*), `macro_rf.py` (MRF Goulet Coulombe 2024 + Residual Boosting), `quantile_models.py` (QRF / Quantile GBDT cu reordonare izotonică).
* **Acceptanță**: Testele de monotonie confirmă semne economice corecte la șocuri pe Brent, EUR/RON și TVA; modelele intră în MCS 90% pe orizonturile tactice.

### Faza 5 — Ensembling, Horizon Blending, Reconciliere MinT & Evaluare Statistică (Săptămânile 11–12)
* **Livrabile**: `horizon_blend.py`, `dma.py`, `convex_stacking.py`, `prediction_pools.py`, `mint_reconciler.py` (MinT-Shrink Ledoit–Wolf cu $\mathbf{S}_{T+h}$ actualizat anual), `statistical_tests.py` (DM-HLN cu HAC lag $h-1$, Giacomini–White, MCS, CRPS, LPS, Pinball Loss, PIT).
* **Acceptanță**: Erori de agregare ierarhică $< 10^{-6}\text{ pp}$ post-reconciliere; ansamblul este nedominat în MCS pe toate orizonturile.

### Faza 6 — Fan Charts (Conformal ACI), Explicabilitate, NLP & Automatizare Lunară (Săptămânile 13–14)
* **Livrabile**: `conformal_aci.py` (EnbPI / ACI), `fan_charts.py`, `grouped_shap.py` (7 blocuri economice), `bvar_hd.py`, `bnr_sentiment.py` *(opțional)* și comanda lunară end-to-end `uv run inflation-ro run --as-of YYYY-MM-DD --scenario baseline`.
* **Acceptanță**: Acoperire empirică OOS în $\pm 5\text{ pp}$ față de benzile nominale 80%/90%; execuție completă sub 15 minute.
