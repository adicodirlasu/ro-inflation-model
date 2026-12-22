# Model Hibrid de Prognoză a Inflației pentru România (`RO-INFL / BNR`)

Portal operațional și implementare modulară în Python a metodologiei hibride (econometrie + Machine Learning) pentru prognoza inflației din România pe orizontul **12–24 luni**: **IPC Național (INS)**, **CORE2 ajustat (BNR)**, **CORE Servicii** și **IAPC / HICP (Eurostat ECOICOP)**.

- **Website Interactiv (GitHub Pages):** [https://adicodirlasu.github.io/ro-inflation-model/](https://adicodirlasu.github.io/ro-inflation-model/)
- **Research Paper (PDF, 18 pag.):** [`docs/downloads/Research_Paper_Inflatie_Romania_12_24M.pdf`](docs/downloads/Research_Paper_Inflatie_Romania_12_24M.pdf)
- **Prezentare Executivă (PPTX, 16 slide-uri):** [`docs/downloads/Prezentare_Model_Inflatie_Romania.pptx`](docs/downloads/Prezentare_Model_Inflatie_Romania.pptx)
- **Rapoarte Operaționale (Excel):** [`docs/downloads/Inflatie_Romania_Raport_Operational_baseline.xlsx`](docs/downloads/Inflatie_Romania_Raport_Operational_baseline.xlsx) (+ `adverse_energy` și `disinflation_fast`)

## Arhitectură pe 4 Straturi

1. **Stratul 1 — Descompunere Oficială BNR (8 Componente + Tax-Wedge):**
   - `CORE2 ajustat` (`65.07%` în 2026): Alimente procesate (`CORE_FOOD_PROC`), Nealimentare (`CORE_NEIG`), Servicii (`CORE_SERV`).
   - Componente exogene (`34.93%`): LFO (`EXOG_LFO`), Combustibili (`EXOG_FUELS`), Energie electrică & gaze (`EXOG_ENERGY`), Administrate (`EXOG_ADMIN`), Tutun & alcool (`EXOG_TOB_ALC`).
   - Calendar fiscal explicit TVA/accize și punte econometrică `IPC → IAPC`.
2. **Stratul 2 — Modele Econometrice Structurale:**
   - `BVAR-SV` (priors GLP) pentru IRF-uri și decompunere istorică a șocurilor (`EURRON`, `BRENT`, `TTF`, `RO_NET_WAGE`, `ROBOR_3M`, `IPI`, `EA CORE`).
   - `NKPC`, `ARDL-ECM`, `U-MIDAS`, `RA-DFM`, `UCSV` și **`ServicesWageNKPC`** specializat pe salarii pentru `CORE_SERV` (`-38.5%` RMSE la `h=12M` vs. `UCSV`).
3. **Stratul 3 — Machine Learning Nativ & Ensembling:**
   - `LightGBM` monoton (`ML_LGBM_MONO`), `Residual Boosting` (`ML_RESID_BOOST`), cuantile ML, Adaptive Lasso, Elastic Net și Macro RF.
   - Combinare dinamică causală (`ENS_EQUAL`, `ENS_INV_RMSE`, `ENS_DMA`, `ENS_CONVEX_STACK`, `ENS_PRED_POOL`, `ENS_HORIZON_BLEND`) și evaluare OOS `2018–2026` (`DM-HLN`, `Giacomini-White`, `Pesaran-Timmermann`, `MCS 90%`).
4. **Stratul 4 — Coerență Ierarhică, Incertitudine & Automatizare:**
   - Reconciliere exactă **MinT-Shrink** (eroare contabilă maximă redusă de la `3.05 pp` la **`0.00 pp`**).
   - Benzi de incertitudine **Adaptive Conformal Inference (ACI)** la `50% / 80% / 90%`.
   - Explicabilitate **Grouped SHAP** pe 7 blocuri economice și orchestrare lunară automată (`monthly_refresh.py`).

## Structura Proiectului

```text
.
├── .github/workflows/pages.yml   # Deploy automat GitHub Pages din ./docs
├── config/                       # Configurații YAML (surse, calendar fiscal, ponderi, scenarii)
├── data/
│   ├── manual/                   # Exclus din Git (date proprietare LSEG/CFA & cache local)
│   └── processed/                # Panouri master generate local (exclus din Git)
├── docs/                         # Website static bilingv RO/EN (GitHub Pages)
├── assets/                       # Asset-uri locale vendorizate (plotly.min.js)
├── scripts/                      # Generatoare PDF, PPTX, figuri academice și website
├── src/inflation_ro/             # Pachet Python modular (ingestie, econometrie, ML, MinT, ACI)
└── tests/                        # Suită de 57 teste automate (pytest)
```

> **Notă privind datele proprietare:** Fișierele locale proprietare (`LSEG/Refinitiv`, curbe settlement/forward energie, `MATIF`, sondaje `CFA România`) și panourile brute din `data/raw/`, `data/manual/` și `data/processed/` sunt excluse intenționat prin `.gitignore` și nu sunt publicate în repository.

## Configurare Mediu & Comenzi Principale

```bash
# Configurare mediu virtual extern (recomandat pe OneDrive)
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/inflation-model-ro"
uv sync --extra dev

# Validare configurații și rulare actualizare lunară completă (scenarii + PDF + PPTX + site)
uv run inflation-ro validate-config
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m inflation_ro.monthly_refresh

# Comparație multi-scenariu (baseline / adverse_energy / disinflation_fast)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run inflation-ro compare-scenarios

# Regenerare website static în docs/
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/build_website.py

# Lint & teste automate
uv run ruff check src tests scripts
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest tests -q
```

## Citare Recomandată

```bibtex
@techreport{codirlasu2026roinfl,
  author      = {Codirlașu, Adrian},
  title       = {Prognoza Hibridă Econometric--ML a Inflației în România pe Orizontul 12--24 Luni},
  institution = {RO-INFL/BNR Inflation Forecasting Project},
  year        = {2026},
  url         = {https://adicodirlasu.github.io/ro-inflation-model/},
  note        = {Hierarchical MinT-Shrink & Conformal ACI Pipeline}
}
```
