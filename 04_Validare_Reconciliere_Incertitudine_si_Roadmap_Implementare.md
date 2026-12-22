# Validare Pseudo-Real-Time, Reconciliere Ierarhică, Incertitudine și Roadmap de Implementare

> [!NOTE]
> Diferența dintre un experiment econometric/ML care arată spectaculos pe hârtie și un sistem instituțional fiabil pe termen de 12–24 luni stă în rigoarea validării (*anti-leakage*), reconcilierea matematică a ierarhiei și cuantificarea onestă a incertitudinii.

---

## 1. Protocol Strict de Backtesting Anti-Leakage (*Pseudo-Real-Time*)

### 1.1 Structura ferestrelor temporale (Chronological Cross-Validation)
Se interzice categoric *k-fold cross-validation* aleatoriu pe serii de timp de inflație. Evaluarea se face exclusiv cronologic, printr-o combinație de **Expanding Window** (preferată pentru a maximiza dimensiunea eșantionului pe România) și **Rolling Window** (ex. fereastră mobilă de 120–144 luni pentru a testa sensibilitatea la schimbări structurale vechi):

* **Fereastră inițială de antrenament**: de exemplu `2006M01 – 2017M12` ($T_0 = 144$ luni, după stabilizarea dezinflației post-2005).
* **Evaluare Out-of-Sample (OOS) segmentată pe regimuri economice (*Slice-Based Error Analysis*)**:
  1. *Regim stabilitate / inflație scăzută–moderată*: `2018M01 – 2019M12`
  2. *Regim șocuri de ofertă suprapuse (COVID + Energie + Război)*: `2020M01 – 2023M12`
  3. *Regim dezinflație, consolidare fiscală și liberalizare energetică*: `2024M01 – 2026M12`

### 1.2 Regula de aur: Zero Data Leakage în Featurizare și Preprocesare
În fiecare pas recursiv $t$ al backtesting-ului (pentru prognoza $\hat{y}_{t+h|t}$), **întregul pipeline de preprocesare** se re-estimează strict pe intervalul $[1, t]$:
* Standardizarea / scalarea (*Z-score*, *RobustScaler*) și imputarea valorilor lipsă;
* Ajustarea sezonieră (**X-13ARIMA-SEATS** sau **STL**) — rularea X-13 pe întreaga serie `2006–2026` înainte de backtest introduce scurgere masivă de informație viitoare în estimarea factorilor sezonieri!
* Estimarea **output gap**-ului (prin filtru Kalman multivariat sau filtru HP *one-sided*, niciodată filtru HP *two-sided* pe toată seria!);
* Extragerea factorilor principali (**PCA / DFM**), selecția de variabile prin **LASSO** și optimizarea hiperparametrilor (Optuna / CV temporal internă în $[1, t]$).

### 1.3 Alinierea *Ragged-Edge* (Calendarul Real de Publicare)
La momentul simulat $t$ (de ex. 13 ale lunii $m$, imediat după publicarea IPC de către INS pentru luna $m-1$), informația disponibilă diferă pe blocuri:
* **Disponibil până la $m$ (parțial) / $m-1$ (complet)**: Curs EUR/RON, USD/RON, ROBOR, Brent, TTF, OPCOM, sondaje DG ECFIN, IPC INS și indicatorii CORE BNR.
* **Disponibil doar până la $m-2$**: Câștigul salarial mediu, cifra de afaceri din comerț, producția industrială, M3/credit (sau $m-1$ spre finalul lunii).
* **Disponibil doar pentru trimestrul anterior ($q-1$)**: PIB real și ULC (plus necesitatea utilizării datelor *vintage* / provizorii acolo unde sunt disponibile, întrucât PIB-ul suferă revizuiri substanțiale).

Matricea $\mathbf{X}_t$ din backtest trebuie să reproducă **exact** acest decalaj de disponibilitate la data prognozei; altfel, modelele vor utiliza date viitoare nepublicate la momentul deciziei.

### 1.4 Tratamentul outlier-ilor extremi (2020, 2022, iul–aug 2025)
Ștergerea observațiilor din anii 2020, 2022 sau 2025 distruge structura dinamică de laguri a modelelor. Abordarea corectă:
* În **BVAR**: utilizarea metodei **Lenza & Primiceri (2022)** (scalarea covarianței șocurilor în episoadele extreme) sau **Volatilitate Stocastică (BVAR-SV)**.
* În **ML / Regresii**: utilizarea funcției de pierdere **Huber Loss** (sau *Pseudo-Huber*) și izolarea prealabilă a efectelor fiscale de runda I ($\tau_t^{\text{TVA/accize}}$), plus indicatori binari exogeni pentru lunile de ruptură legislativă.

---

## 2. Reconcilierea Ierarhică a Prognozelor (MinT — Minimum Trace)

Prognozele brute obținute separat pentru IPC Total ($\hat{y}_{\text{IPC}}$), `CORE2 ajustat` ($\hat{y}_{\text{CORE2}}$), cele 3 sub-componente ale sale și cele 5 blocuri exogene nu respectă automat identitatea contabilă:
$$\hat{\pi}_{\text{IPC}, T+h}^{(m)} \neq \sum_{k=1}^{8} w_{k, y(T+h)} \cdot \hat{\pi}_{k, T+h}^{(m)}$$

Pentru a obține prognoze **coerente** pe întreaga structură (și, de regulă, cu varianță totală mai mică decât a prognozelor nereconciliate), aplicăm reconcilierea optimă **MinT (Wickramasuriya, Athanasopoulos & Hyndman, 2019)**:

$$\tilde{\mathbf{y}}_{T+h} = \mathbf{S}_{T+h} \left(\mathbf{S}_{T+h}' \mathbf{W}_h^{-1} \mathbf{S}_{T+h}\right)^{-1} \mathbf{S}_{T+h}' \mathbf{W}_h^{-1} \hat{\mathbf{y}}_{T+h}$$

Unde:
* $\hat{\mathbf{y}}_{T+h} \in \mathbb{R}^M$ este vectorul tuturor prognozelor de bază (nivel 0 + nivel 1 + nivel 2);
* $\mathbf{S}_{T+h} \in \mathbb{R}^{M \times 8}$ este **matricea de agregare cu ponderi variabile anual** $w_{k, y(T+h)}$ (primele linii conțin ponderile $w_k$ pentru IPC Total și ponderile renormalizate pentru `CORE2 ajustat` și `Exogene`, iar ultimele 8 linii formează matricea identitate $I_8$);
* $\mathbf{W}_h$ este matricea de covarianță a erorilor de prognoză $h$-pași înainte pe setul de validare istoric, estimată robust prin **MinT-Shrink** (estimator de contracție **Ledoit–Wolf / Schäfer–Strimmer** către diagonală, necesar deoarece $T_{\text{val}}$ este limitat).

*Extensie recomandată*: Aplicarea aceleiași formule pentru **reconcilierea bidimensională** (IPC = CORE2 ajustat + Exogene și IPC = Alimentare + Nealimentare + Servicii), urmată de propagarea către **IAPC** prin modelul de punte.

---

## 3. Evaluarea Performanței și Teste Statistice Riguroase

### 3.1 Metrici de acuratețe punctuală și de calibrare a densității
Evaluarea se raportează separat pe orizonturile $h \in \{1, 3, 6, 12, 18, 24\}$ luni, atât pentru variația lunară (`MoM`), cât și pentru rata anuală reconstruită (`YoY`, în puncte procentuale):

| Tip evaluare | Metrică / Test | Formulă / Scop | Notă critică pentru România |
| :--- | :--- | :--- | :--- |
| **Acuratețe punctuală** | **RMSE & MAE** (în pp) | $\sqrt{\frac{1}{N}\sum e_{t,h}^2}$, $\frac{1}{N}\sum |e_{t,h}|$ | **Nu folosiți MAPE!** Când inflația trece pe lângă 0% (ex. 2015–2016 în România), MAPE explodează la infinit. |
| **Performanță relativă** | **Relative RMSE (Theil's U)** | $\text{RMSE}_{\text{model}, h} / \text{RMSE}_{\text{benchmark}, h}$ | Raportat față de 3 benchmark-uri: RW/AO, AR(p)/SARIMA și UCSV. Sub $1{,}0$ = câștig real. |
| **Bias & Eficiență** | **Test Mincer–Zarnowitz** | $\pi_{t+h} = \alpha + \beta \hat{\pi}_{t+h|t} + \varepsilon_{t+h}$, test comun $H_0: (\alpha=0, \beta=1)$ | Detectează sub/supra-estimarea sistematică a punctelor de întoarcere. |
| **Direcție** | **Test Pesaran–Timmermann** | Acuratețea direcțională a schimbării ratei inflației ($\Delta \pi_{t+h}^{(12)}$) | Crucial pentru deciziile de politică monetară (accelerare vs. dezinflație). |
| **Densități (Fan Charts)** | **CRPS & Log Predictive Score (LPS)** | Evaluează simultan centrul, dispersia și cozile distribuției predictive | $\text{CRPS}$ este mai robust la outlieri decât $\text{LPS}$ în perioade de șoc (2022, 2025). |
| **Cuantile & Calibrare** | **Pinball Loss & PIT Histograms** | *Probability Integral Transform*: $u_t = \hat{F}_{t+h|t}(\pi_{t+h}) \sim \mathcal{U}(0,1)$ | Verifică dacă intervalele de 50%, 80%, 90% au acoperire empirică corectă. |

### 3.2 Teste de semnificație statistică și selecție a suitei
1. **Testul Diebold–Mariano (1995) cu corecția Harvey–Leybourne–Newbold (1997)**: Testează diferența de pierdere $d_t = L(e_{1,t,h}) - L(e_{2,t,h})$ folosind estimatorul HAC (**Newey–West** cu trunchiere la lagul $h-1$, obligatoriu deoarece erorile de prognoză la orizont $h > 1$ sunt autocorelate de ordin $h-1$!).
2. **Testul Giacomini–White (2006)**: Testează **abilitatea predictivă condițională** (*Conditional Predictive Ability*), verificând dacă modelul A bate modelul B în medie *sau* în funcție de regimul curent (de ex. ML bate BVAR când volatilitatea este mare, iar BVAR bate ML în perioade calme).
3. **Model Confidence Set — MCS (Hansen, Lunde & Nason, 2011)**: Identifică prin bootstrap bloc (*block-bootstrap*) sub-setul statistic de modele $\widehat{\mathcal{M}}^*$ care nu pot fi respinse ca inferioare la nivelul de încredere $1-\alpha = 90\%$. Modelele care intră în MCS devin baza sistemului de ensembling.

---

## 4. Strategii de Combinare a Prognozelor (*Ensembling*)

Combinarea modelelor diverse (econometrice + ML) reduce dramatic riscul de model și varianța OOS:

1. **Equal Weights / Trimmed Mean Ensemble** (Benchmark de combinare): Media simplă (sau media după eliminarea celei mai mari și celei mai mici prognoze) este surprinzător de dificil de depășit când numărul de observații de evaluare este mic (*forecast combination puzzle*).
2. **Inverse-RMSE / Inverse-MSE pe orizont $h$**: Ponderi $w_{m,h} \propto (\text{RMSE}_{m,h}^{\text{recent}})^{-2}$, recalibrate pe o fereastră mobilă de 24–36 de luni.
3. **Stacking Convex (Granger–Ramanathan constrâns)**:
   $$\min_{\mathbf{w}_h} \sum_{t} \left(\pi_{t+h} - \sum_{m=1}^{M} w_{m,h} \hat{\pi}_{t+h|t}^{(m)}\right)^2 + \lambda \|\mathbf{w}_h\|_2^2 \qquad \text{s.t. } w_{m,h} \ge 0,\ \sum_{m=1}^M w_{m,h} = 1$$
   Constrângerile de ne-negativitate și sumă unitară plus regularizarea Ridge previn supra-ajustarea ponderilor.
4. **Dynamic Model Averaging — DMA (Raftery, Kárný & Ettler, 2010)**:
   Ponderile modelelor evoluează în timp ca probabilități bayesiene updatate recursiv cu un **forgetting factor** $\alpha \in [0{,}90, 0{,}99]$. Dacă structura inflației se schimbă (ex. trecerea la inflație ridicată în 2021–2022 sau revenirea la consolidare), DMA mută automat greutatea spre modelele care performează cel mai bine în noul regim.
5. **Optimal Prediction Pools (Geweke & Amisano, 2011)**: Pentru combinarea completă a **densităților** (nu doar a mediilor punctuale!), se maximizează suma log-scorurilor predictive $\sum_t \ln \left(\sum_m w_{m,h} p_m(\pi_{t+h}|\mathcal{F}_t)\right)$ sub constrângerea $w_{m,h} \ge 0, \sum w_{m,h} = 1$.

---

## 5. Cuantificarea Incertitudinii (*Fan Charts*) și Explicabilitate

### 5.1 Construcția Fan Chart-urilor instituționale și Conformal Prediction
Pe lângă benzile paramatrice/bayesiene din **BVAR-SV** și **UCSV** și benzile non-parametrice din **Quantile Random Forests / Quantile LightGBM**, integrăm **Conformal Prediction adaptată seriilor de timp**:
* **EnbPI (Xu & Xie, 2021)** / **Adaptive Conformal Inference — ACI (Gibbs & Candès, 2021)**: Utilizează reziduurile absolute recente $|y_{t+h} - \hat{y}_{t+h|t}|$ pe o fereastră adaptivă pentru a calibra intervale $[ \hat{y} - q_{1-\alpha, t}, \hat{y} + q_{1-\alpha, t} ]$ cu garanții de acoperire empirică *distribution-free* chiar și sub schimbări de regim (*distribution shift*).
* **Asimetria (Skewness) Fan Chart-ului**: Balanța riscurilor (ex. risc asimetric în sus dinspre decizii fiscale neanunțate sau prețuri la energie vs. risc în jos dinspre deficit de cerere) se modelează din diferența dintre cuantilele superioare și inferioare ale QRF/Quantile GBDT sau prin distribuții **Two-Piece Normal** (metoda clasică Bank of England / BNR).

### 5.2 Explicabilitate pe 3 Niveluri pentru Decidenți
Pentru ca rezultatul să fie comunicabil conducerii, trezoreriei sau comitetului de investiții:
1. **Decompoziție contabilă pe componente (pp)**: Câți din cei $X\%$ prognozați provin din `CORE2 ajustat` (alimente procesate, bunuri nealimentare, servicii) vs. LFO, combustibili, energie, administrate și tutun/TVA.
2. **Grouped SHAP Values (TreeSHAP)**: Pentru modelele bazate pe arbori (RF/LightGBM), valorile SHAP individuale ale celor 40–80 de variabile se grupează aditiv în **7 blocuri economice intuitive**: *(1) Cerere internă/Output gap, (2) Salarii & Piața muncii, (3) Curs valutar EUR/RON & USD/RON, (4) Energie & Materii prime externe, (5) Anticipații & Sondaje, (6) Fiscal/Reglementat, (7) Persistență/Sezonalitate*.
3. **Historical Decomposition & Impulse Response Functions (IRF)**: Extrase din **BVAR-SV**, oferind răspunsul la întrebări de tip *"Ce impact are o depreciere de 3% a EUR/RON sau o creștere cu 15 USD/baril a petrolului Brent asupra inflației la 6, 12 și 24 de luni?"*.

---

## 6. Arhitectura Software Recomandată și Roadmap de Implementare

### 6.1 Structura modulară a proiectului (Python-first + opțional R)
```text
inflation-forecast-ro/
├── config/
│   ├── components_weights.yaml        # Ponderi anuale INS/Eurostat & mapare ierarhica
│   ├── fiscal_calendar.yaml           # TVA, accize, salariu minim, regim energie
│   └── publication_lags.yaml          # Ragged-edge calendar (INS/BNR/Eurostat)
├── data/
│   ├── raw/                           # Snapshot-uri datate (vintage real-time)
│   └── processed/                     # Serii curate, tax-adjusted MoM, factori
├── src/
│   ├── ingestion/                     # API INS TEMPO, XML BNR, Eurostat prc_hicp_minr, piețe
│   ├── features/                      # X-13/STL in-window, PCA, momentum, difuzie, NLP BNR
│   ├── models/
│   │   ├── econometric/               # UCSV, SARIMAX, NKPC, ARDL/NARDL, BVAR-SV, MIDAS, RA-DFM
│   │   └── ml/                        # ElasticNet, RF, LightGBM, QRF, Macro-RF, Panel Global
│   ├── reconciliation/                # MinT-Shrink, Cross-Reconciliation, Bridge IPC-IAPC
│   ├── ensembling/                    # DMA, Convex Stacking, Prediction Pools, Horizon Blend
│   └── evaluation/                    # Pseudo-real-time backtest, DM-HLN, GW, MCS, CRPS, ACI
├── notebooks/                         # Analiză exploratorie și audit trimestrial al erorilor
└── reports/                           # Fan charts, Grouped SHAP, raport narativ automat
```

*Stack tehnic recomandat*:
* **Python (nucleul operațional)**: `pandas`, `polars`, `statsmodels`, `statsforecast`, `pymc` / `bambi` (sau `bvar` / implementare custom Gibbs/Minnesota pentru BVAR-SV & Waggoner-Zha), `scikit-learn`, `lightgbm`, `xgboost`, `hierarchicalforecast` (Nixtla — implementare nativă **MinT**), `shap`, `mapie` (Conformal Prediction), `eurostat`, `requests`/`httpx` (pentru INS TEMPO API și fluxurile BNR).
* **R (opțional pentru rutine econometrice specializate)**: `BVAR` (Kuschnig & Vashold — GLP prior), `midasr` (Ghysels), `seasonal` (interfață nativă X-13ARIMA-SEATS), `fable`/`hts`, `MCS`.

### 6.2 Roadmap de Implementare în 4 Faze

1. **Faza 1 — Infrastructură de Date, Tax Adjustment & Benchmarks (Săptămânile 1–3)**:
   - Automatizarea ingestiei INS TEMPO (`IPC101A`/`IPC102A`), BNR (XML + BD), Eurostat (`prc_hicp_minr`, `prc_hicp_inw`, `ei_bsco_m`) și piețe (Brent, TTF, FAO, EUR/RON).
   - Construirea calendarului fiscal (`TVA`, `accize`, `plafonare/liberalizare energie`) și a motorului `MoM` la taxe constante + reconstrucție `YoY`/`A12`.
   - Implementarea backtester-ului pseudo-real-time *ragged-edge* și a benchmark-urilor (`AO`, `SARIMAX`, `UCSV`).
2. **Faza 2 — Dezagregare IPC/CORE2/IAPC & Nucleul Econometric (Săptămânile 4–7)**:
   - Construirea ierarhiei celor 8 componente BNR + Bridge Model IPC $\leftrightarrow$ IAPC.
   - Implementarea modelelor dedicate: **MIDAS/RA-DFM** (1–3M), **ARDL/NARDL** (combustibili, alimente procesate), **Curba Phillips hibridă** și **BVAR-SV cu prognoze condiționate (Waggoner–Zha)** pentru ancora 12–24M + modulul de scenarii energetice OPCOM/TTF/ANRE.
3. **Faza 3 — Suita ML, Reconciliere MinT și Ensembling (Săptămânile 8–11)**:
   - Antrenarea suitei ML constrânse pe componente (`Elastic Net`, `Random Forest`, `LightGBM` cu monotonie, `Macro-RF`, `QRF`).
   - Implementarea reconcilierii ierarhice **MinT-Shrink**, a tranziției liniei pe orizont (*Horizon Blending*), a combinației **DMA / Convex Stacking** și a evaluării statistice complete (**DM-HLN**, **MCS**, **CRPS**, **PIT**).
4. **Faza 4 — NLP, Conformal Fan Charts și Automatizare Lunară (Săptămânile 12–14)**:
   - Integrarea indicilor de sentiment NLP din comunicatele și *Rapoartele asupra Inflației* BNR.
   - Calibrarea Fan Chart-urilor (**BVAR-SV + QRF + Adaptive Conformal Inference**) și a panoului **Grouped SHAP**.
   - Automatizarea rulării lunare la T+0 (ziua publicării IPC de către INS și a IAPC de către Eurostat), cu generare automată de raport executiv.

---

## 7. Bibliografie Academică și Instituțională Verificată

### Literatură Econometrică, Bayesiană și de Bănci Centrale
1. **Atkeson, A., & Ohanian, L. E. (2001).** *Are Phillips Curves Useful for Forecasting Inflation?* Federal Reserve Bank of Minneapolis Quarterly Review, 25(1), 2–11.
2. **Bańbura, M., Giannone, D., & Reichlin, L. (2010).** *Large Bayesian Vector Auto Regressions.* Journal of Applied Econometrics, 25(1), 71–92.
3. **Bańbura, M., Bobeica, E.,Bodnár, K., et al. (2023).** *Underlying inflation measures: an analytical guide for the euro area.* European Central Bank (ECB), Occasional Paper / Economic Bulletin analytical framework.
4. **Diebold, F. X., & Mariano, R. S. (1995).** *Comparing Predictive Accuracy.* Journal of Business & Economic Statistics, 13(3), 253–263.
5. **Doz, C., Giannone, D., & Reichlin, L. (2011).** *A two-step estimator for large approximate dynamic factor models based on Kalman filtering.* Journal of Econometrics, 164(1), 188–205.
6. **Foroni, C., Marcellino, M., & Schumacher, C. (2015).** *Unrestricted mixed data sampling (MIDAS): MIDAS regressions with unrestricted lag polynomials.* Journal of the Royal Statistical Society: Series A, 178(1), 57–82.
7. **Geweke, J., & Amisano, G. (2011).** *Optimal prediction pools.* Journal of Econometrics, 164(1), 130–141.
8. **Ghysels, E., Sinko, A., & Valkanov, R. (2007).** *MIDAS Regressions: Further Results and New Directions.* Econometric Reviews, 26(1), 53–90.
9. **Giacomini, R., & White, H. (2006).** *Tests of Conditional Predictive Ability.* Econometrica, 74(6), 1545–1578.
10. **Giannone, D., Lenza, M., & Primiceri, G. E. (2015).** *Prior Selection for Vector Autoregressions.* Review of Economics and Statistics, 97(2), 436–451.
11. **Hansen, P. R., Lunde, A., & Nason, J. M. (2011).** *The Model Confidence Set.* Econometrica, 79(2), 453–497.
12. **Harvey, D., Leybourne, S., & Newbold, P. (1997).** *Testing the equality of prediction mean squared errors.* International Journal of Forecasting, 13(2), 281–291.
13. **Koop, G., & Korobilis, D. (2013).** *Large time-varying parameter VARs.* Journal of Econometrics, 177(2), 185–198.
14. **Lenza, M., & Primiceri, G. E. (2022).** *How to estimate a vector autoregression after March 2020.* Journal of Applied Econometrics, 37(4), 688–699.
15. **Primiceri, G. E. (2005).** *Time Varying Structural Vector Autoregressions and Monetary Policy.* Review of Economic Studies, 72(3), 821–852.
16. **Raftery, A. E., Kárný, M., & Ettler, P. (2010).** *Online Prediction Under Model Uncertainty via Dynamic Model Averaging.* Technometrics, 52(1), 52–66.
17. **Stock, J. H., & Watson, M. W. (2007).** *Why Has U.S. Inflation Become Harder to Forecast?* Journal of Money, Credit and Banking, 39(s1), 3–33.
18. **Waggoner, D. F., & Zha, T. (1999).** *Conditional Forecasts in Dynamic Multivariate Models.* Review of Economics and Statistics, 81(4), 639–651.

### Literatură Machine Learning Macroeconomic, Reconciliere și Conformal Prediction
19. **Gibbs, I., & Candès, E. (2021).** *Adaptive Conformal Inference Under Distribution Shift.* Advances in Neural Information Processing Systems (NeurIPS), 34.
20. **Goulet Coulombe, P., Leroux, M., Stevanovic, D., & Surprenant, S. (2022).** *How is Machine Learning Useful for Macroeconomic Forecasting?* Journal of Applied Econometrics, 37(5), 920–964.
21. **Goulet Coulombe, P. (2024).** *The Macroeconomy as a Random Forest.* Journal of Applied Econometrics, 39(3), 401–421.
22. **Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., & Zilberman, E. (2021).** *Forecasting Inflation in a Data-Rich Environment: The Benefits of Machine Learning Methods.* Journal of Business & Economic Statistics, 39(1), 98–119.
23. **Meinshausen, N. (2006).** *Quantile Regression Forests.* Journal of Machine Learning Research, 7, 983–999.
24. **Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019).** *Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization.* Journal of the American Statistical Association (JASA), 114(526), 804–819.
25. **Xu, C., & Xie, Y. (2021).** *Conformal prediction interval for dynamic time-series.* International Conference on Machine Learning (ICML), PMLR 139.

### Studii Specifice României și Documentație Oficială (BNR, INS, Eurostat)
26. **Banca Națională a României (BNR).** *Raport asupra Inflației* (edițiile 2024–2026) — analiza structurii `CORE2 ajustat`, impactul liberalizării energiei electrice și al modificărilor fiscale din 2025–2026, traiectoria proiecțiilor pe termen mediu.
27. **Banca Națională a României (BNR) — Occasional Papers / Working Papers**: cercetări privind modelele pe termen scurt (**BVAR**, **MIDAS**, **RA-DFM**), aplicații **NLP/FinBERT** în analiza comunicării de politică monetară și combinarea prognozelor de densitate.
28. **Copaciu, M., Nalban, V., & Bulete, C. (BNR Working Papers).** *R.E.M. 2.0: An Estimated DSGE Model for Romania* — modelare structurală cu euroizare parțială, petrol și dezagregarea coșului de inflație.
29. **Nalban, V. (BNR).** Cercetări privind utilizarea modelelor **Bayesian VAR (BVAR)** pentru prognoza punctuală și de densitate a indicatorilor macroeconomici din România.
30. **Institutul Național de Statistică (INS).** *Metodologia Indicelui Prețurilor de Consum (IPC)*, *Buletinul Statistic de Prețuri* și baza de date **TEMPO Online** (`IPC101A`–`IPC105A`).
31. **Eurostat.** *Harmonised Index of Consumer Prices (HICP) — Methodological Manual* și documentația tranziției 2026 la **ECOICOP ver. 2**, baza **`2025 = 100`** și tabelele **`prc_hicp_minr`** / **`prc_hicp_inw`** (respectiv istoric `prc_hicp_midx`).

---

> **Înapoi la cuprins**: [00_Sinteza_Executiva_si_Ghid_Metodologic.md](./00_Sinteza_Executiva_si_Ghid_Metodologic.md)
