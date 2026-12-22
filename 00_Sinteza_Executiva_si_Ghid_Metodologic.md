# Prognoza pe Termen Scurt (12–24 Luni) a Inflației în România: Sinteză Executivă și Ghid Metodologic

> [!NOTE]
> Acest document este punctul de intrare al cercetării metodologice pentru construirea unui sistem instituțional de prognoză a inflației în România pe orizontul **12–24 luni**, acoperind **IPC național (INS)** și componentele sale, indicatorii de inflație de bază (**CORE1, CORE2, CORE2 ajustat**) și **IAPC / HICP (Eurostat)**.

---

## 1. Cuprinsul Pachetului de Cercetare

1. **[00_Sinteza_Executiva_si_Ghid_Metodologic.md](./00_Sinteza_Executiva_si_Ghid_Metodologic.md)** — Sinteză executivă, arhitectura generală a sistemului, matricea decizională Componentă $\times$ Orizont $\times$ Model și cele 7 principii de aur pentru România.
2. **[01_Structura_Statistica_IPC_CORE_IAPC_Romania.md](./01_Structura_Statistica_IPC_CORE_IAPC_Romania.md)** — Fundamentul statistic și definițiile exacte INS/BNR/Eurostat (IPC Laspeyres, CORE1/CORE2/CORE2 ajustat, cele 5 blocuri exogene, IAPC ECOICOP ver. 2 și baza `2025 = 100`), plus lecțiile șocurilor structurale 2022–2026.
3. **[02_Metodologii_Econometrice_ML_si_Hibride_12_24M.md](./02_Metodologii_Econometrice_ML_si_Hibride_12_24M.md)** — Analiză aprofundată (ecuații, literatură, limite pe eșantioane $T \approx 180\text{–}300$ luni) a modelelor econometrice (UCSV, NKPC, ARDL/NARDL, BVAR-SV, TVP-BVAR, RA-DFM, MIDAS, QPM/DSGE), regresii penalizate, Machine Learning tabelar, Deep Learning panel, NLP și arhitecturi hibride (Macro-RF, Residual Boosting).
4. **[03_Arhitectura_Metodologiei_de_Forecast_si_Date_Romania.md](./03_Arhitectura_Metodologiei_de_Forecast_si_Date_Romania.md)** — Blueprint operațional: modelarea în variații lunare (`MoM`) cu taxe constante, structura ierarhică dublă IPC + IAPC, modele dedicate pe fiecare componentă, tranziția pe sub-orizonturi (1–3M, 4–12M, 13–24M), catalogul complet al surselor de date și ingineria caracteristicilor.
5. **[04_Validare_Reconciliere_Incertitudine_si_Roadmap_Implementare.md](./04_Validare_Reconciliere_Incertitudine_si_Roadmap_Implementare.md)** — Protocol strict anti-leakage (pseudo-real-time *ragged-edge*), reconciliere ierarhică MinT, teste statistice de evaluare (DM-HLN, GW, MCS, CRPS, PIT), ensembling (DMA, Stacking, Prediction Pools), Fan Charts cu Conformal Prediction, explicabilitate (Grouped SHAP + BVAR HD), roadmap în 4 faze și bibliografie verificată.

---

## 2. Concluziile Cheie ale Cercetării

Construirea unei prognoze robuste a inflației pentru România pe orizontul **1–24 luni** nu poate fi rezolvată optim printr-un singur model monolitic — fie el un BVAR clasic, un DSGE sau un algoritm pur de Machine Learning (ex. Random Forest ori LSTM). Particularitățile economiei românești — serie istorică relativ scurtă post-stabilizare ($T \approx 240\text{–}300$ observații lunare), pondere ridicată a alimentelor și energiei în coșul de consum, frecvența șocurilor fiscale (TVA, accize) și de reglementare (plafonarea energiei în 2022–2025 urmată de liberalizarea din iulie 2025) — impun o **arhitectură hibridă multi-strat**:

1. **Dezagregare Bottom-Up + Reconciliere Ierarhică**: Prognozarea separată a celor **3 sub-componente ale CORE2 ajustat** (alimente procesate, mărfuri nealimentare core, servicii de piață core) și a celor **5 blocuri exogene** (LFO, combustibili, produse energetice, prețuri administrate, tutun și băuturi alcoolice) depășește sistematic prognoza directă a IPC agregat, deoarece determinanții economici sunt radical diferiți (de ex. salariile domină serviciile, pe când cursul și cotația Brent domină combustibilii). Coerența aritmetică pe întreaga ierarhie este garantată prin reconciliere **MinT (Minimum Trace)**.
2. **Complementaritatea Econometrie – Machine Learning pe Orizonturi**:
   - Pe termen foarte scurt (**1–3 luni / Nowcast**): **MIDAS / U-MIDAS**, **RA-DFM**, monitorizarea săptămânală a carburanților/energiei și calendarele fiscale/reglementate domină.
   - Pe termen tactic (**4–12 luni**): metodele **ML regularizate și non-liniare** (Elastic Net, Random Forest, LightGBM, Quantile Regression) și modelele **ARDL/ECM** surprind transmisia non-liniară a șocurilor externe, efectele de runda a II-a și interacțiunile dintre variabile fără supra-parametrizare.
   - Pe termen mediu-scurt (**13–24 luni**): modelele pur bazate pe arbori nu pot extrapola trenduri și nu încorporează mecanisme de echilibru; aici devin esențiale **ancorele macroeconomice structurale și bayesiene** (**BVAR condiționat pe traiectorii exogene**, **Curba Phillips hibridă** și revenirea spre anticipațiile pe termen mediu / ținta BNR de $2{,}5\% \pm 1\text{ pp}$).
3. **Modelarea în Variații Lunare (`MoM`) la Taxe Constante**: Modelarea directă a ratei anuale (`YoY`) introduce erori sistematice ori de câte ori un șoc mare intră sau iese din fereastra de 12 luni (*efecte de bază*, ilustrate pregnant de saltul din iulie–august 2025 și scăderea statistică din T3 2026). Sistemul trebuie să modeleze variația lunară curățată de taxe indirecte de runda I ($\tilde{\pi}_t^{(m)}$), să adauge scenariul fiscal/reglementat exogen și să reconstruiască indicele de prețuri $\hat{P}_{T+h}$ pentru a deriva ratele `YoY` și `A12`.
4. **Puntea IPC $\leftrightarrow$ IAPC (HICP)**: Deoarece BNR țintește **IPC național**, iar BCE/Comisia Europeană evaluează convergența prin **IAPC** (actualizat din 2026 la **ECOICOP ver. 2** și baza `2025 = 100` în `prc_hicp_minr`), arhitectura integrează un **Bridge Model** explicit care exploatează diferențele de ponderi și acoperire între cele două coșuri.

---

## 3. Diagrama Arhitecturii Sistemului de Forecast

```mermaid
flowchart TD
    A["Ingestie Date: INS TEMPO, BNR, Eurostat, Piețe, Calendar Fiscal/ANRE"] --> B["Curățare & Pregătire Real-Time: Ragged-Edge, Izolare TVA/Accize, Sezon"]
    B --> C1["Bloc Endogen: Sub-componente CORE2 Ajustat"]
    B --> C2["Bloc Exogen: LFO, Combustibili, Energie, Administrate, Tutun/Alcool"]
    B --> C3["Bloc Macro & IAPC: BVAR Conditionat, Curba Phillips, Bridge IPC-IAPC"]

    C1 --> D1["1-3M Nowcast: MIDAS, RA-DFM, SARIMAX"]
    C1 --> D2["4-12M Tactical: Elastic Net, RF, LightGBM, ARDL, Macro-RF"]
    C1 --> D3["13-24M Macro Anchor: BVAR-SV Conditionat, UCSV, NKPC"]

    C2 --> D4["Modele Dedicate + Scenarii: NARDL Brent, Curbe OPCOM/TTF, Calendar Accize/ANRE"]

    D1 --> E["Horizon Blending & Ensembling: DMA, Stacking Convex, Prediction Pools"]
    D2 --> E
    D3 --> E
    D4 --> E
    C3 --> E

    E --> F["Reconciliere Ierarhica MinT: IPC Total = CORE2 Ajustat + Exogene = Alim + Nealim + Serv"]
    F --> G["Reconstructie Indice P_t+h -> Rate MoM, YoY, A12 si Bridge IAPC"]
    G --> H["Incertitudine & Explicabilitate: Fan Charts, Conformal Prediction, Grouped SHAP, BVAR HD"]
```

---

## 4. Matricea Decizională: Componentă $\times$ Orizont $\times$ Metodologie

| Țintă / Componentă | Pondere tipică în IPC | Orizont 1–3M (Nowcast) | Orizont 4–12M (Tactic) | Orizont 13–24M (Macro-Ancoră) | Determinanți economici primari |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **CORE2 Ajustat (Agregat)** | ~60–63% | RA-DFM, U-MIDAS, Agregare bottom-up | Agregare bottom-up + Elastic Net / RF / BVAR | BVAR-SV condiționat, Curba Phillips hibridă, UCSV | Output gap, ULC/salarii, EUR/RON, anticipații, costuri energie/alimente |
| **— Alimente procesate** | ~18–20% | SARIMAX, U-MIDAS | ARDL/ECM, LightGBM, RF | BVAR, ECM cu prețuri agricole | IPP alimentar, FAO Food (RON), energie, salarii retail, cerere |
| **— Mărfuri nealimentare core** | ~23–25% | SARIMAX, Elastic Net | Elastic Net, Macro-RF, Curba Phillips deschisă | BVAR condiționat, NKPC | EUR/RON (ERPT), NEIG Zona Euro, IPP bunuri consum, GSCPI, credit consum |
| **— Servicii de piață core** | ~17–19% | SARIMA + calendar ajustări | UCSV, Curba Phillips salarială, Elastic Net | UCSV, NKPC salarială, BVAR | Salariu mediu & minim, ULC, șomaj/tensiune piața muncii, chirii (EUR/RON), indexare |
| **LFO (Legume, Fructe, Ouă)** | ~5–6% | SARIMAX (Fourier) + date săptămânale | LightGBM/RF cu anomalii meteo + sezonalitate | Medie sezonieră istorică + trend agro | Anomalii temperatură/secetă (ANM/ERA5), sezonalitate recoltă, prețuri producător |
| **Combustibili** | ~7–8% | MIDAS săptămânal (preț pompă + Brent) | NARDL/ECM (Brent $\times$ USD/RON) + accize | Curba futures ICE Brent + curs BVAR + accize | Brent, crack spread, USD/RON, accize, marje distribuție |
| **Produse energetice (El./Gaze)** | ~8–10% | Tarif reglementat / PZU / contracte | Scenarii ANRE + curbe futures OPCOM/TTF | Curbe forward TTF/OPCOM + reglementare | Prețuri angro energie/gaze, scheme plafonare/liberalizare, tarife rețea |
| **Prețuri administrate** | ~8–10% | Calendar decizii ANRE / autorități locale | Reguli indexare cu inflația trecută + calendar | Revenire la trend / regulă indexare | Decizii administrative (apă, salubritate, medicamente, transport public) |
| **Tutun și băuturi alcoolice** | ~6–8% | Calendar accize + defazaj stocuri | Model semi-determinist accize + pass-through | Calendar fiscal + inflație core de fundal | Calendar fiscal accize (Codul Fiscal), TVA, politică comercială producători |
| **IAPC / HICP (Eurostat)** | 100% (teritorial) | Bridge IPC$\to$IAPC + ECOICOP v2 bottom-up | Bridge + agregare `TOT_X_NRG_FOOD`, `NRG`, `FOOD` | BVAR pe IAPC + Bridge cu IPC | Ecart ponderi ABF vs. Conturi Naționale, turism/nerezidenți, structură ECOICOP v2 |

---

## 5. Cele 7 Principii de Aur (și Capcane Specifice României)

1. **Nu modela niciodată direct inflația anuală (`YoY`) ca țintă primară**: Ratele `YoY` amestecă dinamica curentă a prețurilor cu șocul de acum 12 luni. Modelează variația lunară (`MoM`) la taxe constante și reconstruiește traiectoria `YoY` prin acumulare exponențială a variațiilor prognozate.
2. **Separă strict șocurile fiscale și administrative (Runda I vs. Runda a II-a)**: Modificările de TVA, accize sau eliminarea plafonării la energie (ex. iulie–august 2025) trebuie tratate prin variabile deterministe exogene sau prin scăderea efectului mecanic de runda I înainte de estimarea modelelor statistice/ML. Altfel, arborii și regresiile vor confunda un salt legislativ unic cu o dinamică macroeconomică recurentă.
3. **Nu confunda acronimele și definițiile BNR vs. Eurostat**: În metodologia BNR pentru România, **LFO** înseamnă **Legume, Fructe, Ouă** (alimente volatile), nu *Light Fuel Oil*. De asemenea, **CORE2 ajustat** exclude explicit administratele, LFO, combustibilii/produsele energetice și tutunul/alcoolul, fiind diferit de agregatul Eurostat `TOT_X_NRG_FOOD` (care exclude toate produsele alimentare și energia).
4. **Respectă structura în trepte a eșantionului românesc ($T \approx 240\text{–}300$)**: Pe serii lunare de 15–25 de ani, modelele cu foarte mulți parametri (VAR nepenalizat, Deep Learning pe o singură serie, XGBoost cu adâncime mare) suferă sever de overfitting. Folosește regularizare bayesiană/penalizată, arbori puțin adânci (`max_depth` 2–4), constrângeri de monotonie și modele panel pe sub-categorii.
5. **Alinierea strictă pseudo-real-time (*Ragged-Edge*)**: La momentul rulării prognozei (de ex. imediat după publicarea IPC de către INS, în jurul datei de 11–14 a lunii), indicii de prețuri sunt disponibili pentru luna $t-1$, dar salariile și producția industrială pot fi disponibile doar până la $t-2$, iar PIB-ul trimestrial doar pentru trimestrul anterior. Backtesting-ul fără reproducerea acestui decalaj induce *data leakage* sever și supraestimează fals acuratețea pe termen scurt.
6. **Nu lăsa modelele bazate pe arbori să extrapoleze trenduri sau niveluri**: Random Forest și LightGBM nu pot genera valori în afara intervalului observat în antrenament. Toate seriile țintă și predictorii nesezonali trebuie aduși la **variații staționare** (diferențe logaritmice lunare, gap-uri, spread-uri), iar la orizontul 13–24M predicția trebuie ancorată în modele liniare/bayesiene.
7. **Cuantifică incertitudinea asimetric și explică economic fiecare prognoză**: O prognoză punctuală fără intervale de încredere calibrate (*Fan Charts*) și fără descompunerea contribuțiilor pe blocuri (CORE2 ajustat vs. Exogene, respectiv Cerere vs. Costuri vs. Curs vs. Fiscal prin Grouped SHAP / BVAR Historical Decomposition) este inutilizabilă într-un proces decizional de politică monetară, trezorerie bancară sau planificare corporativă.

---

> **Pasul următor recomandat**: Parcurge **[01_Structura_Statistica_IPC_CORE_IAPC_Romania.md](./01_Structura_Statistica_IPC_CORE_IAPC_Romania.md)** pentru specificațiile statistice exacte ale seriilor INS, BNR și Eurostat.
