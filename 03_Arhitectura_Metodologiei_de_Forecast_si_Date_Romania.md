# Arhitectura Operațională a Metodologiei de Forecast și Ecosistemul de Date pentru România

> [!NOTE]
> Acest document definește specificația inginerească și econometrică completă a sistemului de prognoză pe **1–24 luni** pentru România: transformarea matematică a țintei, ierarhia dublă IPC + IAPC, modelele dedicate pe fiecare componentă, tranziția între orizonturi, sursele de date și ingineria caracteristicilor.

---

## 1. Formularea Matematică a Variabilei Țintă și Reconstrucția Ratei Anuale

### 1.1 Regula fundamentală: Modelare în `MoM` la taxe constante, NU în `YoY`
Rata anuală a inflației $\pi_t^{(12)} = 100 \cdot (P_t / P_{t-12} - 1)$ este o sumă mobilă pe 12 luni a șocurilor lunare. Modelarea directă a $\pi_t^{(12)}$ pe orizontul $1\text{–}24$ luni introduce distorsiuni grave ori de câte ori apare un șoc discret (ex. majorarea TVA/accizelor și liberalizarea energiei din iulie–august 2025, urmate de ieșirea lor din bază în T3 2026).

Prin urmare, pentru orice componentă $k$, ținta modelată este **variația logaritmică lunară (`MoM`) curățată de efectul mecanic de runda I al taxelor indirecte și al modificărilor legislative discrete**:

$$\pi_{k, t}^{(m)} = 100 \cdot \ln\left(\frac{P_{k,t}}{P_{k,t-1}}\right), \qquad \tilde{\pi}_{k, t}^{(m)} = \pi_{k, t}^{(m)} - \tau_{k, t}^{\text{TVA/accize/plafon}}$$

Unde $\tau_{k, t}$ este contribuția contabilă estimată ex-ante a modificării cotei de TVA, a accizei sau a trecerii de la tarif plafonat la tarif liberalizat.

### 1.2 Reconstrucția traiectoriei `MoM`, `YoY` și `A12` (preluare exactă a efectelor de bază)
Odată obținute prognozele lunare la taxe constante $\hat{\tilde{\pi}}_{k, T+j|T}^{(m)}$ pentru $j = 1, \dots, 24$, se adaugă calendarul fiscal/reglementat cunoscut $\tau_{k, T+j}^{\text{scenariu}}$ și se reconstruiește nivelul indicelui:

$$\hat{\pi}_{k, T+j|T}^{(m)} = \hat{\tilde{\pi}}_{k, T+j|T}^{(m)} + \tau_{k, T+j}^{\text{scenariu}}$$

$$\hat{P}_{k, T+h|T} = P_{k, T} \cdot \exp\left(\frac{1}{100} \sum_{j=1}^{h} \hat{\pi}_{k, T+j|T}^{(m)}\right)$$

Din seria mixtă (realizată $P_{k,t}$ pentru $t \le T$ și prognozată $\hat{P}_{k,T+h|T}$ pentru $h \ge 1$) se calculează exact:
* **Rata anuală (`YoY`)**: $\hat{\pi}_{k, T+h|T}^{(12)} = 100 \cdot \left(\frac{\hat{P}_{k, T+h|T}}{\tilde{P}_{k, T+h-12}} - 1\right)$, unde $\tilde{P}_{t}$ este valoarea realizată dacă $t \le T$ sau prognozată dacă $t > T$. Efectele de bază (precum cele din T3 2026) sunt astfel capturate cu precizie aritmetică de 100%.
* **Rata medie anuală pe 12 luni (`A12`)**:
  $$\hat{\pi}_{k, T+h|T}^{\text{A12}} = 100 \cdot \left(\frac{\sum_{m=0}^{11} \tilde{P}_{k, T+h-m}}{\sum_{m=12}^{23} \tilde{P}_{k, T+h-m}} - 1\right)$$

### 1.3 Direct Multi-Step vs. Iterated (Recursive) Forecasting
* **Strategia Iterativă (Recursive)** — *pentru BVAR, ARDL, QPM*: se estimează dinamica la pasul $t+1$ și se iterează sistemul pe $h=1\dots 24$. Avantaj: coerență internă între variabilele macro (dobândă, curs, output gap, inflație) și utilizare eficientă a eșantionului.
* **Strategia Directă pe Orizonturi / Cumulativă** — *pentru Elastic Net, Random Forest, LightGBM, MIDAS*: pentru fiecare orizont $h \in \{1, \dots, 24\}$ (sau grupat în blocuri cu țintă cumulativă normalizată anualizat $\frac{12}{h}\ln(P_{t+h}/P_t)$), se antrenează un model $f_h(\mathbf{X}_t)$ fără a necesita prognozarea tuturor predictorilor exogeni pe 24 de pași. Evită acumularea erorilor recursive în ML.

---

## 2. Arhitectura Ierarhică Dublă (IPC + CORE2 Ajustat + IAPC)

Sistemul menține două ierarhii paralele conectate printr-un **Bridge Model** explicit:

```mermaid
flowchart LR
    subgraph IPC_Nat ["Ierarhia IPC National (INS / BNR)"]
        IPC["IPC Total (100%)"]
        C2A["CORE2 Ajustat (~60-63%)"]
        EX["Bloc Exogen (~37-40%)"]
        AP["Alimente procesate"]
        MNA["Marfuri nealim. core"]
        SRV["Servicii de piata core"]
        LFO["LFO: Legume, Fructe, Oua"]
        CMB["Combustibili"]
        NRG["Produse energetice"]
        ADM["Preturi administrate"]
        TUT["Tutun si alcool"]
        IPC --- C2A
        IPC --- EX
        C2A --- AP
        C2A --- MNA
        C2A --- SRV
        EX --- LFO
        EX --- CMB
        EX --- NRG
        EX --- ADM
        EX --- TUT
    end

    subgraph IAPC_Eur ["Ierarhia IAPC / HICP (Eurostat ECOICOP v2)"]
        HICP["IAPC Total (CP00)"]
        HCORE["TOT_X_NRG_FOOD"]
        HFOOD["FOOD_P + FOOD_NP"]
        HNRG["NRG (Energie)"]
        HIGD["IGD_NNRG (NEIG)"]
        HSERV["SERV"]
        HICP --- HCORE
        HICP --- HFOOD
        HICP --- HNRG
        HCORE --- HIGD
        HCORE --- HSERV
    end

    IPC <-->|"Bridge Model: Diferenta ponderi + Acoperire teritoriala + AR(1)"| HICP
```

### 2.1 Agregarea cu ponderi variabile anual și reconcilierea încrucișată INS
Deoarece INS actualizează ponderile $w_{k, y}$ în luna ianuarie a fiecărui an, agregarea bottom-up respectă formula exactă:
$$\hat{\pi}_{\text{IPC}, T+h}^{(m)} = \sum_{k=1}^{8} w_{k, y(T+h)} \cdot \hat{\pi}_{k, T+h}^{(m)}$$
Pentru anul $y+1$ (când ponderile oficiale ABF nu au fost încă publicate), se utilizează ponderile anului $y$ actualizate prin *price-updating* până în decembrie $y$ (exact procedura standard Eurostat/INS). În plus, cele 8 blocuri BNR se mapează și pe cele **3 mari grupe INS** (Mărfuri alimentare, Mărfuri nealimentare, Servicii), permițând o reconciliere încrucișată cu eventuale modele directe pe cele 3 grupe INS.

### 2.2 Bridge Model: IPC (INS) $\leftrightarrow$ IAPC (Eurostat)
Pentru a obține prognoze IAPC (`CP00`, `TOT_X_NRG_FOOD`) complet coerente cu prognoza IPC, se combină două rute:
1. **Reponderare pe coșul ECOICOP v2**: Aplicarea ponderilor Eurostat (`prc_hicp_inw`) asupra prognozelor pe categorii echivalente ale IPC (`Alimente procesate`, `Alimente neprocesate`, `NEIG`, `Servicii`, `Energie`).
2. **Ecuația de punte pentru ecartul rezidual**:
   $$\Delta_{\text{IAPC}-\text{IPC}, t} = \pi_t^{\text{IAPC}} - \pi_t^{\text{IPC}} = \underbrace{\sum_{k} \left(w_{k, y}^{\text{IAPC}} - w_{k, y}^{\text{IPC}}\right) \pi_{k, t}}_{\text{Efect de structura a ponderilor}} + \underbrace{\beta_1 \Delta \ln(\text{Sosiri nerezidenti})_t + \beta_2 D_t^{\text{ECOICOP v2}}}_{\text{Efect acoperire teritoriala & clasificare}} + u_t$$
   unde $u_t$ este modelat ca un proces staționar AR(1)/ARMA(1,1).

---

## 3. Modele Dedicate pe Fiecare Componentă a Coșului

Fiecare din cele 8 componente are un proces generator de date distinct și necesită o suită dedicată de modele și predictori:

### 3.1 Sub-componentele CORE2 Ajustat (Motorul de Persistență și Cerere)

1. **Alimente procesate (~18–20% din IPC)**:
   * **Caracteristici**: Răspunde cu un lag de 2–6 luni la costurile inputurilor agricole și energetice, la marjele de retail și la cererea internă.
   * **Modele**: ARDL/ECM + BVAR + LightGBM / Random Forest.
   * **Predictori cheie**: IPP industria alimentară (`STS` / INS), indicele FAO Food Price transformat în RON ($\text{FAO} \times \text{USD/RON}$), cotații futures grâu/porumb/ulei, tarife energie pentru companii, salariul mediu în comerț și industria alimentară, sondaje DG ECFIN (așteptări prețuri vânzare retail).

2. **Mărfuri nealimentare core (~23–25% din IPC)**:
   * **Caracteristici**: Cel mai expus canal la **cursul de schimb (ERPT)** și la prețurile bunurilor importate din Zona Euro și Asia.
   * **Modele**: Curba Phillips deschisă + Elastic Net + Macro-RF (Goulet Coulombe, 2024) + BVAR condiționat.
   * **Predictori cheie**: $\Delta \ln(\text{EUR/RON})$ și $\Delta \ln(\text{USD/RON})$ pe laguri 1–6M, HICP NEIG Zona Euro (`IGD_NNRG` EA), IPP bunuri de consum nealimentare (intern și extern), Global Supply Chain Pressure Index (GSCPI), vânzări cu amănuntul bunuri nealimentare, creditul de consum în RON, stocuri/comenzi industrie.

3. **Servicii de piață core (~17–19% din IPC)**:
   * **Caracteristici**: Componenta cu cea mai mare **persistență** (*stickiness*) și cel mai puternic semnal pentru politica monetară pe orizontul 12–24M.
   * **Modele**: **UCSV (Stock–Watson)** + **Curba Phillips salarială** + Elastic Net + BVAR.
   * **Predictori cheie**: Creșterea salariului mediu net și brut (economie și servicii de piață), ULC (costul unitar cu forța de muncă), rata șomajului BIM și rata locurilor de muncă vacante, majorările **salariului minim brut** (variabilă exogenă de politică cu impact direct în HORECA și servicii), $\Delta \ln(\text{EUR/RON})$ (pentru chirii și telecomunicații indexate în euro), așteptări prețuri servicii DG ECFIN, inflația realizată din ultimele 12 luni (indexare retrospectivă).

### 3.2 Cele 5 Blocuri Exogene (Modele Specializate și Scenarii)

4. **LFO — Legume, Fructe, Ouă (~5–6% din IPC)**:
   * **Caracteristici**: Sezonalitate intra-anuală extrem de pronunțată (scăderi vara, creșteri iarna/primăvara) + șocuri meteo.
   * **Modele**: SARIMAX cu termeni Fourier ($\sin(2\pi k t/12), \cos(2\pi k t/12)$) + LightGBM/RF cu anomalii climatice.
   * **Predictori cheie**: Anomalii de temperatură și deficit de precipitații/secetă în România și sud-estul Europei (date ANM / Copernicus ERA5), indicele prețurilor produselor agricole la poarta fermei (INS), cursul EUR/RON (importuri de legume/fructe în extrasezon). La 13–24M revine la profilul sezonier mediu istoric.

5. **Combustibili (~7–8% din IPC)**:
   * **Caracteristici**: Transmisie rapidă (1–4 săptămâni) și adesea asimetrică ("rockets and feathers") de la cotațiile internaționale și cursul USD/RON.
   * **Modele**: MIDAS pe date săptămânale (*Weekly Oil Bulletin* + Brent zilnic) pentru $h=1\text{–}3$M; NARDL/ECM + curba futures ICE Brent pentru $h=4\text{–}24$M.
   * **Predictori cheie**: Cotația ICE Brent (spot + curba futures 24M), crack spread motorină/benzină Europa, curs USD/RON, modificările legale de **acciză la carburanți** (calculate exact în lei/litru + TVA aferentă!).

6. **Produse energetice — Electricitate, Gaze naturale, Energie termică (~8–10% din IPC)**:
   * **Regulă critică**: **Nu se prognozează prin regresii pure pe serii istorice**, deoarece perioada 2022–2025 a fost dominată de plafoane legislative (OUG 27/2022), iar din iulie 2025 piața energiei electrice a intrat în regim liberalizat.
   * **Modele**: Modul hibrid de **scenarii de piață + reglementare**:
     - Pentru $h=1\text{–}3$M: tarifele medii din ofertele furnizorilor de ultimă instanță / piețe angro OPCOM (PZU) și BRM.
     - Pentru $h=4\text{–}24$M: transmisia din curbele forward **TTF (gaze naturale)** și **OPCOM/EEX (electricitate)** + tarifele de distribuție/transport reglementate de ANRE + ipoteze explicite privind eventuale măsuri fiscale/de sprijin.

7. **Prețuri administrate (~8–10% din IPC)**:
   * **Modele**: Model bazat pe **calendarul deciziilor administrative** (apă, canalizare, salubritate, transport public local/CFR, medicamente CANAMED) pe 1–6M și reguli de indexare cu inflația realizată din anul precedent + componente de cost energetic la 7–24M.

8. **Tutun și băuturi alcoolice (~6–8% din IPC)**:
   * **Modele**: Model **semi-determinist bazat pe Codul Fiscal** (calendarul multianual al creșterilor de accize la țigarete și alcool, aplicat de regulă la 1 ianuarie / 1 aprilie) + pass-through empiric (în România, creșterile de acciză la tutun se reflectă treptat pe parcursul a 1–3 luni din cauza epuizării stocurilor cu timbre vechi) + o componentă reziduală corelată cu `CORE2 ajustat`.

---

## 4. Strategia de Tranziție pe Cele 3 Sub-Orizonturi (*Horizon Blending*)

Deoarece avantajul comparativ al modelelor se schimbă pe măsură ce crește orizontul $h$, ponderea fiecărei familii de modele variază printr-o funcție lină de tranziție $\alpha_m(h)$:

$$\hat{\pi}_{k, T+h}^{\text{final}} = \sum_{m \in \mathcal{M}} w_{k, m}(h) \cdot \hat{\pi}_{k, T+h}^{(m)}, \qquad \sum_m w_{k,m}(h) = 1$$

1. **Orizont 1–3 luni (*Nowcasting & Short-Term Tracking*)**:
   - **Domină**: RA-DFM, MIDAS/U-MIDAS (date zilnice/săptămânale Brent, curs, prețuri pompă), SARIMAX, modele cu calendar fiscal/ANRE exact.
   - Ponderea tipică: ~50% modele de frecvență înaltă/calendar, ~30% ML tactic (Elastic Net/RF), ~20% BVAR.
2. **Orizont 4–12 luni (*Tactical Horizon*)**:
   - **Domină**: Agregarea bottom-up din suita **ML regularizată (Elastic Net, RF, LightGBM, Macro-RF)** + **ARDL/ECM** + **BVAR-SV**.
   - Aici captarea non-linearităților (transmiterea salariilor și a șocurilor externe din ultimele 2–3 trimestre) produce cel mai mare câștig de acuratețe.
3. **Orizont 13–24 luni (*Medium-Term Macro Anchor*)**:
   - **Domină**: **BVAR-SV condiționat**, **Curba Phillips hibridă** și **UCSV** (ancorate spre anticipațiile pe termen mediu și ținta BNR de $2{,}5\%$), plus curbe futures pentru energie/carburanți.
   - Ponderea modelelor ML pur bazate pe arbori scade gradual spre 10–15% (sau este păstrată doar prin arhitectura **Macro-RF** ori **Econometric + ML Residual**), prevenind derivarea sau blocarea prognozelor în platouri artificiale.

---

## 5. Catalogul Complet al Surselor de Date pentru România

| Bloc economic | Indicatori cheie | Sursă și Cod / Referință exactă | Frecvență | Lag publicare (*Ragged Edge*) | Transformare staționară | Tratament revizuiri |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Ținte IPC (Național)** | IPC Total, Alimente, Nealimentare, Servicii, Indicii parțiali (excl. tutun, combustibili, reglementate, LFO), 215 posturi | **INS TEMPO Online**: `IPC101A`, `IPC102A`, `IPC103A`, `IPC104A`, `IPC105A` + *Buletin Statistic de Prețuri* | Lunar | ~11–14 zile după sfârșitul lunii | $100 \cdot \Delta \ln(P_t)$ + ajustare fiscală runda I | Fără revizuiri (doar ponderi anuale în ianuarie) |
| **Ținte CORE (BNR)** | CORE1, CORE2, CORE2 ajustat, sub-componente și blocuri exogene | **BNR**: Baza de date interactivă & *Raport asupra Inflației* (seturi de date anexe) | Lunar | Simultan / +1–3 zile după IPC INS | $100 \cdot \Delta \ln(P_t)$ + ajustare TVA/accize | Fără revizuiri majore |
| **Ținte IAPC (Eurostat)** | IAPC Total (`CP00`), `TOT_X_NRG_FOOD`, `IGD_NNRG`, `SERV`, `FOOD_P`, `FOOD_NP`, `NRG`, ponderi ECOICOP v2 | **Eurostat**: `prc_hicp_minr` (baza `2025=100`, ECOICOP v2), `prc_hicp_inw`, istoric `prc_hicp_midx` | Lunar | ~17–19 zile după sfârșitul lunii (flash/final RO) | $100 \cdot \Delta \ln(P_t)$ / `RCH_M` | Rare (doar la re-bază / schimbare clasificare 2026) |
| **Piața muncii & Salarii** | Câștig salarial mediu brut/net (total și pe sectoare), șomaj BIM, locuri vacante, ULC | **INS TEMPO**: `FOM106E`/`FOM107E`, `AMG`; **Eurostat**: `earn_nt_net`, `une_rt_m`, `namq_10_a10_e` | Lunar / Trimestrial | 40–45 zile (salarii) / 65–70 zile (ULC) | $\Delta \ln(\text{Salarii})$, rată șomaj în nivel/$\Delta$ | Revizuiri minore pe date provizorii |
| **Activitate reală & Cerere** | PIB real (date brute/ajustate sezonier), producție industrială, cifră de afaceri comerț cu amănuntul, construcții | **INS TEMPO**: `CON`, `IND`, `COM`; **Eurostat**: `namq_10_gdp`, `sts_inpr_m`, `sts_trtu_m` | Lunar / Trimestrial | 35–45 zile (lunar) / 45–70 zile (PIB flash/prov.) | $\Delta \ln$, output gap (Kalman/HP one-sided) | **Critice** la PIB (vintage-uri real-time necesare!) |
| **Prețuri producător & Extern** | IPP piața internă/externă (alimentar, bunuri consum, energie), Prețuri agricole, HICP Zona Euro | **INS TEMPO**: `IPP`; **Eurostat**: `sts_inppd_m`, `prc_hicp_minr` (EA20) | Lunar | 30–35 zile | $\Delta \ln(\text{IPP}_t)$ | Revizuiri lunare minore |
| **Monetar, Financiar & Curs** | EUR/RON, USD/RON, dobândă politică monetară BNR, ROBOR 3M/6M, IRCC, M3, credit neguvernamental (RON/valută) | **BNR**: Flux XML zilnic cursuri & Baza de date interactivă | Zilnic / Lunar | T+0 (curs/ROBOR) / ~25 zile (M3/credit) | $\Delta \ln(\text{curs})$, nivel/spread dobânzi, $\Delta \ln(\text{M3})$ | Fără revizuiri la curs/dobânzi |
| **Sondaje & Anticipații** | Indicatori de încredere și așteptări privind prețurile de vânzare (industrie, comerț, servicii, construcții, consumatori ESI) | **Comisia Europeană (DG ECFIN)** / Eurostat `ei_bsco_m`, `ei_bsin_m`, `ei_bsrt_m`, `ei_bsse_m` + sondaj BNR/CFA | Lunar | Sfârșitul lunii curente (**T+0**, înainte de IPC!) | Sold conjunctural (nivel sau $\Delta$); z-score | Fără revizuiri |
| **Piețe Mărfuri & Energie** | ICE Brent (spot & futures), TTF gaze naturale, OPCOM PZU/forward, FAO Food Price Index, GSCPI, Weekly Oil Bulletin | **ICE / EEX / OPCOM / FAO / NY Fed (GSCPI) / EC Oil Bulletin** | Zilnic / Săpt. / Lunar | T+0 / T+3 zile | $\Delta \ln$, spread față de media 12M, curba forward | Fără revizuiri |
| **Fiscal, Reglementat & Clima** | Cote TVA, calendar accize, salariu minim, tarife ANRE / scheme energie, anomalii temperatură/precipitații | **MFP / Monitorul Oficial / ANRE / ANM / Copernicus ERA5** | Discret / Lunar | Cunoscute ex-ante (legislație) / T+5 zile (meteo) | Variabile dummy/cantitative ($\tau_t^{\text{TVA}}$, $\tau_t^{\text{accize}}$), anomalie standardizată | N/A |

---

## 6. Ingineria Caracteristicilor (*Feature Engineering*) Specifică Inflației

Pentru a maximiza semnalul fără a exploda dimensionalitatea pe $T \approx 240$ observații, matricea de caracteristici $\mathbf{X}_t$ se construiește pe 6 clase structurate:

1. **Structura parcimonioasă de laguri și *Momentum***:
   - Laguri selecționate pe dinamica lunară ajustată sezonier ($\pi_{t-1}^{SA}, \pi_{t-2}^{SA}, \pi_{t-3}^{SA}, \pi_{t-6}^{SA}, \pi_{t-12}^{SA}$) — evitând includerea tuturor celor 12 laguri neconstrânse în modelele ML.
   - **Inflation Momentum (3M/3M anualizat)**:
     $$M_t^{(3\text{M})} = \left[\left(\frac{\bar{P}_{t, t-2}^{SA}}{\bar{P}_{t-3, t-5}^{SA}}\right)^4 - 1\right] \cdot 100$$
     Acest indicator captează rapid schimbările de viteză ale inflației subiacente înainte ca rata `YoY` să reacționeze.
2. **Măsuri statistice interne de inflație de bază și difuzie (Cross-Sectional IPC)**:
   - Din cele ~50–100 de sub-serii IPC/ECOICOP disponibile lunar, se calculează ca *features* pentru modelele agregate:
     - **Trimmed Mean (10% / 15%)** și **Weighted Median** ale distribuției variațiilor lunare;
     - **Indici de difuzie**: procentul ponderat din coșul IPC a cărui rată anualizată depășește pragurile de $3\%$, $5\%$ sau $8\%$ (semnal timpuriu de generalizare a presiunilor inflaționiste!).
3. **Extracție de factori pe blocuri (*Block-PCA / PLS*)**:
   - În loc să introducem 40 de indicatori de activitate reală și piața muncii separat într-un Random Forest, extragem **primii 2 factori principali (PCA)** ai blocului real, **primul factor** al blocului monetar-financiar, și **primul factor** al sondajelor de prețuri DG ECFIN — calculate *strict* în fereastra de training.
4. **Transformări economice cu sens cauzal (Spread-uri și Presiuni)**:
   - *Pipeline pressure*: diferența dintre dinamica IPP bunuri de consum și IPC bunuri ($\Delta \ln \text{IPP}_{t-1} - \pi_{t-1}^{\text{bunuri}}$) — măsoară marja de preț ne-transmisă încă în retail.
   - *Real wage-productivity gap*: $\Delta \ln \text{Salariu real}_t - \Delta \ln \text{Productivitate}_t$.
5. **Interacțiuni non-liniare motivate economic**:
   - `ERPT × Regim de inflație ridicată`: produsul $\Delta \ln(\text{EUR/RON})_{t-1} \cdot \mathbb{I}(\pi_{t-1}^{(12)} > 4\%)$, testat empiric ca amplificator al transmisiei cursului în perioade de așteptări dezancorate.
   - `Șoc energie × Ponderea energiei` pentru captarea efectelor indirecte de runda a II-a în alimentele procesate și servicii.
6. **Variabile deterministe de politică și calendar**:
   - Indicatori separați pentru runda I a TVA (`d_VAT_shock`), accize (`d_excise`), scheme de plafonare/liberalizare (`regime_cap_energy`), și factori calendaristici (Paște ortodox, lună de ianuarie cu actualizare de ponderi și ajustări anuale de tarife).

---

> **Pasul următor recomandat**: Parcurge **[04_Validare_Reconciliere_Incertitudine_si_Roadmap_Implementare.md](./04_Validare_Reconciliere_Incertitudine_si_Roadmap_Implementare.md)** pentru protocolul de backtesting anti-leakage, reconcilierea MinT, testele statistice și planul de implementare software.
