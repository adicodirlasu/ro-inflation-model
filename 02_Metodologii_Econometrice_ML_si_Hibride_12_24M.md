# Metodologii Econometrice, Semi-Structurale, Machine Learning și Hibride pentru Prognoza Inflației (12–24 Luni)

> [!NOTE]
> Acest document analizează critic familiile de modele aplicabile prognozei inflației pe orizontul **1–24 luni** într-o economie mică, deschisă și emergentă precum România, unde lungimea utilă a eșantionului lunar post-stabilizare este de regulă $T \approx 180\text{–}300$ observații, iar rupturile structurale și șocurile de ofertă sunt frecvente.

---

## 1. Benchmark-uri și Modele Univariate / Componente Neobservate

Niciun model sofisticat de Machine Learning sau BVAR nu trebuie pus în producție fără a demonstra câștiguri statistic semnificative (*out-of-sample*) față de benchmark-uri parcimonioase.

### 1.1 Random Walk, Atkeson–Ohanian (AO) și AR(p) / SARIMAX
* **Atkeson–Ohanian (2001)**: Prognozează inflația medie pe următoarele 12 luni egală cu media ultimelor 12 luni:
  $$\hat{\pi}_{t+h|t}^{\text{AO}} = \frac{1}{12} \sum_{j=0}^{11} \pi_{t-j}$$
  Deși naiv, acest benchmark este surprinzător de greu de bătut în perioade de stabilitate și reprezintă testul de referință pentru orizonturile $h \in [12, 24]$.
* **SARIMAX cu variabile de intervenție**:
  $$\Phi(L)\Phi_s(L^{12})(1-L)^d (1-L^{12})^D \pi_t^{(m)} = c + \mathbf{\beta}' \mathbf{D}_t^{\text{fiscal/calendar}} + \Theta(L)\Theta_s(L^{12})\varepsilon_t$$
  Unde $\mathbf{D}_t$ include efecte de Paște mobil (*Easter effects* — foarte relevante în România pentru alimente în aprilie/mai), modificări de TVA/accize și zile lucrătoare. Pentru ajustarea sezonieră, standardul instituțional rămâne **X-13ARIMA-SEATS** (rulată strict în fereastra de antrenament în backtest pentru a evita *data leakage*).

### 1.2 UCSV (Unobserved Components with Stochastic Volatility — Stock & Watson, 2007)
Este unul dintre cele mai puternice benchmark-uri pentru **CORE2 ajustat** și **Servicii**, deoarece separă trendul persistent al inflației ($\tau_t$) de zgomotul tranzitoriu ($\varepsilon_t$), permițând varianțelor ambelor componente să varieze în timp:

$$\pi_t = \tau_t + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma_{\varepsilon, t}^2)$$
$$\tau_t = \tau_{t-1} + \eta_t, \qquad \eta_t \sim \mathcal{N}(0, \sigma_{\eta, t}^2)$$
$$\ln \sigma_{\varepsilon, t}^2 = \ln \sigma_{\varepsilon, t-1}^2 + \nu_{\varepsilon, t}, \qquad \ln \sigma_{\eta, t}^2 = \ln \sigma_{\eta, t-1}^2 + \nu_{\eta, t}$$

* **De ce funcționează excelent în România**: Când apare un șoc de ofertă temporar (crește $\sigma_{\varepsilon,t}^2$), filtrul UCSV atribuie mai puțină greutate șocului în actualizarea trendului $\tau_t$. Când presiunile devin persistente (crește $\sigma_{\eta,t}^2$, ex. 2022–2023), trendul se ajustează rapid. Prognoza la orice orizont $h$ este $\hat{\pi}_{T+h|T} = \hat{\tau}_T$, dar densitatea de prognoză se lărgește natural proporțional cu $\sigma_{\eta,T}^2$.

---

## 2. Modele Econometrice Multivariate și Semi-Structurale

### 2.1 Curba Phillips Hibridă pentru Economie Mică Deschisă (NKPC)
Pentru orizontul **6–24 luni**, Curba Phillips rămâne mecanismul economic central care leagă inflația de bază (`CORE2 ajustat`) de ciclul economic și costurile externe:

$$\pi_t^{\text{core}} = \alpha + \sum_{j=1}^{p} \rho_j \pi_{t-j}^{\text{core}} + \gamma \mathbb{E}_t[\pi_{t+12}^{\text{survey}}] + \kappa \cdot \text{gap}_t + \sum_{k=0}^{q} \delta_k \Delta \ln(\text{EUR/RON})_{t-k} + \sum_{m=0}^{r} \lambda_m \Delta \ln(\text{Cost}^{\text{ext/energie}})_{t-m} + \phi \cdot \Delta \text{ULC}_{t-1} + \varepsilon_t$$

* **Constrângere de omogenitate dinamică**: Pe termen lung, $\sum \rho_j + \gamma = 1$ ancorează inflația.
* **Versiunea non-liniară (Curba Phillips convexă / cu prag)**: Literatura post-pandemică arată că panta $\kappa$ devine mai abruptă când șomajul scade sub NAIRU sau când inflația depășește un prag critic (ex. $\pi_{t-1} > 4\text{–}5\%$), unde firmele ajustează prețurile mai frecvent (*state-dependent pricing*). Se modelează cu spline-uri sau *Threshold Regression*.

### 2.2 ARDL și Error Correction Models (ECM / NARDL)
Modelele ARDL/ECM sunt ideale pentru componente individuale unde există o relație de echilibru pe termen lung între prețurile de consum și costurile de producție/cotațiile externe (ex. **Alimente procesate** cu IPP alimentar și FAO; **Combustibili** cu cotația Brent în RON):

$$\Delta \ln P_t^{\text{comp}} = c + \alpha \left(\ln P_{t-1}^{\text{comp}} - \beta_0 - \beta_1 \ln \text{Cost}_{t-1}\right) + \sum_{i=1}^{p} \phi_i \Delta \ln P_{t-i}^{\text{comp}} + \sum_{j=0}^{q} \theta_j^+ \Delta \ln \text{Cost}_{t-j}^+ + \sum_{j=0}^{q} \theta_j^- \Delta \ln \text{Cost}_{t-j}^- + \varepsilon_t$$

* **NARDL (Asimetrie "Rockets and Feathers")**: Decompoziția în șocuri pozitive ($\Delta^+$) și negative ($\Delta^-$) este esențială pentru **Combustibili** și **Alimente**, unde creșterile de costuri se transmit rapid în prețurile la raft/pompă ($\theta^+ > |\theta^-|$), iar scăderile se transmit lent.

### 2.3 Bayesian Vector Autoregression (BVAR)
BVAR este standardul de aur în băncile centrale (inclusiv în cercetarea BNR, ex. Valeriu Nalban) pentru prognoze multivariate coerente pe **3–24 luni**, deoarece rezolvă *blestemul dimensionalității* pe eșantioane de $T \approx 200$ luni printr-o contracție bayesiană structurată (**Minnesota Prior**):

1. **Selecția ierarhică a hiperparametrilor (Giannone, Lenza & Primiceri, 2015 — GLP)**: În locul alegerii arbitrare a parametrului de contracție globală $\lambda$, GLP estimează hiperparametrii prin maximizarea densității marginale a datelor (*marginal likelihood*), adaptând automat gradul de shrinkage la numărul de variabile (**Large BVAR**, Bańbura, Giannone & Reichlin, 2010 — cu 15–25 variabile macro, prețuri, salarii, curs, dobânzi).
2. **BVAR-SV (Stochastic Volatility) și tratamentul șocurilor extreme (Lenza & Primiceri, 2022)**: În prezența varianței extreme din COVID-19 (2020) și criza energetică/fiscală (2022–2025), un BVAR homoscedastic are densități de prognoză distorsionate. Introducerea volatilității stocastice sau a factorilor de scalare a covarianței reziduurilor pe episoadele de șoc previne contaminarea coeficienților autoregresivi.
3. **TVP-BVAR-SV (Primiceri, 2005; Koop & Korobilis, 2013)**: Permite evoluția lină a coeficienților în timp (de ex. scăderea sau creșterea persistenței inflației ori modificarea transmisiei ERPT în România pe parcursul ultimilor 15 ani). Datorită costului computațional, varianta cu *forgetting factors* (Koop & Korobilis) este preferabilă pentru rulări recursive frecvente.
4. **Prognoze condiționate (Waggoner & Zha, 1999)**: Avantajul strategic major al BVAR la **12–24 luni** față de ML este capacitatea de a genera distribuții condiționate de o traiectorie exogenă cunoscută sau asumată (ex. curba futures Brent/TTF, traiectoria ratei de politică monetară BNR sau a cursului EUR/RON).

### 2.4 Dynamic Factor Models (DFM) & Release-Augmented DFM (RA-DFM)
* DFM extrage un număr mic de factori latenți ($r \in [2, 5]$) dintr-un panel larg ($N = 40\text{–}100$ serii lunare/trimestriale: prețuri, industrie, comerț, sondaje DG ECFIN, credit, piața muncii), estimați prin **Filtrul Kalman / EM algorithm** (Doz, Giannone & Reichlin, 2011).
* **RA-DFM (Release-Augmented DFM)**: Investigat activ și în lucrările BNR pentru gestionarea fluxului asincron de date (*ragged edge*) și a revizuirilor statistice în timp real. Excelează la orizontul **1–6 luni (Nowcasting)**.

### 2.5 Mixed-Frequency Models (MIDAS, U-MIDAS, Sparse-Group LASSO-MIDAS)
Datele de piață (Brent, gaze TTF, energie OPCOM PZU, EUR/RON, ROBOR, prețuri săptămânale carburanți din Comisia Europeană *Weekly Oil Bulletin*) au frecvență zilnică sau săptămânală, în timp ce IPC este lunar.
* **MIDAS (Ghysels et al., 2004/2007)** mapează indicatorii de frecvență înaltă pe prognoza lunară printr-o funcție polinomială parcimonioasă (Beta sau Almon) cu doar 2–3 parametri.
* **U-MIDAS (Foroni, Marcellino & Schumacher, 2015)** introduce lagurile de frecvență înaltă nerestricționat când raportul de frecvențe este mic (ex. 4 săptămâni într-o lună).
* **Sparse-Group LASSO-MIDAS**: Combină structura MIDAS cu penalizarea pe grupuri (un grup = toate lagurile unui indicator de frecvență înaltă), permițând selecția automată dintr-un panou de zeci de serii zilnice/săptămânale.

### 2.6 Ancora Structurală BNR: QPM (MAMTF) și DSGE (R.E.M. 2.0)
În sistemul FPAS al BNR, prognozele pe termen scurt (BVAR, MIDAS, modele pe componente) sunt integrate cu două instrumente structurale pe termen mediu (**4–8+ trimestre**):
* **QPM / MAMTF (*Modelul de Analiză și Prognoză pe Termen Mediu*)**: Model semi-structural neo-keynesian de gap-uri (curba IS, Curba Phillips deschisă, regula Taylor pentru dobânda de politică monetară, UIP modificată pentru cursul EUR/RON), care descrie mecanismul de transmisie monetară și revenirea `CORE2 ajustat` spre ținta de $2{,}5\%$.
* **R.E.M. 2.0 (*Romania Estimated Model 2.0* — Copaciu, Nalban & Bulete, BNR)**: Model DSGE estimat bayesian, calibrat pe trăsăturile economiei românești — euroizare parțială a bilanțurilor, petrolul ca input în producție, dezagregarea coșului în inflație de bază și prețuri administrate/energie — utilizat ca "shadow model" pentru coerența narativă și analiza scenariilor de politică.

---

## 3. Regresii Penalizate și Machine Learning Tabelar (Data-Rich Environment)

Literatura empirică recentă (**Medeiros et al., 2021** — *Journal of Business & Economic Statistics*; **Goulet Coulombe et al., 2022** — *Journal of Applied Econometrics*) demonstrează că în medii bogate în date (*data-rich*), metodele de ML pot bate benchmark-urile liniare standard, în special datorită **captării non-linearităților în episoade de stres/șocuri** și selecției automate într-un spațiu mare de predictori.

### 3.1 Shrinkage Liniar și Reducerea Dimensionalității
Pentru $P$ predictori (laguri macro, sub-indici, sondaje, prețuri externe) unde $P$ este comparabil sau mai mare decât $T$:
* **Ridge ($L_2$)**: $\min_\beta \sum (\pi_{t+h} - X_t \beta)^2 + \lambda \|\beta\|_2^2$. Păstrează toți predictorii coliniari (foarte util când mulți indicatori economici se mișcă împreună, ex. indici de prețuri de producție pe ramuri).
* **LASSO ($L_1$) & Adaptive LASSO**: Realizează selecție de variabile ($\beta_j = 0$). *Adaptive LASSO* aplică penalizări ponderate $w_j = 1/|\hat{\beta}_j^{\text{init}}|^\gamma$, obținând proprietăți de consistență oracolă; a fost unul dintre performanții de top în Medeiros et al. (2021).
* **Elastic Net**: Combină $L_1$ și $L_2$: $\alpha \|\beta\|_1 + \frac{1-\alpha}{2} \|\beta\|_2^2$. Recomandat ca model liniar de bază în ML pentru România, deoarece gestionează simultan grupurile coliniare de indicatori și elimină zgomotul pur.
* **Complete Subset Regression (CSR — Elliott et al., 2013) & PLS**: Medierea tuturor regresiilor de dimensiune fixă $k$ sau proiecția pe componente latente maximizând covarianța cu inflația țintă.

### 3.2 Modele Bazate pe Arbori: Random Forest, LightGBM, XGBoost, CatBoost
* **De ce performează Random Forest (RF) și Gradient Boosted Trees (GBDT)**:
  1. Surprind automat pragurile (*thresholds* — de ex., transmisia cursului sau a energiei este mult mai rapidă când rata utilizării capacității sau inflația curentă sunt deja ridicate).
  2. Captează interacțiuni de ordin superior fără specificare manuală (ex. `Creștere salarii × Tensiune piața muncii × Cerere de consum`).
  3. **Goulet Coulombe et al. (2022)** arată că principala sursă de câștig a ML în macroeconomie este **non-linearitatea** în jurul punctelor de inflexiune și al crizelor, nu neapărat numărul uriaș de variabile.
* **Constrângeri obligatorii pentru eșantionul României ($T \approx 240$ luni)**:
  - **Arbori foarte puțin adânci**: `max_depth` între `2` și `4` (în GBDT) și `min_child_samples` / `min_samples_leaf` între `12` și `25` (cel puțin 5–10% din eșantion în fiecare frunză), pentru a evita memorarea zgomotului.
  - **Regularizare puternică în LightGBM/XGBoost**: rată de învățare mică (`learning_rate` $\in [0{,}01, 0{,}05]$), sub-eșantionare pe coloane (`colsample_bytree` $\in [0{,}5, 0{,}8]$) și pe rânduri (`subsample` $\in [0{,}7, 0{,}9]$), penalizare $L_2$ pe greutățile frunzelor (`reg_lambda` ridicat) și *early stopping* strict pe o fereastră temporală de validare.
  - **Monotonicity Constraints**: În LightGBM/XGBoost se pot impune constrângeri de monotonie fundamentate economic (ex. $\partial \hat{\pi} / \partial \text{Brent} \ge 0$, $\partial \hat{\pi} / \partial \Delta \text{EUR/RON} \ge 0$, $\partial \hat{\pi} / \partial \Delta \text{TVA} \ge 0$), reducând dramatic varianța și prevenind semne economice absurde out-of-sample.
  - **Limitarea critică a arborilor**: **Nu pot extrapola** în afara intervalului minim/maxim al variabilei țintă din setul de antrenare. De aceea, se modelează **variația lunară curățată de taxe** ($\tilde{\pi}_t^{(m)}$), și se evită arborii ca model unic la orizontul 13–24M.

### 3.3 Quantile Regression, QRF și Quantile GBDT (*Inflation-at-Risk*)
Pentru estimarea directă a distribuției condiționate și a riscurilor asimetrice (de ex. riscul de coadă dreaptă ca inflația să depășească 8%), se estimează cuantilele $\tau \in \{0{,}05, 0{,}10, 0{,}25, 0{,}50, 0{,}75, 0{,}90, 0{,}95\}$ minimizând funcția **Pinball Loss**:
$$\rho_\tau(u) = u \cdot (\tau - \mathbb{I}(u < 0))$$
Implementări recomandate: **Quantile Elastic Net**, **Quantile Random Forests (Meinshausen, 2006)** și **LightGBM `objective='quantile'`**, completate cu *quantile crossing correction* (reordonare izotonică).

### 3.4 SVR / Kernel Ridge Regression
Support Vector Regression (cu kernel RBF sau liniar) și Kernel Ridge pot performa rezonabil pe seturi mici și netede, dar sunt extrem de sensibile la scalarea feature-urilor și la rupturi de regim; nu oferă interpretabilitate ușoară și sunt în general dominate ca stabilitate și viteză de **Elastic Net** (pentru relații liniare) și **Random Forest / LightGBM constrâns** (pentru relații non-liniare).

---

## 4. Deep Learning, Modele Panel și Time Series Foundation Models

O evaluare lucidă este esențială aici pentru a evita capcana complexității inutile:

1. **Modele Deep Learning pe o singură serie (Univariate/Single-Target LSTM, GRU, TCN, TFT, PatchTST)**:
   * Pe o singură serie lunară din România ($T \approx 240$ puncte, din care doar ~150–180 în fereastra inițială de antrenare), rețelele neurale adânci au mii sau zeci de mii de parametri și suferă sever de **overfitting** și instabilitate la inițializarea aleatoare. În literatura aplicată pe România și CEE, LSTMs antrenate naiv pe serii scurte sunt frecvent depășite de ARDL, BVAR sau Elastic Net.
2. **Unde are valoare reală Deep Learning: Modele Globale / Panel Cross-Series & Cross-Country**:
   * **Panel pe sub-componente ECOICOP/IPC**: Dacă antrenăm un singur model global (**N-HiTS**, **Temporal Fusion Transformer — TFT**, sau **LightGBM Global**) simultan pe toate cele ~60–100 de sub-indici de prețuri din România (cu *static embeddings* pentru categorie, pondere în coș, grupă CORE vs. Exogenă), dimensiunea eșantionului crește de la $240$ la $240 \times 100 = 24.000$ observații!
   * **Panel Regional CEE/UE**: Antrenarea unui model global pe seriile HICP din România, Polonia, Ungaria, Cehia, Bulgaria și Zona Euro (`prc_hicp_minr`) permite transferul de informație privind dinamica șocurilor energetice și alimentare comune, cu *country embeddings* pentru specificul local.
3. **Time Series Foundation Models (Chronos, TimesFM, Moirai)**:
   * Pot fi incluse cu cost zero de antrenare ca **modele zero-shot de referință** sau membri diversificatori în ensemble pe sub-seriile granulare (ex. cele 50–100 de posturi alimentare/nealimentare). Nu pot înlocui însă modelele macroeconomice structurale la 12–24M, deoarece nu cunosc politica monetară a BNR ori pachetele fiscale viitoare din România.

---

## 5. Date Alternative (NLP) și Arhitecturi Hibride Econometrie + ML

### 5.1 NLP și Sentiment din Comunicarea BNR și Presa Financiară
În acord cu direcțiile recente ale BNR (*Occasional Papers* privind utilizarea NLP / FinBERT pe texte de politică monetară), se pot construi indici lunari de sentiment și ton (*hawkish/dovish*, presiune inflaționistă percepută) din:
* Comunicatele de politică monetară și minutele ședințelor CA ale BNR;
* Textele *Rapoartelor asupra Inflației*;
* Știrile economice românești (filtrate pe cuvinte cheie: prețuri, salarii, energie, TVA, curs).

Acești indici NLP nu trebuie folosiți izolat, ci ca **variabile explicative adiționale** într-un model ARDL, Elastic Net sau BVAR (studiile pe România arată că modelele econometrice augmentate cu indici de sentiment NLP depășesc frecvent atât modelele econometrice simple, cât și modelele ML pur numerice la detectarea punctelor de inflexiune).

### 5.2 Trei Arhitecturi Hibride Recomandate
1. **Macroeconomic Random Forest — MRF (Goulet Coulombe, 2024, *Journal of Applied Econometrics*)**:
   În loc ca Random Forest să prezică direct inflația $\pi_{t+h}$, RF estimează **coeficienții variabili în timp** $\beta_t(S_t)$ ai unei ecuații liniare economice interpretabile (de ex. o Curba Phillips mică cu inflație trecută, output gap și curs):
   $$\pi_{t+h} = \mathbf{X}_t^{\text{macro}} \cdot \boldsymbol{\beta}_{\text{RF}}(\mathbf{S}_t) + \varepsilon_{t+h}$$
   Astfel se păstrează extrapolarea liniară corectă din ecuația economică $\mathbf{X}_t^{\text{macro}}$, în timp ce arborele adaptează pantele în funcție de regimul macroeconomic $\mathbf{S}_t$.
2. **Baseline Econometric + ML Residual Boosting**:
   * *Pasul 1*: Se estimează un model structural/liniar stabil (BVAR condiționat sau Curba Phillips / SARIMAX), obținând $\hat{\pi}_{t+h}^{\text{econ}}$ și reziduurile istorice $e_t = \pi_t - \hat{\pi}_t^{\text{econ}}$.
   * *Pasul 2*: Un model LightGBM/Random Forest puternic regularizat prezice componenta non-liniară $\hat{e}_{t+h}^{\text{ML}}$ din interacțiuni de ordin superior și indicatori de înaltă frecvență.
   * *Avantaj*: La 13–24M, dacă semnalul non-liniar dispare ($\hat{e}_{t+h}^{\text{ML}} \to 0$), prognoza revine lin la ancora econometrică.
3. **Two-Stage Selection (ML Variable Screening $\to$ BVAR / ARDL)**:
   Utilizarea Adaptive LASSO sau a importanței permutaționale dintr-un Random Forest (rulată strict în fereastra de training!) pentru a selecta cele mai informative 8–12 variabile dintr-un panou de 100+ serii, care sunt ulterior introduse într-un BVAR-SV capabil să producă prognoze condiționate și funcții de răspuns la impuls (IRF).

---

## 6. Tabel Comparativ Sinoptic al Metodologiilor

| Familie de modele | Orizont optim (luni) | Non-linearități | Performanță pe $T \approx 240$ | Scenarii condiționale | Densități / Fan charts | Interpretabilitate economică | Risc de overfitting |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SARIMAX (cu intervenții)** | 1–6M | Nu | Foarte bună | Parțial (exogene) | Da (simetric) | Medie | Scăzut |
| **UCSV (Stock–Watson)** | 3–24M | Volatilitate SV | Excelentă | Nu | Da (SV adaptiv) | Ridicată (trend/ciclu) | Foarte scăzut |
| **NKPC Hibridă / Threshold** | 6–24M | Da (prag/spline) | Foarte bună | Da | Da | Foarte ridicată | Scăzut |
| **ARDL / NARDL (ECM)** | 1–12M | Da (asimetrie $\pm$) | Foarte bună | Da | Da | Foarte ridicată | Scăzut–Mediu |
| **BVAR-SV / GLP** | 3–24M | Doar pe varianță | Excelentă | **Da (Waggoner-Zha)** | **Excelentă** | Ridicată (IRF, HD) | Scăzut (prin prior) |
| **TVP-BVAR-SV** | 6–24M | Da (parametri $\beta_t$) | Bună (cu forgetting) | Da | Excelentă | Ridicată | Mediu |
| **RA-DFM / DFM** | 1–6M | Nu | Excelentă | Limitat | Da | Medie (factori) | Scăzut |
| **MIDAS / LASSO-MIDAS** | 1–6M | Nu (sau polinomial) | Foarte bună | Parțial | Da (prin quantile) | Medie–Ridicată | Scăzut |
| **QPM / DSGE (BNR FPAS)** | 6–24M+ | Nu (liniarizat) | Calibrat/Bayesian | **Excelentă** | Da | **Maximă** | Scăzut (structural) |
| **Elastic Net / Adaptive LASSO** | 1–18M | Nu | Excelentă | Parțial | Prin Conformal/QR | Ridicată (coeficienți) | Scăzut |
| **Random Forest (Medeiros)** | 1–12M | **Foarte ridicată** | Bună–Foarte bună | Limitat | Prin **QRF** | Medie (TreeSHAP) | Mediu |
| **LightGBM / XGBoost (constrâns)** | 1–12M | **Foarte ridicată** | Bună (cu constrângeri) | Limitat | Prin **Quantile GBDT** | Medie (TreeSHAP) | **Ridicat** fără regularizare |
| **Deep Learning (Single-Series)** | — | Ridicată | **Slabă** | Nu | MC Dropout / Quantile | Scăzută | **Foarte ridicat** |
| **Deep Learning Panel (ECOICOP/CEE)** | 1–12M | Ridicată | Bună (pe $N \times T$) | Limitat | Da (TFT cuantile) | Scăzută–Medie | Mediu |
| **Macro Random Forest (MRF)** | 3–18M | **Ridicată (pe pante)** | Bună–Foarte bună | Da (prin $\mathbf{X}_t$) | Prin bootstrap/QRF | **Ridicată** ($\beta_t$ variați) | Mediu |
| **Econometric + ML Residual** | 1–24M | Da (în reziduu) | Foarte bună | Da (stratul 1) | Hibridă / Conformal | Ridicată | Scăzut–Mediu |

---

> **Pasul următor recomandat**: Parcurge **[03_Arhitectura_Metodologiei_de_Forecast_si_Date_Romania.md](./03_Arhitectura_Metodologiei_de_Forecast_si_Date_Romania.md)** pentru transpunerea acestor metode într-o arhitectură operațională exactă pe componentele și datele României.
