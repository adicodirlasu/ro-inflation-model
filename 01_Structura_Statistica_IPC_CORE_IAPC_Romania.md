# Structura Statistică a Inflației în România: IPC, Componente, CORE și IAPC (HICP)

> [!IMPORTANT]
> O metodologie de prognoză performantă începe cu înțelegerea exactă a obiectului măsurat. O mare parte din erorile modelelor cantitative aplicate României nu provin din alegerea algoritmului, ci din confundarea definițiilor dintre **IPC (INS)**, **CORE2 ajustat (BNR)** și **IAPC (Eurostat)**, ori din ignorarea actualizării anuale a ponderilor și a șocurilor de reglementare.

---

## 1. Indicele Prețurilor de Consum Național (IPC — INS)

### 1.1 Principiu de acoperire și formulă de agregare
**IPC** măsoară evoluția de ansamblu a prețurilor mărfurilor cumpărate și a tarifelor serviciilor utilizate de populație într-o perioadă curentă față de o perioadă de referință.

* **Principiul național**: IPC acoperă cheltuielile monetare de consum ale **tuturor gospodăriilor rezidente în România**, indiferent dacă aceste cheltuieli sunt efectuate pe teritoriul României sau în străinătate.
* **Excluderi metodologice**: Sunt excluse consumul din resurse proprii (autoconsumul agricol), cheltuielile de investiții (achiziții de locuințe), dobânzile la credite, primele de asigurări de viață/economisire, impozitele directe și amenzile.
* **Formula Laspeyres cu bază fixă (reînnoită anual)**:

$$\text{IPC}_{t/0} = \sum_{i=1}^{N} w_{i, y(t)} \cdot I_{i, t/\text{dec}(y-1)}$$

unde ponderile $w_{i, y(t)}$ sunt actualizate anual pe baza **Anchetei Bugetelor de Familie (ABF)** și a Conturilor Naționale, utilizând structura cheltuielilor din anul $t-2$ actualizată la prețurile lunii decembrie din anul $t-1$. Această schimbare anuală a ponderilor în luna **ianuarie** reprezintă o sursă recurentă de ușoare discontinuități în seriile agregate dacă nu este tratată în modelele bottom-up.

### 1.2 Structura de diseminare INS și matricile TEMPO Online
Coșul IPC este colectat lunar în 42 de județe/municipii (plus București), acoperind unități comerciale și prestatori de servicii, și este organizat în **3 grupe mari** și **215 posturi elementare**:

| Grupă mare INS | Număr posturi | Pondere orientativă în coș (%) | Exemple reprezentative |
| :--- | :---: | :---: | :--- |
| **Mărfuri alimentare** | 54 | ~31–34% | Produse de morărit și panificație, carne și preparate, lapte și produse lactate, ulei, legume, fructe, ouă, zahăr, băuturi |
| **Mărfuri nealimentare** | 111 | ~46–48% | Îmbrăcăminte, încălțăminte, combustibili, energie electrică, gaze naturale, energie termică, tutun, medicamente, bunuri de uz casnic, auto |
| **Servicii** | 50 | ~19–21% | Apă, canal, salubritate, chirii, transport urban/interurban, telefonie, internet, îngrijire medicală, restaurante, hoteluri (HORECA), reparații |

*(Notă: ponderile exacte se actualizează anual de INS în luna ianuarie/februarie odată cu publicarea IPC pe ianuarie și pot fi extrase direct din Buletinul Statistic de Prețuri și TEMPO Online.)*

Principalele matrici din baza de date **INS TEMPO Online** (secțiunea *Prețuri $\to$ Indicii Prețurilor de Consum*):
* **`IPC101A`**: Rata medie lunară a inflației pe categorii de mărfuri și servicii.
* **`IPC102A`**: Indicii lunari ai prețurilor de consum — evoluția față de luna anterioară (`MoM`, baza luna precedentă = 100), seria fundamentală pentru modelare.
* **`IPC103A` / `IPC104A` / `IPC105A`**: Indicii prețurilor de consum față de decembrie anul precedent (`YTD`), față de luna corespunzătoare a anului precedent (`YoY`) și agregări/structuri pe baze de referință / ECOICOP.
* **Indici parțiali publicați lunar de INS**: Total IPC exclusiv băuturi alcoolice și tutun; Total IPC exclusiv combustibili; Total IPC exclusiv produse ale căror prețuri sunt reglementate; Total IPC exclusiv legume, fructe, ouă, combustibili și produse reglementate.

---

## 2. Decompoziția Analitică BNR și Inflația de Bază (CORE1, CORE2, CORE2 Ajustat)

Banca Națională a României operează într-un regim de **țintire directă a inflației** (*inflation targeting*), cu o țintă staționară de **$2{,}5\% \pm 1\text{ punct procentual}$** (definită pe rata anuală a IPC). Deoarece rata dobânzii de politică monetară influențează cererea agregată și anticipațiile pe un orizont de 4–8 trimestre, dar nu poate controla șocurile meteorologice, cotațiile petrolului ori deciziile fiscale, BNR utilizează o decompoziție ierarhică în cascadă a coșului IPC:

```mermaid
flowchart TD
    IPC["IPC Total (100%)"] --> |"Eliminare: Preturi administrate (~8-10%)"| C1["CORE1 (~90-92%)"]
    C1 --> |"Eliminare: LFO - Legume, Fructe, Oua + Combustibili / Produse energetice (~20-23%)"| C2["CORE2 (~67-70%)"]
    C2 --> |"Eliminare: Tutun si bauturi alcoolice (~6-8%)"| C2A["CORE2 Ajustat (~60-63%)"]
    C2A --> |"Sub-componenta 1"| AP["Alimente procesate (~18-20%)"]
    C2A --> |"Sub-componenta 2"| MNA["Marfuri nealimentare core (~23-25%)"]
    C2A --> |"Sub-componenta 3"| SRV["Servicii de piata core (~17-19%)"]
```

### 2.1 Formulele exacte ale indicatorilor CORE
1. **CORE1**:
   $$\text{CORE1} = \text{IPC Total} \setminus \{\text{Prețuri administrate}\}$$
2. **CORE2**:
   $$\text{CORE2} = \text{CORE1} \setminus \{\text{Prețuri volatile (LFO)},\ \text{Combustibili și produse energetice}\}$$
   > [!CAUTION]
   > În literatura românească de bancă centrală (BNR), acronimul **LFO** înseamnă exclusiv **Legume, Fructe, Ouă** (alimente cu prețuri puternic sezoniere și volatile). A nu se confunda cu acronimul din piețele de energie (*Light Fuel Oil*).
3. **CORE2 ajustat** (indicatorul principal de inflație de bază al BNR):
   $$\text{CORE2 ajustat} = \text{CORE2} \setminus \{\text{Tutun și băuturi alcoolice}\}$$
   Eliminarea tutunului și băuturilor alcoolice este critică în România, deoarece dinamica prețurilor acestora este dominată aproape integral de calendarul legal de majorare a accizelor.
4. **CORE2 ajustat exclusiv efectul de runda I al TVA**:
   În episoadele de modificare a cotelor de TVA (de ex. reducerea din 2015–2017 sau majorarea din 2025), BNR calculează și comunică analitic **CORE2 ajustat la taxe constante** (izolând efectul contabil imediat al taxei indirecte, presupunând transmisie completă sau estimată empiric, pentru a măsura exclusiv presiunile fundamentale de cerere și cost).

### 2.2 Cele 3 sub-componente endogene vs. cele 5 blocuri exogene
În modelarea operațională (similar structurii din *Raportul asupra Inflației* al BNR), coșul IPC se împarte curat în **8 blocuri disjuncte**:

* **Blocul Endogen (CORE2 ajustat — ~60–63% din IPC)**:
  1. **Alimente procesate** (panificație, carne procesată, lactate, ulei, zahăr, dulciuri, băuturi nealcoolice).
  2. **Mărfuri nealimentare core** (îmbrăcăminte, încălțăminte, electrocasnice, auto, produse de igienă, mobilă, exclusiv energie, combustibili, administrate și tutun).
  3. **Servicii de piață core** (HORECA, chirii, telecomunicații, reparații, servicii personale, servicii medicale private, transport privat).
* **Blocul Exogen (~37–40% din IPC)**:
  4. **LFO** (legume proaspete, fructe proaspete, ouă).
  5. **Combustibili** (benzină, motorină, GPL).
  6. **Produse energetice** (energie electrică, gaze naturale, energie termică — în perioadele de plafonare tratate parțial ca reglementate/plafonate).
  7. **Prețuri administrate** (apă, canal, salubritate, medicamente compensate/reglementate, transport feroviar/urban subvenționat, taxe locale).
  8. **Tutun și băuturi alcoolice** (dominate de accize).

---

## 3. Indicele Armonizat al Prețurilor de Consum (IAPC / HICP — Eurostat)

### 3.1 Diferențele metodologice fundamentale IPC vs. IAPC
Deși lună de lună evoluțiile IPC și IAPC sunt strâns corelate ($r > 0{,}95$ pe serii anuale), între ele apar frecvent ecarturi de $0{,}1\text{–}0{,}6\text{ pp}$ (iar uneori chiar mai mari la schimbarea anuală a ponderilor). Tabelul de mai jos sintetizează sursele exacte ale diferențelor:

| Dimensiune | IPC Național (INS) | IAPC / HICP (Eurostat / INS) | Impact asupra prognozei |
| :--- | :--- | :--- | :--- |
| **Principiu de acoperire** | **Național**: consumul gospodăriilor **rezidente** (în România + în străinătate). | **Domestic / Teritorial**: orice consum **pe teritoriul României** (rezidenți + nerezidenți/turiști; exclude cheltuielile românilor în străinătate). | Turismul receptor și cheltuielile HORECA/transport ale nerezidenților au impact diferit. |
| **Clasificare** | Nomenclator național propriu (3 grupe mari, 215 posturi). | **ECOICOP** (din 2026: **ECOICOP ver. 2**, aliniat UN COICOP 2018, 12/13 diviziuni). | Maparea exactă necesită o matrice de corespondență posturi IPC $\leftrightarrow$ coduri ECOICOP. |
| **Sursa ponderilor** | Ancheta Bugetelor de Familie (ABF). | **Conturile Naționale** (consum final monetar al gospodăriilor pe teritoriu) + ajustări Eurostat. | Ponderi diferite la alimente, combustibili, servicii turistice și telecomunicații. |
| **Actualizări 2026** | Bază mobilă / lanț Laspeyres raportat la anul precedent / decembrie $t-1$. | Tabel unificat **`prc_hicp_minr`**, bază **`2025 = 100`** (începând cu datele ian. 2026), include jocurile de noroc în Div. 09. | Este obligatorie tratarea rupturii de clasificare la joncțiunea seriilor `prc_hicp_midx` (pre-2026) și `prc_hicp_minr`. |
| **Utilizare instituțională** | Ținta de inflație BNR, indexări interne (pensii, salarii, chirii, contracte). | Criteriul Maastricht de stabilitate a prețurilor, comparații BCE / Comisia Europeană. | Un sistem complet pentru România trebuie să producă simultan prognoze coerente pentru ambii indici. |

### 3.2 Structura Eurostat pentru IAPC (`prc_hicp_minr` și agregate speciale)
Începând cu anul 2026, Eurostat diseminează seriile lunare HICP prin setul de date consolidat **`prc_hicp_minr`** (*HICP - ECOICOP ver. 2 - indices and rates of change, monthly data*), utilizând dimensiunea `unit`:
* `I` — Indice lunar (`2025 = 100`, cu serie re-referențiată și în `2015 = 100` pentru continuitate);
* `RCH_M` — Rata lunară de modificare (`MoM`);
* `RCH_A` — Rata anuală de modificare (`YoY`);
* `A12` — Rata medie anuală pe ultimele 12 luni (indicatorul oficial folosit pentru criteriul de convergență Maastricht).

Ponderile anuale (exprimate la 1000 — $\text{‰}$) sunt disponibile în setul **`prc_hicp_inw`**. Pentru analiza și prognoza inflației de bază armonizate, se utilizează următoarele **agregate speciale Eurostat**:
* **`CP00`**: IAPC Total (*All-items HICP*).
* **`TOT_X_NRG_FOOD`**: IAPC exclusiv energie și toate produsele alimentare (inclusiv alcool și tutun) — echivalentul european standard al **HICP Core** (cel mai apropiat conceptual, dar nu identic, cu `CORE2 ajustat`).
* **`TOT_X_NRG_FOOD_NP`**: IAPC exclusiv energie și alimente neprocesate (păstrează alimentele procesate, alcoolul și tutunul — similar cu o definiție extinsă între CORE1 și CORE2).
* **`IGD_NNRG`** (cunoscut și ca **NEIG**): Bunuri industriale non-energetice.
* **`SERV`**: Servicii (agregat armonizat).
* **`FOOD_P`** și **`FOOD_NP`**: Alimente procesate (incl. alcool/tutun în definiția Eurostat) vs. alimente neprocesate.
* **`NRG`**: Energie (electricitate, gaze, combustibili lichizi/solizi, carburanți).

---

## 4. Particularități Structurale ale Inflației în România și Lecțiile Șocurilor 2022–2026

Modelarea inflației românești pe orizontul 12–24 luni trebuie să țină cont de patru trăsături structurale care o diferențiază semnificativ de Zona Euro:

1. **Structura coșului orientată spre bunuri esențiale**: Ponderea cumulată a alimentelor și energiei/combustibililor este mult mai mare decât media UE (~45%+ față de ~30% în Zona Euro). Prin urmare, șocurile externe pe materii prime agricole și petroliere se transmit mult mai rapid și amplu în inflația headline și, prin costuri de producție și anticipații, în alimentele procesate din `CORE2 ajustat`.
2. **Transmisia cursului de schimb (ERPT — Exchange Rate Pass-Through) și euroizarea parțială**: Deși cursul EUR/RON manifestă perioade lungi de stabilitate administrată/cvasi-stabilitate, o depreciere a leului (sau o creștere a volatilității EUR/RON și USD/RON) se transmite atât direct — în prețurile exprimate sau indexate implicit în euro (chirii, telecomunicații, autoturisme, turism) — cât și indirect prin bunurile importate și carburanți (cotați în USD).
3. **Dinamica salariilor și piața muncii**: După convergența salarială rapidă din ultimul deceniu și majorările repetate ale salariului minim brut garantat în plată, costurile unitare cu forța de muncă (**ULC**) au devenit principalul motor al persistenței în componenta **Servicii** din `CORE2 ajustat`.
4. **Frecvența ridicată a șocurilor fiscale și de reglementare (Studiu de caz 2022–2026)**:
   - **Regimul de plafonare energetică (OUG 27/2022)**: Între 2022 și prima jumătate a lui 2025, prețurile la energie electrică și gaze naturale au fost plafonate pe tranșe de consum, INS aplicând algoritmi specifici de ponderare pe tranșe. Efectul econometric: seriile istorice ale componentei energetice prezintă *varianță artificial comprimată* și *rupturi în treaptă* la modificarea plafoanelor.
   - **Șocul suprapus din iulie–august 2025**: Eliminarea plafonării la energia electrică (iulie 2025) combinată cu pachetul de consolidare fiscal-bugetară (majorarea cotelor de TVA și a accizelor din august 2025) a generat un salt abrupt al prețurilor de consum, împingând rata anuală a inflației IPC spre **9–10%** și indicatorul `CORE2 ajustat` spre **8,2–8,3%** la începutul anului 2026.
   - **Efectul de bază din T3 2026 și persistența șocurilor secundare**: La exact 12 luni după șocul din vara lui 2025, ieșirea creșterilor de taxe și energie din baza anuală de comparație a produs o **dezinflație pur statistică** severă în T3 2026 (rata anuală IPC coborând spre **6,17%** în august 2026, iar `CORE2 ajustat` spre **6,2%**), parțial contrabalansată de scumpirea petrolului/carburanților și efectele secetei, determinând BNR să revizuiască proiecția pentru finalul lui 2026 spre **7,4%** și să estimeze revenirea durabilă în intervalul țintei abia în **2028**.

> [!TIP]
> **Implicație directă pentru construcția modelelor**: Dacă un model ML sau econometric ar fi antrenat pe rata anuală `YoY` între 2024 și 2026 fără izolarea șocului fiscal/energetic din iulie–august 2025, algoritmul ar asocia eronat saltul și prăbușirea ulterioară de la 12 luni cu indicatori macroeconomici contemporani. Soluția matematică riguroasă — modelarea în `MoM` ajustat de taxe — este detaliată în [03_Arhitectura_Metodologiei_de_Forecast_si_Date_Romania.md](./03_Arhitectura_Metodologiei_de_Forecast_si_Date_Romania.md).
