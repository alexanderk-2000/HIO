# District Heating Optimization Model (Berlin Scenarios)

Ein entscheidungsunterstützendes Modell zur Bewertung und Optimierung von Wärmeversorgungstechnologien für die Dekarbonisierung der Fernwärme (Net Zero 2045).

## 📊 Kern-Methodik: Die Utility-Funktion

Das Herzstück des Modells ist die **multiplikative Nutzwertanalyse (MCDA)**. Sie bewertet Technologien nicht eindimensional (z.B. nur Kosten), sondern integriert qualitative und quantitative Kriterien.

Die Gesamtbewertung einer Technologie $t$ im Jahr $y$ berechnet sich als:

$$ U_{t,y} = Q_{t,y} \times G_{t,y} $$

### 1. Qualitäts-Score ($Q$)
Ein gewichteter Durchschnitt von 7 Kriterien, der die "innere Güte" einer Technologie beschreibt.
Skala: 0 (Ungenügend) bis 6 (Exzellent).

| Kriterium | Gewicht | Beschreibung |
|-----------|---------|--------------|
| **CO₂-Intensität** | 30% | Emissionen (g/kWh). Wichtigstes Kriterium für Net Zero. |
| **LCOH** | 15% | Wärmegestehungskosten (€/MWh). |
| **CAPEX** | 15% | Investitionskosten (€/kW). |
| **Akzeptanz** | 15% | Soziale Machbarkeit & Genehmigungsrisiken. |
| **Maturity** | 10% | Technologiereife (TRL). |
| **Flexibilität** | 8% | Fähigkeit zur Lastfolge/Speicherung. |
| **Zuverlässigkeit** | 7% | Versorgungssicherheit. |

### 2. Skalierbarkeits-Faktor ($G$)
Bewertet den Beitrag zur Versorgungssicherheit basierend auf dem **realisierbaren Potenzial** (TWh/Jahr).
*   **Logik:** Eine exzellente Technologie ($Q=6$), die nur 0.1 TWh liefert, ist für das Gesamtsystem weniger nützlich als eine gute Technologie ($Q=4$), die 10 TWh liefert.
*   **Sättigungs-Funktion:** Der Grenznutzen zusätzlicher TWh nimmt ab (logarithmisch/exponentiell), um eine Überbewertung von "Massen-Technologien" zu verhindern.

---

## 🚀 Installation & Nutzung

### Voraussetzungen
*   Python 3.9+
*   Browser (für die interaktive `index.html`)

### Installation
```bash
pip install -r requirements.txt
# oder manuell:
pip install pandas numpy pyyaml matplotlib openpyxl
```

### Starten der Analyse
1.  **Interaktives Dashboard (Empfohlen):**
    Öffnen Sie einfach `index.html` in Ihrem Browser.
    *   Veränderung der Gewichte in Echtzeit.
    *   Szenario-Simulation (Fossil Ban, Fachkräfte-Limit).
    *   Sofortige Visualisierung der Ergebnisse.

2.  **Python-Backend (für statische Reports):**
    ```bash
    python run_analysis.py
    ```
    Erzeugt Plots und Rankings im Ordner `/output`.

---


### 3. Implementierung im Code
Das Modell setzt diese Logik exakt im Code um:

#### Python Backend (`heat_supply_model.py`)
Die Funktion `calculate_yearly_utility` (Zeile 264) führt die Berechnung durch:
1.  **Qualität ($Q$):** `calculate_quality_score` normalisiert alle 7 Kriterien auf [0,1] und bildet den gewichteten Durchschnitt.
2.  **Skalierbarkeit ($G$):** `normalize_generation_saturating` wendet die Sättigungsfunktion $1 - e^{-g/g_{ref}}$ an.
3.  **Gesamtnutzen ($U$):** Multiplikation `U = Q * G`.

#### Frontend / Interaktives Modell (`index.html`)
Die Funktion `calculateModel` (Zeile 1229) bildet dies dynamisch ab:
1.  **Constraints:** Zuerst werden Limits (Fossil Ban, Fachkräfte, Wärmebedarf) angewendet, was das effektive Potenzial ($g_{max}$) reduziert.
2.  **Recalculation:** Wenn das Fachkräfte-Limit greift, wird $g_{max}$ reduziert. Da der "Potential Score" im Quality-Mix von $g_{max}$ abhängt, wird $Q$ neu berechnet.
3.  **Final Utility:** Erst mit den limitierten Werten wird $U = Q \times G$ berechnet.

---

## ⚙️ Konfiguration & Szenarien

Das Modell erlaubt diverse Einschränkungen ("Constraints"), die die theoretischen Potenziale begrenzen:

1.  **Fossil Ban (Verbot fossiler Erzeuger):**
    *   Ab einem definierten Jahr (z.B. 2040) dürfen keine *neuen* Gas-Kessel/KWK installiert werden.
    *   Bestandsanlagen werden über ihre Lebensdauer (z.B. 25 Jahre) linear stillgelegt.

2.  **Fachkräfte-Limit (Workforce Constraint):**
    *   Begrenzt den **Zubau an Leistung (MW)** pro Jahr über alle Technologien hinweg.
    *   Standard: **400 MW/Jahr**.
    *   Technologien konkurrieren um diese Installationskapazität basierend auf ihrem Ranking.

3.  **Wärmebedarf ("Deckel"):**
    *   Es wird nicht mehr installiert als nötig. Wenn die Summe der Potenziale den Bedarf übersteigt, werden alle Technologien proportional skaliert (nach dem Ranking-Filter).

## 📂 Projektstruktur

*   `index.html` - Hauptanwendung (Frontend & Berechnungskern in JS)
*   `heat_supply_model.py` - Python-Implementierung der Logik (Backend)
*   `run_analysis.py` - Skript zur Generierung statischer Reports
*   `config.yaml` - Konfiguration für den Python-Lauf
*   `data.csv` - Basisdaten (falls nicht im Code definiert)
