# IU Data Analysis – NLP-Themenanalyse

## 1. Projektbeschreibung

Dieses Projekt untersucht wiederkehrende Themen in englischsprachigen Beschwerden von Universitätsstudierenden mithilfe von Natural Language Processing (NLP).

Es entsteht im Rahmen des IU-Kurses DLBDSEDA02_D – Projekt: Data Analysis.

Ziel ist es, Beschwerdetexte automatisiert zu analysieren, thematische Zusammenhänge zu identifizieren und unterschiedliche Verfahren der Textvektorisierung und Themenmodellierung miteinander zu vergleichen.

Untersucht werden insbesondere:

- Bag-of-Words (BoW) mit Latent Dirichlet Allocation (LDA)
- TF-IDF mit Non-negative Matrix Factorization (NMF)
- Unterschiedliche Preprocessing-Strategien
- Unterschiedliche Themenanzahlen
- Themenkohärenz und inhaltliche Interpretierbarkeit

## 2. Datensatz

Quelle: [University Students Complaints and Reports – Kaggle](https://www.kaggle.com/datasets/omarsobhy14/university-students-complaints-and-reports)

Verwendete Datei: `Datasetprojpowerbi.csv`

Der Datensatz umfasst ursprünglich 1.005 Einträge mit acht Spalten. Für die Themenmodellierung wird ausschließlich die englischsprachige Textspalte `Reports` verwendet.

Ergebnisse der Datenprüfung:

| Kennzahl | Ergebnis |
|---|---:|
| Ursprüngliche Einträge | 1.005 |
| Exakt doppelte Beschwerdetexte | 4 |
| Duplikate nach Kleinschreibung und Entfernung äußerer Leerzeichen | 6 insgesamt |
| Beschwerden nach Duplikatbereinigung | 999 |
| Leere Texte nach der untersuchten Vorverarbeitung | 0 |

Die sechs Duplikate werden entfernt, um eine mehrfache Gewichtung identischer Beschwerdetexte bei der Themenmodellierung zu vermeiden. Die Originaldaten bleiben unverändert.

Der Datensatz ist nicht im Repository enthalten und muss separat von der angegebenen Quelle bezogen werden.

Die CSV-Datei muss lokal unter folgendem Pfad abgelegt werden:

`data/Datasetprojpowerbi.csv`

## 3. Technische Umgebung

Entwicklungsumgebung:

- Python 3.13
- pandas zur Datenverarbeitung
- spaCy zur linguistischen Textvorverarbeitung
- scikit-learn zur Vektorisierung und Themenmodellierung
- Gensim zur Berechnung der Themenkohärenz

Die verwendeten Python-Abhängigkeiten sind mit ihren Versionen in `requirements.txt` dokumentiert. Das englische spaCy-Sprachmodell `en_core_web_sm` ist ebenfalls enthalten.

### Lokale Einrichtung unter Windows

Repository klonen:

`git clone https://github.com/VaultofSecstack/iu-data-analysis-nlp.git`

In das Projektverzeichnis wechseln:

`cd iu-data-analysis-nlp`

Mit Python 3.13 eine virtuelle Umgebung erstellen:

`py -3.13 -m venv .venv313`

Falls der Python Launcher nicht verfügbar ist, kann stattdessen der vollständige Pfad zur Python-3.13-Installation verwendet werden.

Abhängigkeiten installieren:

`.\.venv313\Scripts\python.exe -m pip install -r requirements.txt`

Anschließend die CSV-Datei im lokalen Verzeichnis `data/` ablegen.

## 4. Methodik

### 4.1 Datenprüfung und Bereinigung

Die Datenqualität wird zunächst hinsichtlich Datensatzgröße, fehlender Werte und identischer Beschwerdetexte überprüft.

Für die Duplikatbereinigung werden die Texte durch Kleinschreibung und Entfernung äußerer Leerzeichen vereinheitlicht. Pro identischem Text bleibt der erste Eintrag erhalten.

### 4.2 Linguistische Vorverarbeitung

Die Textverarbeitung erfolgt mit spaCy und umfasst:

- Tokenisierung
- Kleinschreibung
- Lemmatisierung
- Entfernung von Satzzeichen und Leerraum-Tokens
- Unterschiedliche Strategien zur Stopword-Entfernung

Drei Varianten werden untersucht:

| Variante | Beschreibung |
|---|---|
| A | Selektive Stopword-Entfernung mit geschützten Wörtern |
| B | Lemmatisierung ohne Stopword-Entfernung |
| C | Variante A mit zusätzlicher Entfernung ausgewählter allgemeiner Kontextbegriffe |

Variante A erhält unter anderem Verneinungen und ausgewählte Wörter wie `have` und `out`, um deren Einfluss auf Beschwerdeformulierungen zu untersuchen.

Variante C entfernt zusätzlich die Wörter `have`, `student`, `university`, `feel`, `like` und `wish`.

Diese Varianten dienen der Untersuchung, wie sich unterschiedliche Vorverarbeitungsentscheidungen auf die Themenmodellierung auswirken.

### 4.3 Vektorisierung

Für die Umwandlung der Texte in numerische Darstellungen werden zwei Verfahren eingesetzt.

Bag-of-Words erfasst die Häufigkeit von Wörtern innerhalb eines Dokuments.

TF-IDF berücksichtigt zusätzlich, wie verbreitet ein Wort über die gesamte Dokumentensammlung ist.

Für beide Verfahren gelten in den bisherigen Experimenten folgende Einstellungen:

- `min_df = 3`
- `max_df = 0.85`
- Verwendung der bereits vorverarbeiteten Tokens

### 4.4 Themenmodellierung

Die Themen werden mit zwei Verfahren identifiziert.

LDA wird auf der Bag-of-Words-Darstellung trainiert.

NMF wird auf der TF-IDF-Darstellung trainiert.

Die Modelle werden mit einem festgelegten Zufallszustand (`random_state = 42`) ausgeführt.

Untersucht wurden zunächst Themenanzahlen zwischen drei und zehn.

### 4.5 Modellevaluation

Die Evaluation erfolgt anhand mehrerer Kriterien:

- Themenkohärenz `c_v` mit Gensim
- Inhaltliche Interpretation der wichtigsten Themenwörter
- Untersuchung zugeordneter Originalbeschwerden
- Verteilung der Beschwerden auf die identifizierten Themen
- Vergleich unterschiedlicher Preprocessing-Varianten

Ein hoher Kohärenzwert wird nicht automatisch als Beweis für die optimale Themenanzahl betrachtet.

Zusätzlich wird überprüft, ob die erkannten Themen verständlich und voneinander unterscheidbar sind.

## 5. Bisherige Ergebnisse

### 5.1 Auswirkungen des Preprocessings

Für die 999 eindeutigen Beschwerdetexte wurden folgende Kennzahlen ermittelt:

| Kennzahl | Variante A | Variante B |
|---|---:|---:|
| Tokens insgesamt | 11.353 | 22.983 |
| Durchschnittliche Tokens pro Text | 11,36 | 23,01 |
| Unterschiedliche Wörter vor Vokabularfilterung | 1.384 | 1.529 |
| Merkmale nach Vektorisierung | 651 | 761 |

Die selektive Stopword-Entfernung reduziert die Gesamtzahl der Tokens deutlich. Ob diese Reduktion die Themenqualität verbessert, wird anhand der Modellierungsergebnisse untersucht.

### 5.2 Themenkohärenz

Für die Varianten A und B wurden jeweils LDA und NMF mit drei bis zehn Themen getestet.

Ausgewählte Ergebnisse:

| Modell | Variante | Themenanzahl | c_v |
|---|---|---:|---:|
| NMF | A | 3 | 0,6192 |
| NMF | A | 6 | 0,6112 |
| NMF | A | 7 | 0,6160 |
| LDA | A | 10 | 0,5227 |
| NMF | C | 6 | 0,5823 |
| NMF | C | 7 | 0,5771 |

In den bisherigen Experimenten erreicht NMF bei gleicher Themenanzahl und Preprocessing-Variante höhere Kohärenzwerte als LDA.

Die zusätzliche Entfernung allgemeiner Kontextbegriffe in Variante C verändert die identifizierten Themen, führt aber nicht durchgehend zu einer besseren gemessenen Kohärenz.

Die Kohärenzwerte unterschiedlicher Preprocessing-Varianten sind aufgrund ihrer unterschiedlichen Textgrundlagen nur eingeschränkt direkt vergleichbar.

### 5.3 Inhaltliche Bewertung

Mit NMF lassen sich unter anderem folgende Themenbereiche identifizieren:

- Zugang zu Studienmaterialien und Forschungsdatenbanken
- Studienbelastung und Zeitmanagement
- Mensa und Verpflegungsangebote
- Praktika und berufliche Perspektiven
- Psychische Gesundheit und medizinische Versorgung
- Online-Unterricht und technische Schwierigkeiten

Die qualitative Überprüfung zeigt jedoch weiterhin Themenüberschneidungen und teilweise unspezifische Zuordnungen.

Insbesondere bei allgemeinen negativen Beschwerdeformulierungen werden inhaltlich unterschiedliche Anliegen teilweise demselben Thema zugeordnet.

### 5.4 Vorläufige Modellauswahl

NMF mit TF-IDF und Preprocessing-Variante A stellt aktuell einen vielversprechenden Ansatz dar.

Sieben Themen ermöglichen eine differenziertere Darstellung als drei Themen, obwohl die Dreierkonfiguration einen geringfügig höheren Kohärenzwert erreicht.

Die endgültige Konfiguration ist noch nicht festgelegt. Die verbleibenden Themenüberschneidungen werden bei der abschließenden Bewertung berücksichtigt.

## 6. Projektdateien

| Datei | Funktion |
|---|---|
| `daten_check.py` | Erste Datenprüfung und Duplikatanalyse |
| `preprocessing.py` | Basis-Preprocessing und Qualitätskontrolle |
| `vergleich_preprocessing.py` | Vergleich der Varianten A und B |
| `preprocessing_variante_c.py` | Erweiterter Stopword-Filter |
| `vektorisierung.py` | Vergleich von Bag-of-Words und TF-IDF |
| `themenmodellierung.py` | Training und Ausgabe von LDA- und NMF-Themen |
| `themenkohaerenz.py` | Berechnung der Themenkohärenz |
| `themenbewertung.py` | Themenverteilung und qualitative Stichprobenprüfung |
| `requirements.txt` | Python-Abhängigkeiten |
| `ergebnisse/` | Gespeicherte Auswertungsergebnisse |
| `data/` | Lokaler Datensatz, nicht versioniert |

## 7. Ausführung der Analyseskripte

Nach Installation der Abhängigkeiten und Ablage des Datensatzes können die Skripte über die virtuelle Umgebung ausgeführt werden.

Datenprüfung:

`.\.venv313\Scripts\python.exe .\daten_check.py`

Basis-Preprocessing:

`.\.venv313\Scripts\python.exe .\preprocessing.py`

Vergleich der Preprocessing-Varianten:

`.\.venv313\Scripts\python.exe .\vergleich_preprocessing.py`

Vektorisierung:

`.\.venv313\Scripts\python.exe .\vektorisierung.py`

Themenmodellierung:

`.\.venv313\Scripts\python.exe .\themenmodellierung.py`

Themenkohärenz:

`.\.venv313\Scripts\python.exe .\themenkohaerenz.py`

Qualitative Themenbewertung:

`.\.venv313\Scripts\python.exe .\themenbewertung.py`

Die Parameter der Themenmodellierung können in den jeweiligen Skripten angepasst werden.

Hinweis zur Reproduzierbarkeit: Die aktuelle Version von `themenkohaerenz.py` berechnet Variante C mit sechs und sieben Themen. Die früheren Ergebnisse für A und B sind als CSV-Dateien dokumentiert. Eine einheitliche Konfiguration zur erneuten Durchführung sämtlicher Experimente ist noch vorgesehen.

## 8. Gespeicherte Ergebnisse

Die Auswertungsergebnisse befinden sich unter `ergebnisse/`.

- `themenkohaerenz_3-5-7-9.csv` – Varianten A und B mit 3, 5, 7 und 9 Themen
- `themenkohaerenz_4-6-8-10.csv` – Varianten A und B mit 4, 6, 8 und 10 Themen
- `themenkohaerenz_C_6-7.csv` – Variante C mit 6 und 7 Themen

## 9. Methodische Einschränkungen

Die Ergebnisse beziehen sich auf einen einzelnen öffentlich verfügbaren Datensatz.

Die Auswahl der Preprocessing-Verfahren und der Themenanzahl beeinflusst die Modellierung.

Themenkohärenz allein gewährleistet weder eine eindeutige Themenzuordnung noch die vollständige inhaltliche Erfassung aller Beschwerden.

Die Zuordnung einer Beschwerde zum Thema mit dem höchsten NMF-Gewicht ist eine modellbasierte Vereinfachung und keine manuell überprüfte Klassifikation.

Eine systematische Stabilitätsprüfung mit mehreren Initialisierungen beziehungsweise Zufallszuständen steht noch aus.

Die bisherigen Interpretationen und Themenbezeichnungen beruhen auf den ermittelten Themenwörtern und ausgewählten Originalbeschwerden.

## 10. Projektstatus

Phase 1 – Konzeptionsphase: Abgeschlossen.

Phase 2 – Erarbeitungs- und Reflexionsphase: In Bearbeitung.

Bisher umgesetzt wurden Datenbereinigung, NLP-Vorverarbeitung, Vektorisierung, Themenmodellierung sowie quantitative und qualitative Modellvergleiche.

Die abschließende Modellauswahl, Vereinheitlichung der Reproduzierbarkeit und die finale Projektdokumentation stehen noch aus.