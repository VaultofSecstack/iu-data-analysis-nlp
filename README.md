



































IU Data Analysis – NLP-Themenanalyse
1. Projektbeschreibung
Dieses Projekt untersucht wiederkehrende Themen in englischsprachigen Beschwerden von Universitätsstudierenden mithilfe von Natural Language Processing (NLP).

Es entsteht im Rahmen des IU-Kurses DLBDSEDA02_D – Projekt: Data Analysis.

Ziel ist es, Beschwerdetexte automatisiert zu analysieren, thematische Zusammenhänge zu identifizieren und unterschiedliche Verfahren der Textvektorisierung und Themenmodellierung miteinander zu vergleichen.

Untersucht werden insbesondere:

Bag-of-Words (BoW) mit Latent Dirichlet Allocation (LDA)
TF-IDF mit Non-negative Matrix Factorization (NMF)
Unterschiedliche Preprocessing-Strategien
Unterschiedliche Themenanzahlen
Themenkohärenz und inhaltliche Interpretierbarkeit
Reproduzierbarkeit der experimentellen Ergebnisse
2. Datensatz
Quelle: University Students Complaints and Reports – Kaggle

Verwendete Datei: Datasetprojpowerbi.csv

Der Datensatz umfasst ursprünglich 1.005 Einträge mit acht Spalten. Für die Themenmodellierung wird ausschließlich die englischsprachige Textspalte Reports verwendet.

2.1 Ergebnisse der Datenprüfung
Kennzahl	Ergebnis
Ursprüngliche Einträge	1.005
Spalten	8
Fehlende Werte	0
Exakt doppelte Beschwerdetexte	4
Duplikate nach Vereinheitlichung	6 insgesamt
Beschwerden nach Duplikatbereinigung	999
Leere Texte nach Vorverarbeitung	0
Für die Duplikatprüfung werden die Beschwerdetexte durch Kleinschreibung und Entfernung äußerer Leerzeichen vereinheitlicht.

Von den 1.005 Einträgen werden sechs überzählige Duplikate entfernt. Dadurch soll vermieden werden, dass identische Beschwerdetexte bei der Themenmodellierung mehrfach gewichtet werden.

Diese Entscheidung beruht auf der Annahme, dass für die Untersuchung der Themenstruktur eindeutige Formulierungen wichtiger sind als die Häufigkeit identischer Einträge.

Die Originaldatei bleibt unverändert.

2.2 Bereitstellung des Datensatzes
Der Datensatz ist nicht im Repository enthalten und muss separat über die angegebene Kaggle-Quelle bezogen werden.

Die CSV-Datei muss lokal unter folgendem Pfad abgelegt werden:

data/Datasetprojpowerbi.csv

Der Ordner data/ wird durch .gitignore von der Git-Versionierung ausgeschlossen.

3. Technische Umgebung
3.1 Verwendete Technologien
Die Entwicklung und Durchführung der Experimente erfolgt mit Python 3.13.

Die wichtigsten Bibliotheken sind:

Bibliothek	Aufgabe
pandas	Datenprüfung und Datenverarbeitung
spaCy	Tokenisierung, Lemmatisierung und Stopword-Behandlung
scikit-learn	BoW, TF-IDF, LDA und NMF
Gensim	Berechnung der Themenkohärenz
NumPy	Numerische Auswertung der Themenzuordnungen
Das englische spaCy-Sprachmodell en_core_web_sm wird für die linguistische Verarbeitung der Beschwerdetexte verwendet.

Alle installierten Python-Abhängigkeiten sind einschließlich ihrer Versionen in requirements.txt dokumentiert. Das verwendete spaCy-Sprachmodell ist ebenfalls enthalten.

3.2 Lokale Einrichtung unter Windows
Voraussetzungen:

Python 3.13
Git
Internetzugang für das erstmalige Herunterladen der Abhängigkeiten
Separat heruntergeladener Datensatz
Schritt 1 – Repository klonen

git clone https://github.com/VaultofSecstack/iu-data-analysis-nlp.git

Schritt 2 – In das Projektverzeichnis wechseln

cd iu-data-analysis-nlp

Schritt 3 – Virtuelle Python-Umgebung erstellen

Bei installiertem Python Launcher:

py -3.13 -m venv .venv313

Alternativ über den vollständigen Installationspfad von Python 3.13, beispielsweise bei einer Installation über WinGet:

& "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" -m venv .venv313

Schritt 4 – Python-Abhängigkeiten installieren

.\.venv313\Scripts\python.exe -m pip install -r requirements.txt

Schritt 5 – Datensatzordner erstellen

New-Item -ItemType Directory -Force data

Schritt 6 – Datensatz ablegen

Die Datei Datasetprojpowerbi.csv in den Ordner data/ kopieren.

Schritt 7 – Installation überprüfen

.\.venv313\Scripts\python.exe -c "import pandas, spacy, sklearn, gensim; spacy.load('en_core_web_sm'); print('NLP-Umgebung erfolgreich eingerichtet')"

Wenn dieser Test ohne Fehlermeldung abgeschlossen wird, stehen die benötigten Bibliotheken und das englische Sprachmodell zur Verfügung.

4. Methodik
4.1 Datenprüfung und Bereinigung
Vor der Themenmodellierung wird der Datensatz auf folgende Eigenschaften untersucht:

Anzahl der Datensätze und Spalten
Fehlende Werte
Exakt identische Beschwerdetexte
Duplikate nach einfacher Textvereinheitlichung
Auswirkungen der Duplikatbereinigung
Für die weitere Analyse bleiben 999 eindeutige Beschwerdetexte erhalten.

Die Datenbereinigung erfolgt ausschließlich innerhalb der Python-Skripte. Die ursprüngliche CSV-Datei wird nicht überschrieben.

4.2 Linguistische Vorverarbeitung
Die Textvorverarbeitung wird mit spaCy durchgeführt.

Sie umfasst:

Tokenisierung
Kleinschreibung
Lemmatisierung
Entfernung von Satzzeichen und Leerraum-Tokens
Unterschiedliche Strategien zur Stopword-Entfernung
Die Vorverarbeitung wird nicht als feststehender Verarbeitungsschritt betrachtet, sondern experimentell untersucht.

Dafür wurden drei Varianten entwickelt.

Variante	Beschreibung
A	Selektive Stopword-Entfernung mit geschützten Wörtern
B	Lemmatisierung ohne Stopword-Entfernung
C	Variante A mit zusätzlicher Entfernung ausgewählter Kontextbegriffe
Variante A – Selektiver Stopword-Filter

Häufige, wenig aussagekräftige Wörter werden entfernt. Bestimmte Wörter bleiben jedoch erhalten.

Dazu gehören Verneinungen wie not, no und never sowie ausgewählte Wörter wie have und out.

Die zusätzliche Beibehaltung von have und out wurde eingeführt, nachdem die manuelle Prüfung gezeigt hatte, dass bei Formulierungen wie „does not have“ und „sold out“ Informationen verloren gehen können.

Variante B – Ohne Stopword-Filter

Die Texte werden tokenisiert und lemmatisiert. Auf die Stopword-Entfernung wird verzichtet.

Diese Variante dient als Vergleich, um die Auswirkungen der Stopword-Entfernung auf Wortschatz, Textlänge und Themenmodellierung zu untersuchen.

Variante C – Erweiterter Stopword-Filter

Variante C baut auf Variante A auf und entfernt zusätzlich:

have, student, university, feel, like, wish

Diese Begriffe wurden aufgrund ihrer allgemeinen Bedeutung beziehungsweise ihrer Häufigkeit als mögliche Störbegriffe untersucht.

Die zusätzlichen Filterregeln stellen eine experimentelle Hypothese dar. Ihre Eignung wird anhand der Themenkohärenz und der inhaltlichen Ergebnisse überprüft.

4.3 Vektorisierung
Für die numerische Darstellung der Texte werden zwei Verfahren verwendet.

Bag-of-Words (BoW)

Bag-of-Words bildet Dokumente anhand der Häufigkeit der enthaltenen Wörter ab. Die Reihenfolge der Wörter wird in der verwendeten Darstellung nicht berücksichtigt.

Term Frequency – Inverse Document Frequency (TF-IDF)

TF-IDF gewichtet Wörter anhand ihrer Häufigkeit innerhalb eines Dokuments und ihrer Verbreitung in der gesamten Dokumentensammlung.

Wörter, die in vielen Dokumenten auftreten, erhalten dadurch in der Regel ein geringeres relatives Gewicht.

Für beide Verfahren gelten folgende Einstellungen:

Parameter	Wert	Bedeutung
min_df	3	Wörter müssen in mindestens drei Dokumenten vorkommen
max_df	0.85	Wörter in mehr als 85 % der Dokumente werden ausgeschlossen
tokenizer	str.split	Verwendung der bereits vorverarbeiteten Tokens
lowercase	False	Keine zusätzliche Kleinschreibung durch den Vektorisierer
Die Ergebnisse der Vektorisierung werden hinsichtlich Merkmalsanzahl und Matrixdichte untersucht.

4.4 Themenmodellierung
Zur automatisierten Identifikation wiederkehrender Themen werden zwei Verfahren eingesetzt.

Latent Dirichlet Allocation (LDA)

LDA wird mit einer Bag-of-Words-Dokument-Term-Matrix trainiert.

Verwendete Einstellungen:

learning_method = "batch"
max_iter = 30
random_state = 42
Non-negative Matrix Factorization (NMF)

NMF wird mit einer TF-IDF-Dokument-Term-Matrix trainiert.

Verwendete Einstellungen:

init = "nndsvda"
max_iter = 600
random_state = 42
Beide Modelle identifizieren Themen anhand charakteristischer Wörter und ihrer jeweiligen Gewichtung.

Für die erste inhaltliche Interpretation werden pro Thema die zehn am stärksten gewichteten Wörter betrachtet.

4.5 Untersuchung der Themenanzahl
Die geeignete Themenanzahl wird experimentell untersucht.

Für die Preprocessing-Varianten A und B werden jeweils drei bis zehn Themen getestet.

Für die zusätzliche Variante C werden sechs und sieben Themen untersucht.

Insgesamt ergeben sich daraus 36 Modellkonfigurationen:

Preprocessing	Themenanzahlen	Modellläufe
A	3–10	16
B	3–10	16
C	6 und 7	4
Gesamt		36
Die Untersuchung berücksichtigt sowohl LDA als auch NMF.

4.6 Modellevaluation
Die Evaluation erfolgt anhand quantitativer und qualitativer Kriterien.

Quantitative Bewertung

Die Themenkohärenz wird mit dem Gensim-Verfahren c_v berechnet.

Die Kennzahl dient dazu, den inhaltlichen Zusammenhang der wichtigsten Themenwörter zu bewerten.

Qualitative Bewertung

Zusätzlich werden folgende Eigenschaften untersucht:

Inhaltliche Verständlichkeit der Themen
Unterscheidbarkeit zwischen Themen
Zuordnung ausgewählter Originalbeschwerden
Verteilung der Beschwerden auf die identifizierten Themen
Auftreten thematisch unscharfer oder vermischter Gruppen
Für die Themenverteilung wird jede Beschwerde dem Thema mit dem höchsten NMF-Gewicht zugeordnet, sofern ein positives Themengewicht vorliegt.

Diese Zuordnung stellt keine manuell überprüfte Klassifikation dar.

Die Themenkohärenz allein wird nicht als ausreichendes Kriterium für die endgültige Modellauswahl betrachtet.

5. Ergebnisse
5.1 Auswirkungen des Preprocessings
Für die 999 eindeutigen Beschwerdetexte wurden folgende Ergebnisse ermittelt:

Kennzahl	Variante A	Variante B
Tokens insgesamt	11.353	22.983
Durchschnittliche Tokens pro Text	11,36	23,01
Unterschiedliche Wörter vor Vokabularfilterung	1.384	1.529
Merkmale nach Vektorisierung	651	761
Matrixdichte	1,55 %	2,53 %
Leere Texte	0	0
Die selektive Stopword-Entfernung reduziert die Gesamtzahl der Tokens um etwa 50,6 %.

Gleichzeitig reduziert sich die Anzahl unterschiedlicher Wörter vor der Vokabularfilterung um etwa 9,5 %.

In Variante B dominieren allgemeine Begriffe wie be, to, the, i und and.

Variante A reduziert diese häufigen Begriffe deutlich, erhält jedoch weiterhin ausgewählte Verneinungen und weitere geschützte Wörter.

Ob diese Reduktion zu einer besseren Themenmodellierung führt, wird anhand der Modellqualität bewertet.

5.2 Ergebnisse der Themenkohärenz
Für die Varianten A und B wurden LDA und NMF mit jeweils drei bis zehn Themen getestet.

Zusätzlich wurden für Variante C sechs und sieben Themen untersucht.

Ausgewählte Ergebnisse:

Modell	Variante	Themenanzahl	c_v
NMF	A	3	0,6192
NMF	A	6	0,6112
NMF	A	7	0,6160
NMF	A	8	0,6062
LDA	A	10	0,5227
NMF	B	6	0,6117
NMF	C	6	0,5823
NMF	C	7	0,5771
In sämtlichen direkt vergleichbaren Modellkonfigurationen der bisherigen Untersuchung erzielt NMF höhere c_v-Werte als LDA.

Der höchste gemessene NMF-Wert wird mit Variante A und drei Themen erreicht.

Eine qualitative Untersuchung zeigt jedoch, dass bei drei Themen unterschiedliche Beschwerdebereiche teilweise stark zusammengefasst werden.

Mit sechs und sieben Themen können mehrere Beschwerdearten differenzierter dargestellt werden.

Die zusätzliche Entfernung allgemeiner Kontextbegriffe in Variante C verändert die Themenstruktur. Eine durchgängige Verbesserung der gemessenen Kohärenz wurde dabei nicht festgestellt.

Die Kohärenzwerte der unterschiedlichen Preprocessing-Varianten beruhen auf unterschiedlich verarbeiteten Textgrundlagen. Ihre direkte Vergleichbarkeit ist daher eingeschränkt.

5.3 Inhaltliche Bewertung der Themen
Mit NMF lassen sich unter anderem folgende Themenbereiche identifizieren:

Zugang zu Studienmaterialien und Forschungsdatenbanken
Studienbelastung und Zeitmanagement
Mensa und Verpflegungsangebote
Praktika, Berufseinstieg und Karrierechancen
Psychische Gesundheit und medizinische Versorgung
Online-Unterricht und technische Schwierigkeiten
Die qualitative Untersuchung zeigt jedoch, dass nicht sämtliche Themen eindeutig abgegrenzt werden können.

Teilweise werden Beschwerden über unterschiedliche Sachverhalte aufgrund allgemeiner negativer Formulierungen demselben Thema zugeordnet.

Insbesondere unspezifische Begriffe wie not, have, feel und like können bei der Themenbildung eine Rolle spielen.

Die zufällige Überprüfung zugeordneter Originalbeschwerden verdeutlicht, dass die wichtigsten Themenwörter allein nicht ausreichen, um die tatsächliche Themenqualität zu beurteilen.

5.4 Auswahl der Modellkonfiguration
Auf Grundlage der quantitativen und qualitativen Evaluation wurde für die weitere Analyse die Kombination aus TF-IDF, Non-negative Matrix Factorization (NMF) und Preprocessing-Variante A mit sieben Themen ausgewählt.

NMF erreichte bei gleicher Themenanzahl und Preprocessing-Variante in sämtlichen untersuchten Konfigurationen höhere c_v-Kohärenzwerte als LDA. Darüber hinaus ließen sich mehrere von NMF identifizierte Themen anhand ihrer charakteristischen Wörter und ausgewählter Originalbeschwerden nachvollziehbar interpretieren.

Die höchste gemessene Kohärenz wurde mit drei Themen erreicht (c_v = 0,6192). Bei der qualitativen Bewertung zeigte sich jedoch, dass diese Konfiguration unterschiedliche Beschwerdebereiche zu stark zusammenfasst.

Die Konfiguration mit sieben Themen erreichte einen nur geringfügig niedrigeren Kohärenzwert von 0,6160. Gleichzeitig ermöglichte sie eine differenziertere Betrachtung von Studienmaterialien, Studienbelastung, Verpflegung, beruflichen Perspektiven und weiteren universitären Anliegen.

Auch sechs Themen wurden als Alternative untersucht. Diese Konfiguration erreichte einen Kohärenzwert von 0,6112, wies jedoch ebenfalls unscharfe Themenzuordnungen auf.

Die zusätzliche Entfernung allgemeiner Kontextbegriffe in Preprocessing-Variante C veränderte die Themenstruktur, führte jedoch nicht zu einer eindeutig besseren Modellqualität. Deshalb wurde die ursprüngliche Variante A für die weitere Untersuchung beibehalten.

Die Entscheidung für sieben Themen beruht somit nicht ausschließlich auf der Themenkohärenz, sondern berücksichtigt auch die inhaltliche Differenzierung und Interpretierbarkeit.

Bei der qualitativen Überprüfung wurden weiterhin Einschränkungen festgestellt. Insbesondere zwei Themen blieben relativ unspezifisch und umfassten zusammen 411 der 999 Beschwerden. Zudem zeigten einzelne Stichproben, dass thematisch unterschiedliche Anliegen demselben Thema zugeordnet werden können.

Die ausgewählte Konfiguration stellt daher einen begründeten Kompromiss zwischen Kohärenz und thematischer Differenzierung dar. Ein statistischer Nachweis einer allgemein optimalen Themenanzahl liegt nicht vor. Die Ergebnisse sind als explorative Themenanalyse zu interpretieren.

5.5 Überprüfung der Reproduzierbarkeit
Die Kohärenzanalyse wurde in einem einheitlichen Python-Skript zusammengeführt.

Dieses berechnet sämtliche 36 untersuchten Modellkonfigurationen automatisch und vergleicht die Ergebnisse mit den früher gespeicherten CSV-Dateien.

Die Überprüfung ergab:

Prüfkriterium	Ergebnis
Berechnete Modellkonfigurationen	36
Vorhandene Vergleichswerte	36
Nicht zugeordnete Ergebnisse	0
Maximale numerische Abweichung (8 Nachkommastellen)	0,00000000
Sämtliche bisherigen Kohärenzwerte konnten innerhalb der bestehenden Entwicklungsumgebung erneut berechnet werden.

Die Überprüfung bestätigt die numerische Reproduzierbarkeit unter den verwendeten Bedingungen.

Eine unabhängige Reproduktion auf einem anderen Computer beziehungsweise in einer separat eingerichteten Umgebung wurde noch nicht durchgeführt.

6. Projektdateien
Datei	Funktion
daten_check.py	Erste Datenprüfung und Duplikatanalyse
preprocessing.py	Basis-Preprocessing und Qualitätskontrolle
vergleich_preprocessing.py	Vergleich der Preprocessing-Varianten A und B
preprocessing_variante_c.py	Erweiterter Stopword-Filter für Variante C
vektorisierung.py	Vergleich von Bag-of-Words und TF-IDF
themenmodellierung.py	LDA- und NMF-Modelltraining sowie Ausgabe der Themen
themenkohaerenz.py	Einheitliche Kohärenzanalyse aller 36 Konfigurationen
themenbewertung.py	Themenverteilung und qualitative Stichprobenprüfung
requirements.txt	Dokumentierte Python-Abhängigkeiten
ergebnisse/	Gespeicherte Kohärenzanalysen
data/	Lokaler Datensatz, nicht versioniert
Das persönliche Project_Journal.md und die virtuellen Python-Umgebungen werden nicht auf GitHub veröffentlicht.

7. Ausführung der Analyseskripte
Nach Installation der Python-Abhängigkeiten und Ablage des Datensatzes können die Skripte über die virtuelle Umgebung ausgeführt werden.

Datenprüfung

.\.venv313\Scripts\python.exe .\daten_check.py

Basis-Preprocessing

.\.venv313\Scripts\python.exe .\preprocessing.py

Vergleich der Preprocessing-Varianten A und B

.\.venv313\Scripts\python.exe .\vergleich_preprocessing.py

Vektorisierung

.\.venv313\Scripts\python.exe .\vektorisierung.py

Themenmodellierung

.\.venv313\Scripts\python.exe .\themenmodellierung.py

Themenkohärenz

.\.venv313\Scripts\python.exe .\themenkohaerenz.py

Qualitative Themenbewertung

.\.venv313\Scripts\python.exe .\themenbewertung.py

Hinweise zur Ausführung
Die Parameter der Themenmodellierung können in den jeweiligen Skripten angepasst werden.

Das Skript themenkohaerenz.py untersucht automatisch alle 36 dokumentierten Modellkonfigurationen.

Das Skript themenbewertung.py verwendet in seiner aktuellen Konfiguration die ausgewählte Preprocessing-Variante A mit sieben Themen. Es gibt die Themenverteilung sowie reproduzierbar ausgewählte Originalbeschwerden aus.

Die zuvor untersuchten Konfigurationen mit sechs Themen sowie Preprocessing-Variante C bleiben als dokumentierte Vergleichsexperimente erhalten.

Die qualitative Bewertung zeigte, dass insbesondere zwei der sieben Themen weiterhin unscharf abgegrenzt sind. Diese Einschränkung wird bei der Interpretation berücksichtigt.

Die Auswahl der Preprocessing-Variante und der Themenanzahl für die qualitative Bewertung kann im Skript angepasst werden.

Das Skript themenkohaerenz.py vergleicht seine Ergebnisse außerdem automatisch mit den drei gespeicherten ursprünglichen Kohärenzanalysen.

Die zusammengefassten Ergebnisse werden unter ergebnisse/themenkohaerenz_gesamt.csv gespeichert.

8. Gespeicherte Ergebnisse
Die Auswertungsergebnisse befinden sich unter ergebnisse/.

Datei	Inhalt
themenkohaerenz_3-5-7-9.csv	Varianten A und B mit 3, 5, 7 und 9 Themen
themenkohaerenz_4-6-8-10.csv	Varianten A und B mit 4, 6, 8 und 10 Themen
themenkohaerenz_C_6-7.csv	Variante C mit 6 und 7 Themen
themenkohaerenz_gesamt.csv	Zusammenfassung aller 36 Modellkonfigurationen
Die Gesamtdatei wird durch die vereinheitlichte Kohärenzanalyse erzeugt.

Die ursprünglichen Ergebnisdateien bleiben erhalten und dienen als Referenz für die Reproduzierbarkeitsprüfung.

9. Methodische Einschränkungen
Die Ergebnisse beziehen sich auf einen einzelnen öffentlich verfügbaren Datensatz mit englischsprachigen Studierendenbeschwerden.

Die Bereinigung identischer Texte basiert auf der Annahme, dass mehrfach vorhandene Beschwerdeformulierungen die Themenstruktur nicht mehrfach beeinflussen sollen. Tatsächlich könnten wiederholte Einträge auch unabhängige Beschwerden darstellen.

Die Auswahl der Preprocessing-Verfahren und der Themenanzahl beeinflusst die identifizierten Themen.

Die Lemmatisierung kann einzelne Wortformen verändern. Außerdem können durch Stopword-Entfernung und die verwendeten Vektorisierungsverfahren inhaltliche Zusammenhänge verloren gehen.

Die verwendeten BoW- und TF-IDF-Darstellungen erfassen Wortreihenfolgen und den direkten Geltungsbereich von Verneinungen nicht vollständig.

Die Themenkohärenz c_v bewertet den Zusammenhang charakteristischer Themenwörter. Sie gewährleistet weder eine eindeutige Themenzuordnung noch eine vollständige inhaltliche Erfassung aller Beschwerden.

Eine hohe Themenkohärenz bedeutet daher nicht automatisch, dass eine bestimmte Themenanzahl für den praktischen Analysezweck optimal ist.

Die Zuordnung einer Beschwerde zum Thema mit dem höchsten NMF-Gewicht ist eine modellbasierte Vereinfachung und keine manuell überprüfte Klassifikation.

Die bisherigen Interpretationen beruhen auf den wichtigsten Themenwörtern und ausgewählten Originalbeschwerden. Einzelne Themen enthalten weiterhin inhaltlich unterschiedliche Anliegen.

Die Reproduzierbarkeit der Kohärenzwerte wurde innerhalb derselben Entwicklungsumgebung überprüft. Eine unabhängige Reproduktion auf einem anderen System liegt noch nicht vor.

Eine systematische Stabilitätsprüfung mit mehreren unterschiedlichen Initialisierungen beziehungsweise Zufallszuständen wurde bislang nicht durchgeführt.

Die Ergebnisse sind deshalb als explorative Themenanalyse und nicht als abschließend validierte Klassifikation zu verstehen.

10. Projektstatus
Phase 1 – Konzeptionsphase

Abgeschlossen.

Phase 2 – Erarbeitungs- und Reflexionsphase

In Bearbeitung.

Bisher umgesetzt wurden:

Datenprüfung und Duplikatbereinigung
Drei NLP-Preprocessing-Varianten
Bag-of-Words- und TF-IDF-Vektorisierung
LDA- und NMF-Themenmodellierung
Vergleich von 36 Modellkonfigurationen
Quantitative Themenkohärenzbewertung
Qualitative Prüfung von Themen und Originalbeschwerden
Untersuchung der Themenverteilung
Zusammenführung der Kohärenzanalyse in einem reproduzierbaren Skript
Erfolgreiche Reproduktion sämtlicher gespeicherter Kohärenzwerte innerhalb der bestehenden Entwicklungsumgebung
Die technische Implementierung und die experimentelle Modellbewertung sind weitgehend abgeschlossen.

Die Modellkonfiguration NMF mit TF-IDF, Preprocessing-Variante A und sieben Themen wurde auf Grundlage der quantitativen und qualitativen Evaluation ausgewählt.

Die technische Umsetzung und die Reproduzierbarkeitsprüfung innerhalb der bestehenden Entwicklungsumgebung sind abgeschlossen. Die abschließende wissenschaftliche Reflexion und die Vorbereitung der Phase-2-Abgabe stehen noch aus.

Die verbleibenden methodischen Einschränkungen werden bei der abschließenden Bewertung berücksichtigt.