# IU Data Analysis - NLP-Themenanalyse

## Projektbeschreibung

Dieses Projekt untersucht wiederkehrende Themen in englischsprachigen Studierendenbeschwerden mithilfe von Natural Language Processing (NLP).

Es entsteht im Rahmen des IU-Kurses DLBDSEDA02_D - Projekt: Data Analysis.

## Datensatz

Quelle:
https://www.kaggle.com/datasets/omarsobhy14/university-students-complaints-and-reports

Der Datensatz umfasst 1.005 Eintraege. Analysiert wird die Textspalte Reports.

Die Originaldaten sind nicht im Repository enthalten und muessen separat von der Datenquelle bezogen werden.

## Methodik

Geplante Verarbeitung:
- Datenqualitaetspruefung und Duplikatanalyse
- Textbereinigung und linguistische Vorverarbeitung
- Bag-of-Words mit Latent Dirichlet Allocation (LDA)
- TF-IDF mit Non-negative Matrix Factorization (NMF)
- Vergleich der Themenkohaerenz und Interpretierbarkeit

## Projektstatus

Phase 1: Konzeption abgeschlossen.
Phase 2: Praktische Implementierung in Bearbeitung.

## Dateien

- daten_check.py: Erste Datenqualitaetspruefung
- data/: Lokaler Datensatzordner, nicht versioniert
- .venv/: Lokale Python-Umgebung, nicht versioniert

## Ausfuehrung

Die CSV-Datei muss unter data/Datasetprojpowerbi.csv liegen.

Nach Installation der erforderlichen Python-Abhaengigkeiten:

python daten_check.py

Die weiteren Analyseskripte und eine vollstaendige Abhaengigkeitsliste werden im Projektverlauf ergaenzt.
