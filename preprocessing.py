"""Vorverarbeitung und einfache Qualitaetskontrolle der Beschwerdetexte.

IU Data Analysis: Auswertung der Spalte 'Reports' aus Datasetprojpowerbi.csv.
Die Originaldatei wird ausschliesslich gelesen und nicht veraendert.
"""

from collections import Counter
from pathlib import Path

import pandas as pd
import spacy


# Pfade relativ zum Speicherort dieses Skripts festlegen.
PROJEKTORDNER = Path(__file__).resolve().parent
DATENSATZ = PROJEKTORDNER / "data" / "Datasetprojpowerbi.csv"

# Eine erste, bewusst begrenzte Ausnahme vom Stopword-Filter.
# 'have' und 'out' dienen vorerst dem Test der Ausdruecke
# 'does not have' und 'sold out'. Ihre Eignung wird noch bewertet.
GESCHUETZTE_WOERTER = {
    "not",
    "no",
    "never",
    "n't",
    "without",
    "have",
    "out",
}


def preprocess(doc):
    """Lemmatisieren und Stopwoerter selektiv entfernen."""
    woerter = []

    for token in doc:
        if token.is_space or token.is_punct:
            continue

        lemma = token.lemma_.lower()
        if token.is_stop and lemma not in GESCHUETZTE_WOERTER:
            continue

        woerter.append(lemma)

    return " ".join(woerter)


def main():
    if not DATENSATZ.is_file():
        raise FileNotFoundError(
            f"Datensatz nicht gefunden: {DATENSATZ}\n"
            "Bitte die CSV-Datei im lokalen Ordner 'data' ablegen."
        )

    # Originaldaten laden; keine Aenderung an der CSV-Datei.
    df = pd.read_csv(DATENSATZ)
    if "Reports" not in df.columns:
        raise ValueError("Die erforderliche Spalte 'Reports' fehlt.")

    # Exakte und normalisiert identische Texte getrennt pruefen.
    exakt_doppelt = int(df["Reports"].duplicated().sum())
    df["reports_normalized"] = df["Reports"].str.strip().str.lower()
    normalisiert_doppelt = int(df["reports_normalized"].duplicated().sum())

    # Je normalisiert identischem Text nur den ersten Eintrag behalten.
    df = df.drop_duplicates(subset="reports_normalized").copy()

    print(f"Urspruengliche Beschwerden: {len(df) + normalisiert_doppelt}")
    print(f"Exakt doppelte Beschwerdetexte: {exakt_doppelt}")
    print(f"Duplikate nach Vereinheitlichung: {normalisiert_doppelt}")
    print(f"Beschwerden nach Duplikatbereinigung: {len(df)}")

    # Englische Texte tokenisieren und lemmatisieren.
    nlp = spacy.load("en_core_web_sm")
    docs = nlp.pipe(df["Reports"].tolist(), batch_size=100)
    df["processed_text"] = [preprocess(doc) for doc in docs]

    # Originaltexte und Ergebnisse vergleichen.
    for _, zeile in df.head(3).iterrows():
        print("\nORIGINAL:")
        print(zeile["Reports"])
        print("\nBEREINIGT:")
        print(zeile["processed_text"])
        print("-" * 60)

    # Tokenhaeufigkeiten und leere Ergebnisse pruefen.
    tokenlisten = df["processed_text"].str.split()
    worthaeufigkeiten = Counter(
        wort for tokens in tokenlisten for wort in tokens
    )

    print("\n20 haeufigste Woerter nach dem Preprocessing:")
    for wort, anzahl in worthaeufigkeiten.most_common(20):
        print(f"{wort}: {anzahl}")

    leere_texte = sum(len(tokens) == 0 for tokens in tokenlisten)
    print(f"\nLeere Texte nach dem Preprocessing: {leere_texte}")

    print("\nHaeufigkeit ausgewaehlter Begriffe:")
    for wort in ["have", "out", "not", "well", "student"]:
        print(f"{wort}: {worthaeufigkeiten[wort]}")


if __name__ == "__main__":
    main()
