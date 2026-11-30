
"""Vorverarbeitung und Qualitaetskontrolle der Beschwerdetexte.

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

# Bedeutungsrelevante Woerter trotz Stopword-Filter behalten.
# 'have' und 'out' dienen vorerst dem Test der Ausdruecke
# 'does not have' und 'sold out'.
# Ihre Eignung wird spaeter erneut bewertet.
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

        # Stopwoerter entfernen, ausser geschuetzte Woerter.
        if token.is_stop and lemma not in GESCHUETZTE_WOERTER:
            continue

        woerter.append(lemma)

    return " ".join(woerter)


def main():
    # Pruefen, ob der Datensatz vorhanden ist.
    if not DATENSATZ.is_file():
        raise FileNotFoundError(
            f"Datensatz nicht gefunden: {DATENSATZ}\n"
            "Bitte die CSV-Datei im lokalen Ordner 'data' ablegen."
        )

    # Originaldaten laden, ohne die CSV-Datei zu veraendern.
    df = pd.read_csv(DATENSATZ)

    if "Reports" not in df.columns:
        raise ValueError("Die erforderliche Spalte 'Reports' fehlt.")

    anzahl_original = len(df)

    # Exakte und normalisiert identische Texte getrennt pruefen.
    exakt_doppelt = int(df["Reports"].duplicated().sum())

    df["reports_normalized"] = (
        df["Reports"]
        .str.strip()
        .str.lower()
    )

    normalisiert_doppelt = int(
        df["reports_normalized"].duplicated().sum()
    )

    # Je normalisiert identischem Text nur den ersten Eintrag behalten.
    df = df.drop_duplicates(
        subset="reports_normalized"
    ).copy()

    print(f"Urspruengliche Beschwerden: {anzahl_original}")
    print(f"Exakt doppelte Beschwerdetexte: {exakt_doppelt}")
    print(f"Duplikate nach Vereinheitlichung: {normalisiert_doppelt}")
    print(f"Beschwerden nach Duplikatbereinigung: {len(df)}")

    # Englisches Sprachmodell laden.
    nlp = spacy.load("en_core_web_sm")

    # Texte tokenisieren, lemmatisieren und bereinigen.
    docs = nlp.pipe(
        df["Reports"].tolist(),
        batch_size=100
    )

    df["processed_text"] = [
        preprocess(doc) for doc in docs
    ]

    # Originaltexte und bereinigte Texte vergleichen.
    print("\nVergleich der ersten drei Beschwerden:")

    for _, zeile in df.head(3).iterrows():
        print("\nORIGINAL:")
        print(zeile["Reports"])

        print("\nBEREINIGT:")
        print(zeile["processed_text"])

        print("-" * 60)

    # Tokenlisten aus den vorverarbeiteten Texten erstellen.
    tokenlisten = df["processed_text"].str.split()

    # Worthaeufigkeiten berechnen.
    # Mehrfache Vorkommen innerhalb einer Beschwerde werden gezaehlt.
    worthaeufigkeiten = Counter(
        wort
        for tokens in tokenlisten
        for wort in tokens
    )

    print("\n20 haeufigste Woerter nach dem Preprocessing:")

    for wort, anzahl in worthaeufigkeiten.most_common(20):
        print(f"{wort}: {anzahl}")

    # Pruefen, ob durch die Bereinigung leere Texte entstanden sind.
    leere_texte = sum(
        len(tokens) == 0
        for tokens in tokenlisten
    )

    print(f"\nLeere Texte nach dem Preprocessing: {leere_texte}")

    # Worthaeufigkeit ausgewaehlter Begriffe pruefen.
    print("\nHaeufigkeit ausgewaehlter Begriffe:")

    for wort in ["have", "out", "not", "well", "student"]:
        print(f"{wort}: {worthaeufigkeiten[wort]}")

    # Dokumenthaeufigkeiten berechnen.
    # Jedes Wort wird pro Beschwerde nur einmal gezaehlt.
    dokumenthaeufigkeiten = Counter(
        wort
        for tokens in tokenlisten
        for wort in set(tokens)
    )

    print("\nDokumenthaeufigkeit ausgewaehlter Begriffe:")

    for wort in [
        "have",
        "student",
        "not",
        "university",
        "access",
        "job"
    ]:
        print(
            f"{wort}: "
            f"{worthaeufigkeiten[wort]} Vorkommen, "
            f"in {dokumenthaeufigkeiten[wort]} "
            f"von {len(df)} Beschwerden"
        )


if __name__ == "__main__":
    main()
