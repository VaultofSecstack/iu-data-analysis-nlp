
"""Qualitative und quantitative Bewertung der NMF-Themen.

IU Data Analysis - Projektphase 2

Ausgewaehlte Modellkonfiguration:
- Preprocessing-Variante A
- TF-IDF-Vektorisierung
- NMF mit 7 Themen
- random_state = 42

Untersucht werden die Themenverteilung sowie reproduzierbar
gezogene Stichproben aus den Originalbeschwerden.
"""

import numpy as np
import pandas as pd
import spacy

from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from preprocessing import DATENSATZ, preprocess


# Ausgewaehlte Modellkonfiguration
THEMENANZAHLEN = [7]
RANDOM_STATE = 42
STICHPROBEN_PRO_THEMA = 2


def modell_auswerten(k, matrix, vectorizer, originaltexte):
    """NMF trainieren und zugeordnete Beschwerden untersuchen."""

    modell = NMF(
        n_components=k,
        init="nndsvda",
        random_state=RANDOM_STATE,
        max_iter=600
    )

    dokument_thema_matrix = modell.fit_transform(matrix)

    # Pro Dokument das Thema mit dem hoechsten Gewicht bestimmen.
    # Dokumente ohne positive Themengewichte separat behandeln.
    gewichtssummen = dokument_thema_matrix.sum(axis=1)
    gueltig = gewichtssummen > 0

    zuordnungen = np.full(
        len(originaltexte),
        -1,
        dtype=int
    )

    zuordnungen[gueltig] = (
        dokument_thema_matrix[gueltig].argmax(axis=1)
    )

    print(f"\nNMF MIT {k} THEMEN")
    print("=" * 65)

    print(f"Beschwerden insgesamt: {len(originaltexte)}")
    print(f"Ohne positive Themengewichte: {(~gueltig).sum()}")

    vokabular = vectorizer.get_feature_names_out()

    # Fester Zufallszustand fuer reproduzierbare Stichproben
    zufall = np.random.default_rng(RANDOM_STATE + k)

    for thema in range(k):
        indizes = np.flatnonzero(zuordnungen == thema)

        anzahl = len(indizes)
        anteil = anzahl / len(originaltexte) * 100

        top_indizes = np.argsort(
            modell.components_[thema]
        )[-10:][::-1]

        top_woerter = [
            vokabular[index]
            for index in top_indizes
        ]

        print(f"\nTHEMA {thema + 1}")
        print("-" * 50)
        print(f"Beschwerden: {anzahl} ({anteil:.1f} %)")
        print("Top-Woerter: " + ", ".join(top_woerter))

        if anzahl == 0:
            print("Keine Beschwerden zugeordnet.")
            continue

        # Zufaellige Dokumente aus den diesem Thema
        # hauptsaechlich zugeordneten Beschwerden ziehen
        beispiele = zufall.choice(
            indizes,
            size=min(STICHPROBEN_PRO_THEMA, anzahl),
            replace=False
        )

        print("\nZufaellige Beispielbeschwerden:")

        for nummer, index in enumerate(beispiele, start=1):
            text = " ".join(
                originaltexte[int(index)].split()
            )

            # Ausgabe begrenzen, Original bleibt unveraendert
            auszug = text[:300]

            if len(text) > 300:
                auszug += "..."

            print(f"{nummer}. {auszug}")


def main():
    # Datensatz laden und Duplikate entfernen
    df = pd.read_csv(DATENSATZ)

    df["reports_normalized"] = (
        df["Reports"]
        .str.strip()
        .str.lower()
    )

    df = df.drop_duplicates(
        subset="reports_normalized"
    ).copy()

    originaltexte = df["Reports"].tolist()

    print(f"Beschwerden nach Bereinigung: {len(df)}")

    # Preprocessing-Variante A
    nlp = spacy.load("en_core_web_sm")

    docs = nlp.pipe(
        originaltexte,
        batch_size=100
    )

    texte = [
        preprocess(doc)
        for doc in docs
    ]

    # Identische Einstellungen wie in der bisherigen Analyse
    vectorizer = TfidfVectorizer(
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        min_df=3,
        max_df=0.85
    )

    matrix = vectorizer.fit_transform(texte)

    print(f"TF-IDF-Matrix: {matrix.shape}")

    for k in THEMENANZAHLEN:
        modell_auswerten(
            k,
            matrix,
            vectorizer,
            originaltexte
        )


if __name__ == "__main__":
    main()
