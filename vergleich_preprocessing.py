
"""Vergleich zweier Preprocessing-Varianten fuer die Themenmodellierung."""

from collections import Counter

import pandas as pd
import spacy

from preprocessing import DATENSATZ, preprocess


def preprocess_ohne_stopwoerter(doc):
    """Lemmatisieren, ohne Stopwoerter zu entfernen."""
    woerter = []

    for token in doc:
        if token.is_space or token.is_punct:
            continue

        woerter.append(token.lemma_.lower())

    return " ".join(woerter)


def auswerten(name, texte):
    """Kennzahlen einer Preprocessing-Variante ausgeben."""
    tokenlisten = [text.split() for text in texte]

    worthaeufigkeiten = Counter(
        wort
        for tokens in tokenlisten
        for wort in tokens
    )

    tokenanzahl = sum(len(tokens) for tokens in tokenlisten)
    durchschnitt = tokenanzahl / len(tokenlisten)

    leere_texte = sum(
        len(tokens) == 0
        for tokens in tokenlisten
    )

    print(f"\n{name}")
    print("-" * 50)
    print(f"Anzahl Beschwerden: {len(texte)}")
    print(f"Gesamtzahl Tokens: {tokenanzahl}")
    print(f"Durchschnittliche Tokens pro Text: {durchschnitt:.2f}")
    print(f"Unterschiedliche Woerter: {len(worthaeufigkeiten)}")
    print(f"Leere Texte: {leere_texte}")

    print("\n10 haeufigste Woerter:")
    for wort, anzahl in worthaeufigkeiten.most_common(10):
        print(f"{wort}: {anzahl}")


def main():
    df = pd.read_csv(DATENSATZ)

    # Identische Duplikatbereinigung wie im Basisskript.
    df["reports_normalized"] = (
        df["Reports"].str.strip().str.lower()
    )

    df = df.drop_duplicates(
        subset="reports_normalized"
    ).copy()

    print(f"Beschwerden nach Duplikatbereinigung: {len(df)}")

    nlp = spacy.load("en_core_web_sm")

    docs = list(
        nlp.pipe(
            df["Reports"].tolist(),
            batch_size=100
        )
    )

    # Variante A: Bestehende Vorverarbeitung.
    variante_a = [preprocess(doc) for doc in docs]

    # Variante B: Ohne Stopword-Entfernung.
    variante_b = [
        preprocess_ohne_stopwoerter(doc)
        for doc in docs
    ]

    auswerten("VARIANTE A - MIT STOPWORD-FILTER", variante_a)
    auswerten("VARIANTE B - OHNE STOPWORD-FILTER", variante_b)

    # Beispieltext fuer einen direkten Vergleich.
    print("\nBEISPIELVERGLEICH")
    print("-" * 50)

    print("\nOriginal:")
    print(df.iloc[1]["Reports"])

    print("\nVariante A:")
    print(variante_a[1])

    print("\nVariante B:")
    print(variante_b[1])


if __name__ == "__main__":
    main()
