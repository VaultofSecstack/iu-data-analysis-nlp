
"""Vergleich der BoW- und TF-IDF-Vektorisierung."""

import pandas as pd
import spacy

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)

from preprocessing import DATENSATZ, preprocess
from vergleich_preprocessing import preprocess_ohne_stopwoerter


def vektorisieren(name, texte):
    """BoW und TF-IDF fuer eine Textvariante berechnen."""

    print(f"\n{name}")
    print("=" * 60)

    # Identische Einstellungen fuer einen fairen Vergleich.
    einstellungen = {
        "tokenizer": str.split,
        "token_pattern": None,
        "lowercase": False,
        "min_df": 3,
        "max_df": 0.85,
    }

    verfahren = {
        "Bag-of-Words": CountVectorizer(**einstellungen),
        "TF-IDF": TfidfVectorizer(**einstellungen),
    }

    for methode, vectorizer in verfahren.items():
        matrix = vectorizer.fit_transform(texte)

        dokumente, merkmale = matrix.shape

        print(f"\n{methode}")
        print(f"Dokumente: {dokumente}")
        print(f"Merkmale: {merkmale}")
        print(f"Matrixform: {matrix.shape}")

        dichte = (
            matrix.nnz / (dokumente * merkmale) * 100
        )

        print(f"Matrixdichte: {dichte:.2f} %")

        # Bei BoW die haeufigsten Begriffe ausgeben.
        if methode == "Bag-of-Words":
            woerter = vectorizer.get_feature_names_out()
            haeufigkeiten = matrix.sum(axis=0).A1

            top_indizes = (
                haeufigkeiten.argsort()[-10:][::-1]
            )

            print("\n10 haeufigste Woerter im BoW-Vokabular:")

            for index in top_indizes:
                print(
                    f"{woerter[index]}: "
                    f"{int(haeufigkeiten[index])}"
                )


def main():
    df = pd.read_csv(DATENSATZ)

    # Dieselbe Duplikatbereinigung wie zuvor.
    df["reports_normalized"] = (
        df["Reports"].str.strip().str.lower()
    )

    df = df.drop_duplicates(
        subset="reports_normalized"
    ).copy()

    print(f"Beschwerden: {len(df)}")

    nlp = spacy.load("en_core_web_sm")

    docs = list(
        nlp.pipe(
            df["Reports"].tolist(),
            batch_size=100
        )
    )

    variante_a = [preprocess(doc) for doc in docs]

    variante_b = [
        preprocess_ohne_stopwoerter(doc)
        for doc in docs
    ]

    vektorisieren(
        "VARIANTE A - MIT STOPWORD-FILTER",
        variante_a
    )

    vektorisieren(
        "VARIANTE B - OHNE STOPWORD-FILTER",
        variante_b
    )


if __name__ == "__main__":
    main()
