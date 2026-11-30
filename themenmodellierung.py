
"""Themenmodellierung mit LDA und NMF.

IU Data Analysis - Projektphase 2

Vergleich der Themenmodellierungsverfahren:
- LDA mit Bag-of-Words
- NMF mit TF-IDF
- Preprocessing-Variante A
- 7 Themen
- Reproduzierbare Ergebnisse durch random_state = 42

Die wichtigsten Themenwoerter und beispielhafte
Originalbeschwerden werden zur Interpretation ausgegeben.

NMF mit TF-IDF ist die ausgewaehlte Modellkonfiguration.
LDA dient weiterhin als Vergleichsverfahren.
"""

import pandas as pd
import spacy

from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)

from preprocessing import DATENSATZ, preprocess


# Ausgewaehlte Themenanzahl fuer die abschliessende Analyse
ANZAHL_THEMEN = 7
ANZAHL_TOP_WOERTER = 10
RANDOM_STATE = 42


def themen_anzeigen(modell, vectorizer, name):
    """Die wichtigsten Begriffe pro Thema ausgeben."""

    woerter = vectorizer.get_feature_names_out()

    print(f"\n{name}")
    print("=" * 60)

    for thema_nr, gewichte in enumerate(
        modell.components_, start=1
    ):
        top_indizes = gewichte.argsort()[
            -ANZAHL_TOP_WOERTER:
        ][::-1]

        top_woerter = [
            woerter[index]
            for index in top_indizes
        ]

        print(
            f"Thema {thema_nr}: "
            + ", ".join(top_woerter)
        )


def beispieldokumente_anzeigen(
    dokument_thema_matrix,
    originaltexte,
    name
):
    """Pro Thema ein stark zugeordnetes Originaldokument ausgeben."""

    print(f"\nBeispieldokumente - {name}")
    print("-" * 60)

    anzahl_themen = dokument_thema_matrix.shape[1]

    for thema in range(anzahl_themen):
        dokument_index = (
            dokument_thema_matrix[:, thema].argmax()
        )

        originaltext = originaltexte[dokument_index]

        print(f"\nThema {thema + 1}:")
        print(originaltext[:300])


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

    print(f"Beschwerden: {len(df)}")

    originaltexte = df["Reports"].tolist()

    # Preprocessing-Variante A
    nlp = spacy.load("en_core_web_sm")

    docs = nlp.pipe(
        originaltexte,
        batch_size=100
    )

    texte = [preprocess(doc) for doc in docs]

    # Einheitliche Vokabular-Einstellungen
    einstellungen = {
        "tokenizer": str.split,
        "token_pattern": None,
        "lowercase": False,
        "min_df": 3,
        "max_df": 0.85,
    }

    # Bag-of-Words
    bow_vectorizer = CountVectorizer(
        **einstellungen
    )

    X_bow = bow_vectorizer.fit_transform(texte)

    # TF-IDF
    tfidf_vectorizer = TfidfVectorizer(
        **einstellungen
    )

    X_tfidf = tfidf_vectorizer.fit_transform(texte)

    print(f"BoW-Matrix: {X_bow.shape}")
    print(f"TF-IDF-Matrix: {X_tfidf.shape}")

    # LDA mit Bag-of-Words trainieren
    lda = LatentDirichletAllocation(
        n_components=ANZAHL_THEMEN,
        random_state=RANDOM_STATE,
        learning_method="batch",
        max_iter=30
    )

    lda_dokument_themen = lda.fit_transform(X_bow)

    themen_anzeigen(
        lda,
        bow_vectorizer,
        "LDA - BAG-OF-WORDS"
    )

    beispieldokumente_anzeigen(
        lda_dokument_themen,
        originaltexte,
        "LDA"
    )

    # NMF mit TF-IDF trainieren
    nmf = NMF(
        n_components=ANZAHL_THEMEN,
        init="nndsvda",
        random_state=RANDOM_STATE,
        max_iter=600
    )

    nmf_dokument_themen = nmf.fit_transform(
        X_tfidf
    )

    themen_anzeigen(
        nmf,
        tfidf_vectorizer,
        "NMF - TF-IDF"
    )

    beispieldokumente_anzeigen(
        nmf_dokument_themen,
        originaltexte,
        "NMF"
    )


if __name__ == "__main__":
    main()
