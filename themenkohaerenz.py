
"""Systematischer Vergleich der Themenkohaerenz.

IU Data Analysis - Preprocessing-Variante C

Untersucht werden:
- Preprocessing C: Erweiterter Stopword-Filter
- LDA mit Bag-of-Words
- NMF mit TF-IDF
- Themenanzahlen 6 und 7

Bewertung ueber die Gensim-Kohaerenzmetrik c_v.
Die Ergebnisse werden separat als CSV gespeichert.
"""

from pathlib import Path

import pandas as pd
import spacy

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel

from sklearn.decomposition import (
    LatentDirichletAllocation,
    NMF,
)

from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)

from preprocessing import DATENSATZ
from preprocessing_variante_c import preprocess_variante_c


# Konfiguration
THEMENANZAHLEN = [6, 7]
ANZAHL_TOP_WOERTER = 10
RANDOM_STATE = 42

PROJEKTORDNER = Path(__file__).resolve().parent
ERGEBNISORDNER = PROJEKTORDNER / "ergebnisse"

AUSGABEDATEI = (
    ERGEBNISORDNER
    / "themenkohaerenz_C_6-7.csv"
)


def themen_extrahieren(modell, vectorizer):
    """Die wichtigsten Woerter jedes Themas ermitteln."""

    vokabular = vectorizer.get_feature_names_out()
    themen = []

    for gewichte in modell.components_:
        indizes = gewichte.argsort()[
            -ANZAHL_TOP_WOERTER:
        ][::-1]

        themenwoerter = [
            vokabular[index]
            for index in indizes
        ]

        themen.append(themenwoerter)

    return themen


def kohaerenz_berechnen(
    modell,
    vectorizer,
    tokenlisten,
    dictionary
):
    """c_v-Kohaerenz der extrahierten Themen berechnen."""

    themen = themen_extrahieren(
        modell,
        vectorizer
    )

    coherence_model = CoherenceModel(
        topics=themen,
        texts=tokenlisten,
        dictionary=dictionary,
        coherence="c_v",
        processes=1
    )

    return coherence_model.get_coherence()


def variante_auswerten(name, texte):
    """LDA und NMF fuer die gewaehlten Themenanzahlen testen."""

    print(f"\n{name}")
    print("=" * 60)

    # Tokenlisten fuer die Kohärenzberechnung erstellen.
    tokenlisten = [
        text.split()
        for text in texte
    ]

    dictionary = Dictionary(tokenlisten)

    # Identische Vektorisierungseinstellungen wie bisher.
    einstellungen = {
        "tokenizer": str.split,
        "token_pattern": None,
        "lowercase": False,
        "min_df": 3,
        "max_df": 0.85,
    }

    # Bag-of-Words fuer LDA erstellen.
    bow_vectorizer = CountVectorizer(
        **einstellungen
    )

    X_bow = bow_vectorizer.fit_transform(texte)

    # TF-IDF fuer NMF erstellen.
    tfidf_vectorizer = TfidfVectorizer(
        **einstellungen
    )

    X_tfidf = tfidf_vectorizer.fit_transform(texte)

    print(f"\nBoW-Matrix: {X_bow.shape}")
    print(f"TF-IDF-Matrix: {X_tfidf.shape}")

    ergebnisse = []

    for k in THEMENANZAHLEN:
        print(f"\nTeste {k} Themen ...", flush=True)

        # -------------------------------------
        # LDA mit Bag-of-Words
        # -------------------------------------

        lda = LatentDirichletAllocation(
            n_components=k,
            random_state=RANDOM_STATE,
            learning_method="batch",
            max_iter=30
        )

        lda.fit(X_bow)

        lda_score = kohaerenz_berechnen(
            lda,
            bow_vectorizer,
            tokenlisten,
            dictionary
        )

        print(
            f"LDA | {k} Themen | "
            f"c_v = {lda_score:.4f}",
            flush=True
        )

        ergebnisse.append({
            "Variante": name,
            "Modell": "LDA",
            "Themenanzahl": k,
            "Kohaerenz_c_v": lda_score,
        })

        # -------------------------------------
        # NMF mit TF-IDF
        # -------------------------------------

        nmf = NMF(
            n_components=k,
            init="nndsvda",
            random_state=RANDOM_STATE,
            max_iter=600
        )

        nmf.fit(X_tfidf)

        nmf_score = kohaerenz_berechnen(
            nmf,
            tfidf_vectorizer,
            tokenlisten,
            dictionary
        )

        print(
            f"NMF | {k} Themen | "
            f"c_v = {nmf_score:.4f}",
            flush=True
        )

        ergebnisse.append({
            "Variante": name,
            "Modell": "NMF",
            "Themenanzahl": k,
            "Kohaerenz_c_v": nmf_score,
        })

    return ergebnisse


def main():
    # -------------------------------------
    # 1. Datensatz laden
    # -------------------------------------

    if not DATENSATZ.is_file():
        raise FileNotFoundError(
            f"Datensatz nicht gefunden: {DATENSATZ}"
        )

    df = pd.read_csv(DATENSATZ)

    if "Reports" not in df.columns:
        raise ValueError(
            "Die erforderliche Spalte 'Reports' fehlt."
        )

    print(f"Urspruengliche Beschwerden: {len(df)}")

    # -------------------------------------
    # 2. Duplikate bereinigen
    # -------------------------------------

    df["reports_normalized"] = (
        df["Reports"]
        .str.strip()
        .str.lower()
    )

    df = df.drop_duplicates(
        subset="reports_normalized"
    ).copy()

    print(
        f"Beschwerden nach Duplikatbereinigung: {len(df)}"
    )

    # -------------------------------------
    # 3. Preprocessing-Variante C
    # -------------------------------------

    nlp = spacy.load("en_core_web_sm")

    docs = nlp.pipe(
        df["Reports"].tolist(),
        batch_size=100
    )

    variante_c = [
        preprocess_variante_c(doc)
        for doc in docs
    ]

    leere_texte = sum(
        not text.strip()
        for text in variante_c
    )

    print(
        f"Leere Texte nach Preprocessing C: {leere_texte}"
    )

    if leere_texte > 0:
        raise ValueError(
            "Preprocessing C hat leere Texte erzeugt. "
            "Bitte die Vorverarbeitung ueberpruefen."
        )

    # -------------------------------------
    # 4. Modelle trainieren und bewerten
    # -------------------------------------

    alle_ergebnisse = variante_auswerten(
        "C - ERWEITERTER STOPWORD-FILTER",
        variante_c
    )

    # -------------------------------------
    # 5. Ergebnisse zusammenfassen
    # -------------------------------------

    ergebnis_df = pd.DataFrame(
        alle_ergebnisse
    )

    print("\nGESAMTERGEBNIS")
    print("=" * 60)

    print(
        ergebnis_df.to_string(
            index=False
        )
    )

    # -------------------------------------
    # 6. Ergebnisse als CSV speichern
    # -------------------------------------

    ERGEBNISORDNER.mkdir(
        parents=True,
        exist_ok=True
    )

    ergebnis_df.to_csv(
        AUSGABEDATEI,
        index=False
    )

    print(
        f"\nErgebnisse gespeichert: {AUSGABEDATEI}"
    )


if __name__ == "__main__":
    main()
