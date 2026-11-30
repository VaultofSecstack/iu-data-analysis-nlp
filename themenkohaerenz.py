
"""Reproduzierbare Kohärenzanalyse für das IU-Data-Analysis-Projekt.

Vergleich von:
- Variante A: selektiver Stopword-Filter
- Variante B: ohne Stopword-Filter
- Variante C: erweiterter Stopword-Filter

Verfahren:
- LDA mit Bag-of-Words
- NMF mit TF-IDF

Evaluation:
- Gensim c_v-Themenkohärenz
- 36 Modellkonfigurationen
- Vergleich mit bereits gespeicherten Ergebnissen
"""

from pathlib import Path

import pandas as pd
import spacy

from gensim.corpora import Dictionary
from gensim.models import CoherenceModel

from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.feature_extraction.text import (
    CountVectorizer,
    TfidfVectorizer,
)

from preprocessing import DATENSATZ, preprocess
from vergleich_preprocessing import preprocess_ohne_stopwoerter
from preprocessing_variante_c import preprocess_variante_c


# Allgemeine Konfiguration
RANDOM_STATE = 42
ANZAHL_TOP_WOERTER = 10

THEMENANZAHLEN_AB = list(range(3, 11))
THEMENANZAHLEN_C = [6, 7]

PROJEKTORDNER = Path(__file__).resolve().parent
ERGEBNISORDNER = PROJEKTORDNER / "ergebnisse"

AUSGABEDATEI = (
    ERGEBNISORDNER / "themenkohaerenz_gesamt.csv"
)

ALTE_ERGEBNISDATEIEN = [
    "themenkohaerenz_3-5-7-9.csv",
    "themenkohaerenz_4-6-8-10.csv",
    "themenkohaerenz_C_6-7.csv",
]


def themen_extrahieren(modell, vectorizer):
    """Die zehn wichtigsten Woerter jedes Themas ermitteln."""

    vokabular = vectorizer.get_feature_names_out()
    themen = []

    for gewichte in modell.components_:
        indizes = gewichte.argsort()[
            -ANZAHL_TOP_WOERTER:
        ][::-1]

        themen.append([
            vokabular[index]
            for index in indizes
        ])

    return themen


def kohaerenz_berechnen(
    modell,
    vectorizer,
    tokenlisten,
    dictionary
):
    """Die c_v-Kohaerenz des trainierten Modells berechnen."""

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


def variante_auswerten(name, texte, themenanzahlen):
    """LDA und NMF fuer eine Preprocessing-Variante auswerten."""

    print(f"\n{name}")
    print("=" * 65, flush=True)

    tokenlisten = [
        text.split()
        for text in texte
    ]

    dictionary = Dictionary(tokenlisten)

    einstellungen = {
        "tokenizer": str.split,
        "token_pattern": None,
        "lowercase": False,
        "min_df": 3,
        "max_df": 0.85,
    }

    # Bag-of-Words fuer LDA
    bow_vectorizer = CountVectorizer(
        **einstellungen
    )
    X_bow = bow_vectorizer.fit_transform(texte)

    # TF-IDF fuer NMF
    tfidf_vectorizer = TfidfVectorizer(
        **einstellungen
    )
    X_tfidf = tfidf_vectorizer.fit_transform(texte)

    print(f"BoW-Matrix: {X_bow.shape}")
    print(f"TF-IDF-Matrix: {X_tfidf.shape}")

    ergebnisse = []

    for k in themenanzahlen:
        print(f"\nTeste {k} Themen ...", flush=True)

        # LDA mit Bag-of-Words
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
            f"LDA | {k} Themen | c_v = {lda_score:.4f}",
            flush=True
        )

        ergebnisse.append({
            "Variante": name,
            "Modell": "LDA",
            "Themenanzahl": k,
            "Kohaerenz_c_v": lda_score,
        })

        # NMF mit TF-IDF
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
            f"NMF | {k} Themen | c_v = {nmf_score:.4f}",
            flush=True
        )

        ergebnisse.append({
            "Variante": name,
            "Modell": "NMF",
            "Themenanzahl": k,
            "Kohaerenz_c_v": nmf_score,
        })

    return ergebnisse


def gespeicherte_ergebnisse_pruefen(neue_ergebnisse):
    """Neue Werte mit vorhandenen CSV-Ergebnissen vergleichen."""

    daten = []

    for dateiname in ALTE_ERGEBNISDATEIEN:
        dateipfad = ERGEBNISORDNER / dateiname

        if dateipfad.is_file():
            daten.append(
                pd.read_csv(dateipfad)
            )
        else:
            print(
                f"Hinweis: Vergleichsdatei fehlt: {dateiname}"
            )

    if not daten:
        print("\nKeine bisherigen Ergebnisse zum Vergleich.")
        return

    alte_ergebnisse = pd.concat(
        daten,
        ignore_index=True
    )

    vergleich = alte_ergebnisse.merge(
        neue_ergebnisse,
        on=["Variante", "Modell", "Themenanzahl"],
        how="left",
        suffixes=("_alt", "_neu"),
        validate="one_to_one"
    )

    fehlende_werte = int(
        vergleich["Kohaerenz_c_v_neu"].isna().sum()
    )

    abweichungen = (
        vergleich["Kohaerenz_c_v_alt"]
        - vergleich["Kohaerenz_c_v_neu"]
    ).abs()

    print("\nREPRODUZIERBARKEITSPRUEFUNG")
    print("=" * 65)

    print(
        f"Bisherige Vergleichswerte: {len(alte_ergebnisse)}"
    )

    print(
        f"Nicht erneut zugeordnete Werte: {fehlende_werte}"
    )

    if fehlende_werte == 0:
        maximale_abweichung = abweichungen.max()

        print(
            f"Maximale numerische Abweichung: "
            f"{maximale_abweichung:.8f}"
        )

        if maximale_abweichung < 0.000001:
            print(
                "Ergebnis: Bisherige Werte erfolgreich "
                "reproduziert."
            )
        else:
            print(
                "Hinweis: Numerische Abweichungen vorhanden."
            )


def main():
    # 1. Daten laden
    if not DATENSATZ.is_file():
        raise FileNotFoundError(
            f"Datensatz nicht gefunden: {DATENSATZ}"
        )

    df = pd.read_csv(DATENSATZ)

    if "Reports" not in df.columns:
        raise ValueError(
            "Die Spalte 'Reports' fehlt."
        )

    print(f"Urspruengliche Beschwerden: {len(df)}")

    # 2. Duplikate bereinigen
    df["reports_normalized"] = (
        df["Reports"].str.strip().str.lower()
    )

    df = df.drop_duplicates(
        subset="reports_normalized"
    ).copy()

    print(f"Eindeutige Beschwerden: {len(df)}")

    # 3. Alle drei Varianten erstellen
    nlp = spacy.load("en_core_web_sm")

    docs = list(
        nlp.pipe(
            df["Reports"].tolist(),
            batch_size=100
        )
    )

    varianten = [
        (
            "A - MIT STOPWORD-FILTER",
            [preprocess(doc) for doc in docs],
            THEMENANZAHLEN_AB,
        ),
        (
            "B - OHNE STOPWORD-FILTER",
            [preprocess_ohne_stopwoerter(doc) for doc in docs],
            THEMENANZAHLEN_AB,
        ),
        (
            "C - ERWEITERTER STOPWORD-FILTER",
            [preprocess_variante_c(doc) for doc in docs],
            THEMENANZAHLEN_C,
        ),
    ]

    alle_ergebnisse = []

    # 4. Varianten systematisch auswerten
    for name, texte, themenanzahlen in varianten:
        leere_texte = sum(
            not text.strip()
            for text in texte
        )

        print(f"\nLeere Texte ({name}): {leere_texte}")

        if leere_texte > 0:
            raise ValueError(
                f"Leere Texte in Variante {name} gefunden."
            )

        ergebnisse = variante_auswerten(
            name,
            texte,
            themenanzahlen
        )

        alle_ergebnisse.extend(ergebnisse)

    # 5. Ergebnisse zusammenfassen
    ergebnis_df = pd.DataFrame(
        alle_ergebnisse
    )

    print("\nGESAMTERGEBNIS")
    print("=" * 65)
    print(ergebnis_df.to_string(index=False))

    print(
        f"\nAnzahl Modellkonfigurationen: {len(ergebnis_df)}"
    )

    if len(ergebnis_df) != 36:
        raise ValueError(
            "Es wurden nicht alle 36 Modelle ausgewertet."
        )

    # 6. Reproduzierbarkeit kontrollieren
    gespeicherte_ergebnisse_pruefen(
        ergebnis_df
    )

    # 7. Ergebnisse speichern
    ERGEBNISORDNER.mkdir(
        parents=True,
        exist_ok=True
    )

    ergebnis_df.to_csv(
        AUSGABEDATEI,
        index=False
    )

    print(
        f"\nGesamtergebnisse gespeichert: {AUSGABEDATEI}"
    )


if __name__ == "__main__":
    main()
