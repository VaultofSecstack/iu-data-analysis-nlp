
"""Experimentelle Preprocessing-Variante C.

Erweitert Variante A um einen domänenspezifischen Wortfilter.
Die bisherige Vorverarbeitung bleibt unveraendert.
"""

from preprocessing import preprocess


# Allgemeine Begriffe, deren Einfluss auf die
# Themenmodellierung experimentell untersucht wird.
ZUSAETZLICHE_STOPWOERTER = {
    "have",
    "student",
    "university",
    "feel",
    "like",
    "wish",
}


def preprocess_variante_c(doc):
    """Variante A plus Entfernung ausgewaehlter Kontextbegriffe."""

    basistext = preprocess(doc)

    woerter = [
        wort
        for wort in basistext.split()
        if wort not in ZUSAETZLICHE_STOPWOERTER
    ]

    return " ".join(woerter)
