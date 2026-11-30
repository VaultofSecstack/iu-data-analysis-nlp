import pandas as pd

# Datensatz einlesen
df = pd.read_csv("data/Datasetprojpowerbi.csv")

# Anzahl der Zeilen und Spalten ausgeben
print("Datensatzgröße:", df.shape)

# Spaltennamen anzeigen
print("\nSpalten:")
print(df.columns.tolist())

# Fehlende Werte überprüfen
print("\nFehlende Werte:")
print(df.isnull().sum())

# Erste drei Beschwerdetexte vollständig anzeigen
print("\nBeispielbeschwerden:")
for nummer, text in enumerate(df["Reports"].head(3), start=1):
    print(f"{nummer}. {text}\n")

# Datensatz auf doppelte Beschwerdetexte prüfen
print("\nExakt doppelte Beschwerdetexte:")
print(df["Reports"].duplicated().sum())

# Texte vor dem Vergleich vereinheitlichen
bereinigte_texte = df["Reports"].str.strip().str.lower()

print("\nDuplikate nach einfacher Vereinheitlichung:")
print(bereinigte_texte.duplicated().sum())

# Alle mehrfach vorkommenden Beschwerdetexte anzeigen
print("\nMehrfach vorkommende Beschwerdetexte:")

duplikate = bereinigte_texte.duplicated(keep=False)

for index in df.index[duplikate]:
    print(f"\nDatensatz-Index: {index}")
    print(f"Genre: {df.at[index, 'Genre']}")
    print(f"Beschwerde: {df.at[index, 'Reports']}")