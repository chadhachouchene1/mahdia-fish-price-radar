"""
Étape 2 – Enrichissement du dataset journalier
Ajoute à chaque jour : météo de Mahdia (Open-Meteo), calendrier, Ramadan,
et les valeurs de la veille (lag features).

Usage :  python src/enrich.py
Entrée : data/raw/fish_daily_2013_2015.csv
Sortie : data/processed/fish_dataset.csv
"""
import os
import pandas as pd
import requests

RAW = "data/raw/fish_daily_2013_2015.csv"
WEATHER_CACHE = "data/raw/weather_mahdia.csv"
OUT = "data/processed/fish_dataset.csv"

MAHDIA = dict(latitude=35.50, longitude=11.06)

# Ramadan (dates approximatives en Tunisie)
RAMADAN = [("2013-07-10", "2013-08-08"), ("2014-06-29", "2014-07-27")]


def get_weather(start, end):
    """Télécharge la météo journalière de Mahdia (une seule fois, puis cache)."""
    if os.path.exists(WEATHER_CACHE):
        return pd.read_csv(WEATHER_CACHE, parse_dates=["date"])
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = dict(**MAHDIA, start_date=start, end_date=end, timezone="Africa/Tunis",
                  daily="wind_speed_10m_max,wind_gusts_10m_max,wind_direction_10m_dominant,"
                        "precipitation_sum,temperature_2m_mean")
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    d = r.json()["daily"]
    w = pd.DataFrame(d).rename(columns={
        "time": "date",
        "wind_speed_10m_max": "vent_max_kmh",
        "wind_gusts_10m_max": "rafales_max_kmh",
        "wind_direction_10m_dominant": "vent_direction",
        "precipitation_sum": "pluie_mm",
        "temperature_2m_mean": "temperature_c",
    })
    w["date"] = pd.to_datetime(w["date"])
    w.to_csv(WEATHER_CACHE, index=False)
    print(f"Météo téléchargée : {len(w)} jours -> {WEATHER_CACHE}")
    return w


def main():
    df = pd.read_csv(RAW, parse_dates=["date"])
    df = df.dropna(subset=["prix_millimes_kg"]).sort_values(["espece", "date"])

    # --- Météo (jour J et veille : les bateaux sortent la nuit d'avant) ---
    start = (df.date.min() - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    end = df.date.max().strftime("%Y-%m-%d")
    w = get_weather(start, end).sort_values("date")
    for col in ["vent_max_kmh", "rafales_max_kmh", "pluie_mm"]:
        w[col + "_veille"] = w[col].shift(1)
    w["vent_moy_3j"] = w["vent_max_kmh"].rolling(3).mean()
    df = df.merge(w, on="date", how="left")

    # --- Calendrier ---
    df["jour_semaine"] = df.date.dt.dayofweek          # 0 = lundi
    df["weekend"] = df.jour_semaine.isin([5, 6]).astype(int)
    df["saison"] = df.mois.map({12: "hiver", 1: "hiver", 2: "hiver",
                                3: "printemps", 4: "printemps", 5: "printemps",
                                6: "ete", 7: "ete", 8: "ete",
                                9: "automne", 10: "automne", 11: "automne"})
    df["ramadan"] = 0
    for a, b in RAMADAN:
        df.loc[df.date.between(a, b), "ramadan"] = 1

    # --- Valeurs de la veille pour chaque espèce (lag features) ---
    g = df.groupby("espece")
    df["prix_veille"] = g["prix_millimes_kg"].shift(1)
    df["quantite_veille"] = g["quantite_tonnes"].shift(1)
    # Pas de "veille" si le jour précédent connu est à plus de 4 jours (trou entre les mois)
    ecart = (df.date - g["date"].shift(1)).dt.days
    df.loc[ecart > 4, ["prix_veille", "quantite_veille"]] = None

    # --- Cible pour la classification : le prix monte-t-il par rapport à la veille ? ---
    df["variation_pct"] = (df.prix_millimes_kg / df.prix_veille - 1) * 100
    df["tendance"] = pd.cut(df.variation_pct, [-1e9, -5, 5, 1e9],
                            labels=["baisse", "stable", "hausse"])

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"✅ {len(df)} lignes, {df.shape[1]} colonnes -> {OUT}")
    print(df.isna().sum()[df.isna().sum() > 0])


if __name__ == "__main__":
    main()
