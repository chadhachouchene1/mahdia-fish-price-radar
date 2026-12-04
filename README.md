# 🐟 Mahdia Fish-Price Radar

> Peut-on prédire le prix du poisson au marché de gros de Tunis à partir de la météo à Mahdia ?

Mini-projet Data Mining – 3 DNI – 2026 *(README complet à venir)*

## Données
- **Prix et quantités** : bulletins « Mercuriale Bir El Kassaa » de l'ONAGRI (onagri.nat.tn)
  - `data/raw/fish_daily_2013_2015.csv` : 836 observations journalières (sardine, chourou, triglia blanche)
  - `data/raw/fish_prices.csv` : moyennes mensuelles 2025-2026 (12 espèces)
- **Météo** : Open-Meteo Historical API, port de Mahdia (35.50 N, 11.06 E)

## Installation
```bash
pip install -r requirements.txt
python src/enrich.py          # télécharge la météo et crée data/processed/fish_dataset.csv
jupyter notebook notebooks/01_eda.ipynb
```
