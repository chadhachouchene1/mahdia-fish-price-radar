# 🐟 Mahdia Fish-Price Radar

> **Le vent à Mahdia peut-il prédire le prix du poisson au marché de gros de Tunis ?**

Mini-projet Data Mining · 3 DNI · 2026

🌐 **Site web du projet (avec prédicteur interactif) : https://chadhachouchene1.github.io/mahdia-fish-price-radar/**

---

## 📌 Description

Mahdia fournit environ 12 % de la production halieutique tunisienne. Quand le vent souffle, les bateaux restent au port.
Ce projet mesure cet effet sur le marché à partir de **données réelles** : les prix et quantités journaliers du marché de gros de **Bir El Kassaa** (ONAGRI), croisés avec la **météo historique du port de Mahdia**.
Ce que fait le site aujourd'hui

Il répond à la question : « Demain, y aura-t-il peu de poisson au marché de gros de Bir El Kassaa ? » Et donc, indirectement : le prix risque-t-il d'être élevé ?

Le conseil affiché (« bon moment pour acheter » ou « mieux vaut attendre ») s'adresse donc à quelqu'un qui ACHÈTE au marché de gros.

Qui peut l'utiliser ?
Utilisateur	Sa décision	Comment le site l'aide
🧑‍🍳 Poissonnier / revendeur (utilisateur principal)	Acheter aujourd'hui ou attendre ? Combien stocker ?	Si une pénurie est annoncée demain → acheter plus aujourd'hui, tant que le prix est encore normal
🍽️ Restaurant / hôtel	Planifier le menu de la semaine	Si une tempête arrive → choisir une autre espèce ou acheter à l'avance
⛵ Pêcheur / grossiste	Quand vendre ?	Jour de pénurie → prix plus élevé → bon moment pour vendre son stock
🏛️ ONAGRI / autorités	Surveiller le marché	Anticiper les flambées de prix (Ramadan + vent fort)
Nous appliquons

**trois familles d'algorithmes de Data Mining** :

| Algorithme | Type | Question |
|---|---|---|
| **K-Means** | Clustering | Existe-t-il des « profils » de jours de marché ? |
| **Apriori** | Règles d'association | Quelles conditions mènent à une pénurie ou à un prix élevé ? |
| **Random Forest / Régression logistique** | Classification & régression | Peut-on prédire un jour de pénurie ? |

## 📊 Données

| Source | Contenu |
|---|---|
| **ONAGRI** – *Mercuriales Bir El Kassaa* (onagri.nat.tn) | Prix (millimes/kg) et quantités (tonnes) **journaliers** de la sardine, du chourou et de la triglia blanche · 2013 → début 2015 · **836 observations** |
| **ONAGRI** – bulletins mensuels 2025-2026 | Prix et quantités mensuels de 12 espèces (contexte) |
| **Open-Meteo Historical API** | Météo journalière de Mahdia (35,50 N · 11,06 E) : vent, rafales, pluie, température |

Les bulletins ONAGRI étant publiés en HTML/PDF, nous avons écrit un **extracteur** (`src/extract_onagri_daily.py`) qui transforme les tableaux en CSV.

**Variables construites (24 colonnes)** : météo du jour et **de la veille** (les bateaux sortent la nuit précédente), vent moyen sur 3 jours, jour de la semaine, week-end, saison, Ramadan, prix et quantité de la veille, tendance du prix (hausse / stable / baisse).

## 🔍 Principaux résultats

### 1. Analyse exploratoire
- Corrélation **négative** entre quantité et prix pour les 3 espèces (triglia : −0,49).
- Quand le vent de la veille dépasse 35 km/h, l'arrivage de sardine et de chourou **s'effondre** (médiane < 1 t contre 3–4 t).

### 2. K-Means (k = 3, silhouette ≈ 0,28)
| Profil | Part | Caractéristiques |
|---|---|---|
| 🌤️ Jour calme / abondance | 66 % | rafales modérées, quantité ↑, prix ↓ |
| 🌬️ Jour venteux / pénurie | 33 % | rafales ≈ 49 km/h la veille, quantité ↓, prix ↑ |
| 🌧️ Jour de forte pluie | 1 % | pluie ≈ 34 mm, événement rare |

### 3. Apriori
| Règle | Confiance | Lift |
|---|---|---|
| `{triglia blanche, Ramadan} → prix élevé` | 0,93 | **2,80** |
| `{hiver, vent fort la veille} → quantité faible` | 0,83 | **2,52** |
| `{vent fort la veille} → quantité faible` | 0,75 | **2,26** |
| `{triglia blanche, été} → quantité faible` | 0,56 | ≈ 2,0 |

Les jours de vent fort étant rares (≈ 2 %), le seuil de support a été abaissé à 1 % pour les étudier.

### 4. Prédiction d'un jour de pénurie
Découpage **temporel** (test : nov. 2014 → janv. 2015).

| Modèle | Accuracy | F1 | AUC |
|---|---|---|---|
| Baseline (pénurie si pénurie la veille) | 0,694 | 0,564 | 0,663 |
| **Régression logistique** ✅ | **0,713** | **0,622** | **0,771** |
| Random Forest (optimisé par GridSearch) | 0,669 | 0,536 | 0,710 |

**Apport de la météo** (validation croisée temporelle, 5 périodes) :

| Modèle | AUC avec météo | AUC sans météo |
|---|---|---|
| Régression logistique | **0,697** | 0,633 |
| Random Forest | **0,685** | 0,654 |

➡️ La chaîne **vent → pénurie → hausse du prix** apparaît dans l'EDA, K-Means et Apriori. La météo améliore la prédiction de façon **réelle mais modérée**. Avec environ 650 jours d'entraînement, le modèle simple (régression logistique) généralise mieux que le Random Forest.

## ⚙️ Installation et utilisation

### Option 1 – Google Colab (recommandé)
Ouvrir un notebook depuis GitHub dans Colab et cliquer sur **Exécution → Tout exécuter**. La première cellule clone le dépôt, télécharge la météo et crée le dataset.

### Option 2 – En local
```bash
git clone https://github.com/chadhachouchene1/mahdia-fish-price-radar.git
cd mahdia-fish-price-radar
pip install -r requirements.txt

python src/enrich.py        # télécharge la météo + crée data/processed/fish_dataset.csv
jupyter notebook            # puis ouvrir les notebooks dans l'ordre 01 → 04
python src/export_web.py    # (re)génère docs/model.json et docs/data.json pour le site
```

**Dépendances** : Python 3.10+, pandas, numpy, scikit-learn, mlxtend, matplotlib, seaborn, requests.

## 📁 Structure du dépôt
```
mahdia-fish-price-radar/
├── data/
│   ├── raw/                    # données extraites des bulletins ONAGRI
│   └── processed/              # dataset enrichi (généré par enrich.py)
├── notebooks/
│   ├── 01_eda.ipynb            # analyse exploratoire
│   ├── 02_kmeans.ipynb         # clustering K-Means
│   ├── 03_apriori.ipynb        # règles d'association
│   └── 04_prediction.ipynb     # Random Forest, régression logistique, validation
├── src/
│   ├── extract_onagri_daily.py # extraction des tableaux ONAGRI
│   ├── enrich.py               # météo + calendrier + variables de la veille
│   └── export_web.py           # export du modèle et des résultats pour le site
├── docs/                       # site web (GitHub Pages)
│   ├── index.html
│   ├── model.json
│   └── data.json
└── requirements.txt
```

## 🌐 Site web
Le site présente les découvertes et propose un **prédicteur interactif** : on saisit la météo prévue à Mahdia et la situation de la veille, et le site affiche le **risque de pénurie** avec un conseil d'achat. La régression logistique est exportée en JSON et la prédiction est calculée **dans le navigateur** (pas de serveur).

## ⚠️ Limites
- Données journalières disponibles pour 2013 → début 2015 seulement, et pas pour février → mai.
- Jours de vent fort rares (≈ 2 %) : les règles qui les concernent reposent sur environ 18 observations.
- Facteurs non observés : arrivages d'autres ports, importations, demande.
- Prix du marché de gros de Tunis, et non de la criée de Mahdia.
- **Multicolinéarité** des variables de vent (vent, rafales, vent moyen sur 3 jours) : leurs coefficients séparés ne sont pas interprétables un par un. Dans le site, les rafales sont donc liées au vent (≈ 2 ×, rapport observé dans les données) pour que les scénarios restent réalistes.

## 👥 Équipe
- Nom Prénom 1
- Nom Prénom 2
- Nom Prénom 3

Classe : 3 DNI

## 📚 Sources
- ONAGRI – Observatoire National de l'Agriculture : https://www.onagri.nat.tn
- Open-Meteo Historical Weather API : https://open-meteo.com
