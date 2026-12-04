"""
Export pour le site web (GitHub Pages)
- entraîne le meilleur modèle (régression logistique « pénurie ») sur tout le dataset
- exporte ses coefficients en JSON pour faire la prédiction dans le navigateur
- exporte les résultats (graphiques, clusters K-Means, règles Apriori)

Usage : python src/export_web.py      (après python src/enrich.py)
Sortie : docs/model.json, docs/data.json
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

SRC = "data/processed/fish_dataset.csv"
OUT = "docs"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(SRC, parse_dates=["date"])
df["prix_dt"] = df.prix_millimes_kg / 1000
ESPECES = sorted(df.espece.unique())

# ---------------------------------------------------------------- 1. Modèle
BASE = ["mois", "jour_semaine", "weekend", "ramadan",
        "vent_max_kmh_veille", "rafales_max_kmh_veille", "pluie_mm_veille", "vent_moy_3j",
        "vent_max_kmh", "pluie_mm", "temperature_c", "prix_veille", "quantite_veille"]
d = df.dropna(subset=BASE).copy()
seuil = df.groupby("espece").quantite_tonnes.quantile(1 / 3)
d["penurie"] = (d.quantite_tonnes <= d.espece.map(seuil)).astype(int)
for e in ESPECES:
    d["esp_" + e] = (d.espece == e).astype(int)
FEATURES = BASE + ["esp_" + e for e in ESPECES]

scaler = StandardScaler().fit(d[FEATURES])
clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(d[FEATURES]), d.penurie)

model = {
    "features": FEATURES,
    "mean": scaler.mean_.round(6).tolist(),
    "scale": scaler.scale_.round(6).tolist(),
    "coef": clf.coef_[0].round(6).tolist(),
    "intercept": round(float(clf.intercept_[0]), 6),
    "seuil_penurie_tonnes": seuil.round(2).to_dict(),
    # Prix observés (DT/kg) les jours de pénurie et les jours normaux, par espèce
    "prix": {e: {etat: {"med": round(float(g.loc[m, "prix_dt"].median()), 2),
                        "p25": round(float(g.loc[m, "prix_dt"].quantile(.25)), 2),
                        "p75": round(float(g.loc[m, "prix_dt"].quantile(.75)), 2),
                        "n": int(m.sum())}
                 for etat, m in [("penurie", g.quantite_tonnes <= seuil[e]),
                                 ("normal", ~(g.quantite_tonnes <= seuil[e]))]}
             for e, g in df.groupby("espece")},
    "defaults": {e: {"quantite": round(float(g.quantite_tonnes.median()), 1),
                     "prix": round(float(g.prix_dt.median()), 2)}
                 for e, g in df.groupby("espece")},
}
json.dump(model, open(f"{OUT}/model.json", "w"), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- 2. Graphiques
data = {"n_lignes": int(len(df)), "periode": [str(df.date.min().date()), str(df.date.max().date())],
        "especes": ESPECES}

data["prix_mois"] = {e: g.groupby("mois").prix_dt.mean().round(2).to_dict()
                     for e, g in df.groupby("espece")}

df["classe_vent"] = pd.cut(df.vent_max_kmh_veille, [0, 20, 35, 200], labels=["calme", "modere", "fort"])
data["vent"] = {e: {"quantite": g.groupby("classe_vent", observed=False).quantite_tonnes.median().round(2).to_dict(),
                    "prix": g.groupby("classe_vent", observed=False).prix_dt.median().round(2).to_dict()}
                for e, g in df.groupby("espece")}

data["correlation"] = {e: round(float(g.quantite_tonnes.corr(g.prix_dt)), 2) for e, g in df.groupby("espece")}
data["ramadan"] = {e: g.groupby("ramadan").prix_dt.mean().round(2).to_dict() for e, g in df.groupby("espece")}

# ---------------------------------------------------------------- 3. K-Means (k = 3)
k = df.dropna(subset=["vent_max_kmh_veille"]).copy()
for c in ["prix_dt", "quantite_tonnes"]:
    k[c + "_z"] = k.groupby("espece")[c].transform(lambda s: (s - s.mean()) / s.std())
kf = ["prix_dt_z", "quantite_tonnes_z", "vent_max_kmh_veille", "rafales_max_kmh_veille", "pluie_mm_veille"]
k["cluster"] = KMeans(3, n_init=20, random_state=42).fit_predict(StandardScaler().fit_transform(k[kf]))
prof = k.groupby("cluster").agg(nb=("cluster", "size"), prix_z=("prix_dt_z", "mean"),
                                quantite_z=("quantite_tonnes_z", "mean"),
                                vent=("vent_max_kmh_veille", "mean"),
                                rafales=("rafales_max_kmh_veille", "mean"),
                                pluie=("pluie_mm_veille", "mean")).round(2).reset_index()
data["clusters"] = prof.to_dict(orient="records")

# ---------------------------------------------------------------- 4. Apriori
a = df.dropna(subset=["vent_max_kmh_veille", "tendance"]).copy()
T = pd.DataFrame({
    "espece": a.espece,
    "vent_veille": pd.cut(a.vent_max_kmh_veille, [0, 20, 35, 200], labels=["calme", "modere", "fort"]),
    "pluie_veille": np.where(a.pluie_mm_veille > 1, "oui", "non"),
    "saison": a.saison, "ramadan": np.where(a.ramadan == 1, "oui", "non"),
})
for c, nom in [("quantite_tonnes", "quantite"), ("prix_dt", "prix")]:
    T[nom] = a.groupby("espece")[c].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["faible", "moyen", "eleve"]))
tx = [[f"{c}={v}" for c, v in r.items()] for _, r in T.dropna().astype(str).iterrows()]
te = TransactionEncoder()
oh = pd.DataFrame(te.fit(tx).transform(tx), columns=te.columns_)
rules = association_rules(apriori(oh, min_support=0.01, use_colnames=True, max_len=3),
                          metric="confidence", min_threshold=0.4)
rules["SI"] = rules.antecedents.apply(lambda s: sorted(s))
rules["ALORS"] = rules.consequents.apply(lambda s: sorted(s))
cause = ~rules.SI.apply(lambda s: any(x.startswith(("prix=", "quantite=")) for x in s))
cible = rules.ALORS.apply(lambda s: len(s) == 1 and s[0] in ("prix=eleve", "quantite=faible"))
top = rules[cause & cible & (rules.lift > 1.3)].sort_values("lift", ascending=False).head(8)
data["regles"] = [{"si": r.SI, "alors": r.ALORS, "support": round(r.support, 3),
                   "confiance": round(r.confidence, 2), "lift": round(r.lift, 2)} for r in top.itertuples()]

json.dump(data, open(f"{OUT}/data.json", "w"), ensure_ascii=False, indent=1, default=str)
print(f"✅ {OUT}/model.json et {OUT}/data.json créés ({len(data['regles'])} règles, {len(FEATURES)} variables)")
