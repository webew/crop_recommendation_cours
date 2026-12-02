"""Les valeurs de la vidéo d'introduction, calculées sur les données du cours (donnees.json) : de vraies parcelles de riz et de maïs,
les températures de l'entraînement et celles d'une région plus chaude de 10 °C, et les réponses du vrai modèle.

Dans une copie fraîche du dépôt, à l'étape 0 (mêmes découpage et réglages que le notebook) :

    python3 donnees.py
"""
import os
import subprocess
import tempfile
from pathlib import Path

ICI = Path(__file__).parent
CALCUL = '''
import json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
df = pd.read_csv("data/raw/crop_recommendation.csv")
X, y = df.drop(columns="label"), df["label"]
Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
m = RandomForestClassifier(n_estimators=200, random_state=42).fit(Xa, ya)
# les demandes reçues : comme uv run simulate --scenario region-chaude (200 parcelles du jeu de test, 10 degrés de plus)
normal = Xt.sample(n=200, replace=True, random_state=42).reset_index(drop=True)
chaud = normal.assign(temperature=normal.temperature + 10)
riz = X.iloc[[0]].round(1)
pas = np.arange(8, 56, 2)
json.dump({
    "points": {c: df[df.label == c].sample(45, random_state=3)[["temperature", "rainfall"]].round(2).values.tolist() for c in ("rice", "maize")},
    "pluie": {c: [float(df[df.label == c].rainfall.min()), float(df[df.label == c].rainfall.max())] for c in ("rice", "maize")},
    "parcelle": riz.iloc[0].to_dict(), "temp_max": float(Xa.temperature.max()),
    "reponse": m.predict(riz)[0], "reponse_58": m.predict(riz.assign(temperature=58.0))[0],
    "accuracy": float(m.score(Xt, yt)), "memes_reponses": float((m.predict(normal) == m.predict(chaud)).mean()),
    "bornes": pas.tolist(), "entrainement": (np.histogram(Xa.temperature, pas)[0] / len(Xa)).tolist(),
    "recues": (np.histogram(chaud.temperature, pas)[0] / len(chaud)).tolist(),
}, open(sys.argv[1], "w"), indent=1)
'''

if __name__ == "__main__":
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--branch", "main", str(ICI.parent.parent), tmp + "/c"], check=True)
        subprocess.run(["git", "checkout", "-q", "-f", "etape-0"], cwd=tmp + "/c", check=True)
        subprocess.run(["uv", "run", "-q", "python", "-c", CALCUL, str(ICI / "donnees.json")], cwd=tmp + "/c", env=env, check=True)
