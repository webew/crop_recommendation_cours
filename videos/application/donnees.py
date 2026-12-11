"""Les températures de la séquence « rapport de dérive » : celles du jeu d'entraînement (la référence de uv run drift) et celles
des 200 demandes du scénario region-chaude (uv run simulate, même graine), calculées avec le code du projet.
Écrit captures/temperatures.json. Depuis la racine du dépôt :

    uv run python videos/application/donnees.py
"""
import json
from pathlib import Path

from crop_recommendation_tp.config import load_config
from crop_recommendation_tp.data import load_dataset, split_dataset
from crop_recommendation_tp.drift import load_reference
from crop_recommendation_tp.simulate import build_requests

config = load_config()
reference = load_reference(config)["temperature"]
_, X_test, _, _ = split_dataset(load_dataset(config), config)
demandes = build_requests(X_test, "region-chaude", 200, 42)["temperature"]
sortie = Path(__file__).parent / "captures" / "temperatures.json"
sortie.write_text(json.dumps({"reference": reference.round(2).tolist(), "demandes": demandes.round(2).tolist()}), encoding="utf-8")
print(len(reference), "températures de référence,", len(demandes), "demandes ;",
      f"moyennes {reference.mean():.1f} et {demandes.mean():.1f} °C")
