"""Adéquation du modèle (étape 17) : le champion trouve-t-il encore les bonnes cultures ?

On note le champion sur le fichier de données (l'année 2), dont chaque parcelle porte la
culture qui a réussi : exactitude globale, puis par culture. Un score global peut cacher
un problème local : une culture mal reconnue pèse peu dans la moyenne.
"""

import sys

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from crop_recommendation_tp.config import load_config
from crop_recommendation_tp.data import get_data_version, get_features, load_dataset
from crop_recommendation_tp.promote import get_champion
from crop_recommendation_tp.reference import get_data_md5
from crop_recommendation_tp.tracking import setup_mlflow


def score_by_crop(y_true: pd.Series, y_pred) -> tuple[float, pd.DataFrame]:
    """Exactitude globale, et par culture (part des parcelles bien trouvées, nombre de parcelles)."""
    correct = pd.Series(np.asarray(y_pred) == y_true.to_numpy(), index=y_true.index)
    by_crop = (
        correct.groupby(y_true)
        .agg(exactitude="mean", parcelles="size")
        .sort_values("exactitude")
    )
    return float(correct.mean()), by_crop


def is_adequate(accuracy: float, by_crop: pd.DataFrame, rules: dict) -> bool:
    """Vrai si l'exactitude globale et celle de chaque culture atteignent les seuils."""
    return (
        accuracy >= rules["min_accuracy"]
        and by_crop["exactitude"].min() >= rules["min_crop_accuracy"]
    )


def main() -> None:
    """Note le champion sur les nouvelles données ; code de sortie 1 s'il est inadapté."""
    config = load_config()
    rules = config["evaluation"]
    setup_mlflow(config)
    client = MlflowClient()

    champion = get_champion(client, config)
    if champion is None:
        print(
            "Aucun champion : rien à évaluer. Lancer uv run train, puis uv run promote."
        )
        return
    if get_data_version(config) == get_data_md5(client, champion.run_id):
        print(
            "Le fichier de données est celui qui a entraîné le champion : rien de nouveau.\n"
            "Simuler l'année suivante : uv run new-year --scenario <scénario>."
        )
        return

    df = load_dataset(config)
    model = mlflow.pyfunc.load_model(f"models:/{champion.name}/{champion.version}")
    y_pred = model.predict(df[get_features(config)].astype("float64"))
    accuracy, by_crop = score_by_crop(df[config["dataset"]["target"]], y_pred)
    test_accuracy = client.get_run(champion.run_id).data.metrics.get("accuracy")

    print(
        f"Champion (version {champion.version}) sur les {len(df)} nouvelles parcelles :"
    )
    reference = f" (sur son jeu de test : {test_accuracy:.1%})" if test_accuracy else ""
    print(f"  exactitude globale : {accuracy:.1%}{reference}")
    print("  cultures les moins bien trouvées :")
    for crop, exactitude, parcelles in by_crop.head(3).itertuples():
        print(f"    {crop:<12} {exactitude:.1%} ({parcelles} parcelles)")
    seuils = (
        f"seuils : {rules['min_accuracy']:.0%} au global, "
        f"{rules['min_crop_accuracy']:.0%} par culture"
    )
    if not is_adequate(accuracy, by_crop, rules):
        print(f"Modèle inadapté aux nouvelles données ({seuils}).")
        sys.exit(1)
    print(f"Modèle toujours adapté aux nouvelles données ({seuils}).")
