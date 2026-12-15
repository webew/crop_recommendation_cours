import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict

from crop_recommendation_tp.config import load_config
from crop_recommendation_tp.data import build_cv
from crop_recommendation_tp.reference import (
    get_data_md5,
    get_training_rows,
    is_versioned,
)
from crop_recommendation_tp.tracking import setup_mlflow
from crop_recommendation_tp.train import build_model


def get_champion(client: MlflowClient, config: dict) -> ModelVersion | None:
    """Retourne la version qui porte l'alias champion, ou None s'il n'y en a pas."""
    registry = config["mlflow"]
    try:
        return client.get_model_version_by_alias(
            registry["registered_model_name"], registry["champion_alias"]
        )
    except MlflowException:
        return None


def get_run_score(client: MlflowClient, run_id: str, metric: str) -> float | None:
    """Retourne la valeur d'une métrique d'un run, ou None si le run ne l'a pas enregistrée."""
    return client.get_run(run_id).data.metrics.get(metric)


def promote_candidate(client: MlflowClient, config: dict, run_id: str) -> ModelVersion:
    """Enregistre le modèle d'un run comme nouvelle version et lui attribue l'alias champion."""
    registry = config["mlflow"]
    name = registry["registered_model_name"]
    version = mlflow.register_model(f"runs:/{run_id}/model", name)
    client.set_registered_model_alias(name, registry["champion_alias"], version.version)
    return version


def find_candidate_run_id(client: MlflowClient, config: dict) -> str | None:
    """Retourne l'identifiant du run candidat le plus récent, ou None s'il n'y en a pas."""
    experiment = client.get_experiment_by_name(config["mlflow"]["experiment_name"])
    if experiment is None:
        return None
    for run in client.search_runs([experiment.experiment_id]):
        if run.data.tags.get("stage") == "candidate":
            return run.info.run_id
    return None


def compare_on_unseen_rows(
    client: MlflowClient, champion: ModelVersion, run_id: str
) -> tuple[float, float, int]:
    """Scores (F1 macro) du candidat et du champion sur les mêmes lignes, jamais apprises.

    Ces lignes sont celles de l'entraînement du candidat que le champion n'a pas vues. Le champion
    les prédit directement ; le candidat, en validation croisée : chaque ligne est prédite par un
    modèle entraîné sans elle. Le jeu de test n'est pas utilisé : il ne sert jamais à choisir.
    Retourne (score du candidat, score du champion, nombre de lignes comparées).
    """
    X, y, run_config = get_training_rows(client, run_id)
    X_seen, y_seen, _ = get_training_rows(client, champion.run_id)
    target = y.name
    # Une ligne déjà vue : mêmes mesures ET même réponse. Une parcelle dont la bonne réponse
    # a changé (concept drift) est une ligne nouvelle.
    seen = pd.MultiIndex.from_frame(X_seen.assign(**{target: y_seen}))
    unseen = ~pd.MultiIndex.from_frame(X.assign(**{target: y})).isin(seen)
    if not unseen.any():
        raise ValueError(
            "Toutes les lignes du candidat ont déjà servi au champion : rien pour les départager."
        )

    candidate_pred = cross_val_predict(
        build_model(run_config), X, y, cv=build_cv(run_config)
    )[unseen]
    model = mlflow.pyfunc.load_model(f"models:/{champion.name}/{champion.version}")
    champion_pred = np.asarray(model.predict(X[unseen].astype("float64")))
    y_true = y[unseen]
    # La moyenne porte sur les cultures présentes dans ces lignes : une culture absente,
    # prédite une fois par erreur, compterait sinon pour un score de 0.
    crops = sorted(y_true.unique())
    return (
        float(f1_score(y_true, candidate_pred, labels=crops, average="macro")),
        float(f1_score(y_true, champion_pred, labels=crops, average="macro")),
        int(unseen.sum()),
    )


def main() -> None:
    """Compare le dernier run candidat au champion et promeut le meilleur."""
    config = load_config()
    setup_mlflow(config)
    client = MlflowClient()
    metric = f"cv_{config['tuning']['scoring']}_mean"

    run_id = find_candidate_run_id(client, config)
    if run_id is None:
        print("Aucun run candidat : lancer d'abord uv run train.")
        return
    candidate_score = get_run_score(client, run_id, metric)
    if candidate_score is None:
        print(f"Le run candidat n'a pas la métrique {metric}.")
        return

    champion = get_champion(client, config)
    if champion is not None:
        if champion.run_id == run_id:
            print(f"Le candidat est déjà le champion (version {champion.version}).")
            return
        champion_score = get_run_score(client, champion.run_id, metric)
        candidate_md5 = get_data_md5(client, run_id)
        champion_md5 = get_data_md5(client, champion.run_id)
        if candidate_md5 != champion_md5:
            # Deux scores de validation croisée calculés sur des données différentes ne se comparent pas
            if not (is_versioned(candidate_md5) and is_versioned(champion_md5)):
                print(
                    "Données du candidat ou du champion non enregistrées par DVC : "
                    "scores de validation croisée comparés, sans garantie."
                )
            else:
                print(
                    f"Nouvelles données ({champion_md5[:8]}… → {candidate_md5[:8]}…) : "
                    "comparaison sur les lignes que le champion n'a jamais vues."
                )
                try:
                    candidate_score, champion_score, n = compare_on_unseen_rows(
                        client, champion, run_id
                    )
                except (FileNotFoundError, ValueError) as erreur:
                    print(f"Candidat non promu : {erreur}")
                    return
                print(
                    f"{n} lignes : candidat {candidate_score:.4f}, "
                    f"champion {champion_score:.4f}."
                )
        if champion_score is not None and candidate_score <= champion_score:
            print(
                f"Candidat non promu : {candidate_score:.4f} <= {champion_score:.4f}."
            )
            return
    version = promote_candidate(client, config, run_id)
    print(f"Version {version.version} promue champion (score {candidate_score:.4f}).")
