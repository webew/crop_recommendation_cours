import hashlib
from datetime import UTC, datetime, timedelta

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from crop_recommendation_tp import drift_prod
from crop_recommendation_tp.config import load_config
from crop_recommendation_tp.data import get_features
from crop_recommendation_tp.monitoring import log_request

NOW = datetime.now(UTC)


def parcelles(n: int, seed: int, chaleur: float = 0.0) -> pd.DataFrame:
    """Parcelles fabriquées, conformes au schéma ; chaleur décale la température."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "N": rng.integers(0, 100, n),
            "P": rng.integers(0, 100, n),
            "K": rng.integers(0, 100, n),
            "temperature": rng.normal(25 + chaleur, 3, n),
            "humidity": rng.uniform(20, 90, n),
            "ph": rng.uniform(4, 9, n),
            "rainfall": rng.uniform(20, 250, n),
            "label": np.resize(["rice", "maize"], n),
        }
    )


CSV = parcelles(500, seed=0).to_csv(index=False).encode()
MD5 = hashlib.md5(CSV).hexdigest()


def champion(client: MlflowClient, config: dict, md5: str) -> None:
    """Un champion fictif : un run avec data_md5 et config.yaml, inscrit au registre."""
    name = config["mlflow"]["registered_model_name"]
    mlflow.set_experiment(config["mlflow"]["experiment_name"])
    with mlflow.start_run() as run:
        mlflow.set_tag("data_md5", md5)
        mlflow.log_dict(config, "config.yaml")
    client.create_registered_model(name)
    version = client.create_model_version(
        name, f"runs:/{run.info.run_id}/model", run.info.run_id
    )
    client.set_registered_model_alias(name, "champion", version.version)


@pytest.fixture
def serveur(config, monkeypatch):
    """Configuration complète, champion inscrit, stockage S3 remplacé par CSV."""
    projet = load_config()
    config["dataset"] = projet["dataset"]
    config["split"] = projet["split"]
    config["monitoring"] = projet["monitoring"] | config["monitoring"]
    champion(MlflowClient(), config, MD5)
    monkeypatch.setattr(drift_prod, "fetch_data", lambda url, md5: CSV)
    return config


def recevoir(config: dict, mesures: pd.DataFrame) -> None:
    path = drift_prod.get_log_path(config)
    for ligne in mesures[get_features(config)].to_dict(orient="records"):
        log_request(path, ligne, "rice", "1")


def runs_de_surveillance(config: dict) -> list:
    experiment = mlflow.get_experiment_by_name(config["monitoring"]["experiment_name"])
    if experiment is None:
        return []
    return MlflowClient().search_runs([experiment.experiment_id])


def test_derive_detectee_et_enregistree(serveur):
    recevoir(serveur, parcelles(200, seed=1, chaleur=10))
    mesures = drift_prod.monitor(serveur, NOW)
    assert "crop_drift_detected 1\n" in mesures
    assert "crop_drift_requests 200\n" in mesures
    assert 'crop_drift_p_value{variable="temperature"}' in mesures
    (run,) = runs_de_surveillance(serveur)
    assert run.data.tags["data_md5"] == MD5
    assert run.data.metrics["requetes"] == 200


def test_pas_de_conclusion_sous_le_minimum(serveur):
    recevoir(serveur, parcelles(10, seed=1))
    mesures = drift_prod.monitor(serveur, NOW)
    assert "crop_drift_requests 10\n" in mesures
    assert "crop_drift_last_run_timestamp_seconds" in mesures
    assert "crop_drift_detected" not in mesures
    assert runs_de_surveillance(serveur) == []


def test_requetes_anciennes_ignorees(serveur):
    recevoir(serveur, parcelles(200, seed=1))
    plus_tard = NOW + timedelta(days=serveur["monitoring"]["window_days"] + 1)
    assert "crop_drift_requests 0\n" in drift_prod.monitor(serveur, plus_tard)


def test_donnees_non_enregistrees(config):
    champion(MlflowClient(), config, MD5 + "-modified")
    with pytest.raises(ValueError, match="référence introuvable"):
        drift_prod.get_champion_data(MlflowClient(), config)
