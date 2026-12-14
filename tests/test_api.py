import urllib.request

import mlflow
import mlflow.sklearn
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlflow import MlflowClient
from mlflow.models import infer_signature
from prometheus_client import REGISTRY
from sklearn.dummy import DummyClassifier

from crop_recommendation_tp import api
from crop_recommendation_tp.monitoring import get_log_path, read_request_log
from crop_recommendation_tp.tracking import setup_mlflow

MESURES = {
    "N": 90,
    "P": 42,
    "K": 43,
    "temperature": 20.8,
    "humidity": 82.0,
    "ph": 6.5,
    "rainfall": 202.9,
}


@pytest.fixture
def champion(config):
    """Enregistre un modèle minimal et lui attribue l'alias champion."""
    X = pd.DataFrame([MESURES, MESURES]).astype("float64")
    model = DummyClassifier(strategy="most_frequent").fit(X, ["rice", "rice"])
    setup_mlflow(config)
    name = config["mlflow"]["registered_model_name"]
    with mlflow.start_run():
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X, model.predict(X)),
            registered_model_name=name,
        )
    MlflowClient().set_registered_model_alias(name, "champion", "1")


@pytest.fixture
def client(config, champion, monkeypatch):
    monkeypatch.setattr(api, "load_config", lambda: config)
    with TestClient(api.app) as client:
        yield client


def test_health(client):
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["status"] == "ok"
    assert reponse.json()["version"] == "1"


def test_predict(client):
    reponse = client.post("/predict", json=MESURES)
    assert reponse.status_code == 200
    assert reponse.json() == {"culture": "rice", "version": "1"}


def test_predict_journalise_la_requete(client, config):
    client.post("/predict", json=MESURES)
    journal = read_request_log(get_log_path(config))
    assert len(journal) == 1
    assert journal.loc[0, "ph"] == 6.5
    assert journal.loc[0, "prediction"] == "rice"
    assert journal.loc[0, "model_version"] == "1"


def test_predict_valeur_hors_bornes(client, config):
    reponse = client.post("/predict", json={**MESURES, "ph": 15})
    assert reponse.status_code == 422
    assert read_request_log(get_log_path(config)).empty  # rejetée avant le modèle


def test_predict_champ_manquant(client):
    mesures = {nom: valeur for nom, valeur in MESURES.items() if nom != "ph"}
    reponse = client.post("/predict", json=mesures)
    assert reponse.status_code == 422


def mesure(nom: str, **etiquettes) -> float:
    """Valeur d'une mesure. Les compteurs sont communs à tous les tests : on compare avant et après."""
    return REGISTRY.get_sample_value(nom, etiquettes) or 0.0


@pytest.mark.parametrize(
    ("methode", "adresse", "mesures", "route", "code"),
    [
        ("POST", "/predict", MESURES, "/predict", "200"),
        ("POST", "/predict", {**MESURES, "ph": 15}, "/predict", "422"),
        ("GET", "/health", None, "/health", "200"),
        ("GET", "/wp-admin", None, "autre", "404"),  # adresse essayée par un robot
    ],
)
def test_requete_comptee(client, methode, adresse, mesures, route, code):
    avant = mesure("crop_requests_total", route=route, code=code)
    durees = mesure("crop_request_duration_seconds_count", route=route)
    assert client.request(methode, adresse, json=mesures).status_code == int(code)
    assert mesure("crop_requests_total", route=route, code=code) == avant + 1
    assert mesure("crop_request_duration_seconds_count", route=route) == durees + 1


def test_panne_du_modele_comptee(client, monkeypatch):
    class ModeleEnPanne:
        def predict(self, donnees):
            raise ValueError("modèle en panne")

    monkeypatch.setattr(api.app.state, "model", ModeleEnPanne())
    avant = mesure("crop_requests_total", route="/predict", code="500")
    with pytest.raises(ValueError, match="en panne"):
        client.post("/predict", json=MESURES)
    assert mesure("crop_requests_total", route="/predict", code="500") == avant + 1


def test_cultures_predites_comptees(client):
    avant = mesure("crop_predictions_total", culture="rice")
    client.post("/predict", json=MESURES)
    client.post("/predict", json={**MESURES, "ph": 15})  # rejetée : pas de prédiction
    assert mesure("crop_predictions_total", culture="rice") == avant + 1


def test_mesures_absentes_du_port_de_l_api(client):
    assert client.get("/metrics").status_code == 404
    port = api.app.state.metrics_server.server_port
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as reponse:
        assert 'crop_model_info{run_id="' in reponse.read().decode()


def test_demarrage_sans_champion(config, monkeypatch):
    monkeypatch.setattr(api, "load_config", lambda: config)
    with pytest.raises(RuntimeError, match="uv run promote"), TestClient(api.app):
        pass
