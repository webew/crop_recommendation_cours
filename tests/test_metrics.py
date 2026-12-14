import urllib.request

import pytest

from crop_recommendation_tp.metrics import (
    declare_predictions,
    record_request,
    start_metrics_server,
)


def lire(port: int) -> str:
    """Le texte que lit Prometheus : une mesure par ligne."""
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as reponse:
        return reponse.read().decode()


@pytest.fixture
def serveur(config):
    serveur = start_metrics_server(config)
    yield serveur
    serveur.shutdown()
    serveur.server_close()


def test_mesures_lisibles_par_prometheus(serveur):
    record_request("/essai", 200, 0.02)
    texte = lire(serveur.server_port)
    assert 'crop_requests_total{code="200",route="/essai"} 1.0' in texte
    # 20 ms : absente de la tranche « 10 ms au plus », comptée dans « 25 ms au plus »
    assert 'crop_request_duration_seconds_bucket{le="0.01",route="/essai"} 0.0' in texte
    assert (
        'crop_request_duration_seconds_bucket{le="0.025",route="/essai"} 1.0' in texte
    )


def test_erreurs_de_predict_visibles_des_le_demarrage(serveur):
    texte = lire(serveur.server_port)
    for code in ("200", "422", "500"):
        assert f'crop_requests_total{{code="{code}",route="/predict"}}' in texte


def test_cultures_visibles_avant_leur_premiere_prediction(serveur):
    declare_predictions(["culture-essai"])
    assert 'crop_predictions_total{culture="culture-essai"} 0.0' in lire(
        serveur.server_port
    )


def test_variable_d_environnement_prioritaire(config, monkeypatch):
    monkeypatch.setenv("METRICS_PORT", "0")
    config["monitoring"]["metrics_port"] = "invalide"  # ne doit pas être lu
    serveur = start_metrics_server(config)
    assert "crop_requests_total" in lire(serveur.server_port)
    serveur.shutdown()
    serveur.server_close()
