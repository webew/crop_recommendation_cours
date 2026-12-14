import os

from prometheus_client import Counter, Histogram, Info, start_http_server

# Un compteur ne fait qu'augmenter : c'est Prometheus qui en déduit un débit (requêtes par minute).
REQUETES = Counter(
    "crop_requests_total",
    "Requêtes reçues par l'API, par route et code de réponse",
    ["route", "code"],
)
# Un histogramme compte les requêtes par tranche de durée : il donne la durée médiane, le 95e centile…
DUREES = Histogram(
    "crop_request_duration_seconds",
    "Durée de traitement des requêtes, en secondes",
    ["route"],
)
PREDICTIONS = Counter(
    "crop_predictions_total",
    "Prédictions rendues, par culture",
    ["culture"],
)
MODELE = Info("crop_model", "Modèle chargé par l'API : version et run MLflow")

# Les séries de /predict existent dès le démarrage, à 0 : sans cela, Prometheus ne verrait pas
# le passage de 0 à 1, donc la première erreur.
for _code in ("200", "422", "500"):
    REQUETES.labels(route="/predict", code=_code)


def declare_predictions(cultures: list[str]) -> None:
    """Crée à 0 la série de chaque culture : sans cela, ses premières prédictions seraient invisibles."""
    for culture in cultures:
        PREDICTIONS.labels(culture=culture)


def record_request(route: str, code: int, duree: float) -> None:
    """Compte une requête et range sa durée dans l'histogramme."""
    REQUETES.labels(route=route, code=str(code)).inc()
    DUREES.labels(route=route).observe(duree)


def start_metrics_server(config: dict):
    """Publie les mesures sur un port à part, que Prometheus vient lire ; retourne le serveur.

    Un port à part, et non une route de l'API : le proxy publie tout le port de l'API sur Internet,
    les mesures n'ont pas à y être. METRICS_PORT et METRICS_HOST l'emportent sur config.yaml.
    """
    port = os.environ.get("METRICS_PORT") or config["monitoring"]["metrics_port"]
    host = os.environ.get("METRICS_HOST") or "127.0.0.1"
    serveur, _ = start_http_server(int(port), addr=host)
    return serveur
