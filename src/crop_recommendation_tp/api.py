import time
from contextlib import asynccontextmanager

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, Request
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from pydantic import Field, create_model

from crop_recommendation_tp.config import load_config, load_yaml
from crop_recommendation_tp.metrics import (
    MODELE,
    PREDICTIONS,
    declare_predictions,
    record_request,
    start_metrics_server,
)
from crop_recommendation_tp.monitoring import get_log_path, log_request
from crop_recommendation_tp.tracking import setup_mlflow


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    setup_mlflow(config)
    registry = config["mlflow"]
    name = registry["registered_model_name"]
    alias = registry["champion_alias"]
    try:
        version = MlflowClient().get_model_version_by_alias(name, alias)
    except MlflowException as erreur:
        raise RuntimeError(
            f"Alias {alias} introuvable pour {name} : vérifier que le serveur "
            "MLflow tourne, puis lancer uv run train et uv run promote."
        ) from erreur
    app.state.model = mlflow.pyfunc.load_model(f"models:/{name}/{version.version}")
    app.state.version = str(version.version)
    app.state.run_id = version.run_id
    app.state.log_path = get_log_path(config)
    MODELE.info({"version": app.state.version, "run_id": app.state.run_id})
    app.state.metrics_server = start_metrics_server(config)
    yield
    # à l'arrêt de l'API, libérer le port des mesures
    app.state.metrics_server.shutdown()
    app.state.metrics_server.server_close()


TYPES = {"int": int, "float": float}


def build_input_model(config):
    schema = load_yaml(config["dataset"]["schema"])
    target = config["dataset"]["target"]
    fields = {}
    for name, rules in schema["columns"].items():
        if name == target:
            continue
        fields[name] = (
            TYPES[rules["dtype"]],
            Field(ge=rules.get("min"), le=rules.get("max")),
        )
    return create_model("CropInput", **fields)


CropInput = build_input_model(load_config())


def get_cultures(config) -> list[str]:
    schema = load_yaml(config["dataset"]["schema"])
    return schema["columns"][config["dataset"]["target"]]["allowed"]


declare_predictions(get_cultures(load_config()))

app = FastAPI(lifespan=lifespan)


@app.middleware("http")
async def mesurer(request: Request, call_next):
    """Entoure chaque requête, y compris celles rejetées avant predict() (422)."""
    debut = time.perf_counter()
    code = 500  # valeur gardée si le traitement lève une exception
    try:
        reponse = await call_next(request)
        code = reponse.status_code
        return reponse
    finally:
        # Les adresses inconnues sont regroupées : une série par adresse essayée par un robot
        # ferait grossir la base de Prometheus sans limite.
        route = request.scope.get("route")
        nom = route.path if route else "autre"
        record_request(nom, code, time.perf_counter() - debut)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": app.state.version,
        "run_id": app.state.run_id,
    }


@app.post("/predict")
def predict(entree: CropInput):  # pyright: ignore[reportInvalidTypeForm]
    mesures = entree.model_dump()
    donnees = pd.DataFrame([mesures]).astype("float64")
    culture = str(app.state.model.predict(donnees)[0])
    log_request(app.state.log_path, mesures, culture, app.state.version)
    PREDICTIONS.labels(culture=culture).inc()
    return {"culture": culture, "version": app.state.version}
