"""Surveillance de la dérive sur le serveur (étape 18), lancée chaque nuit par surveiller-derive.sh.

Le champion dit sur quelles données il a été entraîné (tag data_md5 de son run) ; DVC les range dans S3
sous ce nom. La référence est donc retrouvée sans rien copier sur le serveur.

Sortie standard : les mesures pour Prometheus, et rien d'autre. Messages : sortie d'erreur.
"""

import contextlib
import hashlib
import io
import os
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import boto3
import mlflow
import pandas as pd
from mlflow import MlflowClient

from crop_recommendation_tp.config import load_config, load_yaml
from crop_recommendation_tp.data import get_features, split_dataset
from crop_recommendation_tp.drift import run_report, summarize
from crop_recommendation_tp.monitoring import get_log_path, read_request_log
from crop_recommendation_tp.tracking import setup_mlflow
from crop_recommendation_tp.validation import validate


def get_champion_data(client: MlflowClient, config: dict) -> tuple[str, str, dict]:
    """Retourne la version du champion, l'empreinte de ses données et son découpage."""
    registry = config["mlflow"]
    version = client.get_model_version_by_alias(
        registry["registered_model_name"], registry["champion_alias"]
    )
    md5 = client.get_run(version.run_id).data.tags.get("data_md5", "")
    if not md5 or md5.endswith("-modified"):
        raise ValueError(
            f"Le champion (version {version.version}) a été entraîné sur des données non "
            f"enregistrées par DVC (data_md5 = {md5 or 'absent'}) : référence introuvable."
        )
    champion_config = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/config.yaml")
    return str(version.version), md5, champion_config["split"]


def fetch_data(url: str, md5: str) -> bytes:
    """Lit dans le stockage S3 le fichier que DVC a rangé sous cette empreinte."""
    bucket, _, prefix = url.removeprefix("s3://").partition("/")
    s3 = boto3.client("s3", endpoint_url=os.environ.get("S3_ENDPOINT_URL"))
    key = f"{prefix}/files/md5/{md5[:2]}/{md5[2:]}"
    content = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    if hashlib.md5(content).hexdigest() != md5:
        raise ValueError(
            f"s3://{bucket}/{key} : le contenu ne correspond pas à son nom."
        )
    return content


def load_reference(config: dict, md5: str, split: dict) -> pd.DataFrame:
    """Les variables du jeu d'entraînement du champion."""
    content = fetch_data(config["monitoring"]["reference_url"], md5)
    df = pd.read_csv(io.BytesIO(content))
    errors = validate(df, load_yaml(config["dataset"]["schema"]))
    if errors:
        raise ValueError("Données de référence non conformes :\n" + "\n".join(errors))
    X_train, _, _, _ = split_dataset(df, {**config, "split": split})
    return X_train.reset_index(drop=True)


def recent_requests(journal: pd.DataFrame, days: int, now: datetime) -> pd.DataFrame:
    """Les requêtes des derniers jours : un journal entier diluerait un changement récent."""
    if journal.empty:
        return journal
    dates = pd.to_datetime(journal["timestamp"], utc=True)
    return journal[dates >= now - timedelta(days=days)]


def format_metrics(n: int, resume: dict | None, now: datetime) -> str:
    """Les mesures au format de Prometheus, lues par node-exporter."""
    lines = [
        "# TYPE crop_drift_last_run_timestamp_seconds gauge",
        f"crop_drift_last_run_timestamp_seconds {int(now.timestamp())}",
        "# TYPE crop_drift_requests gauge",
        f"crop_drift_requests {n}",
    ]
    # Sous le minimum de requêtes, pas de conclusion : ni « dérive », ni « pas de dérive »
    if resume is not None:
        lines += [
            "# TYPE crop_drift_detected gauge",
            f"crop_drift_detected {int(resume['derive'])}",
            "# TYPE crop_drift_share gauge",
            f"crop_drift_share {resume['part']}",
            "# TYPE crop_drift_p_value gauge",
        ]
        lines += [
            f'crop_drift_p_value{{variable="{name}"}} {column["p_value"]}'
            for name, column in resume["colonnes"].items()
        ]
    return "\n".join(lines) + "\n"


def log_report(config: dict, snapshot, resume: dict, tags: dict, n: int) -> None:
    """Range le rapport HTML et les résultats dans une expérience MLflow à part."""
    mlflow.set_experiment(config["monitoring"]["experiment_name"])
    with mlflow.start_run(run_name="derive"), tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "drift_report.html"
        snapshot.save_html(str(report))
        mlflow.log_artifact(str(report))
        mlflow.set_tags(tags)
        mlflow.log_metrics(
            {"requetes": n, "part_en_derive": float(resume["part"])}
            | {f"p_value_{k}": v["p_value"] for k, v in resume["colonnes"].items()}
        )


def monitor(config: dict, now: datetime) -> str:
    """Compare les requêtes récentes aux données du champion ; retourne les mesures."""
    monitoring = config["monitoring"]
    setup_mlflow(config)
    version, md5, split = get_champion_data(MlflowClient(), config)
    reference = load_reference(config, md5, split)
    current = recent_requests(
        read_request_log(get_log_path(config)), monitoring["window_days"], now
    )
    n = len(current)
    print(
        f"Champion : version {version}, données {md5[:8]}… ({len(reference)} lignes)."
    )
    if n < monitoring["min_requests"]:
        print(
            f"{n} requête(s) sur {monitoring['window_days']} jours : il en faut au moins "
            f"{monitoring['min_requests']} pour conclure."
        )
        return format_metrics(n, None, now)

    snapshot = run_report(reference, current[get_features(config)], monitoring)
    resume = summarize(snapshot)
    log_report(config, snapshot, resume, {"model_version": version, "data_md5": md5}, n)
    for name, column in resume["colonnes"].items():
        decision = "DÉRIVE" if column["derive"] else "ok"
        print(f"  {name:<12} p-value {column['p_value']:<8.3g} : {decision}")
    print("Dérive détectée." if resume["derive"] else "Pas de dérive détectée.")
    return format_metrics(n, resume, now)


def main() -> None:
    config = load_config()
    # MLflow et Evidently écrivent parfois sur la sortie standard : réservée ici aux mesures
    with contextlib.redirect_stdout(sys.stderr):
        metrics = monitor(config, datetime.now(UTC))
    print(metrics, end="")
