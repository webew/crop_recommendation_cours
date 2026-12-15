"""Dérive des données (étape 16) : les nouvelles parcelles ressemblent-elles aux anciennes ?

On compare le fichier de données (l'année 2) aux lignes qui ont entraîné le champion
(l'année 1, retrouvée par son empreinte dans le cache DVC), variable par variable.
Seules les mesures sont comparées : la dérive ne dit rien de la bonne réponse.
"""

import sys

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset
from mlflow import MlflowClient

from crop_recommendation_tp.config import ROOT, load_config
from crop_recommendation_tp.data import get_data_version, get_features, load_dataset
from crop_recommendation_tp.promote import get_champion
from crop_recommendation_tp.reference import (
    get_data_md5,
    get_training_rows,
    is_versioned,
)
from crop_recommendation_tp.tracking import setup_mlflow


def run_report(reference: pd.DataFrame, current: pd.DataFrame, monitoring: dict):
    """Compare chaque variable des nouvelles données à la même variable de la référence.

    Le test (Kolmogorov-Smirnov) renvoie une p-value par variable : la probabilité
    d'observer un tel écart si les deux échantillons venaient de la même distribution.
    """
    report = Report(
        [
            DataDriftPreset(
                method=monitoring["drift_method"],
                threshold=monitoring["drift_threshold"],
                drift_share=monitoring["drift_share"],
            )
        ]
    )
    return report.run(current_data=current, reference_data=reference)


def summarize(snapshot) -> dict:
    """Extrait du rapport Evidently, pour chaque variable, la p-value et la décision."""
    colonnes = {}
    part = seuil_part = None
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if config["type"].endswith("ValueDrift"):
            p_value, seuil = float(metric["value"]), config["threshold"]
            colonnes[config["column"]] = {
                "p_value": p_value,
                "seuil": seuil,
                "derive": p_value < seuil,  # écart trop grand pour être dû au hasard
            }
        elif config["type"].endswith("DriftedColumnsCount"):
            part, seuil_part = metric["value"]["share"], config["drift_share"]
    return {"colonnes": colonnes, "part": part, "derive": part >= seuil_part}


def main() -> None:
    """Compare les nouvelles données à celles du champion ; code de sortie 1 si dérive."""
    config = load_config()
    monitoring = config["monitoring"]
    setup_mlflow(config)
    client = MlflowClient()

    champion = get_champion(client, config)
    if champion is None:
        print(
            "Aucun champion : rien à comparer. Lancer uv run train, puis uv run promote."
        )
        return
    md5 = get_data_md5(client, champion.run_id)
    if not is_versioned(md5):
        print(
            "Données du champion non enregistrées par DVC : impossible de les retrouver."
        )
        return
    if get_data_version(config) == md5:
        print(
            "Le fichier de données est celui qui a entraîné le champion : rien de nouveau.\n"
            "Simuler l'année suivante : uv run new-year --scenario <scénario>."
        )
        return
    try:
        reference, _, _ = get_training_rows(client, champion.run_id)
    except FileNotFoundError as erreur:
        print(erreur)
        return

    current = load_dataset(config)[get_features(config)]
    snapshot = run_report(reference.reset_index(drop=True), current, monitoring)
    resume = summarize(snapshot)
    report_path = ROOT / monitoring["drift_report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(report_path))

    print(
        f"{len(current)} nouvelles parcelles comparées aux {len(reference)} parcelles "
        f"qui ont entraîné le champion (version {champion.version}, données {md5[:8]}…)."
    )
    for nom, colonne in resume["colonnes"].items():
        decision = "DÉRIVE" if colonne["derive"] else "ok"
        print(
            f"  {nom:<12} p-value {colonne['p_value']:<8.3g} "
            f"(seuil {colonne['seuil']}) : {decision}"
        )
    print(
        f"Variables en dérive : {resume['part']:.0%}. "
        f"Rapport : {monitoring['drift_report']}"
    )
    if resume["derive"]:
        print(
            "Dérive détectée : les nouvelles parcelles ne ressemblent plus à celles du champion."
        )
        sys.exit(1)
    print(
        "Pas de dérive détectée : les nouvelles parcelles ressemblent à celles du champion."
    )
