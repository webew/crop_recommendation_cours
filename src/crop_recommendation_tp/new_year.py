"""L'année suivante (étape 16) : une nouvelle version, étiquetée, des données.

Il n'y a pas de vraies récoltes de l'année 2 : la commande les simule à partir de l'année 1,
selon un scénario, et réécrit le fichier de données. Dans la réalité, ce fichier vient des
agriculteurs ou de leur coopérative, après la récolte.

Elle part toujours de la version enregistrée par DVC (le fichier .dvc) : relancée avec un autre
scénario, elle remplace l'année simulée au lieu de s'y ajouter.
"""

import argparse

import numpy as np
import pandas as pd

from crop_recommendation_tp.config import ROOT, load_config, load_yaml
from crop_recommendation_tp.reference import read_data_version
from crop_recommendation_tp.validation import validate

RAINFALL_LIMIT = 230.0  # mm : scénario « cultures », en dessous le riz a échoué
SEED = 42


def normale(df: pd.DataFrame, target: str, rng: np.random.Generator) -> pd.DataFrame:
    """Une année ordinaire : chaque mesure climatique varie un peu (1 % en moyenne)."""
    year = df.copy()
    for column in ["temperature", "humidity", "ph", "rainfall"]:
        year[column] = df[column] * rng.normal(1, 0.01, len(df))
    return year


def chaude(df: pd.DataFrame, target: str, rng: np.random.Generator) -> pd.DataFrame:
    """Une année chaude : 2 °C de plus sur chaque parcelle."""
    return df.assign(temperature=df["temperature"] + 2.0)


def seche(df: pd.DataFrame, target: str, rng: np.random.Generator) -> pd.DataFrame:
    """Une année sèche : 30 % de pluie en moins sur chaque parcelle."""
    return df.assign(rainfall=df["rainfall"] * 0.7)


def cultures(df: pd.DataFrame, target: str, rng: np.random.Generator) -> pd.DataFrame:
    """Les mêmes mesures, mais d'autres cultures réussissent : des restrictions d'eau
    d'irrigation ont fait échouer le riz sous 230 mm de pluie ; le maïs y a réussi."""
    year = df.copy()
    year.loc[(df[target] == "rice") & (df["rainfall"] < RAINFALL_LIMIT), target] = (
        "maize"
    )
    return year


SCENARIOS = {"normale": normale, "chaude": chaude, "seche": seche, "cultures": cultures}
DESCRIPTIONS = {
    "normale": "une année ordinaire, les mesures varient un peu",
    "chaude": "2 °C de plus",
    "seche": "30 % de pluie en moins",
    "cultures": "mêmes mesures, mais le riz a échoué sous 230 mm de pluie (maïs à la place)",
}


def clip_to_schema(df: pd.DataFrame, schema: dict) -> pd.DataFrame:
    """Ramène les mesures dans les bornes du schéma (une humidité de 100,4 % devient 100 %)."""
    year = df.copy()
    for column, rules in schema["columns"].items():
        if "min" in rules or "max" in rules:
            year[column] = year[column].clip(rules.get("min"), rules.get("max"))
    return year


def simulate_year(
    df: pd.DataFrame, scenario: str, target: str, schema: dict
) -> pd.DataFrame:
    """Retourne l'année 2 simulée à partir de l'année 1 ; df n'est pas modifié."""
    rng = np.random.default_rng(SEED)
    return clip_to_schema(SCENARIOS[scenario](df, target, rng), schema)


def main() -> None:
    """Remplace le fichier de données par l'année 2, simulée selon le scénario choisi."""
    parser = argparse.ArgumentParser(
        description="Simule les récoltes de l'année suivante."
    )
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    scenario = parser.parse_args().scenario

    config = load_config()
    dataset = config["dataset"]
    schema = load_yaml(dataset["schema"])
    md5 = load_yaml(dataset["path"] + ".dvc")["outs"][0]["md5"]
    year = simulate_year(read_data_version(md5), scenario, dataset["target"], schema)
    errors = validate(year, schema)
    if errors:
        raise ValueError("Données non conformes au schéma :\n" + "\n".join(errors))
    # lineterminator fixé : le même fichier, donc la même empreinte DVC, sous Windows et ailleurs
    year.to_csv(ROOT / dataset["path"], index=False, lineterminator="\n")
    print(f"Année suivante, scénario « {scenario} » : {DESCRIPTIONS[scenario]}.")
    print(
        f"{dataset['path']} réécrit à partir de la version {md5[:8]}… ({len(year)} parcelles)."
    )
