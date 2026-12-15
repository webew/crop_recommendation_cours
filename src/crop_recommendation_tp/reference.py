"""Les données d'un modèle : la version que DVC a rangée sous son empreinte (data_md5).

Chaque run de train note l'empreinte des données qui l'ont entraîné (tag data_md5) et sa
configuration (artefact config.yaml). Avec les deux, on retrouve ses lignes d'entraînement.
"""

import mlflow
import pandas as pd
from mlflow import MlflowClient

from crop_recommendation_tp.config import ROOT
from crop_recommendation_tp.data import split_dataset

# Le cache DVC du poste range chaque version des données sous son empreinte,
# comme le stockage S3 (étape 14) : files/md5/<2 premiers caractères>/<suite>.
DVC_CACHE = ROOT / ".dvc" / "cache"


def read_data_version(md5: str) -> pd.DataFrame:
    """Lit dans le cache DVC la version des données qui porte cette empreinte."""
    path = DVC_CACHE / "files" / "md5" / md5[:2] / md5[2:]
    if not path.exists():
        raise FileNotFoundError(
            f"Données {md5[:8]}… absentes du cache DVC : "
            "lancer uv run dvc fetch --all-commits, puis recommencer."
        )
    # round_trip : relire les décimaux à l'identique
    return pd.read_csv(path, float_precision="round_trip")


def get_data_md5(client: MlflowClient, run_id: str) -> str:
    """Retourne l'empreinte des données d'un run (tag data_md5), ou "" si elle est absente."""
    return client.get_run(run_id).data.tags.get("data_md5", "")


def is_versioned(md5: str) -> bool:
    """Vrai si les données sont une version enregistrée par DVC, donc retrouvable."""
    return bool(md5) and not md5.endswith("-modified")


def get_training_rows(client: MlflowClient, run_id: str):
    """Les lignes d'entraînement d'un run : ses données (data_md5), découpées comme lui (config.yaml)."""
    run_config = mlflow.artifacts.load_dict(f"runs:/{run_id}/config.yaml")
    df = read_data_version(get_data_md5(client, run_id))
    X_train, _, y_train, _ = split_dataset(df, run_config)
    return X_train, y_train, run_config
