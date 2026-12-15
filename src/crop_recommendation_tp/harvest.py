"""Bilan d'une saison (étape 19) : une nouvelle version, étiquetée, des données d'entraînement.

Le concept drift de la diapo 14 : les mesures ne changent pas, la bonne réponse change.
Cette saison, les restrictions d'eau d'irrigation ont fait échouer le riz là où il tombe
moins de 230 mm de pluie ; le maïs y a réussi. Le bilan corrige ces parcelles.

Le script réécrit le fichier de données. La suite est le geste DVC habituel :
dvc add, dvc push, git commit du fichier .dvc ; puis train et promote.
"""

import pandas as pd

from crop_recommendation_tp.config import ROOT, load_config, load_yaml
from crop_recommendation_tp.validation import validate

RAINFALL_LIMIT = 230.0  # mm : en dessous, le riz a échoué cette saison


def apply_season(df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, int]:
    """Riz devenu maïs sous la limite de pluie ; retourne les données et le nombre de parcelles changées."""
    changed = (df[target] == "rice") & (df["rainfall"] < RAINFALL_LIMIT)
    season = df.copy()
    season.loc[changed, target] = "maize"
    return season, int(changed.sum())


def main() -> None:
    """Applique le bilan de la saison au fichier de données, sur place."""
    config = load_config()
    dataset = config["dataset"]
    path = ROOT / dataset["path"]
    # round_trip : relire les décimaux à l'identique, pour que seules les parcelles changées diffèrent
    df = pd.read_csv(path, float_precision="round_trip")
    season, n = apply_season(df, dataset["target"])
    if n == 0:
        print("Aucune parcelle à changer : le bilan de la saison est déjà appliqué.")
        return
    errors = validate(season, load_yaml(dataset["schema"]))
    if errors:
        raise ValueError("Données non conformes au schéma :\n" + "\n".join(errors))
    season.to_csv(path, index=False)
    print(
        f"{n} parcelles de riz (moins de {RAINFALL_LIMIT:.0f} mm de pluie) "
        f"deviennent du maïs dans {dataset['path']}."
    )
    print("Suite : uv run dvc add, uv run dvc push, git commit du fichier .dvc.")
