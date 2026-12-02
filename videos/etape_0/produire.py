"""La version publiée : vidéo compressée, image d'aperçu, chapitres, sous-titres français (voir ../outils_production.py).

    uv run --no-project --with imageio-ffmpeg python produire.py
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_production import produire  # noqa: E402

if __name__ == "__main__":
    produire(ICI, "etape_0", None, apercu=(0, 18.5), chapitres={
        0: "Introduction", 2: "Passer à l'étape", 6: "Les fichiers du projet", 9: "Le notebook et les données",
        11: "La mesure de succès et l'exploration", 13: "Le protocole d'évaluation", 16: "Un run MLflow",
        17: "Choisir et régler le modèle", 19: "L'évaluation finale", 21: "Les essais dans MLflow", 24: "Pièges fréquents", 25: "En résumé",
    })
