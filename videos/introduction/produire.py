"""La version publiée : vidéo compressée, image d'aperçu, chapitres, sous-titres français (voir ../outils_production.py).

    uv run --no-project --with imageio-ffmpeg python produire.py
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_production import produire  # noqa: E402

if __name__ == "__main__":
    produire(ICI, "introduction", None, apercu=(0, 14.2), chapitres={
        0: "Introduction", 1: "Pourquoi le MLOps ?", 6: "Le modèle en service", 8: "Le data drift", 13: "Le concept drift",
        16: "Les deux dérives côte à côte", 17: "Quiz", 23: "Réagir à une dérive", 25: "Le plan du cours",
    })
