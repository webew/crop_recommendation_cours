"""La version publiée : vidéo compressée, image d'aperçu, chapitres, sous-titres français (voir ../outils_production.py).

    uv run --no-project --with imageio-ffmpeg python produire.py
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_production import produire  # noqa: E402

if __name__ == "__main__":
    produire(ICI, "installation", None, apercu=(0, 7.4), chapitres={
        0: "Introduction", 1: "Les outils", 2: "Installer les outils", 4: "Récupérer le projet", 5: "Ouvrir le projet dans VS Code",
        7: "Les étapes du cours", 9: "À chaque étape", 10: "Les surprises", 12: "Garder son travail", 13: "Voir ce qu'une étape apporte",
        14: "Le manuel et les vidéos", 15: "En résumé",
    })
