"""La version publiée : vidéo compressée, image d'aperçu, chapitres, sous-titres français (voir ../outils_production.py).

    uv run --no-project --with imageio-ffmpeg python produire.py
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_production import produire  # noqa: E402

if __name__ == "__main__":
    produire(ICI, "application", None, apercu=(5, 14.0), chapitres={
        0: "Introduction", 1: "Ce qu'elle fait", 3: "Comment elle est construite", 6: "Démarrer les services",
        7: "Entraîner : tune, train, promote", 11: "Servir : l'API", 15: "Surveiller : simulate, drift", 18: "La boucle", 19: "Le plan du cours",
    })
