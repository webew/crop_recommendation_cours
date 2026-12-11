# Les vidéos du cours

Une introduction au MLOps (`videos/introduction/`), une présentation de l'application finale (`videos/application/`), une vidéo d'installation (`videos/installation/`), puis une vidéo par étape (`videos/etape_N/`), fabriquées par du code. Le résultat va dans `videos/dist/<nom>/` (non versionné) : vidéo, image d'aperçu, sous-titres français, chapitres.

| Fichier | Rôle |
| --- | --- |
| `etape_N/captures.py` | Exécute l'étape dans une copie fraîche du dépôt : sorties du terminal, valeurs du notebook, interface MLflow |
| `introduction/donnees.py` | Les valeurs de l'introduction, calculées sur les données du cours (remplace `captures.py`) |
| `application/captures.py` | Exécute `main` dans une copie fraîche, avec une pile Docker à part : sorties de `docker compose`, `tune`, `train`, `promote`, `simulate`, `drift`, réponses de l'API, captures de MLflow, de l'API et du rapport de dérive |
| `application/donnees.py` | Les températures de référence et celles des demandes simulées, calculées avec le code du projet |
| `etape_N/narration.py` | Le texte dit, découpé en séquences et en fragments |
| `etape_N/etape_N.py` | L'animation (Manim), calée sur la voix |
| `etape_N/produire.py` | Compression, aperçu, chapitres, sous-titres |
| `outils_*.py` | Communs : voix et prononciation, styles, écrans redessinés, scène, production |

## Fabriquer une vidéo

Depuis `videos/etape_N/` :

```bash
uv run --no-project --with playwright python captures.py   # Google Chrome doit être installé
uv run --no-project --with azure-cognitiveservices-speech --with edge-tts --with av --with numpy python narration.py
uv run --no-project --with manim manim -r 1920,1080 --frame_rate 30 --disable_caching -o etape_N.mp4 etape_N.py EtapeN
uv run --no-project --with imageio-ffmpeg python produire.py
```

Pour l'installation, depuis `videos/installation/` : `python3 captures.py`, puis les trois dernières commandes avec `installation.mp4 installation.py Installation`.

Pour l'application, depuis `videos/application/` (Docker démarré) : `uv run --no-project --with playwright python captures.py`, puis depuis la racine du dépôt `uv run python videos/application/donnees.py`, puis les trois dernières commandes avec `application.mp4 application.py Application`. La pile des captures (projet Docker `video-application`, ports 5011 et 8011) ne touche pas à celle du cours, et elle est supprimée à la fin.

Pour l'introduction, depuis `videos/introduction/` : `python3 donnees.py`, puis les trois dernières commandes avec `introduction.mp4 introduction.py Introduction`.

Pour un brouillon de quelques séquences : `SEQUENCES=3-5` devant la commande Manim.

La voix (Vivienne Multilingue) utilise Azure Speech : variables `AZURE_SPEECH_KEY` et `AZURE_SPEECH_REGION`. Après tout changement de texte, relancer la narration puis l'animation.

**Prononciation** : chaque mot anglais d'une narration doit figurer dans `ANGLAIS` (`outils_narration.py`) ; `ALIAS` donne ce que la voix doit dire quand elle lit mal un mot (« SQLite » : « S Q L Light ») et `BALISES` impose un son en phonétique quand aucune écriture ne convient (« VS Code »).
