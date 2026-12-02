# Les vidéos du cours

Une vidéo par étape, dans `videos/etape_N/`, fabriquée par du code. Le résultat va dans `videos/dist/etape_N/` (non versionné) : vidéo, image d'aperçu, sous-titres français, chapitres.

| Fichier | Rôle |
| --- | --- |
| `etape_N/captures.py` | Exécute l'étape dans une copie fraîche du dépôt : sorties du terminal, valeurs du notebook, interface MLflow |
| `etape_N/narration.py` | Le texte dit, découpé en séquences et en fragments |
| `etape_N/etape_N.py` | L'animation (Manim), calée sur la voix |
| `etape_N/produire.py` | Compression, aperçu, chapitres, sous-titres |
| `outils_*.py` | Communs : voix et prononciation, styles, écrans redessinés, production |

## Fabriquer une vidéo

Depuis `videos/etape_N/` :

```bash
uv run --no-project --with playwright python captures.py   # Google Chrome doit être installé
uv run --no-project --with azure-cognitiveservices-speech --with edge-tts --with av --with numpy python narration.py
uv run --no-project --with manim manim -r 1920,1080 --frame_rate 30 --disable_caching -o etape_N.mp4 etape_N.py EtapeN
uv run --no-project --with imageio-ffmpeg python produire.py
```

La voix (Vivienne Multilingue) utilise Azure Speech : variables `AZURE_SPEECH_KEY` et `AZURE_SPEECH_REGION`. Après tout changement de texte, relancer la narration puis l'animation.

**Prononciation** : chaque mot anglais d'une narration doit figurer dans `ANGLAIS` (`outils_narration.py`) ; `ALIAS` donne ce que la voix doit dire quand elle lit mal un mot (« SQLite » : « S Q L Light »).
