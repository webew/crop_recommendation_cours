"""La narration de la vidéo « Étape 0 : point de départ » (la voix : voir ../outils_narration.py).


    uv run --no-project --with azure-cognitiveservices-speech --with edge-tts --with av --with numpy python narration.py
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_narration import synthese  # noqa: E402

SEQUENCES = [
    [  # 0. bienvenue
        "Bienvenue dans l'étape zéro de ce cours.",
        "Notre problème : recommander une culture, parmi vingt-deux, à partir de sept mesures du sol et du climat.",
        "Un notebook sait déjà le faire, et il le fait bien. C'est notre point de départ.",
        "Les étapes suivantes vont le transformer, pièce par pièce, en une véritable application.",
    ],
    [  # 1. programme
        "Au programme : installer l'étape,",
        "comprendre les fichiers du projet,",
        "dérouler le notebook,",
        "et retrouver chaque essai dans MLflow.",
    ],
    [  # 2. premier terminal : git checkout, uv sync
        "On commence par se placer sur l'étape zéro, avec git checkout.",
        "Git affiche un long message : c'est normal. La dernière ligne confirme que nous sommes au point de départ.",
        "Ensuite, uv sync crée l'environnement virtuel du projet,",
        "et y installe toutes les bibliothèques.",
    ],
    [  # 3. l'environnement virtuel
        "Un nouveau dossier est apparu : c'est l'environnement virtuel.",
        "Il contient un Python et des bibliothèques propres au projet, isolés du reste de la machine.",
        "Deux projets peuvent ainsi utiliser des versions différentes d'une même bibliothèque, sans se gêner.",
    ],
    [  # 4. second terminal : le serveur MLflow
        "Dans un second terminal, que l'on laisse ouvert, on démarre le serveur MLflow.",
        "Tout ce que nous allons enregistrer ira dans une base SQLite : un simple fichier, dans le dossier du projet.",
        "Et on choisit le port 5001, car le port 5000 est souvent occupé, notamment sur Mac.",
    ],
    [  # 5. l'interface
        "Ouvrons cette adresse dans le navigateur : voici l'interface de MLflow.",
        "En haut à gauche, choisissez Model training : c'est le mode qui correspond à notre cours.",
        "Pour l'instant, il n'y a qu'une expérience par défaut, et elle est vide.",
        "C'est le notebook qui créera la nôtre, et qui la remplira.",
    ],
    [  # 6. pyproject.toml et uv.lock
        "Regardons maintenant les fichiers du projet. D'abord, pyproject : la liste de nos bibliothèques, avec une version minimale.",
        "Mais « au moins telle version », cela peut donner des versions différentes, selon le jour de l'installation.",
        "C'est là qu'intervient uv.lock : il note la version exacte de chaque bibliothèque, y compris celles dont dépendent les nôtres.",
        "Résultat : tout le monde travaille avec le même environnement.",
    ],
    [  # 7. config.yaml
        "Ensuite, la configuration. Tous les réglages sont dans un seul fichier, en dehors du code.",
        "D'abord, où sont les données, et quelle colonne il faut prédire.",
        "Puis la part du jeu de test, vingt pour cent, et la graine aléatoire : elle fige le hasard, pour que chacun obtienne le même découpage.",
        "L'adresse du serveur MLflow.",
        "Et enfin, les réglages à essayer pour le modèle. Ici, null veut dire : pas de limite.",
    ],
    [  # 8. config.py
        "Ce petit module lit la configuration.",
        "Une ligne mérite qu'on s'y arrête : celle qui calcule la racine du projet.",
        "On part du fichier lui-même, et on remonte : le dossier du paquet, puis src, puis la racine.",
        "Ainsi, les chemins sont justes, que l'on travaille depuis un terminal ou depuis un notebook.",
        "Et pour lire le fichier, on utilise safe load, qui refuse d'exécuter du code caché à l'intérieur.",
    ],
    [  # 9. le noyau
        "Passons au notebook. Ouvrez-le dans VS Code, et cliquez sur « Sélectionner un noyau », en haut à droite.",
        "Choisissez « Environnements Python », puis celui du projet : venv.",
        "C'est l'étape qu'on oublie le plus souvent ! Ensuite, cliquez sur Run All, et laissez tourner.",
    ],
    [  # 10. les données
        "Voici les données. Chaque ligne est une parcelle.",
        "L'azote, le phosphore, le potassium, la température, l'humidité, le pH et la pluie.",
        "Et la dernière colonne, la culture adaptée : c'est elle que le modèle doit prédire.",
        "Deux mille deux cents parcelles, cent par culture, aucune valeur manquante : des données très propres.",
    ],
    [  # 11. le F1 macro
        "Comment saura-t-on que le modèle est bon ? On le décide avant de modéliser.",
        "Prenons le riz. La précision : parmi les parcelles prédites « riz », combien le sont vraiment ?",
        "Le rappel : parmi les vraies parcelles de riz, combien en a-t-on trouvé ?",
        "Le score F1 combine les deux. Et le F1 macro fait la moyenne sur les vingt-deux cultures : chacune compte autant.",
    ],
    [  # 12. exploration
        "On explore ensuite les données. Dans cette figure, chaque ligne est une culture, chaque colonne une variable.",
        "Plus la couleur est marquée, plus la culture sort de l'ordinaire. Le riz, par exemple, demande beaucoup de pluie.",
        "Les profils sont bien différents : les cultures devraient être faciles à distinguer.",
        "Une seule corrélation notable entre les variables : le phosphore et le potassium.",
    ],
    [  # 13. le jeu de test
        "Voici maintenant le point le plus important : comment évaluer honnêtement ?",
        "On commence par mettre de côté vingt pour cent des parcelles : c'est le jeu de test.",
        "On le met sous clé. Il ne servira qu'une fois, tout à la fin.",
        "Le découpage est stratifié : chaque culture garde la même proportion. Il y a donc vingt parcelles de chacune dans le test.",
    ],
    [  # 14. la validation croisée
        "Alors, comment choisir un modèle sans toucher au test ? Avec la validation croisée.",
        "On découpe l'entraînement en cinq parts, qu'on appelle des plis.",
        "On entraîne sur quatre plis, et on évalue sur le cinquième. Puis on change de pli, cinq fois de suite.",
        "La moyenne des cinq scores donne une mesure fiable, et leur écart-type dit si elle est stable.",
    ],
    [  # 15. la règle
        "Retenez bien cette règle.",
        "Tous les choix se font en validation croisée. Le jeu de test ne sert qu'une fois.",
        "Si on l'utilisait pour choisir, son score deviendrait trop optimiste : il ne mesurerait plus la performance sur des données jamais vues.",
    ],
    [  # 16. un run MLflow
        "Dans le notebook, une fonction évalue chaque modèle, et enregistre le résultat dans MLflow.",
        "Start run ouvre un run : c'est la fiche d'un essai.",
        "On y range des tags, des informations libres ;",
        "des paramètres, c'est-à-dire les réglages en entrée ;",
        "et des métriques : les résultats chiffrés.",
        "On peut aussi y joindre des fichiers, qu'on appelle des artefacts.",
    ],
    [  # 17. la comparaison
        "Trois modèles sont en compétition.",
        "Les deux premiers sont sensibles aux échelles : la pluie va jusqu'à trois cents, alors que le pH ne dépasse pas dix.",
        "On ramène donc les variables à la même échelle, dans un pipeline. Ce réglage est appris sur les plis d'entraînement seulement : rien ne fuit du pli d'évaluation.",
        "Résultat : la forêt aléatoire l'emporte, avec un F1 macro de 99,4 pour cent.",
    ],
    [  # 18. le réglage
        "On règle ensuite la forêt : combien d'arbres, et de quelle profondeur ?",
        "Douze combinaisons, chacune évaluée sur les mêmes cinq plis.",
        "Avec des arbres trop peu profonds, le score chute. Au-delà, tout se vaut presque.",
        "On retient la meilleure : deux cents arbres, sans limite de profondeur.",
    ],
    [  # 19. l'évaluation finale
        "Le modèle est choisi. On peut enfin ouvrir le jeu de test.",
        "Sur quatre cent quarante parcelles, deux erreurs seulement : 99,5 pour cent de bonnes réponses.",
        "Un blackgram, une sorte de haricot, pris pour du maïs ; et une parcelle de riz prise pour du jute.",
        "C'est cohérent avec la validation croisée : le modèle tient ses promesses.",
    ],
    [  # 20. l'importance des variables
        "Quelles variables le modèle utilise-t-il le plus ? La pluie et l'humidité, puis le potassium et le phosphore.",
        "Ce sont elles qu'il faudra surveiller en priorité, quand le modèle sera en service.",
    ],
    [  # 21. MLflow : les runs
        "Retournons dans MLflow. Une nouvelle expérience est apparue : ouvrons-la.",
        "Elle contient cinq runs : les trois modèles comparés, le réglage, et le modèle final.",
    ],
    [  # 22. MLflow : comparer
        "Cochons les trois modèles, puis cliquons sur Compare.",
        "Plus bas dans la page, leurs scores s'affichent côte à côte, sans rien relancer.",
    ],
    [  # 23. MLflow : le modèle final
        "Ouvrons maintenant le modèle final. En descendant, on trouve ses résultats sur le test, et ses paramètres.",
        "Dans l'onglet Artifacts, on retrouve les fichiers enregistrés : ici, la matrice de confusion.",
        "Dans six mois, on saura encore exactement ce qui a été essayé, et avec quels résultats.",
    ],
    [  # 24. les pièges
        "Trois erreurs reviennent souvent.",
        "Module not found : le notebook n'utilise pas le bon noyau. Choisissez celui du projet.",
        "Connection refused : le serveur MLflow est arrêté. Relancez-le dans le second terminal.",
        "Address already in use : le port est déjà pris. Choisissez-en un autre, et reportez-le dans la configuration.",
    ],
    [  # 25. conclusion
        "Récapitulons. Un environnement identique pour tous, et des réglages rassemblés dans un seul fichier.",
        "Un jeu de test utilisé une seule fois, et des essais tous enregistrés.",
        "Mais nous avons fait une hypothèse, sans le dire : que les données sont correctes.",
        "Que se passerait-il avec un pH de vingt-cinq, ou une colonne manquante ?",
        "C'est l'objet de l'étape un : la validation des données.",
        "D'ici là, faites les manipulations du manuel, et répondez à ses questions. À bientôt !",
    ],
]

if __name__ == "__main__":
    synthese(SEQUENCES, ICI)
