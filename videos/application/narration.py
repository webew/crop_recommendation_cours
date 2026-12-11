"""La narration de la vidéo « L'application » : ce qu'elle fait, comment elle est construite, comment s'en servir
(la voix : voir ../outils_narration.py). À voir avant la séance 1, après l'introduction et l'installation.

    uv run --no-project --with azure-cognitiveservices-speech --with edge-tts --with av --with numpy python narration.py
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_narration import synthese  # noqa: E402

SEQUENCES = [
    [  # 0. ouverture
        "Dans l'introduction, vous avez suivi la coopérative agricole et son modèle.",
        "Voici l'application que vous aurez construite à la fin du cours.",
        "Nous allons voir ce qu'elle fait, comment elle est construite, et comment on s'en sert.",
    ],
    [  # 1. ce qu'elle fait
        "Ce qu'elle fait, d'abord. On lui donne sept mesures d'une parcelle :",
        "l'azote, le phosphore et le potassium du sol ; la température, l'humidité, le pH, et la pluie.",
        "Elle répond par une culture, parmi vingt-deux. Ici : du riz.",
    ],
    [  # 2. trois usages
        "Autour de cette réponse, il y a trois activités.",
        "Entraîner : fabriquer un modèle, et choisir le meilleur.",
        "Servir : répondre aux demandes, à tout moment.",
        "Et surveiller : vérifier que les demandes ressemblent toujours aux données d'apprentissage.",
    ],
    [  # 3. les points d'entrée
        "Chaque activité a ses commandes. Pour entraîner : tune, train et promote.",
        "Pour servir : l'API, un service web qui tourne en permanence.",
        "Pour surveiller : simulate, qui envoie de fausses demandes, et drift, qui les compare aux données d'apprentissage.",
    ],
    [  # 4. le socle commun
        "Ces six programmes ne repartent pas de zéro. Ils s'appuient sur un socle commun, de cinq modules Python.",
        "config lit les réglages. validation contrôle les données. data les charge et les découpe.",
        "tracking enregistre les essais dans MLflow. Et monitoring tient le journal des demandes.",
        "Chaque commande importe les modules dont elle a besoin. Le même code sert partout : on ne le recopie jamais.",
    ],
    [  # 5. les ressources
        "En dessous, les ressources. Deux fichiers de réglages, écrits en YAML.",
        "Le fichier de données, versionné.",
        "Le serveur MLflow, avec sa base de données, qui garde tous les essais.",
        "Et le journal des demandes reçues par l'API.",
    ],
    [  # 6. démarrer les services
        "Passons à la pratique. Tout commence par une commande : docker compose up.",
        "Elle démarre trois services, chacun dans son conteneur : la base de données, le serveur MLflow, et l'API.",
        "Mais l'API s'arrête aussitôt. Normal : il n'y a encore aucun modèle à servir.",
    ],
    [  # 7. tune
        "Fabriquons-en un. uv run tune essaie douze combinaisons de réglages pour la forêt aléatoire,",
        "et il affiche la meilleure : deux cents arbres, sans limite de profondeur.",
        "C'est elle qu'on inscrit dans le fichier de configuration.",
    ],
    [  # 8. train
        "uv run train entraîne alors le modèle avec ces réglages.",
        "Il le mesure deux fois : en validation croisée, puis sur un jeu de test, mis de côté.",
        "Et tout est enregistré dans MLflow : c'est un run.",
    ],
    [  # 9. le run dans MLflow
        "Ouvrons le run dans MLflow. On y trouve les réglages, et les scores.",
        "Mais aussi deux étiquettes précieuses : l'empreinte des données, et le commit du code.",
        "Dans six mois, on saura encore exactement d'où vient ce modèle.",
    ],
    [  # 10. promote
        "Ce modèle n'est encore qu'un candidat. uv run promote le compare au modèle en service, le champion.",
        "Il n'y en a pas encore : le candidat devient la version un, et il reçoit l'étiquette champion.",
        "Plus tard, un nouveau candidat ne prendra sa place que s'il fait mieux.",
    ],
    [  # 11. l'API démarre
        "Relançons l'API. Au démarrage, elle demande à MLflow quelle version porte l'étiquette champion, et elle la charge.",
        "Cette fois, elle reste en marche.",
    ],
    [  # 12. interroger l'API
        "Interrogeons-la, comme le ferait l'application de la coopérative.",
        "On envoie les sept mesures. Réponse : du riz, avec le numéro de la version qui a répondu.",
        "L'API a sa documentation interactive : on peut l'essayer directement dans le navigateur.",
    ],
    [  # 13. donnée invalide
        "Et le capteur en panne, avec son pH de quinze ?",
        "L'API refuse : erreur quatre cent vingt-deux. Elle précise même quelle valeur pose problème.",
        "Le modèle n'est jamais appelé. C'est la validation des données, à l'entrée.",
    ],
    [  # 14. le journal
        "Chaque prédiction réussie laisse une trace : une ligne dans le journal.",
        "La date, les sept mesures, la culture prédite, et la version du modèle.",
    ],
    [  # 15. simulate
        "Pour surveiller, il faut du trafic. uv run simulate envoie deux cents demandes à l'API.",
        "Ici, le scénario région chaude : des parcelles plus chaudes de dix degrés. Vous le reconnaissez ?",
    ],
    [  # 16. drift
        "uv run drift compare alors le journal aux données d'apprentissage, variable par variable.",
        "Verdict : la température a dérivé. Les six autres mesures, non.",
        "C'est le data drift de l'introduction, détecté sans connaître la bonne réponse.",
    ],
    [  # 17. le rapport
        "Un rapport accompagne le verdict. Pour chaque mesure, il place les deux distributions côte à côte.",
        "Superposons-les, pour la température : les demandes reçues sont nettement décalées vers la droite.",
    ],
    [  # 18. la boucle
        "Et ensuite ? On collecte de nouvelles données, avec la bonne réponse.",
        "On relance train, puis promote. Si le nouveau modèle fait mieux, il devient champion,",
        "et l'API le charge à son redémarrage. La boucle est bouclée.",
    ],
    [  # 19. le plan
        "Tout cela, vous allez le construire pièce par pièce.",
        "La phase un rend le projet reproductible : la configuration, la validation, les données versionnées, les tests, et l'entraînement.",
        "La phase deux suit les essais, choisit le modèle, et le sert. La phase trois le surveille, et le livre.",
        "Et tout commence par un simple notebook. Rendez-vous à l'étape zéro !",
    ],
]

if __name__ == "__main__":
    synthese(SEQUENCES, ICI)
