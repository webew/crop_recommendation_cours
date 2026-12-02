"""La narration de la vidéo « Installation et étapes » (la voix : voir ../outils_narration.py).

    uv run --no-project --with azure-cognitiveservices-speech --with edge-tts --with av --with numpy python narration.py
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_narration import synthese  # noqa: E402

SEQUENCES = [
    [  # 0. ouverture
        "Avant de commencer le cours, préparons votre poste.",
        "Nous verrons ensuite comment passer d'une étape à l'autre, sans rien casser.",
    ],
    [  # 1. les outils
        "Trois outils suffisent pour commencer.",
        "Git garde l'historique du projet.",
        "uv installe Python et les bibliothèques.",
        "Et VS Code est l'éditeur : il sert à lire le code, et à exécuter le notebook.",
        "Docker viendra plus tard, à l'étape sept. Inutile de l'installer maintenant.",
    ],
    [  # 2. installer
        "Sous Windows, ouvrez PowerShell, et lancez ces trois commandes. Mettez la vidéo en pause pour les recopier.",
        "Sur un Mac, il y a une commande pour Git, et une autre pour uv. VS Code, lui, se télécharge sur son site.",
    ],
    [  # 3. vérifier
        "Ensuite, fermez le terminal, et ouvrez-en un nouveau. Sans cela, les nouvelles commandes restent introuvables.",
        "Puis vérifiez : git version, et uv version.",
        "Chacune affiche un numéro ? Tout est prêt. Le vôtre peut être différent.",
    ],
    [  # 4. cloner
        "Récupérons maintenant le projet. git clone copie tout le dépôt depuis GitHub, avec son historique.",
        "Le dossier du cours est arrivé sur votre ordinateur.",
    ],
    [  # 5. VS Code
        "Ouvrez ce dossier dans VS Code, par le menu Fichier.",
        "Ajoutez trois extensions : Python, Jupyter et Ruff.",
        "Puis ouvrez un terminal, dans VS Code : il se place tout seul dans le dossier du projet.",
    ],
    [  # 6. le bon dossier
        "C'est important. Dans un autre dossier, les commandes échouent.",
        "Si vous lisez un de ces messages, vous n'êtes pas au bon endroit : rien n'est cassé.",
    ],
    [  # 7. l'album
        "Le cours compte quatorze étapes, numérotées de zéro à treize.",
        "Dans Git, chaque étape est une photo complète du projet. On appelle cela un commit.",
        "Et chaque photo porte une étiquette, qui donne le numéro de l'étape.",
    ],
    [  # 8. changer de photo
        "git checkout remplace les fichiers du dossier par ceux de la photo choisie.",
        "À l'étape zéro, le projet est petit.",
        "Passons à l'étape un : deux fichiers apparaissent, pour valider les données.",
        "On ne recopie rien à la main. C'est comme tourner les pages d'un album.",
    ],
    [  # 9. le rituel
        "À chaque étape, donc, deux commandes. git checkout, pour changer les fichiers ;",
        "puis uv sync, pour installer les bibliothèques de l'étape. Certaines étapes en ajoutent.",
        "À partir de l'étape deux, il y en a une troisième, pour récupérer les données : uv run dvc pull. Nous la préparerons ensemble à ce moment-là.",
    ],
    [  # 10. detached HEAD
        "Passons aux surprises. Première surprise : Git affiche un long message, qui parle de detached HEAD.",
        "Cela veut dire que vous regardez une photo précise, et non la dernière version du projet. C'est exactement ce qu'on veut.",
        "Ce n'est donc pas une erreur. Lisez plutôt la dernière ligne : elle confirme l'étape.",
    ],
    [  # 11. le refus
        "Deuxième surprise. Vous avez modifié un fichier, pour essayer. Puis vous voulez changer d'étape.",
        "Sans l'option f, Git refuse : il protège votre modification.",
        "Avec l'option f, comme forcer, il passe. Mais attention : votre modification est perdue.",
    ],
    [  # 12. garder son travail
        "Pour garder votre travail, copiez le fichier sous un autre nom, avant de changer d'étape.",
        "Les fichiers que vous créez, eux, restent en place. Git ne les suit pas : il les laisse tranquilles.",
    ],
    [  # 13. git diff
        "Encore une commande, très utile pour apprendre : git diff, entre deux étapes.",
        "Avec l'option stat, elle donne la liste des fichiers modifiés.",
        "Et pour un fichier précis, elle montre les lignes. Le signe plus, en vert, marque ce que l'étape ajoute : ici, une seule ligne.",
    ],
    [  # 14. le manuel
        "Un dernier conseil. Le manuel et les liens vers les vidéos n'existent pas dans les premières étapes.",
        "Gardez donc la page GitHub du cours ouverte dans votre navigateur : elle montre toujours la dernière version.",
    ],
    [  # 15. résumé
        "En résumé. Une seule fois : installer les outils, et cloner le projet.",
        "À chaque étape : git checkout, puis uv sync.",
        "Et si vous êtes perdu, relancez ces deux commandes : les fichiers du cours reviennent à l'état de l'étape.",
        "Vous êtes prêt. Rendez-vous à l'étape zéro !",
    ],
]

if __name__ == "__main__":
    synthese(SEQUENCES, ICI)
