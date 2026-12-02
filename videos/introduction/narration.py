"""La narration de la vidéo d'introduction « Qu'est-ce que le MLOps ? » (la voix : voir ../outils_narration.py).

    uv run --no-project --with azure-cognitiveservices-speech --with edge-tts --with av --with numpy python narration.py
"""
import sys
from pathlib import Path

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_narration import synthese  # noqa: E402

SEQUENCES = [
    [  # 0. la question
        "Imaginez : votre modèle donne 99,5 pour cent de bonnes réponses.",
        "Le travail est terminé ? Pas tout à fait.",
        "Que peut-il lui arriver, une fois sorti de votre ordinateur ?",
        "C'est toute la question du MLOps.",
    ],
    [  # 1. la coopérative
        "Prenons un cas concret. Une coopérative agricole veut conseiller ses agriculteurs.",
        "Pour chaque parcelle, elle dispose de sept mesures du sol et du climat.",
        "Le modèle, lui, recommande une culture, parmi vingt-deux.",
        "Il a été mis au point dans un notebook. Suivons-le pendant quelques saisons.",
    ],
    [  # 2. chez moi, ça marche
        "Premier incident, avant même la mise en service.",
        "Un collègue relance le notebook sur son ordinateur… et il obtient un autre résultat.",
        "Pourtant, il a exactement le même code ! Alors, que s'est-il passé ?",
    ],
    [  # 3. les trois ingrédients
        "Un modèle, c'est comme un gâteau : la recette ne suffit pas.",
        "Il y a le code : c'est la recette.",
        "Il y a les données : ce sont les ingrédients. Si le fichier a été corrigé entre-temps, le modèle change.",
        "Et il y a l'environnement : c'est le four. Avec d'autres versions des bibliothèques, le résultat peut changer aussi.",
        "Pour refaire le même modèle, il faut retrouver les trois.",
    ],
    [  # 4. tout ce qui entoure le notebook
        "Le notebook n'est donc qu'une petite pièce d'un ensemble.",
        "Autour de lui, il faut des données versionnées, et validées ; une configuration ; un environnement reproductible ;",
        "le suivi des essais, le choix du modèle, un service pour l'interroger ;",
        "une surveillance, et des tests.",
        "Tout ce qui entoure le notebook, c'est le MLOps.",
    ],
    [  # 5. la définition
        "MLOps, pour Machine Learning Operations : ce sont des pratiques qui rendent un projet",
        "reproductible : on peut refaire le même modèle ;",
        "traçable : on sait d'où il vient ;",
        "vérifié : les erreurs se voient tôt ;",
        "et déployable : d'autres applications peuvent s'en servir, et on le met à jour sans crainte.",
    ],
    [  # 6. la mise en service
        "La coopérative met son modèle en service.",
        "Un agriculteur envoie ses sept mesures, et il reçoit une réponse : du riz.",
        "Tout va bien. Mais essayons la même parcelle, avec une température de cinquante-huit degrés.",
        "Le modèle répond encore : du riz. Sans hésiter.",
        "Il n'a pourtant jamais rien vu au-delà de quarante-quatre degrés. Retenez-le : un modèle répond toujours, même quand il ne sait pas.",
    ],
    [  # 7. la donnée invalide
        "Au printemps, un capteur tombe en panne. Il envoie un pH de quinze.",
        "Or, le pH va de zéro à quatorze : cette valeur est impossible.",
        "La solution est simple : une règle, à l'entrée, qui rejette la demande. C'est la validation des données.",
        "Elle regarde les demandes une par une, et elle arrête l'impossible.",
        "Mais elle n'arrête pas l'inhabituel. Et c'est là que les vraies difficultés commencent.",
    ],
    [  # 8. la carte
        "Pour comprendre la suite, dessinons une carte. De gauche à droite, la température ; de bas en haut, la pluie.",
        "Chaque point est une parcelle. En vert, celles où le riz convient ; en jaune, celles où c'est le maïs.",
        "En apprenant, le modèle trace une frontière entre les deux.",
        "Au-dessus de la ligne, il répond : riz. En dessous, il répond : maïs.",
        "Gardez cette image en tête : elle va nous servir deux fois.",
    ],
    [  # 9. data drift
        "En été, la coopérative accueille une nouvelle région, plus chaude de dix degrés.",
        "Regardez les parcelles : elles glissent toutes vers la droite.",
        "La frontière, elle, n'a pas bougé. Ce sont les points qui se sont déplacés.",
        "C'est le data drift, la dérive des données : les entrées ne ressemblent plus à celles de l'apprentissage.",
    ],
    [  # 10. l'élève, chapitre non étudié
        "C'est comme un élève, interrogé sur un chapitre qu'il n'a pas étudié.",
        "Il répondra peut-être juste. Mais plus rien ne le garantit.",
    ],
    [  # 11. détecter le data drift
        "Comment s'en apercevoir ? En comparant deux populations.",
        "En bleu, les températures vues à l'entraînement. En orange, celles des demandes reçues.",
        "Les deux bosses ne se superposent plus : l'alerte est donnée.",
        "Et remarquez bien : on n'a pas eu besoin de connaître la bonne réponse. Les entrées suffisent, donc on s'en aperçoit vite.",
    ],
    [  # 12. dérive n'est pas erreur
        "Attention à une idée fausse : une dérive ne veut pas dire que le modèle se trompe.",
        "Avec dix degrés de plus, notre modèle recommande les mêmes cultures, 99 fois sur cent.",
        "A-t-il raison ? Personne ne le sait. Ce qu'on a perdu, c'est la garantie : il travaille en terrain inconnu.",
    ],
    [  # 13. concept drift
        "L'année suivante, changement de décor : l'eau est rationnée, on ne peut plus irriguer.",
        "Les parcelles sont les mêmes. Même sol, même température, même pluie.",
        "Mais sans irrigation, le riz ne convient plus à certaines d'entre elles. La bonne réponse, désormais, c'est le maïs.",
        "Cette fois, les points n'ont pas bougé. C'est la vraie frontière qui s'est déplacée.",
        "Et le modèle, lui, utilise toujours l'ancienne. Entre les deux lignes, il se trompe.",
        "C'est le concept drift : la relation entre les mesures et la bonne réponse a changé.",
    ],
    [  # 14. l'élève, barème modifié
        "Reprenons notre élève. Il a bien appris, et ses réponses n'ont pas changé.",
        "Mais le barème, lui, a été modifié en cours d'année. Ce qui était juste hier est faux aujourd'hui.",
    ],
    [  # 15. la vérité terrain arrive tard
        "Et comment s'en apercevoir ? Les entrées sont identiques : comparer les populations ne montre rien.",
        "Il faut connaître la bonne réponse. Suivons le calendrier.",
        "En avril, le modèle recommande. En mai, on sème. En septembre, on récolte.",
        "Et c'est seulement là qu'on découvre si la culture était adaptée. Cinq mois plus tard !",
        "Cette bonne réponse, constatée sur place, s'appelle la vérité terrain. Comme elle arrive tard, on surveille d'abord les entrées.",
    ],
    [  # 16. côte à côte
        "Mettons les deux dérives côte à côte.",
        "Data drift : les points bougent. Cela se voit vite, dans les entrées.",
        "Concept drift : la frontière bouge. Cela se voit tard, grâce à la vérité terrain.",
        "Et les deux peuvent très bien arriver en même temps.",
    ],
    [  # 17. quiz 1, question (silence après)
        "À vous de jouer ! Trois situations. À chaque fois : data drift, concept drift, ou ni l'un ni l'autre ?",
        "Première situation. Des agriculteurs de montagne rejoignent la coopérative. Leurs parcelles sont plus froides.",
    ],
    [  # 18. quiz 1, réponse
        "Data drift ! Les entrées changent : ces parcelles ne ressemblent pas à celles de l'apprentissage.",
    ],
    [  # 19. quiz 2, question (silence après)
        "Deuxième situation. Une nouvelle maladie frappe le maïs. Sur des parcelles identiques, il ne pousse plus.",
    ],
    [  # 20. quiz 2, réponse
        "Concept drift ! Les mesures sont les mêmes, mais la bonne réponse a changé.",
    ],
    [  # 21. quiz 3, question (silence après)
        "Troisième situation. Un capteur envoie une humidité de cent quarante pour cent.",
    ],
    [  # 22. quiz 3, réponse
        "Ni l'un ni l'autre ! C'est une valeur impossible, donc une donnée invalide. La validation la rejette.",
    ],
    [  # 23. réagir
        "Une dérive est détectée. Que fait-on ? On réentraîne le modèle, bien sûr.",
        "Mais pas avec les demandes reçues : elles ne contiennent pas la bonne réponse !",
        "Il faut d'abord collecter de nouvelles données, avec la culture réellement adaptée.",
        "Ensuite seulement, on réentraîne, on compare avec l'ancien modèle, et on garde le meilleur.",
    ],
    [  # 24. la boucle
        "On obtient une boucle. Des données, qu'on valide ;",
        "un entraînement, puis le choix du meilleur modèle ;",
        "sa mise en service, et sa surveillance.",
        "Et dès que quelque chose change, on recommence.",
        "Un modèle n'est jamais terminé. C'est l'idée la plus importante de cette vidéo.",
    ],
    [  # 25. le plan du cours
        "Dans ce cours, vous allez construire cette boucle, en trois phases.",
        "D'abord, un projet reproductible : l'environnement, les données, le code et les tests.",
        "Puis, suivre les essais, choisir un modèle, et le servir.",
        "Enfin, aller vers la production : surveiller, livrer, automatiser.",
        "Et tout commence par un simple notebook. Rendez-vous à l'étape zéro !",
    ],
]

if __name__ == "__main__":
    synthese(SEQUENCES, ICI)
