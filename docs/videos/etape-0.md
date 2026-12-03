# Vidéo — Étape 0 : point de départ

**Durée visée** : 15 à 18 minutes
**Prérequis** : vidéo d'introduction (démarche MLOps, installation, navigation entre les étapes)
**Manuel** : section « Étape 0 : point de départ »

**Objectifs** : à la fin de la vidéo, l'étudiant sait :
- installer l'environnement de l'étape et démarrer MLflow ;
- expliquer le rôle de `pyproject.toml`, `uv.lock` et `config/config.yaml` ;
- dérouler la démarche de modélisation du notebook et justifier le protocole d'évaluation ;
- retrouver et comparer les runs dans l'interface MLflow.

**À préparer avant l'enregistrement**
- Dépôt sur `etape-0` (`git checkout -f etape-0`), `uv sync` déjà fait une fois pour que l'installation à l'écran soit rapide.
- Supprimer `mlflow.db` et `mlruns/` pour partir d'une interface MLflow vide.
- Mettre VS Code en thème clair, police agrandie (zoom +2), barre latérale avec l'explorateur ouvert.
- Fermer les notifications du système.

**Conventions** : « À l'écran » décrit ce qui est montré ; « Voix » est le texte à dire (ou à donner à un outil de synthèse vocale). Les durées sont indicatives.

---

## 1. Ouverture — 0:00 (1 min)

**À l'écran** : diapositive de titre « Étape 0 : point de départ », puis schéma de la chaîne complète (données → modèle → API → surveillance), avec la case « notebook » mise en évidence.

**Voix** :
> Bienvenue dans cette première étape. Notre objectif dans ce cours : recommander une culture parmi vingt-deux, à partir de sept mesures du sol et du climat, puis industrialiser cette démarche, étape par étape.
>
> L'étape 0, c'est le point de départ : une démarche de modélisation complète et correcte, réalisée dans un notebook, avec chaque essai enregistré dans MLflow. Toutes les étapes suivantes vont industrialiser cette démarche, sans la changer. Il est donc important de bien la comprendre maintenant.
>
> Au programme : on installe l'étape, on regarde les fichiers du projet, on déroule le notebook, et on explore les résultats dans MLflow.

---

## 2. Passer à l'étape — 1:00 (2 min)

**À l'écran** : terminal intégré de VS Code.

```bash
git checkout -f etape-0
uv sync
```

**Voix** :
> On commence par se placer sur l'étape 0 avec `git checkout`. Puis `uv sync` crée l'environnement virtuel du projet, le dossier `.venv`, et y installe toutes les bibliothèques.

**À l'écran** : montrer le dossier `.venv` apparu dans l'explorateur.

> Un environnement virtuel, c'est un Python et des bibliothèques propres au projet, isolés du reste de la machine. Deux projets peuvent ainsi utiliser des versions différentes d'une même bibliothèque sans se gêner.

**À l'écran** : ouvrir un second terminal (bouton « + » du terminal), lancer le serveur.

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
```

**Voix** :
> Dans un second terminal, que l'on laisse ouvert, on démarre le serveur MLflow. Les runs seront enregistrés dans une base SQLite, le fichier `mlflow.db`. On utilise le port 5001, car le 5000 est souvent occupé, par AirPlay sur macOS par exemple.

**À l'écran** : ouvrir <http://127.0.0.1:5001> dans le navigateur : interface vide.

> L'interface est disponible à cette adresse. Pour l'instant, elle est vide : c'est le notebook qui va la remplir.

---

## 3. Les fichiers du projet — 3:00 (3 min)

### `pyproject.toml` et `uv.lock`

**À l'écran** : ouvrir `pyproject.toml`, surligner la liste `dependencies` et un `>=`. Puis ouvrir `uv.lock`, faire défiler rapidement, rechercher `name = "mlflow"` pour montrer la version exacte.

**Voix** :
> `pyproject.toml` donne l'identité du projet et ses dépendances, avec seulement une version minimale : « au moins telle version ». Deux installations faites à des dates différentes pourraient donc obtenir des versions différentes.
>
> C'est le rôle de `uv.lock`, le fichier de verrouillage : il note la version exacte de chaque bibliothèque, y compris celles dont dépendent nos bibliothèques. Avec lui, tous les postes ont exactement le même environnement. On ne le modifie jamais à la main : c'est uv qui le tient à jour.

### `config/config.yaml`

**À l'écran** : ouvrir `config/config.yaml`, surligner successivement chaque bloc.

**Voix** :
> Tous les réglages du projet sont rassemblés dans ce fichier YAML, un format texte organisé par indentation. C'est ce qu'on appelle une configuration externalisée : on change un réglage sans toucher au code, et chaque réglage n'est écrit qu'à un seul endroit.
>
> Le bloc `dataset` indique où sont les données et quelle colonne prédire. Le bloc `split` fixe la part du jeu de test, 20 %, et la graine aléatoire, 42. La graine fige le hasard : tout le monde obtient exactement le même découpage. Le bloc `mlflow` donne l'adresse du serveur. Et `tuning` décrit la recherche d'hyperparamètres : cinq plis de validation croisée, la mesure F1 macro, et les combinaisons à essayer. Notez `null` : c'est l'équivalent de `None` en Python.

### `config.py`

**À l'écran** : ouvrir `src/crop_recommendation_tp/config.py`. Afficher à côté (schéma ou explorateur déplié) l'arborescence `racine / src / crop_recommendation_tp / config.py`, avec les flèches `parents[0]`, `parents[1]`, `parents[2]`.

**Voix** :
> Ce petit module lit la configuration. La ligne importante est celle de `ROOT`. `__file__` contient le chemin de ce fichier lui-même. On remonte de trois niveaux : `parents[0]`, c'est le dossier du paquet, `parents[1]`, c'est `src`, et `parents[2]`, la racine du projet.
>
> Grâce à cela, les chemins de la configuration fonctionnent quel que soit l'endroit d'où l'on lance le code : terminal, notebook ou tests.
>
> Dernier détail : on utilise `yaml.safe_load` et pas `yaml.load`. `safe_load` refuse d'exécuter du code qui serait caché dans le fichier : c'est une bonne pratique de sécurité.
>
> Ce code est un paquet Python, installé par `uv sync` : c'est pour ça que le notebook peut l'importer directement.

---

## 4. Le notebook — 6:00 (7 min)

**À l'écran** : ouvrir `notebooks/01_demarche_modelisation.ipynb`. Cliquer sur *Sélectionner un noyau* → *Environnements Python* → `.venv`. Lancer *Run All*.

**Voix** :
> Ouvrons maintenant le notebook. Première chose : choisir le noyau `.venv` du projet. Si on oublie, on obtient une erreur `ModuleNotFoundError` à l'import du paquet. Puis *Run All* : l'exécution dure une quinzaine de secondes. Pendant ce temps, parcourons la démarche.

### Données, objectif et qualité (sections 1 et 2)

**À l'écran** : faire défiler sections 1 et 2, s'arrêter sur le tableau des effectifs.

**Voix** :
> Sept variables : l'azote, le phosphore et le potassium du sol, la température, l'humidité, le pH et les précipitations. Et une cible : la culture, parmi vingt-deux.
>
> Avant même de modéliser, on choisit la mesure de succès : le F1 macro. Le F1 d'une culture combine la précision — parmi les parcelles prédites « riz », combien le sont vraiment — et le rappel — parmi les vraies parcelles de riz, combien ont été trouvées. Le F1 macro fait la moyenne sur les vingt-deux cultures, chacune avec le même poids. L'accuracy seule pourrait masquer un modèle qui ignore les cultures rares.
>
> Côté qualité : 2 200 lignes, exactement 100 par culture, aucune valeur manquante.

### Analyse exploratoire (section 3)

**À l'écran** : s'arrêter sur les profils par culture puis la matrice de corrélation, entourer la case `P`–`K`.

**Voix** :
> L'analyse exploratoire montre des cultures bien séparées les unes des autres. Une seule corrélation notable : entre le phosphore et le potassium.

### Le protocole d'évaluation (section 4)

**À l'écran** : s'arrêter sur la cellule `train_test_split` / `StratifiedKFold`. Puis schéma animé : les données → 80 % entraînement / 20 % test mis de côté (cadenas) ; l'entraînement découpé en 5 plis, chaque pli servant tour à tour à l'évaluation.

**Voix** :
> C'est la section la plus importante. On fixe le protocole d'évaluation avant toute modélisation.
>
> D'abord, `train_test_split` met de côté 20 % des lignes : le jeu de test. Il ne servira qu'une seule fois, à la toute fin. Avec `stratify`, chaque culture garde la même proportion dans les deux jeux : exactement vingt parcelles par culture dans le test.
>
> Ensuite, la validation croisée. Le jeu d'entraînement est découpé en cinq plis. On entraîne cinq fois, en gardant à chaque fois un pli différent pour évaluer, et on fait la moyenne des cinq scores. On obtient une mesure fiable, plus un écart-type qui indique sa stabilité, sans toucher au jeu de test. On mélange les lignes avant de découper, car le fichier est rangé par culture.

**À l'écran** : encadré plein écran avec la règle.

> Retenez cette règle essentielle : tous les choix — le modèle, les hyperparamètres — se font sur le score de validation croisée. Le test sert une seule fois. S'il servait à choisir, son score deviendrait trop optimiste : il ne mesurerait plus la performance sur des données jamais vues.

### La fonction `evaluer`

**À l'écran** : s'arrêter sur la fonction `evaluer`, surligner `with mlflow.start_run(...)`, puis `set_tag`, `log_params`, `log_metrics`.

**Voix** :
> Pour comparer les modèles, on utilise la fonction `evaluer`. Elle calcule les scores en validation croisée, puis les enregistre dans MLflow.
>
> Un peu de vocabulaire MLflow. Un run, c'est un entraînement enregistré. Il regroupe des paramètres, les réglages en entrée ; des métriques, les résultats chiffrés ; des tags, des informations libres ; et des artefacts, des fichiers comme des figures ou des rapports. Les runs sont rangés dans des expériences.
>
> Tout ce qui est enregistré à l'intérieur du bloc `with mlflow.start_run` est rattaché au run, qui se ferme automatiquement à la sortie du bloc.

### Comparaison, réglage, évaluation finale (sections 5 à 7)

**À l'écran** : s'arrêter sur `make_pipeline(StandardScaler(), LogisticRegression(...))`, puis sur le tableau de comparaison des modèles, puis sur le résultat final.

**Voix** :
> Trois modèles sont comparés : la régression logistique, les k plus proches voisins et la forêt aléatoire. Les deux premiers sont sensibles à l'échelle des variables — les précipitations montent jusqu'à 300, le pH jusqu'à 10. On les met donc à l'échelle avec `StandardScaler`, placé dans un pipeline. Ainsi, la mise à l'échelle est apprise uniquement sur les plis d'entraînement : aucune information du pli d'évaluation ne fuit dans l'entraînement.
>
> La forêt aléatoire l'emporte, avec un F1 macro de 0,9937. Le réglage des hyperparamètres retient 200 arbres de profondeur illimitée : 0,9943.
>
> Et seulement maintenant, on utilise le jeu de test, une seule fois : accuracy de 0,9955, soit deux erreurs sur 440 parcelles.

### Importance des variables et conclusions (sections 8 et 9)

**À l'écran** : graphique d'importance des variables, puis la feuille de route en conclusion.

**Voix** :
> Les variables les plus utilisées par le modèle sont les précipitations, l'humidité, le potassium et le phosphore.
>
> La conclusion du notebook donne la feuille de route : chaque partie de cette démarche va devenir un composant de l'application. C'est tout l'objet des étapes suivantes.

---

## 5. Explorer les résultats dans MLflow — 13:00 (3 min)

**À l'écran** : navigateur, <http://127.0.0.1:5001>, rafraîchir.

1. Ouvrir l'expérience `crop-recommendation-exploration` : montrer les cinq runs.
2. Cocher les trois runs « comparaison » → *Compare* → montrer `cv_f1_macro_mean`.
3. Revenir, ouvrir le run « modèle final » → onglet *Overview* : `test_accuracy` = 0,9955.
4. Onglet *Artifacts* : ouvrir la matrice de confusion, le rapport de classification, l'importance des variables.

**Voix** :
> Retournons dans MLflow. L'expérience `crop-recommendation-exploration` contient maintenant cinq runs : les trois modèles comparés, le réglage, et le modèle final.
>
> Cochons les trois runs de comparaison et cliquons sur *Compare* : on retrouve côte à côte les scores de validation croisée, sans avoir à relancer quoi que ce soit.
>
> Ouvrons le run du modèle final : on y trouve l'accuracy sur le test, 0,9955. Et dans l'onglet *Artifacts*, les fichiers enregistrés : la matrice de confusion — on y voit les deux seules erreurs —, le rapport de classification et l'importance des variables.
>
> C'est l'intérêt de MLflow : chaque essai est tracé, avec ses réglages, ses résultats et ses fichiers. On peut revenir dessus à tout moment.

---

## 6. Pièges fréquents — 16:00 (1 min)

**À l'écran** : tableau du manuel.

| Symptôme | Cause | Solution |
| --- | --- | --- |
| `ModuleNotFoundError: crop_recommendation_tp` | noyau du notebook différent de `.venv` | choisir le noyau `.venv`, relancer |
| `Connection refused` | serveur MLflow arrêté | démarrer le serveur dans un second terminal |
| `Address already in use` | port 5001 occupé | autre port (`--port 5003`), à reporter dans `mlflow.tracking_uri` |

**Voix** :
> Trois erreurs reviennent souvent. `ModuleNotFoundError` : le notebook n'utilise pas le bon noyau, choisissez `.venv`. `Connection refused` : le serveur MLflow n'est pas démarré. `Address already in use` : le port 5001 est déjà pris ; utilisez-en un autre, et reportez-le dans le fichier de configuration.

---

## 7. Conclusion — 17:00 (1 min)

**À l'écran** : diapositive récapitulative, puis la question « Et si on relançait ce notebook dans six mois ? », puis le titre de l'étape suivante.

**Voix** :
> Récapitulons. Nous avons un environnement reproductible grâce à uv et `uv.lock`, des réglages rassemblés dans `config.yaml`, une démarche de modélisation rigoureuse avec un jeu de test utilisé une seule fois, et des essais tracés dans MLflow.
>
> Mais cette démarche fait une hypothèse silencieuse : que les données sont correctes. Et si demain le fichier arrivait avec une colonne manquante, ou un pH de 25 ? C'est l'objet de l'étape 1 : la validation des données.
>
> Avant de passer à la suite, faites les manipulations de cette étape et répondez aux questions de compréhension du manuel.

---

## Notes de montage

- **Schémas à préparer** : chaîne complète (section 1), arborescence `parents[...]` (section 3), découpage train/test et validation croisée en 5 plis (section 4), encadré « règle du jeu de test » (section 4).
- **Chapitres** à placer dans la vidéo (repères ci-dessus) pour la navigation.
- **Pendant le *Run All***, couper au montage l'attente si l'exécution est plus longue que la narration.
- **Chiffres à vérifier** à l'enregistrement : 0,9937, 0,9943, 0,9955, deux erreurs sur 440. Ils dépendent des versions des bibliothèques ; s'ils diffèrent, corriger la narration et le manuel.
