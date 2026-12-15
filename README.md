# Recommandation de cultures : démarche MLOps

Projet support du cours : recommander une culture (22 classes) à partir de 7 mesures du sol et du climat, puis industrialiser la démarche étape par étape.

**Manuel étudiant** : [`docs/manuel_etudiant.md`](docs/manuel_etudiant.md). Notions, lecture commentée du code et manipulations, étape par étape, pour suivre le cours en autonomie.

**Vidéos** : [page des vidéos du cours](https://github.com/webew/crop_recommendation_cours/releases/tag/videos), une par étape (en cours de publication). Commencer par l'introduction : [Qu'est-ce que le MLOps ? (8 min)](https://github.com/webew/crop_recommendation_cours/releases/download/videos/introduction.mp4), puis [L'application : ce qu'elle fait, comment s'en servir (5 min)](https://github.com/webew/crop_recommendation_cours/releases/download/videos/application.mp4), puis [Installation et passage d'une étape à l'autre (4 min)](https://github.com/webew/crop_recommendation_cours/releases/download/videos/installation.mp4).

Le manuel et les liens vers les vidéos ne sont pas dans les fichiers des premières étapes : garder [la page GitHub du dépôt](https://github.com/webew/crop_recommendation_cours) ouverte dans le navigateur, elle affiche toujours la dernière version.

## Étapes

Chaque étape correspond à un commit et à une étiquette Git. Pour passer à une étape donnée :

```bash
git checkout -f etape-2     # -f : abandonne les modifications locales des fichiers suivis
uv sync                     # installe les dépendances de cette étape
uv run dvc pull             # à partir de l'étape 2 : restaure les données gérées par DVC
```

La première fois qu'on atteint l'étape 2, le stockage DVC n'existe pas encore : suivre la section « Première mise en place » avant `dvc pull`.

À partir de l'étape 16, `dvc pull` et `dvc push` utilisent le stockage S3 du serveur : tunnel SSH ouvert et identifiants dans `.dvc/config.local` (manuel, étape 16). Sans serveur, le stockage local reste utilisable : `uv run dvc pull -r local_storage`.

Les essais MLflow ne sont pas suivis par Git : ils sont conservés d'une étape à l'autre.

| Étiquette | Étape | Apport | Vidéo |
| --- | --- | --- | --- |
| `etape-0` | Point de départ | projet uv, configuration, notebook, MLflow local | [8 min](https://github.com/webew/crop_recommendation_cours/releases/download/videos/etape_0.mp4) |
| `etape-1` | Validation des données | schéma des données, fonction `validate` | |
| `etape-2` | Versionnage des données | DVC : données hors de Git, stockage local | |
| `etape-3` | Du notebook au paquet | `data.py` : chargement validé, découpage, plis de validation croisée | |
| `etape-4` | Tests et qualité du code | pytest, Ruff | |
| `etape-5` | Entraînement en script | `uv run tune`, `uv run train`, runs tracés dans MLflow | |
| `etape-6` | Intégration continue | GitHub Actions : Ruff et tests à chaque push | |
| `etape-7` | Serveur MLflow | Docker Compose : MLflow et PostgreSQL | |
| `etape-8` | Registre et promotion | `uv run promote`, alias `champion` | |
| `etape-9` | API de prédiction | FastAPI : `/health`, `/predict` | |
| `etape-10` | API en conteneur | `Dockerfile.api`, service `api` dans Docker Compose | |
| `etape-11` | Journal des requêtes | chaque prédiction enregistrée dans `logs/requests.jsonl`, base de la surveillance de la dérive | |
| `etape-12` | Surveillance de la dérive | `uv run simulate` (scénarios d'utilisateurs), `uv run drift` (Evidently : journal comparé aux données d'entraînement) | |
| `etape-13` | Image publiée et dépendances à jour | la CI publie l'image de l'API sur `ghcr.io` ; Dependabot propose les mises à jour | |
| `etape-14` | Déploiement sur un serveur | `deploy/` : les images publiées sur un VPS, Nginx en HTTPS, MLflow joint par tunnel SSH | |
| `etape-15` | Déploiement continu et sauvegardes | chaque push sur `main` déployé par la CI, retour arrière automatique ; sauvegarde quotidienne de MLflow et restauration | |
| `etape-16` | Stockage objet (S3) | Garage sur le serveur ; DVC envoie les données dans un bucket S3, par tunnel SSH ; le bucket est sauvegardé chaque nuit (rclone) | |
| `etape-17` | Surveillance du service | mesures de l'API ; `deploy/surveillance/` : Prometheus, Grafana et node-exporter, tableau de bord et cinq alertes testées | |
| `etape-18` | Dérive en production | chaque nuit, le serveur compare les requêtes aux données du champion (lues dans S3) ; rapport dans MLflow, deux alertes | |
| `etape-19` | Réentraîner sur de nouvelles données | `uv run harvest` (bilan d'une saison : concept drift) ; `promote` compare les modèles à données égales quand les données ont changé | |

## Contenu

| Élément | Rôle |
| --- | --- |
| `pyproject.toml`, `uv.lock`, `.python-version` | Projet Python et versions exactes des dépendances |
| `config/config.yaml` | Réglages : données, découpage, MLflow, hyperparamètres du modèle, grille de recherche |
| `config/schema.yaml` | Schéma des données : colonnes, types, bornes, cultures autorisées |
| `src/crop_recommendation_tp/config.py` | Lecture des fichiers YAML |
| `src/crop_recommendation_tp/validation.py` | Contrôle d'un tableau par rapport au schéma |
| `src/crop_recommendation_tp/data.py` | Chargement et validation des données, variables explicatives, découpage, plis de validation croisée, empreinte des données |
| `src/crop_recommendation_tp/tracking.py` | Connexion à MLflow, enregistrement des runs |
| `src/crop_recommendation_tp/tune.py` | Commande `tune` : recherche des hyperparamètres |
| `src/crop_recommendation_tp/train.py` | Commande `train` : entraînement et évaluation du modèle |
| `src/crop_recommendation_tp/promote.py` | Commande `promote` : choix du modèle champion |
| `src/crop_recommendation_tp/harvest.py` | Commande `harvest` : bilan d'une saison, nouvelle version étiquetée des données (manuel, étape 19) |
| `src/crop_recommendation_tp/api.py` | API de prédiction, qui sert le modèle champion |
| `src/crop_recommendation_tp/monitoring.py` | Journal des requêtes de l'API : écriture et lecture |
| `src/crop_recommendation_tp/drift_prod.py` | Commande `drift-prod` : la dérive, mesurée sur le serveur (manuel, étape 18) |
| `src/crop_recommendation_tp/metrics.py` | Mesures de l'API, publiées sur le port 8002 pour Prometheus |
| `src/crop_recommendation_tp/simulate.py` | Commande `simulate` : envoie à l'API des parcelles du jeu de test, selon un scénario |
| `src/crop_recommendation_tp/drift.py` | Commande `drift` : compare le journal aux données d'entraînement (Evidently) |
| `data/raw/crop_recommendation.csv.dvc` | Étiquette DVC des données : empreinte md5 et taille |
| `data/raw/crop_recommendation.csv` | Données (2 200 parcelles), gérées par DVC et ignorées par Git |
| `.dvc/config` | Configuration de DVC : stockage S3 par défaut (`stockage`) ; identifiants dans `.dvc/config.local`, ignoré par Git |
| `notebooks/01_demarche_modelisation.ipynb` | Démarche de modélisation, essais enregistrés dans MLflow |
| `tests/` | Tests automatisés (pytest) |
| `videos/` | Scripts qui fabriquent les vidéos du cours (voir `videos/README.md`) |
| `.vscode/settings.json` | Ruff à l'enregistrement dans VS Code |
| `.github/workflows/ci.yml` | Intégration et déploiement continus (GitHub Actions) : tests, publication des images, déploiement sur le serveur |
| `.github/dependabot.yml` | Mises à jour automatiques des dépendances, proposées en pull requests |
| `compose.yaml` | Services Docker : PostgreSQL, serveur MLflow, API |
| `compose.ghcr.yaml` | Variante : l'API vient de l'image publiée au lieu d'être construite |
| `deploy/` | Déploiement sur un serveur : `compose.yaml` (images publiées), `.env.example`, site Nginx (`nginx-crop.conf`), `deployer.sh` (lancé par la CI, retour arrière automatique), `sauvegarder.sh` et son minuteur systemd ; `garage/` : stockage objet S3 (Garage), une application à part |
| `deploy/surveillance/` | Surveillance du service, une application à part : Prometheus, Grafana, node-exporter, alertes et tableau de bord |
| `Dockerfile.mlflow`, `Dockerfile.api`, `Dockerfile.monitoring` | Images du serveur MLflow, de l'API et de la surveillance de la dérive |
| `.dockerignore` | Fichiers exclus des images (secrets, données, environnement) |
| `.env.example` | Modèle du fichier des secrets `.env` (ignoré par Git) |

## Prérequis

| Outil | Rôle |
| --- | --- |
| [Git](https://git-scm.com/) | Historique du code |
| [uv](https://docs.astral.sh/uv/) | Python, environnement virtuel et dépendances |
| [VS Code](https://code.visualstudio.com/) | Éditeur, avec les extensions *Python*, *Jupyter* et *Ruff* |
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Serveur MLflow, base PostgreSQL et API |

La version de Python (3.13) est indiquée dans `.python-version` : uv l'installe si nécessaire.

## Installation

```bash
git clone <url-du-dépôt>
cd crop_recommendation_cours
uv sync
```

`uv sync` crée l'environnement virtuel `.venv` et installe les versions exactes de `uv.lock`.

## Démarrer MLflow

Le serveur MLflow, sa base PostgreSQL et l'API tournent dans Docker (`compose.yaml`).

Première fois : créer le fichier des secrets, puis y renseigner `POSTGRES_PASSWORD`.

```bash
cp .env.example .env        # Windows (PowerShell) : Copy-Item .env.example .env
```

Démarrage :

```bash
docker compose up -d --build
docker compose ps            # les services doivent être « healthy »
```

- Interface MLflow : <http://127.0.0.1:5001> ; API : <http://127.0.0.1:8000/docs>. Les ports sont publiés sur `127.0.0.1` seulement ; les variables `MLFLOW_PORT` et `API_PORT` permettent d'en choisir d'autres.
- Au premier démarrage, le registre est vide : l'API s'arrête, avec un message qui demande de lancer `uv run train` puis `uv run promote`. La relancer ensuite avec `docker compose restart api`.
- Les essais sont conservés dans deux volumes Docker : `postgres_data` (paramètres, métriques) et `mlflow_artifacts` (modèles, figures, rapports).
- Les essais enregistrés auparavant dans le serveur local (`mlflow.db`) ne sont pas repris : relancer le notebook et `uv run train`.

| Commande | Effet |
| --- | --- |
| `docker compose ps` | État des services |
| `docker compose logs --tail 20 api` | Dernières lignes du journal d'un service |
| `docker compose restart api` | Recharger le champion dans l'API |
| `docker compose down` | Arrêt ; les essais sont conservés |
| `docker compose down -v` | Arrêt **et suppression** des essais |

## Exécuter le notebook

1. Ouvrir `notebooks/01_demarche_modelisation.ipynb` dans VS Code.
2. Choisir le noyau : *Sélectionner un noyau* → *Environnements Python* → `.venv` du projet.
3. Lancer toutes les cellules (*Run All*).
4. Dans MLflow, ouvrir l'expérience `crop-recommendation-exploration` : un run par modèle comparé, un run de réglage et un run « modèle final ».

## Données (DVC)

Le fichier de données est versionné avec DVC. Git conserve l'étiquette `data/raw/crop_recommendation.csv.dvc` ; le contenu est rangé dans le cache DVC (`.dvc/cache/`) et dans le stockage `../crop_recommendation_cours_storage`, un dossier situé à côté du dépôt.

### Première mise en place (passage à l'étape 2)

En passant de l'étape 1 à l'étape 2, Git supprime le CSV du dossier de travail : il n'est plus suivi par Git, et le stockage DVC n'existe pas encore sur le poste. Le récupérer depuis l'historique Git, puis le confier à DVC :

```bash
git show etape-1:data/raw/crop_recommendation.csv > data/raw/crop_recommendation.csv
uv run dvc add data/raw/crop_recommendation.csv
uv run dvc push
```

`dvc add` retrouve la même empreinte que l'étiquette `.dvc` : `git status` ne signale aucune modification.

### Commandes

| Commande | Effet |
| --- | --- |
| `uv run dvc status` | Compare les données à l'étiquette `.dvc` |
| `uv run dvc add <fichier>` | Calcule l'empreinte, range le fichier dans le cache, met à jour le `.dvc` |
| `uv run dvc push` | Envoie les données du cache vers le stockage |
| `uv run dvc pull` | Récupère les données décrites par les fichiers `.dvc` |
| `uv run dvc checkout --force` | Remet les données dans l'état décrit par les fichiers `.dvc`, en écrasant les modifications locales |

Contrôle : `uv run dvc status` doit afficher `Data and pipelines are up to date.`

## Contrôler les données

Le schéma `config/schema.yaml` décrit les données attendues. La fonction `validate` renvoie la liste des écarts ; une liste vide signifie des données conformes.

```bash
uv run python -c "import pandas as pd; from crop_recommendation_tp.config import load_config, load_yaml; from crop_recommendation_tp.validation import validate; c = load_config(); print(validate(pd.read_csv(c['dataset']['path']), load_yaml(c['dataset']['schema'])))"
```

Résultat attendu : `[]`.

## Entraîner un modèle

Le serveur MLflow doit être démarré.

```bash
uv run tune     # occasionnel : compare les combinaisons de tuning.param_grid en validation croisée
uv run train    # entraîne le modèle avec model.params et enregistre un run
```

1. `tune` affiche la meilleure combinaison et enregistre un run « tuning » (un run enfant par combinaison) dans l'expérience `crop-recommendation`.
2. On reporte la meilleure combinaison dans `model.params` de `config/config.yaml`, puis on commite.
3. `train` charge et valide les données, les découpe, entraîne le modèle, mesure le score en validation croisée et sur le jeu de test, puis enregistre un run.

Chaque run de `train` enregistre :

| Élément | Contenu |
| --- | --- |
| Paramètres | réglages du modèle, part du jeu de test |
| Métriques | `cv_f1_macro_mean`, `cv_f1_macro_std`, `accuracy`, `f1_macro` |
| Tags | `data_md5` (empreinte des données), `git_commit` (commit du code), `stage = candidate` |
| Artefacts | `config.yaml`, `schema.yaml`, rapport de classification, matrice de confusion, modèle |

Le suffixe `-dirty` de `git_commit` signale des modifications non commitées ; le suffixe `-modified` de `data_md5`, des données différentes de l'étiquette `.dvc`. Commiter avant d'entraîner un modèle que l'on veut garder.

## Registre et promotion

Le registre MLflow conserve les versions du modèle `crop-recommendation`. L'alias `champion` désigne la version de référence.

```bash
uv run train      # entraîne un candidat (run étiqueté stage = candidate)
uv run promote    # compare le dernier candidat au champion
```

`promote` compare le score de validation croisée (`cv_f1_macro_mean`) du dernier candidat à celui du champion :

| Situation | Résultat |
| --- | --- |
| Aucun run candidat | Message : lancer d'abord `uv run train` |
| Le candidat n'a pas la métrique | Message, aucune promotion |
| Registre sans champion | Candidat promu |
| Candidat déjà champion | Aucune action |
| Score inférieur ou égal à celui du champion | Champion conservé |
| Score strictement supérieur, ou champion sans score | Nouvelle version, qui reçoit l'alias `champion` |

### Nouvelles données

Si le candidat a été entraîné sur d'autres données que le champion (tags `data_md5` différents), leurs scores de validation croisée ne se comparent plus. `promote` relit alors, dans le cache DVC, les données de chacun et compare les deux modèles sur les lignes d'entraînement du candidat que le champion n'a jamais vues : le champion les prédit directement, le candidat en validation croisée (`cross_val_predict`). Le jeu de test n'est pas utilisé.

```bash
uv run harvest                                      # bilan de la saison : 43 parcelles de riz deviennent du maïs
uv run dvc add data/raw/crop_recommendation.csv
uv run dvc push
git commit -am "Données : bilan de la saison"
uv run train
uv run promote    # → 195 lignes : candidat 0.9933, champion 0.8953.
```

Les anciennes données doivent être dans le cache DVC du poste : sinon, `uv run dvc fetch --all-commits`. Démarche complète, mise en service et retour arrière : manuel, étape 19.

Le nom du modèle et celui de l'alias se trouvent dans la section `mlflow` de `config/config.yaml`.

Dans l'interface MLflow, l'alias se voit dans *Model registry* (barre de navigation de gauche), colonne *Aliased versions*. L'onglet *Models* d'une expérience liste les modèles enregistrés par les runs : ils n'ont jamais d'alias.

## API de prédiction

Au démarrage, l'API demande au registre la version qui porte l'alias `champion` et charge ce modèle en mémoire. Prérequis : serveur MLflow démarré et champion existant (`uv run train`, puis `uv run promote`).

L'API tourne dans le conteneur `api` (section « Démarrer MLflow ») : <http://127.0.0.1:8000/docs>. Elle joint MLflow par son nom dans le réseau Docker (`MLFLOW_TRACKING_URI=http://mlflow:5000`) ; l'option `--allowed-hosts` du serveur MLflow autorise ce nom.

Pour développer l'API sans reconstruire l'image :

```bash
docker compose stop api      # libérer le port 8000
uv run fastapi dev           # rechargement automatique à chaque modification du code
```

`fastapi dev` trouve l'application grâce à `[tool.fastapi]` dans `pyproject.toml`.

| Route | Rôle |
| --- | --- |
| `GET /health` | État de l'API, version et run du modèle chargé |
| `POST /predict` | Culture recommandée pour 7 mesures |
| `GET /docs` | Documentation interactive |

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"N": 90, "P": 42, "K": 43, "temperature": 20.8, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}'
# → {"culture": "rice", "version": "1"}
```

- Les entrées sont validées d'après `config/schema.yaml` : une valeur hors bornes ou une variable absente renvoie une erreur **422**.
- Le modèle est chargé au démarrage : après une promotion, `docker compose restart api`.
- Sans champion, l'API refuse de démarrer, avec un message qui demande de lancer `uv run train` puis `uv run promote`.

### Journal des requêtes

Chaque prédiction réussie ajoute une ligne JSON au journal : date (UTC), 7 mesures, culture prédite, version du modèle. Les requêtes rejetées (422) n'atteignent pas le modèle et ne sont pas journalisées.

| Lancement | Emplacement du journal |
| --- | --- |
| `uv run fastapi dev` | `logs/requests.jsonl` (ignoré par Git) |
| conteneur `api` | `/app/logs/requests.jsonl`, dans le volume Docker `api_logs` |

Le chemin est réglé par `monitoring.requests_log` dans `config/config.yaml` ; la variable d'environnement `REQUESTS_LOG_PATH` l'emporte.

```bash
docker compose exec api tail -n 3 logs/requests.jsonl     # dernières requêtes reçues par le conteneur
uv run python -c "from crop_recommendation_tp.config import load_config; from crop_recommendation_tp.monitoring import get_log_path, read_request_log; print(read_request_log(get_log_path(load_config())))"
```

## Surveillance de la dérive

`uv run drift` compare les 7 mesures du journal aux mêmes mesures du jeu d'entraînement, variable par variable (test de Kolmogorov-Smirnov, avec Evidently). Il écrit un rapport HTML et se termine avec le code 1 en cas de dérive, 0 sinon.

```bash
docker compose exec api rm -f logs/requests.jsonl           # vider le journal du conteneur
uv run simulate --scenario region-chaude                      # 200 requêtes envoyées à l'API
docker compose cp api:app/logs/requests.jsonl logs/           # copier le journal sur le poste
uv run drift                                                  # → temperature : DÉRIVE
```

| Scénario | Requêtes envoyées | Résultat de `uv run drift` |
| --- | --- | --- |
| `normal` | parcelles du jeu de test | pas de dérive |
| `region-chaude` | température + 10 °C | dérive de `temperature` |
| `secheresse` | pluie divisée par 3 | dérive de `rainfall` |
| `concept` | parcelles du jeu de test, inchangées | pas de dérive : le concept drift ne se voit pas dans les entrées |

- Rapport : `reports/drift_report.html`, à ouvrir dans un navigateur.
- Réglages dans `config/config.yaml`, rubrique `monitoring` : test, seuil de p-value, part de variables en dérive qui déclenche l'alerte, nombre minimal de requêtes.
- `simulate` : `--n` (nombre de requêtes, 200), `--seed` (graine, 42), `--url` ou variable `API_URL` (adresse de l'API).
- Evidently est dans le groupe de dépendances `monitoring`, installé par `uv sync` mais absent de l'image de l'API (`--no-default-groups`).
- Evidently 0.7 ne fonctionne pas avec pandas 3 : le projet utilise pandas 2 (`pandas>=2.3,<3`).

## Surveillance du service

L'API publie ses mesures (requêtes, codes de réponse, durées, cultures prédites, version du champion) sur un port à part, 8002, qui n'est pas exposé sur Internet. Sur le serveur, `deploy/surveillance/` lit ces mesures (Prometheus), les affiche (Grafana) et déclenche cinq alertes : API arrêtée, erreurs 500, trop de requêtes rejetées, disque presque plein, sauvegarde trop ancienne. Installation et manipulations : manuel, étape 17.

```bash
curl http://127.0.0.1:8002/metrics     # avec l'API lancée par uv run fastapi dev
ssh -N -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 <serveur>     # Grafana et Prometheus du serveur
```

## Tests et qualité du code

```bash
uv run pytest                 # tests automatisés
uv run ruff check .           # erreurs probables, ordre des imports
uv run ruff format --check .  # mise en forme
```

| Fichier | Tests | Ce qui est vérifié |
| --- | --- | --- |
| `tests/test_validation.py` | 9 | Règles du schéma : colonnes, types, valeurs manquantes, bornes, cultures autorisées |
| `tests/test_data.py` | 4 | Variables explicatives, découpage stratifié et reproductible, plis de validation croisée |
| `tests/test_train.py` | 1 | `train` et `tune` donnent le même score pour les mêmes réglages |
| `tests/test_promote.py` | 14 | Règle de promotion, dans tous les cas du tableau ci-dessus, et à données différentes : concept drift, nouvelles parcelles, anciennes données absentes du cache |
| `tests/test_harvest.py` | 3 | Bilan de la saison : seules les parcelles de riz sous la limite de pluie changent, une seule fois |
| `tests/test_api.py` | 13 | Routes `/health` et `/predict`, erreurs 422, comptage des requêtes, démarrage sans champion |
| `tests/test_drift_prod.py` | 4 | Dérive sur le serveur : détection, minimum de requêtes, fenêtre, données non enregistrées |
| `tests/test_metrics.py` | 4 | Mesures publiées pour Prometheus : lecture, séries à 0 dès le démarrage, port réglable |

Les tests utilisent de petits tableaux fabriqués et une base MLflow SQLite temporaire (fixture `config` de `tests/conftest.py`) : ils s'exécutent sans les données, sans Docker et sans serveur MLflow.

`uv run ruff check . --fix` et `uv run ruff format .` corrigent automatiquement la plupart des écarts. Dans VS Code, avec l'extension Ruff, `.vscode/settings.json` trie les imports, applique les corrections et met en forme le code à chaque enregistrement.

## Intégration continue

Le workflow `.github/workflows/ci.yml` s'exécute à chaque `push` sur `main` ou d'un tag, et à chaque `pull_request`, sur une machine neuve. Les branches des pull requests sont testées une seule fois, par l'événement `pull_request`. Il installe l'environnement exact (`uv sync --locked`), puis lance :

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

`uv sync --locked` échoue si `uv.lock` ne correspond pas à `pyproject.toml`. Avant chaque commit, lancer les trois mêmes commandes en local. Résultat des exécutions : onglet *Actions* du dépôt GitHub, ou `gh run list`.

### Publication de l'image

Quand les tests passent, le job `image` construit deux images et les publie sur GitHub Container Registry, sous les mêmes étiquettes : `Dockerfile.api` donne `ghcr.io/webew/crop_recommendation_cours`, `Dockerfile.mlflow` donne `ghcr.io/webew/crop_recommendation_cours-mlflow` (une matrice lance les deux constructions en parallèle). Il ne tourne que pour un push sur `main` ou d'un tag `etape-*`, jamais pour une pull request.

| Événement | Étiquettes de l'image |
| --- | --- |
| push sur `main` | `latest`, `sha-<commit>` |
| push du tag `etape-13` | `etape-13`, `sha-<commit>` |

L'étiquette `sha-<commit>` relie chaque image au code exact qui l'a produite. Pour lancer la pile avec l'image publiée au lieu de la construire :

```bash
docker compose -f compose.yaml -f compose.ghcr.yaml up -d            # latest
API_TAG=etape-13 docker compose -f compose.yaml -f compose.ghcr.yaml up -d
docker compose images api                                            # image réellement utilisée
```

Aucun secret à créer : le job se connecte avec le jeton temporaire `GITHUB_TOKEN`, autorisé à écrire dans le registre par `permissions: packages: write`.

### Déploiement continu

Après un push sur `main`, le job `deploy` se connecte au serveur par SSH et y lance `deploy/deployer.sh` avec l'étiquette `sha-<commit>` qui vient d'être publiée ; le script installe la nouvelle version et revient à la précédente si l'API ne démarre pas. Le job vérifie ensuite `<SITE_URL>/health`. Il est ignoré tant que le dépôt n'a pas de serveur configuré (variable `VPS_HOTE`) : réglages et installation du serveur dans le manuel, étape 15.

| Réglage du dépôt (*Settings* → *Secrets and variables* → *Actions*) | Contenu |
| --- | --- |
| secret `VPS_CLE_SSH` | clé privée réservée au déploiement, limitée sur le serveur à `deployer.sh` |
| variable `VPS_HOTE` | adresse du serveur |
| variable `VPS_EMPREINTE` | empreinte du serveur (`ssh-keyscan -t ed25519 <VPS_HOTE>`) |
| variable `SITE_URL` | adresse publique de l'API (`https://…`) |

### Dependabot

`.github/dependabot.yml` demande à GitHub de vérifier chaque semaine les versions des bibliothèques Python (`uv.lock`), des images Docker et, chaque mois, des actions de la CI. Chaque mise à jour arrive en pull request, que la CI teste : on fusionne si elle est verte. Les mises à jour mineures et correctives de Python sont regroupées dans une seule PR, et pandas 3 est ignoré tant qu'Evidently ne le prend pas en charge. Liste des PR : onglet *Pull requests*, ou `gh pr list --author app/dependabot`.

## Résolution de problèmes

| Message ou symptôme | Cause | Solution |
| --- | --- | --- |
| `Connection refused` dans le notebook ou les scripts | Serveur MLflow arrêté | `docker compose up -d` |
| `port is already allocated` au démarrage | Port 5001 déjà utilisé, par exemple par le serveur local des étapes précédentes | Arrêter ce serveur (`Ctrl+C`), ou choisir un autre port : `MLFLOW_PORT=5003 docker compose up -d`, à reporter dans `mlflow.tracking_uri` de `config/config.yaml` |
| `env file … .env not found` | Fichier des secrets absent | `cp .env.example .env`, puis renseigner `POSTGRES_PASSWORD` |
| Le service `api` s'arrête : `Alias champion introuvable…` | Registre sans champion | `uv run train`, `uv run promote`, puis `docker compose restart api` |
| `403` et `Invalid Host header` dans le journal de l'API | Nom d'hôte non autorisé par MLflow | Ajouter ce nom à `--allowed-hosts` dans `compose.yaml` |
| `denied` ou `unauthorized` lors du téléchargement de l'image `ghcr.io` | Paquet privé (il hérite de la visibilité du dépôt) | Sur GitHub : *Packages* → paquet → *Package settings* → *Change visibility* → *Public* |
| `ModuleNotFoundError: crop_recommendation_tp` | Noyau du notebook différent de `.venv` | Sélectionner le noyau `.venv`, puis relancer |
| `FileNotFoundError: 'config/config.yaml'` | Le notebook ne tourne pas depuis la racine du projet | Redémarrer le noyau et relancer toutes les cellules |
| `FileNotFoundError: … crop_recommendation.csv` après `git checkout etape-2` | Données retirées de Git, stockage DVC absent | Section « Première mise en place » |
| `Some of the cache files do not exist` lors de `dvc pull` | Stockage DVC absent sur ce poste | Section « Première mise en place » |
| `promote` : `Données … absentes du cache DVC` | Le champion a été entraîné sur une version des données jamais téléchargée sur ce poste | `uv run dvc fetch --all-commits`, puis `uv run promote` |
| `Could not connect to the endpoint URL` ou `Unable to locate credentials` lors de `dvc pull` (étape 16 et après) | Tunnel vers le serveur fermé, ou identifiants S3 absents | Manuel, étape 16, manipulation 4 ; ou `uv run dvc pull -r local_storage` |
