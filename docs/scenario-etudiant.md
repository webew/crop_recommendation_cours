# Scénario : un modèle en service, puis l'année suivante

Ce scénario se joue **entièrement sur votre poste**, sans serveur. Il part d'un clone du dépôt et raconte l'histoire du cours de bout en bout : un modèle mis en service, puis l'arrivée des récoltes de l'année suivante.

Durée : 1 h environ, dont 10 à 15 min d'installation (la première construction des images Docker est la plus longue).

> Un groupement d'agriculteurs veut un outil qui indique la culture la mieux adaptée à une parcelle, à partir de relevés du sol et du climat.
>
> Chaque année, après les récoltes, le groupement publie un fichier : les relevés de chaque parcelle et la culture qui s'y est révélée la mieux adaptée.
>
> À chaque nouveau fichier, on se pose deux questions : **les mesures ont-elles changé ?** **Le modèle est-il toujours bon ?**

Le détail de chaque commande (ce qu'elle fait, le code qui l'implémente) est dans le manuel étudiant (`docs/manuel_etudiant.md`), étapes 5 à 10, 16 et 17.

## Ce qu'il faut sur le poste

- **Git**, **uv** et **Docker** (Docker Desktop lancé sous Windows et macOS).
- Les ports **5001** (MLflow) et **8000** (API) libres.
- Une identité Git (`git config --global user.name` et `user.email`), pour le commit du temps 3.

Les commandes sont écrites pour **bash** (macOS, Linux, Git Bash). Quand **PowerShell** diffère, la variante est donnée en commentaire.

## 0. Préparer le poste (15 min)

**Cloner le dépôt et installer l'environnement** :

```bash
git clone https://github.com/webew/crop_recommendation_cours.git
cd crop_recommendation_cours
uv sync
```

**Les données de l'année 1.** Le fichier est suivi par DVC : le clone ne contient que sa fiche (`data/raw/crop_recommendation.csv.dvc`), pas le fichier lui-même. On le récupère dans l'historique Git (avant l'étape 2, il était suivi par Git), puis on le confie à DVC :

```bash
git restore --source etape-1 data/raw/crop_recommendation.csv
uv run dvc add data/raw/crop_recommendation.csv
uv run dvc status                  # → Data and pipelines are up to date.
git status                         # → rien à commiter : c'est bien le fichier du dépôt (empreinte 5e743dd4…)
```

**Le fichier des secrets** :

```bash
cp .env.example .env               # PowerShell : Copy-Item .env.example .env
```

Ouvrez `.env` et **choisissez un mot de passe** pour `POSTGRES_PASSWORD` : vide, PostgreSQL refuse de démarrer.

**La pile locale** : PostgreSQL, le serveur MLflow et l'API.

```bash
docker compose up -d --build       # la première fois : plusieurs minutes
docker compose ps                  # mlflow et postgres : healthy
```

**Le premier modèle.** L'API charge le modèle désigné `champion` dans MLflow : tant qu'il n'y en a pas, elle ne répond pas. On entraîne, on promeut, puis on redémarre l'API :

```bash
uv run train                       # → Run … enregistré : {… 'accuracy': 0.9954…}
uv run promote                     # → Version 1 promue champion (score 0.9943).
docker compose restart api
```

## Temps 1 : un modèle en service (10 min)

**Une prédiction**, pour une parcelle (azote, phosphore, potassium, température, humidité, pH, pluie) :

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}'
# PowerShell :
# Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"N": 90, "P": 42, "K": 43, "temperature": 20.9, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}'
```

Notez la culture recommandée et la version du modèle. La documentation interactive de l'API est sur <http://127.0.0.1:8000/docs>.

**Remonter à l'origine de la prédiction**, dans MLflow (<http://127.0.0.1:5001>) : *Models* → `crop-recommendation` → la version qui porte l'alias `champion` → son run → les tags `git_commit` et `data_md5`.

À vérifier :

- `data_md5` est l'empreinte de `data/raw/crop_recommendation.csv.dvc` ;
- `git_commit` est le commit affiché par `git log -1`.

**Question.** L'API répond, vite, sans erreur. Le modèle est-il bon ? Que faudrait-il pour le savoir ?

## Temps 2 : l'année suivante (25 min)

Un an passe. `new-year` simule le fichier publié par le groupement après les récoltes : les mêmes parcelles, avec les relevés et la culture de l'année 2. Quatre années possibles :

| Scénario | Ce qui change |
| --- | --- |
| `normale` | une année ordinaire : les mesures varient un peu |
| `chaude` | 2 °C de plus partout |
| `seche` | 30 % de pluie en moins |
| `cultures` | les mesures ne changent pas, mais le riz a échoué sous 230 mm de pluie : du maïs à la place |

Pour chaque scénario : **pariez d'abord** sur les deux réponses, puis lancez les trois commandes, et remplissez le tableau.

```bash
uv run new-year --scenario normale       # puis chaude, seche, cultures
uv run drift; echo $?                    # les mesures ont-elles changé ?  code 1 : oui
uv run evaluate; echo $?                 # le modèle est-il toujours bon ? code 1 : non
# PowerShell : echo $LASTEXITCODE au lieu de echo $?
```

`new-year` repart toujours de l'année 1 : inutile de remettre les données entre deux scénarios.

| | Le modèle est toujours bon | Le modèle est inadapté |
| --- | --- | --- |
| **Les mesures n'ont pas changé** | | |
| **Les mesures ont changé** | | |

Après l'année `chaude`, ouvrez le rapport de dérive, `reports/drift_report.html` (macOS : `open` ; Windows : `start` ; Linux : `xdg-open`), et regardez l'histogramme de `temperature`.

Les seuils sont dans `config/config.yaml` :

- `drift` signale une variable quand le test de Kolmogorov-Smirnov donne une p-value sous 0,05 ;
- `evaluate` exige 95 % de bonnes réponses au global, et 90 % pour chaque culture.

<details>
<summary>Résultats attendus (après vos paris)</summary>

| Scénario | `drift` | `evaluate` | Case |
| --- | --- | --- | --- |
| `normale` | aucune dérive, code 0 | 99,8 %, adapté, code 0 | mesures stables, modèle bon : on le garde |
| `chaude` | `temperature` (p ≈ 5e-34), code 1 | 99,7 %, adapté, code 0 | les mesures ont changé, mais le modèle tient : on le garde |
| `seche` | `rainfall` (p ≈ 7e-91), code 1 | 92,3 % (blackgram 0 %, riz 65 %), inadapté, code 1 | la dérive casse le modèle : on réentraîne |
| `cultures` | aucune dérive, code 0 | 98,0 % au global, **maïs 69,9 %**, inadapté, code 1 | mêmes mesures, autre bonne réponse (*concept drift*) : on réentraîne |

À retenir :

- **Une alerte de dérive ne veut pas dire que le modèle se trompe** (année chaude). D'où deux contrôles séparés.
- **`drift` ne peut pas voir un concept drift** (année `cultures`) : seule la bonne réponse, la récolte, le révèle.
- **Un score global peut cacher un problème local** : 98 % au global, mais 43 des 143 parcelles de maïs prises pour du riz. C'est pourquoi `evaluate` regarde aussi chaque culture.
- Simplification : pour `chaude` et `seche`, la culture de chaque parcelle ne change pas. On mesure si le modèle change d'avis, pas s'il a raison dans la réalité.

</details>

## Temps 3 : réentraîner (15 min)

L'année `cultures` rend le modèle inadapté. On referme la boucle : on garde ces récoltes, on entraîne un nouveau modèle, on le compare au champion, et le meilleur part en service.

On travaille sur une branche, pour garder `main` sur l'année 1 :

```bash
git switch -c annee-2

# 1. L'année 2, et le constat
uv run new-year --scenario cultures
uv run evaluate                                       # → Modèle inadapté

# 2. Garder ces récoltes : les versionner, puis commiter
uv run dvc add data/raw/crop_recommendation.csv
git --no-pager diff data/raw/crop_recommendation.csv.dvc   # → md5 5e743dd4… devient 30173a13…
uv run dvc push -r local_storage                      # copie dans un dossier à côté du dépôt (facultatif)
git commit -am "Données : récoltes de l'année 2"

# 3. Entraîner le candidat, puis le comparer au champion
uv run train
uv run promote
# → Nouvelles données (5e743dd4… → 30173a13…) : comparaison sur les lignes que le champion n'a jamais vues.
# → 195 lignes : candidat 0.9933, champion 0.8953.
# → Version 2 promue champion (score 0.9933).

# 4. L'API charge le champion au démarrage
docker compose restart api
```

Puis refaites la requête du temps 1 (après une vingtaine de secondes) : la même parcelle donne maintenant **`maize`**, avec la version **2**.

L'ordre compte :

- **`dvc add` avant `train`** : sinon le tag `data_md5` du run finit par `-modified`, et `promote` refuse de comparer, faute de pouvoir retrouver les données.
- **`git commit` avant `train`** : sinon `git_commit` finit par `-dirty`, et le run ne désigne plus un état précis du dépôt.

**Pourquoi `promote` ne compare pas simplement les scores ?** Les deux modèles n'ont pas été notés sur les mêmes données. `promote` les compare donc sur les lignes que l'ancien champion n'a jamais vues, sans toucher au jeu de test (manuel, étape 17).

Dans MLflow, les deux versions du registre ont un `data_md5` différent : pour chaque prédiction, on sait quel modèle a répondu, avec quelles données et quel code il a été entraîné.

**Pour aller plus loin** : faut-il automatiser ce réentraînement ? Ici, la bonne réponse arrive une fois par an, et un humain décide que les données sont bonnes. Voir la discussion de l'étape 17 du manuel.

## Rejouer ou nettoyer

**Revenir à l'année 1** (le champion reste la version 2) :

```bash
git switch main
uv run dvc checkout --force
```

**Remettre la version 1 en service**, pour rejouer les temps 2 et 3 :

```bash
uv run python -c "from mlflow import MlflowClient; MlflowClient('http://127.0.0.1:5001').set_registered_model_alias('crop-recommendation', 'champion', '1')"
docker compose restart api
git branch -D annee-2
```

**Tout effacer** (conteneurs, base MLflow et modèles) :

```bash
docker compose down -v
```

## Si quelque chose casse

| Symptôme | Cause | Solution |
| --- | --- | --- |
| `dvc` : « commande introuvable », « n'est pas reconnu » | `uv run` oublié | `uv run dvc …` |
| `postgres` s'arrête : `superuser password is not specified` | `POSTGRES_PASSWORD` vide dans `.env` | choisir un mot de passe, puis `docker compose up -d` |
| `port is already allocated` | 5001 ou 8000 déjà pris | arrêter l'autre programme, ou régler `MLFLOW_PORT` / `API_PORT` dans `.env` |
| l'API ne répond pas | pas encore de champion, ou API pas redémarrée | `uv run train`, `uv run promote`, `docker compose restart api` |
| `Connection refused` sur `train`, `drift`… | pile arrêtée | `docker compose up -d` |
| `git status` signale `crop_recommendation.csv.dvc` modifié après la préparation | CSV différent de l'original (souvent : `git show … >` sous PowerShell) | `git checkout -- data/raw`, puis la commande `git restore --source etape-1 …` |
| `dvc push` : `Unable to locate credentials` | `-r local_storage` oublié : le stockage par défaut est celui du serveur (étape 14) | `uv run dvc push -r local_storage` |
| `drift` ou `evaluate` : `rien de nouveau` | le fichier est encore celui du champion | lancer `new-year` d'abord |
| `promote` : données `-modified` | `train` lancé avant `dvc add` | `uv run dvc add …`, `git commit -am …`, puis `train` et `promote` |
| `git commit` : `Please tell me who you are` | identité Git absente | `git config --global user.name "…"` et `user.email "…"` |
| `git diff` ne rend pas la main | il s'affiche page par page | touche `q` ; ou `git --no-pager diff` |
| `evaluate` affiche un avertissement sur des versions de paquets | MLflow compare l'environnement d'entraînement au vôtre | sans conséquence ici |
