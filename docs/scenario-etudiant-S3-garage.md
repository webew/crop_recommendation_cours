# Scénario, variante S3 : un modèle en service, puis l'année suivante

Ce scénario se joue **entièrement sur votre poste**, sans serveur. Il part d'un clone du dépôt et raconte l'histoire du cours de bout en bout : un modèle mis en service, puis l'arrivée des récoltes de l'année suivante.

**Ce qui change dans cette variante :** les versions des données sont envoyées dans un **stockage objet S3**, et non dans un simple dossier. Ce stockage, **Garage**, est celui que le cours installe sur le serveur à l'étape 14. Ici, il tourne dans un conteneur Docker sur votre poste.

Durée : 1 h 10 environ, dont 15 à 20 min d'installation (la première construction des images Docker est la plus longue).

> Un groupement d'agriculteurs veut un outil qui indique la culture la mieux adaptée à une parcelle, à partir de relevés du sol et du climat.
>
> Chaque année, après les récoltes, le groupement publie un fichier : les relevés de chaque parcelle et la culture qui s'y est révélée la mieux adaptée.
>
> À chaque nouveau fichier, on se pose deux questions : **les mesures ont-elles changé ?** **Le modèle est-il toujours bon ?**

Le détail de chaque commande (ce qu'elle fait, le code qui l'implémente) est dans le manuel étudiant (`docs/manuel_etudiant.md`), étapes 5 à 10, 14 (Garage), 16 et 17.

## Ce qu'il faut sur le poste

- **Git**, **uv** et **Docker** (Docker Desktop lancé sous Windows et macOS).
- Les ports **5001** (MLflow), **8000** (API) et **3900** (Garage) libres. Un tunnel SSH vers le serveur du cours occupe souvent le 3900 : fermez-le.
- Une identité Git (`git config --global user.name` et `user.email`), pour le commit du temps 3.
- Le fichier **`crop_recommendation_cours_storage.zip`**, fourni par le formateur : les données de l'année 1.

Les commandes sont écrites pour **bash** (macOS, Linux, Git Bash). Quand **PowerShell** diffère, la variante est donnée en commentaire.

## 0. Préparer le poste (15 min)

**Cloner le dépôt et installer l'environnement** :

```bash
git clone https://github.com/webew/crop_recommendation_cours.git
cd crop_recommendation_cours
uv sync
```

**Les données de l'année 1.** Git ne contient pas les données, seulement leur fiche (`data/raw/crop_recommendation.csv.dvc`). Elles vous sont fournies dans un stockage DVC simple, un dossier livré en zip : `crop_recommendation_cours_storage`. Vous les rangerez ensuite dans votre stockage S3.

Placez le zip **à côté** du dossier `crop_recommendation_cours` (dans le dossier parent), puis, depuis le dépôt :

```bash
uv run python -m zipfile -e ../crop_recommendation_cours_storage.zip ..   # crée ../crop_recommendation_cours_storage
uv run dvc pull -r local_storage   # → 1 file fetched and 1 file added
uv run dvc status                  # → Data and pipelines are up to date.
git status                         # → rien à commiter : c'est bien le fichier du dépôt
```

La décompression passe par Python, pour fonctionner sur tous les systèmes. N'ouvrez pas le CSV avec Excel : en l'enregistrant, il le modifierait.

**Le stockage S3 : Garage.** Le cache DVC (`.dvc/cache`) garde déjà toutes les versions des données, mais seulement sur ce poste. Un stockage S3 sert de sauvegarde, et de point de partage : un collègue retrouve les données avec `dvc pull`. Le dépôt prévoit déjà ce stockage. Dans `.dvc/config`, le stockage par défaut, nommé `stockage`, vise un bucket `crop-donnees` sur `http://127.0.0.1:3900`. Il suffit donc qu'un Garage réponde à cette adresse :

```bash
uv run python deploy/garage/garage_local.py
# → Garage : en service sur 127.0.0.1:3900.
# → Disposition : version 1, un serveur (…).
# → Bucket crop-donnees : créé.
# → Clé crop-poste : créée (GK…).
# → Droits : crop-poste lit et écrit dans crop-donnees.
# → DVC : clé rangée dans .dvc/config.local (stockage « stockage »).

uv run dvc push                    # → 1 file pushed
uv run dvc status -c               # → Cache and remote 'stockage' are in sync.
docker exec -e RUST_LOG=warn garage /garage bucket info crop-donnees   # → Objects: 1
# Git Bash : //garage au lieu de /garage, sinon le chemin est converti en chemin Windows
git status                         # → rien à commiter : la clé est dans .dvc/config.local, que Git ignore
```

<details>
<summary>Que fait ce script, et pourquoi faut-il « initialiser » Garage ?</summary>

Le serveur PostgreSQL de la pile démarre prêt à servir. Son image contient un script qui crée l'utilisateur et la base au premier démarrage, à partir de `POSTGRES_USER` et `POSTGRES_DB`. **Garage, lui, démarre vide**, et refuse de stocker quoi que ce soit tant qu'on ne lui a pas indiqué trois choses :

1. **Quels serveurs stockent les données** : c'est la *disposition* (*layout*). Garage est conçu pour répartir chaque objet sur plusieurs serveurs, souvent dans plusieurs lieux. Il ne peut pas deviner ce choix. Sans disposition, même la liste des buckets est refusée (`Layout not ready`).
2. **Dans quel bucket** ranger les objets.
3. **Qui a le droit d'y lire et d'y écrire** : une clé d'accès, et ses droits sur ce bucket.

Ce sont des décisions d'administration, pas des réglages. Elles ne sont donc pas dans `garage.toml`. Sur le serveur de l'étape 14, on les tape une à une, parce que c'est là qu'on apprend ces notions. Ici, le script `deploy/garage/garage_local.py` fait les mêmes opérations :

| Le script… | Commande équivalente de l'étape 14 du manuel |
| --- | --- |
| crée `deploy/garage/.env` avec un secret tiré au hasard | `echo "GARAGE_RPC_SECRET=$(openssl rand -hex 32)" > .env` |
| lance le conteneur et attend qu'il soit en bonne santé | `docker compose up -d --wait` |
| déclare ce poste comme unique serveur, puis applique cette disposition | `garage layout assign -z dc1 -c 1G <ID>`, puis `garage layout apply --version 1` |
| crée le bucket | `garage bucket create crop-donnees` |
| crée la clé du poste | `garage key create crop-poste` |
| donne à cette clé la lecture et l'écriture, sans l'administration du bucket | `garage bucket allow --read --write crop-donnees --key crop-poste` |
| range la clé pour DVC | `dvc remote modify --local stockage access_key_id …` et `secret_access_key …` |

Le script peut être relancé sans risque : chaque opération vérifie d'abord si elle a déjà été faite. Après un redémarrage du poste, il suffit de le relancer pour remettre Garage en service.

Ce qu'il faut en retenir :

- **un bucket** : un espace de rangement, désigné par un nom ;
- **une clé** : un identifiant (`GK…`) et un secret, l'équivalent d'un utilisateur et de son mot de passe ;
- **les droits** : ce que chaque clé peut faire dans chaque bucket ;
- **le secret de la clé ne va jamais dans le dépôt**. Il est dans `.dvc/config.local`, que Git ignore. `.dvc/config`, versionné, ne contient que l'adresse et le nom du bucket.

</details>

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
| `cultures` | suite à des restrictions d'eau, sur les parcelles de riz qui ont reçu moins de 230 mm de pluie, le riz a échoué : elles sont maintenant étiquetées maïs |

Pour chaque scénario, lancez les trois commandes :

```bash
uv run new-year --scenario normale       # puis chaude, seche, cultures
uv run drift; echo $?                    # les mesures ont-elles changé ?  code 1 : oui
uv run evaluate; echo $?                 # le modèle est-il toujours bon ? code 1 : non
# PowerShell : echo $LASTEXITCODE au lieu de echo $?
```

`new-year` repart toujours de l'année 1 : inutile de remettre les données entre deux scénarios.

Les résultats :

| Scénario | `drift` | `evaluate` | Action à mener |
| --- | --- | --- | --- |
| `normale` | aucune dérive, code 0 | 99,8 %, adapté, code 0 | mesures stables, modèle bon : on le garde |
| `chaude` | `temperature` (p ≈ 5e-34), code 1 | 99,7 %, adapté, code 0 | les mesures ont changé, mais le modèle tient : on le garde |
| `seche` | `rainfall` (p ≈ 7e-91), code 1 | 92,3 % (blackgram 0 %, riz 65 %), inadapté, code 1 | la dérive casse le modèle : on réentraîne |
| `cultures` | aucune dérive, code 0 | 98,0 % au global, **maïs 69,9 %**, inadapté, code 1 | mêmes mesures, autre bonne réponse (*concept drift*) : on réentraîne |

Les quatre années se rangent dans les quatre cases :

| | Le modèle est toujours bon | Le modèle est inadapté |
| --- | --- | --- |
| **Les mesures n'ont pas changé** | `normale` : on garde le modèle | `cultures` : on réentraîne (*concept drift*) |
| **Les mesures ont changé** | `chaude` : on garde le modèle | `seche` : on réentraîne |

Après l'année `chaude`, ouvrez le rapport de dérive, `reports/drift_report.html` (macOS : `open` ; Windows : `start` ; Linux : `xdg-open`), et regardez l'histogramme de `temperature`.

Les seuils sont dans `config/config.yaml` :

- `drift` signale une variable quand le test de Kolmogorov-Smirnov donne une p-value sous 0,05 (le test est expliqué en [annexe](#annexe--le-test-de-kolmogorov-smirnov)) ;
- `evaluate` exige 95 % de bonnes réponses au global, et 90 % pour chaque culture.

À retenir :

- **Une alerte de dérive ne veut pas dire que le modèle se trompe** (année chaude). D'où deux contrôles séparés.
- **`drift` ne peut pas voir un concept drift** (année `cultures`) : seule la bonne réponse, la récolte, le révèle.
- **Un score global peut cacher un problème local** : 98 % au global, mais 43 des 143 parcelles de maïs prises pour du riz. C'est pourquoi `evaluate` regarde aussi chaque culture.
- Simplification : pour `chaude` et `seche`, la culture de chaque parcelle ne change pas. On mesure si le modèle change d'avis, pas s'il a raison dans la réalité.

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
uv run dvc push                                       # → 1 file pushed : l'année 2 part dans Garage
docker exec -e RUST_LOG=warn garage /garage bucket info crop-donnees   # → Objects: 2 (années 1 et 2)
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

**L'ordre compte** : on enregistre d'abord les données (`dvc add`), puis le code (`git commit`), et seulement ensuite on entraîne. Le run note alors exactement avec quelles données et quel code le modèle a été produit, et `promote` peut comparer les deux modèles à armes égales. Dans l'autre ordre, cette traçabilité est perdue (détail : manuel, étape 17).

**Pourquoi `promote` ne compare pas simplement les scores ?** Les deux modèles n'ont pas été notés sur les mêmes données. `promote` les compare donc sur les lignes que l'ancien champion n'a jamais vues, sans toucher au jeu de test (manuel, étape 17).

Dans MLflow, les deux versions du registre renvoient à des données différentes : pour chaque prédiction, on sait quel modèle a répondu, avec quelles données et quel code il a été entraîné.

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

**Effacer Garage** (le conteneur, le bucket et les données qu'il contient), et la clé rangée pour DVC :

```bash
docker compose -f deploy/garage/compose.yaml down -v
rm .dvc/config.local               # PowerShell : Remove-Item .dvc/config.local
```

Effacez bien `.dvc/config.local` si vous utilisez ensuite le serveur du cours. Sinon, DVC présenterait au Garage du serveur la clé de votre Garage local, et le serveur la refuserait.

## Si quelque chose casse

| Symptôme | Cause | Solution |
| --- | --- | --- |
| `dvc` : « commande introuvable », « n'est pas reconnu » | `uv run` oublié | `uv run dvc …` |
| `postgres` s'arrête : `superuser password is not specified` | `POSTGRES_PASSWORD` vide dans `.env` | choisir un mot de passe, puis `docker compose up -d` |
| `port is already allocated` | 5001 ou 8000 déjà pris | arrêter l'autre programme, ou régler `MLFLOW_PORT` / `API_PORT` dans `.env` |
| l'API ne répond pas | pas encore de champion, ou API pas redémarrée | `uv run train`, `uv run promote`, `docker compose restart api` |
| `Connection refused` sur `train`, `drift`… | pile arrêtée | `docker compose up -d` |
| `dvc pull` : `failed to pull data from the cloud` | le dossier `crop_recommendation_cours_storage` n'est pas à côté du dépôt (souvent : extrait dans un sous-dossier du même nom) | le placer dans le dossier parent du dépôt, puis relancer `uv run dvc pull -r local_storage` |
| `dvc status` signale `crop_recommendation.csv` `modified` après la préparation | CSV modifié (par exemple ouvert et enregistré avec Excel) | `uv run dvc checkout --force` remet le fichier du stockage |
| `dvc push` : `Unable to locate credentials` | clé absente de `.dvc/config.local` | `uv run python deploy/garage/garage_local.py` |
| `dvc push` : `Could not connect to the endpoint URL` | Garage arrêté (après un redémarrage du poste, par exemple) | `uv run python deploy/garage/garage_local.py` |
| `garage_local.py` : `port is already allocated` | le port 3900 est pris, souvent par un tunnel SSH vers le serveur du cours | fermer le tunnel, puis relancer le script |
| `garage_local.py` : `GARAGE_RPC_SECRET absent de .env` | `deploy/garage/.env` existe, mais vide | le supprimer, puis relancer le script |
| `drift` ou `evaluate` : `rien de nouveau` | le fichier est encore celui du champion | lancer `new-year` d'abord |
| `promote` : données `-modified` | `train` lancé avant `dvc add` | `uv run dvc add …`, `git commit -am …`, puis `train` et `promote` |
| `git commit` : `Please tell me who you are` | identité Git absente | `git config --global user.name "…"` et `user.email "…"` |
| `git diff` ne rend pas la main | il s'affiche page par page | touche `q` ; ou `git --no-pager diff` |
| `evaluate` affiche un avertissement sur des versions de paquets | MLflow compare l'environnement d'entraînement au vôtre | sans conséquence ici |

## Annexe : le test de Kolmogorov-Smirnov

`drift` répond à une question : les parcelles de l'année 2 ressemblent-elles à celles qui ont entraîné le modèle ? Il y répond une variable à la fois, avec le test de Kolmogorov-Smirnov (KS).

### L'idée : comparer deux piles de mesures

Prenons `temperature`. D'un côté, les 1 760 températures qui ont entraîné le champion. De l'autre, les 2 200 températures de l'année 2. KS n'associe pas chaque parcelle de l'année 2 à son équivalente de l'année 1. Il regarde les deux piles en entier, et demande si elles ont **la même forme**.

Comparer les moyennes ne suffit pas. Imaginons deux régions de même moyenne, 25 °C. Dans la première, toutes les parcelles sont à 25 °C. Dans la seconde, la moitié est à 15 °C et l'autre moitié à 35 °C. Les cultures adaptées ne sont pas du tout les mêmes. KS voit cette différence, parce qu'il compare toute la répartition des valeurs.

### Étape 1 : pour chaque température, la part des parcelles en dessous

Pour chaque température t, on calcule la part des parcelles qui ont une température **inférieure ou égale à t**. Pour chaque année, ces parts montent de 0 % à 100 % quand t augmente. Elles forment une courbe en escalier.

Exemple à la main, avec 5 parcelles par année :

- année 1 : 18, 20, 22, 24, 26 °C ;
- année 2 : 23, 25, 27, 29, 31 °C (5 °C de plus partout).

| t | Part des parcelles ≤ t, année 1 | Part des parcelles ≤ t, année 2 | Écart |
| --- | --- | --- | --- |
| 18 °C | 20 % | 0 % | 20 % |
| 20 °C | 40 % | 0 % | 40 % |
| 22 °C | 60 % | 0 % | **60 %** |
| 23 °C | 60 % | 20 % | 40 % |
| 24 °C | 80 % | 20 % | **60 %** |
| 25 °C | 80 % | 40 % | 40 % |
| 26 °C | 100 % | 40 % | **60 %** |
| 27 °C | 100 % | 60 % | 40 % |
| 29 °C | 100 % | 80 % | 20 % |
| 31 °C | 100 % | 100 % | 0 % |

### Étape 2 : le plus grand écart, appelé D

On note **D** le plus grand écart de la colonne Écart. Ici, D = 0,6 (60 %).

- D = 0 : à chaque température, les deux années ont exactement la même part de parcelles en dessous.
- D = 1 : les deux piles ne se chevauchent pas du tout ; par exemple, toutes les parcelles de l'année 2 sont plus chaudes que toutes celles de l'année 1.

### Étape 3 : D est-il trop grand pour être dû au hasard ? La p-value

Même sans aucun changement de climat, deux années ne donnent jamais exactement les mêmes mesures. Un petit D peut donc venir du hasard. La **p-value** répond à la question suivante : *si rien n'avait changé, quelle serait la probabilité d'observer un écart au moins aussi grand que D ?*

- Une p-value **grande**, par exemple 0,36 : un tel écart arrive souvent par hasard. Rien ne permet de dire que les mesures ont changé.
- Une p-value **minuscule**, par exemple 5e-34 (0,000…0005, avec 33 zéros après la virgule) : un tel écart n'arrive pratiquement jamais par hasard. Les mesures ont changé.

Le seuil est 0,05 (`drift_threshold` dans `config/config.yaml`). Sous 0,05, `drift` déclare une dérive. Autrement dit, quand rien n'a changé, on accepte 5 % de risque de fausse alerte, pour chaque variable.

Dans l'exemple à la main, D = 0,6, mais la p-value vaut 0,36 : **pas de dérive**, malgré 5 °C de plus. Avec 5 parcelles par année, un écart de cette taille peut encore venir du hasard.

### Le nombre de parcelles change tout

Avec peu de parcelles, il faut un très grand D pour conclure. Avec beaucoup de parcelles, un petit D suffit. Quand les deux années comptent beaucoup de parcelles, le seuil de D pour une p-value de 0,05 vaut environ 1,36 × √((n + m) / (n × m)), où n et m sont les nombres de parcelles des deux années :

| Comparaison | D à dépasser (environ) |
| --- | --- |
| 5 parcelles contre 5 | 1 : les deux piles ne doivent pas se chevaucher du tout |
| 20 parcelles contre 20 | 0,43 |
| 1 760 parcelles contre 2 200 (ce cours) | 0,043 |

Avec les données du cours, voici ce que donne KS quand on augmente toutes les températures de l'année 1 d'une même valeur :

| Hausse de température | D | p-value | Verdict |
| --- | --- | --- | --- |
| + 0,2 °C | 0,033 | 0,24 | pas de dérive |
| + 0,5 °C | 0,064 | 0,0006 | dérive |
| + 1 °C | 0,115 | 1e-11 | dérive |
| + 2 °C (année `chaude`) | 0,198 | 5e-34 | dérive |

Avec ce nombre de parcelles, KS détecte une hausse d'un demi-degré. Ce n'est probablement pas assez pour changer la bonne culture d'une parcelle. **Une p-value dit que l'écart n'est pas dû au hasard. Elle ne dit pas si cet écart est grave pour le modèle.** C'est le cas de l'année `chaude` : la dérive est réelle, mais le modèle tient. D'où le second contrôle, `evaluate`.

### Ce que `drift` mesure sur les quatre scénarios

| Scénario | Variable la plus touchée | D | p-value | Verdict |
| --- | --- | --- | --- | --- |
| `normale` | aucune (`temperature` : D = 0,010) | 0,010 | ≈ 1 | pas de dérive |
| `chaude` | `temperature` | 0,198 | 5e-34 | dérive |
| `seche` | `rainfall` | 0,323 | 7e-91 | dérive |
| `cultures` | aucune (D ≤ 0,01 partout) | ≤ 0,01 | ≈ 1 | pas de dérive |

`drift` fait ce test sur chacune des 7 variables. Le paramètre `drift_share` vaut 0,1 : il suffit que 10 % des variables soient en dérive pour déclencher l'alerte, donc **une seule variable sur 7 suffit**.

### Ce que KS ne voit pas

- **La bonne réponse.** KS ne compare que les mesures, jamais la culture récoltée. Dans l'année `cultures`, les mesures sont identiques et seule la culture change : KS ne peut pas voir ce *concept drift*.
- **Les liens entre variables.** KS regarde une variable à la fois. Supposons que les parcelles chaudes étaient humides et qu'elles deviennent sèches, alors que la température et l'humidité gardent chacune la même répartition : KS ne voit rien.
- **Le risque de fausse alerte augmente avec le nombre de tests.** Avec 7 variables testées chacune avec 5 % de risque, des données vraiment nouvelles mais sans aucun changement de fond déclencheraient au moins une fausse alerte environ une fois sur trois (1 − 0,95⁷ ≈ 30 %).

### À retenir

- **D** est le plus grand écart, à une même température, entre les parts de parcelles en dessous de cette température dans chaque année.
- La **p-value** est la probabilité d'observer un écart au moins aussi grand par hasard. Sous 0,05, on déclare une dérive.
- Avec beaucoup de données, KS détecte de très petits écarts. Une dérive détectée n'est pas forcément grave pour le modèle.
- KS regarde une variable à la fois, et jamais la bonne réponse.

Pour refaire l'exemple à la main :

```bash
uv run python -c "from scipy.stats import ks_2samp; print(ks_2samp([18, 20, 22, 24, 26], [23, 25, 27, 29, 31]))"
# → statistic=0.6 (D), pvalue=0.357
```
