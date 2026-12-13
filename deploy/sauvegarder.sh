#!/usr/bin/env bash
# =============================================================================
# Sauvegarde quotidienne de l'application (étape 15), lancée par le minuteur systemd
# crop-sauvegarde.timer. Trois éléments, dans un dossier par jour (/var/backups/crop/crop_AAAA-MM-JJ/) :
#
#   mlflow.dump        la base de MLflow (runs, métriques, registre, alias champion) : pg_dump
#   artefacts.tar.gz   les fichiers de MLflow (modèles, figures, rapports) : le dossier /mlartifacts
#   journal.tar.gz     le journal des requêtes de l'API (surveillance de la dérive)
#
# La base et les artefacts vont ensemble : la base désigne des fichiers, les fichiers n'ont de sens
# que décrits par la base. Chaque fichier est relu avant d'être conservé.
# Conservation : 14 jours, plus la sauvegarde du 1er de chaque mois pendant un an.
#
# Lancer à la main :   sudo systemctl start crop-sauvegarde
# Voir les résultats : journalctl -u crop-sauvegarde
# =============================================================================
set -euo pipefail

DOSSIER="${DOSSIER:-/var/backups/crop}"
JOURS=14
MOIS_JOURS=400

install -d -m 700 "$DOSSIER"
final="$DOSSIER/crop_$(date +%F)"
tmp="$(mktemp -d "$DOSSIER/.en-cours.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT

# Les identifiants de la base sont lus DANS le conteneur (variables POSTGRES_* de son environnement) : le script,
# lancé en root, ne lit pas .env, que l'utilisateur « deploiement » a le droit de modifier.
docker exec crop-postgres sh -c 'pg_dump -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Fc' > "$tmp/mlflow.dump"
docker exec -i crop-postgres pg_restore --list < "$tmp/mlflow.dump" > /dev/null # une sauvegarde illisible ne remplace pas une bonne

# docker cp … - : le dossier du conteneur, sous forme d'archive tar, sur la sortie standard
docker cp crop-mlflow:/mlartifacts - | gzip > "$tmp/artefacts.tar.gz"
tar -tzf "$tmp/artefacts.tar.gz" > /dev/null
docker cp crop-api:/app/logs - | gzip > "$tmp/journal.tar.gz"
tar -tzf "$tmp/journal.tar.gz" > /dev/null

versions="$(docker exec crop-postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At -c "SELECT count(*) FROM model_versions"')"

chmod 700 "$tmp"
chmod 600 "$tmp"/*
rm -rf "$final" # une seconde sauvegarde le même jour remplace la première
mv "$tmp" "$final"
trap - EXIT
echo "Sauvegarde $final : $(du -sh "$final" | cut -f1), $versions version(s) du modèle dans le registre."

# Rotation : les JOURS derniers jours, et la sauvegarde du 1er du mois pendant MOIS_JOURS jours
find "$DOSSIER" -maxdepth 1 -type d -name 'crop_*' -mtime +"$JOURS" ! -name 'crop_*-01' -print -exec rm -rf {} + | sed 's/^/Supprimée : /'
find "$DOSSIER" -maxdepth 1 -type d -name 'crop_*-01' -mtime +"$MOIS_JOURS" -print -exec rm -rf {} + | sed 's/^/Supprimée : /'
