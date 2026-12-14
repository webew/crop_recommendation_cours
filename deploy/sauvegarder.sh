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
# Puis les données de DVC (étape 16) : le bucket crop-donnees de Garage, copié dans /var/backups/crop/donnees/.
# Il faut la clé en lecture seule crop-sauvegarde, dans stockage.env, à côté de ce script.
#
# Quand tout a réussi, il note la date dans /var/lib/crop/mesures/, pour la surveillance (étape 17).
#
# Lancer à la main :   sudo systemctl start crop-sauvegarde
# Voir les résultats : sudo journalctl -u crop-sauvegarde
# =============================================================================
set -euo pipefail

DOSSIER="${DOSSIER:-/var/backups/crop}"
JOURS=14
MOIS_JOURS=400
MESURES="${MESURES:-/var/lib/crop/mesures}"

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

# Les données de DVC (étape 16), en dernier : si elles échouent, la sauvegarde de MLflow est déjà en place.
# Un seul dossier, complété chaque nuit, et non une copie par jour : DVC range chaque version des données
# sous son empreinte et ne modifie jamais un objet. rclone copy ajoute les nouveaux objets et ne supprime
# rien : un objet effacé par erreur dans le bucket reste dans la copie.
cles="$(dirname "$(readlink -f "$0")")/stockage.env"
if [ ! -f "$cles" ]; then
    echo "Données NON sauvegardées : $cles absent (clé crop-sauvegarde, voir le manuel, étape 16)." >&2
    exit 1
fi
install -d -m 700 "$DOSSIER/donnees"
rclone() { # rclone dans un conteneur, sur le réseau de Garage ; configuré par ses variables RCLONE_CONFIG_GARAGE_*,
           # sans fichier de configuration (/dev/null) ; les clés viennent de stockage.env
    docker run --rm --network stockage --env-file "$cles" \
        --cap-drop ALL --security-opt no-new-privileges \
        -e RCLONE_CONFIG=/dev/null -e RCLONE_CONFIG_GARAGE_TYPE=s3 -e RCLONE_CONFIG_GARAGE_PROVIDER=Other \
        -e RCLONE_CONFIG_GARAGE_ENDPOINT=http://garage:3900 -e RCLONE_CONFIG_GARAGE_REGION=garage \
        -v "$DOSSIER/donnees:/donnees" rclone/rclone:1.76.1 "$@"
}
rclone copy garage:crop-donnees /donnees
rclone check --one-way --log-level ERROR garage:crop-donnees /donnees # chaque objet du bucket est dans la copie, identique
echo "Données $DOSSIER/donnees : $(find "$DOSSIER/donnees" -type f | wc -l) objet(s), $(du -sh "$DOSSIER/donnees" | cut -f1)."

# La date de cette réussite, pour l'alerte « Sauvegarde trop ancienne » (étape 17). En toute fin : set -e arrête
# le script à la première erreur, la date n'avance donc que si TOUT a réussi. node-exporter lit ce fichier
# (755 et 644 : il n'est pas root). mv remplace le fichier d'un coup : jamais de lecture d'un fichier à moitié écrit.
install -d -m 755 "$MESURES"
{
    echo "# HELP crop_backup_last_success_timestamp_seconds Date de la dernière sauvegarde complète et réussie"
    echo "# TYPE crop_backup_last_success_timestamp_seconds gauge"
    echo "crop_backup_last_success_timestamp_seconds $(date +%s)"
} > "$MESURES/sauvegarde.tmp"
chmod 644 "$MESURES/sauvegarde.tmp"
mv "$MESURES/sauvegarde.tmp" "$MESURES/sauvegarde.prom"
