#!/usr/bin/env bash
# =============================================================================
# Surveillance de la dérive (étape 18), lancée chaque nuit par crop-derive.timer.
#
# Lance le conteneur « derive » de compose.yaml : il compare les requêtes récentes aux données qui ont
# entraîné le champion, range son rapport dans MLflow et écrit ses résultats sur la sortie standard.
# Ils sont placés dans /var/lib/crop/mesures/, où node-exporter les lit pour Prometheus (étape 17).
#
# Il faut derive.env, à côté de ce script : la clé S3 en lecture seule (voir le manuel, étape 18).
#
# Lancer à la main :   sudo systemctl start crop-derive
# Voir les résultats : sudo journalctl -u crop-derive
# =============================================================================
set -euo pipefail

MESURES="${MESURES:-/var/lib/crop/mesures}"
cd "$(dirname "$(readlink -f "$0")")"

if [[ ! -f derive.env ]]; then
    echo "derive.env absent (clé crop-surveillance, voir le manuel, étape 18)." >&2
    exit 1
fi

install -d -m 755 "$MESURES"
tmp="$(mktemp "$MESURES/derive.XXXXXX")"
trap 'rm -f "$tmp"' EXIT

# --no-deps : ne rien démarrer ni recréer d'autre. -T : pas de terminal, la sortie est redirigée.
docker compose run --rm --no-deps -T derive > "$tmp"

# set -e : en cas d'échec, l'ancien fichier reste, et sa date finit par déclencher l'alerte
chmod 644 "$tmp"
mv "$tmp" "$MESURES/derive.prom"
