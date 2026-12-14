#!/usr/bin/env bash
# =============================================================================
# Déploiement d'une nouvelle version, lancé par GitHub Actions par SSH (étape 15).
#
# C'est la SEULE commande que la clé SSH de GitHub Actions peut lancer sur le serveur.
# Dans ~deploiement/.ssh/authorized_keys :
#   restrict,command="/opt/apps/crop/deployer.sh" ssh-ed25519 AAAA… github-actions-crop
# Quoi que le client SSH demande, c'est ce script qui s'exécute. La commande demandée arrive dans
# la variable SSH_ORIGINAL_COMMAND, et le script la vérifie : « deployer sha-<commit> ».
#
# Il télécharge les images, remplace IMAGE_TAG dans .env, recrée les services et attend que l'API
# réponde. Si elle ne répond pas, il remet la version précédente et se termine en erreur.
# Il ne garde sur le disque que les images de la version en service et de la précédente.
# =============================================================================
set -euo pipefail

read -r action tag reste <<< "${SSH_ORIGINAL_COMMAND:-}" || true
if [[ "${action:-}" != "deployer" || -n "${reste:-}" ]]; then
    echo "Commande refusée." >&2
    exit 1
fi
# sha- suivi de 7 à 40 chiffres hexadécimaux : l'étiquette publiée par la CI (type=sha), rien d'autre
if [[ ! "${tag:-}" =~ ^sha-[0-9a-f]{7,40}$ ]]; then
    echo "Version invalide." >&2
    exit 1
fi

cd "$(dirname "$(readlink -f "$0")")" # le dossier de l'application, où se trouvent compose.yaml et .env

ancien="$(grep -m1 '^IMAGE_TAG=' .env | cut -d= -f2-)" || true
if [[ -z "$ancien" ]]; then
    echo "IMAGE_TAG absent de .env." >&2
    exit 1
fi

changer_version() {
    # .env contient aussi le mot de passe de la base : on ne remplace que la ligne IMAGE_TAG.
    # Réécriture sur place, sans sed -i : sed -i crée un fichier temporaire dans le dossier,
    # où « deploiement » n'a pas le droit d'écrire ; il n'a le droit d'écrire que dans .env.
    local autres
    autres="$(grep -v '^IMAGE_TAG=' .env || true)"
    printf '%s\nIMAGE_TAG=%s\n' "$autres" "$1" > .env
}

api_en_service() {
    # le contrôle de santé de l'image (route /health), pendant 2 minutes au plus
    local etat
    for _ in $(seq 1 40); do
        etat="$(docker inspect -f '{{.State.Health.Status}}' crop-api 2>/dev/null || echo inconnu)"
        [[ "$etat" == healthy ]] && return 0
        sleep 3
    done
    return 1
}

nettoyer_images() {
    # Chaque version garde son étiquette (sha-…) : sans ce ménage, les anciennes images (près de 4 Go
    # par version) rempliraient le disque. On ne garde que la version en service et la précédente,
    # et on ne touche qu'aux images de cette application.
    local depot
    for depot in $(docker compose --profile derive config --images | sed 's/:[^:]*$//' | sort -u); do
        docker images "$depot" --format '{{.Repository}}:{{.Tag}}' \
            | grep -E ':(sha|etape)-' | grep -vx -e "$depot:$tag" -e "$depot:$ancien" \
            | xargs -r docker rmi > /dev/null 2>&1 || true
    done
}

echo "Version en service : $ancien ; nouvelle version : $tag"

# 1. Télécharger les images, sans rien changer encore. IMAGE_TAG passé ainsi l'emporte sur celui de .env.
# --profile derive : aussi l'image de la surveillance de la dérive (étape 18), que « up » ne démarre pas.
if ! IMAGE_TAG="$tag" docker compose --profile derive pull --quiet; then
    echo "Images $tag introuvables (la CI les a-t-elle publiées ?) : rien n'a changé, $ancien reste en service." >&2
    exit 1
fi

# 2. Changer de version et attendre que l'API réponde.
changer_version "$tag"
if docker compose up -d --remove-orphans && api_en_service; then
    nettoyer_images
    echo "Version $tag en service."
    exit 0
fi

# 3. Sinon, revenir à la version précédente, dont les images sont encore là.
echo "La version $tag ne démarre pas : retour à la version $ancien." >&2
docker compose logs --tail 30 api >&2 || true
changer_version "$ancien"
docker compose up -d --remove-orphans
if api_en_service; then
    echo "Version $ancien rétablie." >&2
else
    echo "ATTENTION : la version $ancien ne répond pas non plus." >&2
fi
exit 1
