"""Garage sur le poste, sans serveur : lancement, initialisation, et branchement de DVC.

Variante locale de l'étape 14 (manipulations 2 à 4) : les mêmes opérations, sans les saisir.
Ce script ne sert que sur le poste : il n'est pas à copier sur le serveur.

    uv run python deploy/garage/garage_local.py

Relançable sans risque : chaque étape vérifie d'abord si elle a déjà été faite.

Pourquoi une initialisation ? Garage démarre vide, et refuse de stocker quoi que ce soit tant
qu'on ne lui a pas dit :
  1. quels serveurs stockent les données (la disposition, ou layout) : Garage est fait pour
     répartir les objets sur plusieurs serveurs, ce choix ne peut pas être deviné ;
  2. dans quel bucket ranger les objets ;
  3. qui a le droit d'y lire et d'y écrire : une clé d'accès, et ses droits sur le bucket.
Ce sont des décisions d'administration, pas des réglages : elles ne sont pas dans garage.toml.
L'image de PostgreSQL, elle, contient un script qui crée l'utilisateur et la base au premier
démarrage (POSTGRES_USER, POSTGRES_DB) ; celle de Garage ne contient que le programme garage.

Les opérations passent par « garage json-api », qui appelle l'API d'administration et répond en
JSON : plus sûr à lire depuis un programme que le texte affiché par « garage status ».
"""

import json
import secrets
import subprocess
import sys
from pathlib import Path

GARAGE_DIR = Path(__file__).resolve().parent
ROOT = GARAGE_DIR.parent.parent
CONTAINER = "garage"  # container_name dans compose.yaml
BUCKET = "crop-donnees"  # le bucket que vise .dvc/config (url = s3://crop-donnees/dvc)
KEY_NAME = "crop-poste"
REMOTE = "stockage"  # le stockage DVC par défaut, qui vise 127.0.0.1:3900
CAPACITY = 1_000_000_000  # 1 Go annoncé : sert à répartir entre serveurs, ce n'est pas un quota


def run(command: list[str], **kwargs) -> str:
    """Lance une commande ; s'arrête avec son message d'erreur si elle échoue."""
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", **kwargs
    )
    if result.returncode != 0:
        sys.exit(f"Échec de : {' '.join(command[:4])} …\n{result.stderr.strip()}")
    return result.stdout


def admin(endpoint: str, payload: dict | None = None):
    """Appelle l'API d'administration de Garage, dans le conteneur, et retourne sa réponse."""
    command = ["docker", "exec", "-i", "-e", "RUST_LOG=warn", CONTAINER, "/garage"]
    command += ["json-api", endpoint]
    if payload is None:  # les lectures sans paramètre refusent tout JSON
        return json.loads(run(command))
    return json.loads(run([*command, "-"], input=json.dumps(payload)))


def write_secret() -> None:
    """Crée deploy/garage/.env et son secret, s'il n'existe pas (Git l'ignore)."""
    env = GARAGE_DIR / ".env"
    if env.exists():
        print("Secret : deploy/garage/.env existe déjà.")
        return
    env.write_text(f"GARAGE_RPC_SECRET={secrets.token_hex(32)}\n", encoding="utf-8")
    print("Secret : deploy/garage/.env créé.")


def start() -> None:
    """Lance le conteneur et attend qu'il soit en bonne santé."""
    compose = ["docker", "compose", "-f", str(GARAGE_DIR / "compose.yaml")]
    run([*compose, "up", "-d", "--wait"])
    print("Garage : en service sur 127.0.0.1:3900.")


def assign_layout() -> None:
    """Un seul serveur, ce poste, qui stocke tout : sans disposition, Garage refuse tout objet."""
    if admin("GetClusterLayout")["version"] > 0:
        print("Disposition : déjà appliquée.")
        return
    node = admin("GetClusterStatus")["nodes"][0]["id"]
    role = {"id": node, "zone": "dc1", "capacity": CAPACITY, "tags": []}
    admin("UpdateClusterLayout", {"roles": [role]})
    admin("ApplyClusterLayout", {"version": 1})
    print(f"Disposition : version 1, un serveur ({node[:16]}).")


def create_bucket() -> str:
    """Le bucket qui reçoit les données : retourne son identifiant."""
    for bucket in admin("ListBuckets"):
        if BUCKET in bucket["globalAliases"]:
            print(f"Bucket {BUCKET} : existe déjà.")
            return bucket["id"]
    print(f"Bucket {BUCKET} : créé.")
    return admin("CreateBucket", {"globalAlias": BUCKET})["id"]


def create_key() -> tuple[str, str]:
    """La clé du poste : retourne son identifiant et son secret."""
    known = [key["id"] for key in admin("ListKeys") if key["name"] == KEY_NAME]
    if known:
        key = admin("GetKeyInfo", {"id": known[0], "showSecretKey": True})
        print(f"Clé {KEY_NAME} : existe déjà ({key['accessKeyId']}).")
    else:
        key = admin("CreateKey", {"name": KEY_NAME})
        print(f"Clé {KEY_NAME} : créée ({key['accessKeyId']}).")
    return key["accessKeyId"], key["secretAccessKey"]


def allow(bucket_id: str, key_id: str) -> None:
    """La clé du poste peut lire et écrire dans le bucket, sans l'administrer."""
    permissions = {"read": True, "write": True, "owner": False}
    admin(
        "AllowBucketKey",
        {"bucketId": bucket_id, "accessKeyId": key_id, "permissions": permissions},
    )
    print(f"Droits : {KEY_NAME} lit et écrit dans {BUCKET}.")


def configure_dvc(key_id: str, secret: str) -> None:
    """Range la clé dans .dvc/config.local, que Git ignore : le dépôt ne change pas."""
    dvc = [sys.executable, "-m", "dvc", "remote", "modify", "--local", REMOTE]
    run([*dvc, "access_key_id", key_id], cwd=ROOT)
    run([*dvc, "secret_access_key", secret], cwd=ROOT)
    print(f"DVC : clé rangée dans .dvc/config.local (stockage « {REMOTE} »).")


def main() -> None:
    write_secret()
    start()
    assign_layout()
    bucket_id = create_bucket()
    key_id, secret = create_key()
    allow(bucket_id, key_id)
    configure_dvc(key_id, secret)
    print("Prêt : uv run dvc push envoie les données dans Garage.")


if __name__ == "__main__":
    main()
