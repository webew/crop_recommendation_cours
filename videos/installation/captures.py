"""Les captures de la vidéo « Installation et étapes » (terminal.json) : les vraies sorties des commandes, dans un dépôt fraîchement
cloné depuis GitHub (dossier temporaire), comme chez un étudiant. Les chemins personnels sont remplacés par ~.

    python3 captures.py
"""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ICI = Path(__file__).parent
URL = "https://github.com/webew/crop_recommendation_cours.git"
CONFIG = "config/config.yaml"


def main() -> None:
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    # la configuration Git personnelle (couleurs, alias, conseils désactivés) ne doit pas changer les sorties
    env |= {"NO_COLOR": "1", "UV_NO_PROGRESS": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_PAGER": "cat", "LC_ALL": "en_US.UTF-8", "COLUMNS": "68"}   # 68 : la largeur du terminal dessiné
    with tempfile.TemporaryDirectory() as tmp:
        depot = Path(tmp) / "crop_recommendation_cours"

        def lancer(commande: str, ou: Path = depot, echec: bool = False) -> str:
            r = subprocess.run(commande.split(), cwd=ou, env=env, capture_output=True, text=True)
            if bool(r.returncode) != echec:
                raise RuntimeError(f"{commande} : code {r.returncode}\n{r.stdout}{r.stderr}")
            s = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", r.stdout + r.stderr)
            for chemin in (str(depot.resolve()), str(depot)):
                s = s.replace(chemin, "~/crop_recommendation_cours")
            return s.replace(str(Path.home()), "~").rstrip()

        def fichiers() -> list[str]:
            return sorted(p.name for p in depot.iterdir() if p.name != ".git")

        s = {"git_version": lancer("git --version", Path(tmp)), "uv_version": lancer("uv --version", Path(tmp))}
        s["clone"] = lancer(f"git clone --progress {URL}", Path(tmp))
        s["clone"] = "\n".join(x.rstrip() for x in s["clone"].splitlines() if "%" not in x or x.rstrip().endswith("done."))   # sans la progression
        s["hors_projet"] = [lancer("git checkout -f etape-0", Path(tmp), echec=True), lancer("uv sync", Path(tmp), echec=True)]
        s["fichiers_main"] = fichiers()
        s["tags"] = lancer("git tag --sort=version:refname --list etape-*")
        s["log"] = lancer("git log --oneline etape-13")
        s["checkout_0"] = lancer("git checkout -f etape-0")
        s["fichiers_0"] = fichiers()
        s["sync_0"] = lancer("uv sync")
        s["fichiers_0_sync"] = fichiers()
        s["config_0"] = (depot / CONFIG).read_text(encoding="utf-8")
        # l'étudiant modifie un fichier suivi et en crée un nouveau
        modifie = s["config_0"].replace("test_size: 0.2", "test_size: 0.3")
        assert modifie != s["config_0"]
        (depot / CONFIG).write_text(modifie, encoding="utf-8")
        (depot / "mes_notes.md").write_text("mes notes\n", encoding="utf-8")
        s["statut"] = lancer("git status --short")
        s["refus"] = {n: None for n in range(1, 14)}
        for n in s["refus"]:   # la première étape pour laquelle Git refuse
            r = subprocess.run(["git", "checkout", f"etape-{n}"], cwd=depot, env=env, capture_output=True, text=True)
            if r.returncode:
                s["refus"] = {"etape": n, "sortie": (r.stdout + r.stderr).rstrip()}
                break
            subprocess.run(["git", "checkout", "-q", "etape-0"], cwd=depot, env=env, check=True)
        s["checkout_1"] = lancer("git checkout -f etape-1")
        s["fichiers_1"] = fichiers()
        s["notes_restent"] = (depot / "mes_notes.md").exists()
        s["modification_perdue"] = "test_size: 0.3" not in (depot / CONFIG).read_text(encoding="utf-8")
        s["sync_1"] = lancer("uv sync")
        s["diff_01"] = lancer("git diff --stat etape-0 etape-1")
        s["diff_config"] = lancer(f"git diff etape-0 etape-1 -- {CONFIG}")
        s["checkout_2"] = lancer("git checkout -f etape-2")
        s["sync_2"] = lancer("uv sync")
        s["checkout_main"] = lancer("git checkout main")
    sortie = json.dumps(s, ensure_ascii=False, indent=1)
    assert not re.search(r"[\w.]+@[\w.]+\.\w+|/Users/|/home/", sortie), "adresse ou chemin personnel dans les captures"
    (ICI / "terminal.json").write_text(sortie, encoding="utf-8")


if __name__ == "__main__":
    main()
