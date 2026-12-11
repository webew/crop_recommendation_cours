"""Les captures de la vidéo « L'application » : les vraies sorties des commandes et les vraies interfaces (MLflow, API, rapport
de dérive), dans une copie fraîche de main, comme chez un étudiant qui a terminé le cours.

- captures/terminal.json : sorties de docker compose, tune, train, promote, simulate, drift ; réponses de l'API ; journal ;
- captures/*.png et zones.json : les interfaces dans Chrome, et la place des éléments à montrer (en fractions de l'image) ;
- captures/temperatures.json vient de donnees.py (les deux distributions de la température, superposées dans la vidéo).

La pile Docker des captures est un projet à part (COMPOSE_PROJECT_NAME), sur les ports MLFLOW_PORT et API_PORT : elle ne touche
ni aux volumes ni aux conteneurs du cours. Elle est supprimée à la fin (volumes et images construites compris).
Les sorties sont réécrites comme avec les noms et ports du cours (5001, 8000) ; les chemins personnels sont remplacés par ~.
Le fichier de données est copié depuis le dépôt (le stockage DVC est propre à chaque poste).

    uv run --no-project --with playwright python captures.py      # Docker démarré, Google Chrome installé
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ICI = Path(__file__).parent
DEPOT = ICI.parent.parent
SORTIE = ICI / "captures"
PROJET, MLFLOW, API = "video-application", 5011, 8011
VUE = {"width": 1200, "height": 675}
RIZ = {"N": 90, "P": 42, "K": 43, "temperature": 20.8, "humidity": 82.0, "ph": 6.5, "rainfall": 202.9}
PANNE = {**RIZ, "ph": 15.0}


def nettoyer(texte: str, copie: Path) -> str:
    texte = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", texte)
    for chemin in (str(copie.resolve()), str(copie), copie.as_posix()):
        texte = texte.replace(chemin, "~/crop_recommendation_cours")
    texte = texte.replace(str(Path.home()), "~").replace(PROJET, "crop_recommendation_cours")
    return texte.replace(str(MLFLOW), "5001").replace(str(API), "8000").rstrip()


def attendre(url: str, delai: float = 180) -> None:
    fin = time.time() + delai
    while time.time() < fin:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except (OSError, urllib.error.HTTPError):
            time.sleep(1)
    raise TimeoutError(url)


def appeler(route: str, corps: dict | None = None) -> tuple[int, dict]:
    requete = urllib.request.Request(f"http://127.0.0.1:{API}{route}", data=json.dumps(corps).encode() if corps else None,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(requete) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


class Navigateur:
    """Le Chrome installé, et les captures avec la place des éléments à montrer."""

    def __init__(self, p):
        self.navigateur = p.chromium.launch(channel="chrome")
        self.page = self.navigateur.new_page(viewport=VUE, device_scale_factor=2.4, locale="fr-FR")
        self.zones: dict = {}

    def photo(self, nom: str, **elements) -> None:
        self.page.mouse.move(0, 0)
        self.page.wait_for_timeout(1200)
        self.page.screenshot(path=SORTIE / f"{nom}.png")
        self.zones[nom] = {}
        for cle, element in elements.items():
            b = element.bounding_box()
            self.zones[nom][cle] = [b["x"] / VUE["width"], b["y"] / VUE["height"],
                                    (b["x"] + b["width"]) / VUE["width"], (b["y"] + b["height"]) / VUE["height"]]


def photos_mlflow(n: Navigateur) -> None:
    p = n.page
    url = f"http://127.0.0.1:{MLFLOW}"
    p.goto(url, wait_until="load")
    p.wait_for_timeout(6000)   # l'interface interroge le serveur en continu : pas d'état « inactif » à attendre
    p.get_by_text("Model training", exact=True).click()   # le mode du cours, sans le bandeau ni l'assistant
    p.wait_for_timeout(1500)
    for bouton in ("Close alert", "Close"):
        cible = p.get_by_role("button", name=bouton, exact=True)
        if cible.count():
            cible.first.click()
            p.wait_for_timeout(800)
    p.goto(url + "/#/")
    p.reload()
    p.wait_for_timeout(5000)
    p.get_by_role("link", name="crop-recommendation").first.click()
    p.wait_for_timeout(4000)
    if "/runs" not in p.url:
        p.goto(p.url.split("?")[0].rstrip("/") + "/runs")
        p.wait_for_timeout(4000)
    p.get_by_role("link", name="train", exact=True).first.click()
    p.wait_for_timeout(5000)
    tags = p.get_by_text("Tags", exact=True).first
    tags.evaluate("e => e.scrollIntoView({block: 'start'})")
    p.wait_for_timeout(1000)
    n.photo("mlflow_run", tags=tags, md5=p.get_by_text("data_md5", exact=False).first,
            commit=p.get_by_text("git_commit", exact=False).first, stage=p.get_by_text("stage", exact=False).first)
    cv = p.get_by_text("cv_f1_macro_mean", exact=True).first
    cv.evaluate("e => e.scrollIntoView({block: 'center'})")
    p.wait_for_timeout(1000)
    n.photo("mlflow_mesures", cv=cv, accuracy=p.get_by_text("accuracy", exact=True).first,
            estimators=p.get_by_text("n_estimators", exact=True).first)
    p.goto(url + "/#/models/crop-recommendation")
    p.wait_for_timeout(5000)
    n.photo("mlflow_registre", champion=p.get_by_text("champion", exact=False).first,
            version=p.get_by_role("link", name="Version 1", exact=True).first)


def photos_api(n: Navigateur) -> None:
    p = n.page
    p.goto(f"http://127.0.0.1:{API}/docs", wait_until="load")
    p.wait_for_timeout(3000)
    p.locator("#operations-default-predict_predict_post .opblock-summary").click()
    p.wait_for_timeout(1000)
    p.get_by_role("button", name="Try it out").click()
    p.wait_for_timeout(800)
    p.locator("#operations-default-predict_predict_post textarea").fill(json.dumps(RIZ, indent=2))
    p.get_by_role("button", name="Execute").click()
    p.wait_for_timeout(2500)
    reponse = p.locator("#operations-default-predict_predict_post .live-responses-table .response-col_description pre").first
    reponse.evaluate("e => e.scrollIntoView({block: 'center'})")
    p.wait_for_timeout(800)
    n.photo("api_essai", reponse=reponse)


def photos_rapport(n: Navigateur, rapport: Path) -> None:
    p = n.page
    p.goto(rapport.as_uri(), wait_until="load")
    p.wait_for_timeout(6000)
    titre = p.get_by_text("temperature", exact=True).first
    titre.evaluate("e => e.scrollIntoView({block: 'center'})")
    p.wait_for_timeout(1500)
    n.photo("rapport_tableau", temperature=titre)


def main() -> None:
    from playwright.sync_api import sync_playwright

    SORTIE.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "MLFLOW_TRACKING_URI", "API_URL")}
    env |= {"NO_COLOR": "1", "UV_NO_PROGRESS": "1", "PYTHONIOENCODING": "utf-8", "COMPOSE_PROJECT_NAME": PROJET,
            "MLFLOW_PORT": str(MLFLOW), "API_PORT": str(API), "COMPOSE_PROGRESS": "plain", "COMPOSE_ANSI": "never",
            "MLFLOW_DISABLE_AGENT_HINT": "1", "USERNAME": "etudiant", "USER": "etudiant", "LOGNAME": "etudiant"}   # l'auteur des runs
    local = env | {"MLFLOW_TRACKING_URI": f"http://127.0.0.1:{MLFLOW}", "API_URL": f"http://127.0.0.1:{API}"}
    s: dict = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        copie = Path(tmp) / "crop_recommendation_cours"

        def lancer(*commande: str, codes=(0,), avec=env) -> str:
            r = subprocess.run(commande, cwd=copie, env=avec, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode not in codes:
                raise RuntimeError(f"{commande} : code {r.returncode}\n{r.stdout}{r.stderr}")
            return nettoyer(r.stdout + r.stderr, copie)

        subprocess.run(["git", "clone", "-q", "--branch", "main", str(DEPOT), str(copie)], check=True)
        shutil.copy(DEPOT / "data/raw/crop_recommendation.csv", copie / "data/raw/crop_recommendation.csv")
        (copie / ".env").write_text((copie / ".env.example").read_text(encoding="utf-8").replace("POSTGRES_PASSWORD=", "POSTGRES_PASSWORD=video-application"), encoding="utf-8")
        s["commit"] = lancer("git", "rev-parse", "HEAD")
        s["statut"] = lancer("git", "status", "--porcelain")
        assert s["statut"] == "", s["statut"]   # sinon git_commit serait suffixé par -dirty
        s["config"] = (copie / "config/config.yaml").read_text(encoding="utf-8")
        lancer("uv", "sync")
        lancer("docker", "compose", "build")
        try:
            s["up"] = lancer("docker", "compose", "up", "-d")
            fin = time.time() + 240   # l'API cherche le champion, ne le trouve pas, et s'arrête
            while "Exited" not in lancer("docker", "compose", "ps", "-a", "--format", "{{.Status}}", "api"):
                if time.time() > fin:
                    raise TimeoutError("l'API ne s'est pas arrêtée")
                time.sleep(3)
            s["ps_avant"] = lancer("docker", "compose", "ps", "-a", "--format", "table {{.Service}}\t{{.Status}}")
            s["logs_api"] = lancer("docker", "compose", "logs", "--no-log-prefix", "--tail", "12", "api")
            s["tune"] = lancer("uv", "run", "tune", avec=local)
            s["train"] = lancer("uv", "run", "train", avec=local)
            s["promote"] = lancer("uv", "run", "promote", avec=local)
            s["restart"] = lancer("docker", "compose", "restart", "api")
            attendre(f"http://127.0.0.1:{API}/health")
            s["ps_apres"] = lancer("docker", "compose", "ps", "-a", "--format", "table {{.Service}}\t{{.Status}}")
            s["health"] = appeler("/health")
            s["riz"] = appeler("/predict", RIZ)
            s["panne"] = appeler("/predict", PANNE)
            s["journal"] = lancer("docker", "compose", "exec", "api", "tail", "-n", "1", "logs/requests.jsonl")
            with sync_playwright() as p:
                n = Navigateur(p)
                photos_mlflow(n)
                photos_api(n)
                lancer("docker", "compose", "exec", "api", "rm", "-f", "logs/requests.jsonl")
                s["simulate"] = lancer("uv", "run", "simulate", "--scenario", "region-chaude", avec=local)
                lancer("docker", "compose", "cp", "api:app/logs/requests.jsonl", "logs/")
                s["drift"] = lancer("uv", "run", "drift", codes=(1,), avec=local)
                photos_rapport(n, copie / "reports/drift_report.html")
                (SORTIE / "zones.json").write_text(json.dumps(n.zones, indent=1), encoding="utf-8")
                n.navigateur.close()
        finally:
            subprocess.run(["docker", "compose", "down", "-v", "--rmi", "local"], cwd=copie, env=env, capture_output=True)
    sortie = json.dumps(s, ensure_ascii=False, indent=1)
    assert not re.search(r"[\w.]+@[\w.]+\.\w+|/Users/|/home/|C:\\\\Users", sortie), "adresse ou chemin personnel dans les captures"
    (SORTIE / "terminal.json").write_text(sortie, encoding="utf-8")
    print("captures :", ", ".join(sorted(p.name for p in SORTIE.iterdir())))


if __name__ == "__main__":
    main()
