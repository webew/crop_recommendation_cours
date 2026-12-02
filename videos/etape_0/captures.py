"""Les captures de la vidéo de l'étape 0 : les vraies sorties des commandes, les vraies valeurs du notebook, la vraie interface MLflow.

Tout se passe dans une copie fraîche du dépôt (dans un dossier temporaire), comme chez un étudiant qui vient de cloner :
- captures/terminal.json : sorties de `git checkout -f etape-0`, de `uv sync` et du serveur MLflow, contenu de fichiers ;
- captures/donnees.json : les valeurs calculées par le notebook (exécuté en entier, une cellule ajoutée à la fin les écrit) ;
- captures/mlflow_*.png et zones.json : l'interface dans Chrome, et la place des éléments à montrer (en fractions de l'image).

Le serveur de la vidéo écoute sur le port 5001 ; celui des captures sur PORT, pour ne pas gêner un serveur déjà lancé.
Les sorties sont réécrites comme si c'était le port 5001, les chemins personnels sont remplacés par ~, l'utilisateur par « etudiant ».

    uv run --no-project --with playwright python captures.py
"""
import json
import os
import re
import signal
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

ICI = Path(__file__).parent
DEPOT = ICI.parent.parent
SORTIE = ICI / "captures"
PORT = 5011
URL = f"http://127.0.0.1:{PORT}"
ETAPE = "etape-0"
VUE = {"width": 1200, "height": 675}
NOTEBOOK = "notebooks/01_demarche_modelisation.ipynb"

# ajoutée à la fin de la copie du notebook : écrit les valeurs que la vidéo affiche
CELLULE = '''
import json as _json
_plis = cross_validate(candidats["forêt aléatoire"], X_train, y_train, cv=cv, scoring="f1_macro")["test_score"]
_json.dump({
    "lignes": len(df), "colonnes": list(df.columns), "tete": df.head(5).round(1).astype(str).values.tolist(),
    "cultures": list(profil_z.index), "variables": features, "profil": profil_z.values.tolist(), "corr": corr.values.tolist(),
    "entrainement": len(X_train), "test": len(X_test), "plis": _plis.tolist(),
    "comparaison": [[r["modèle"], r["f1_macro_moyen"], r["f1_macro_écart_type"]] for r in resultats],
    "grille": [[int(r.param_n_estimators), None if pd.isna(r.param_max_depth) else int(r.param_max_depth), r.mean_test_score] for r in grille.itertuples()],
    "meilleurs": recherche.best_params_, "test_metrics": test_metrics,
    "erreurs": erreurs.values.tolist(), "importances": importances.to_dict(),
}, open("donnees.json", "w"), ensure_ascii=False, default=float)
'''


def nettoyer(texte: str, copie: Path) -> str:
    texte = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", texte)
    for chemin in (str(copie.resolve()), str(copie)):
        texte = texte.replace(chemin, "~/crop_recommendation_cours")
    return texte.replace(str(Path.home()), "~").replace(str(PORT), "5001").rstrip()


def attendre(url: str, delai: float = 60) -> None:
    fin = time.time() + delai
    while time.time() < fin:
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(url)


class Interface:
    """Le Chrome installé (aucun navigateur à télécharger) et les captures de l'interface MLflow."""

    def __init__(self, p):
        self.navigateur = p.chromium.launch(channel="chrome")
        self.page = self.navigateur.new_page(viewport=VUE, device_scale_factor=2.4, locale="fr-FR")
        self.zones: dict = {}
        self.page.goto(URL, wait_until="load")
        self.page.wait_for_timeout(6000)   # l'interface interroge le serveur en continu : pas d'état « inactif » à attendre
        # l'interface du cours : le mode « Model training », sans le bandeau de télémétrie ni le panneau de l'assistant
        self.page.get_by_text("Model training", exact=True).click()
        self.page.wait_for_timeout(1500)
        for bouton in ("Close alert", "Close"):
            cible = self.page.get_by_role("button", name=bouton, exact=True)
            if cible.count():
                cible.first.click()
                self.page.wait_for_timeout(800)

    def photo(self, nom: str, **elements) -> None:
        self.page.mouse.move(0, 0)
        self.page.wait_for_timeout(1200)
        self.page.screenshot(path=SORTIE / f"mlflow_{nom}.png")
        self.zones[nom] = {}
        for cle, element in elements.items():
            b = element.bounding_box()
            self.zones[nom][cle] = [b["x"] / VUE["width"], b["y"] / VUE["height"],
                                    (b["x"] + b["width"]) / VUE["width"], (b["y"] + b["height"]) / VUE["height"]]


def photos_vide(i: Interface) -> None:
    p = i.page
    i.photo("vide", genai=p.get_by_text("GenAI", exact=True), mode=p.get_by_text("Model training", exact=True).first,
            defaut=p.get_by_role("link", name="Default", exact=True))


def photos_remplie(i: Interface) -> None:
    p = i.page
    p.goto(URL + "/#/")
    p.reload()
    p.wait_for_timeout(5000)
    experience = p.get_by_role("link", name="crop-recommendation-exploration").first
    i.photo("accueil", experience=experience)
    experience.click()
    p.wait_for_timeout(4000)
    if "/runs" not in p.url:
        p.goto(p.url.split("?")[0].rstrip("/") + "/runs")
        p.wait_for_timeout(4000)
    modeles = ["forêt aléatoire", "k plus proches voisins", "régression logistique"]
    noms = ["modèle final", "réglage forêt aléatoire", *modeles]
    liens = {f"run{k}": p.get_by_role("link", name=n, exact=True).first for k, n in enumerate(noms)}
    i.photo("runs", **liens)
    cases = p.get_by_role("checkbox", name=re.compile("Press Space to toggle row selection"))
    for k in (2, 3, 4):   # les lignes sont dans l'ordre de « noms » (du plus récent au plus ancien)
        cases.nth(k).click()
        p.wait_for_timeout(400)
    comparer = p.get_by_role("button", name="Compare", exact=True).or_(p.get_by_role("link", name="Compare", exact=True)).first
    i.photo("coches", comparer=comparer, **liens, case2=cases.nth(2), case4=cases.nth(4))
    comparer.click()
    p.wait_for_timeout(5000)
    metrique = p.get_by_text("cv_f1_macro_mean", exact=True).last
    metrique.evaluate("e => e.scrollIntoView({block: 'center'})")
    i.photo("comparer", metrique=metrique)
    p.go_back()
    p.wait_for_timeout(4000)
    p.get_by_role("link", name="modèle final", exact=True).first.click()
    p.wait_for_timeout(4000)
    onglet = p.get_by_role("tab", name="Artifacts")
    i.photo("final", artifacts=onglet)
    accuracy = p.get_by_text("test_accuracy", exact=True).first
    accuracy.evaluate("e => e.scrollIntoView({block: 'start'})")
    i.photo("resultats", accuracy=accuracy, f1=p.get_by_text("test_f1_macro", exact=True).first,
            arbres=p.get_by_text("n_estimators", exact=True).first, profondeur=p.get_by_text("max_depth", exact=True).first)
    onglet.click()
    p.wait_for_timeout(2500)
    p.get_by_text("confusion_matrix.png", exact=True).first.click()
    p.wait_for_timeout(3500)
    i.photo("artefacts", fichier=p.get_by_text("confusion_matrix.png", exact=True).first,
            premier=p.get_by_text("classification_report.txt", exact=True).first,
            dernier=p.get_by_text("importance_des_variables.png", exact=True).first)


def main() -> None:
    from playwright.sync_api import sync_playwright

    SORTIE.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env |= {"NO_COLOR": "1", "UV_NO_PROGRESS": "1", "MLFLOW_DISABLE_AGENT_HINT": "1", "LOGNAME": "etudiant", "USER": "etudiant"}
    with tempfile.TemporaryDirectory() as tmp:
        copie = Path(tmp) / "crop_recommendation_cours"

        def lancer(*commande: str) -> str:
            r = subprocess.run(commande, cwd=copie, env=env, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stdout + r.stderr)
            return nettoyer(r.stdout + r.stderr, copie)

        subprocess.run(["git", "clone", "-q", "--branch", "main", str(DEPOT), str(copie)], check=True)
        sorties = {"checkout": lancer("git", "checkout", "-f", ETAPE), "sync": lancer("uv", "sync")}
        sorties["venv"] = sorted(p.name for p in copie.iterdir() if p.name != ".git")
        sorties["fichiers"] = {f: (copie / f).read_text(encoding="utf-8")
                               for f in ("pyproject.toml", "config/config.yaml", "src/crop_recommendation_tp/config.py")}
        verrou = (copie / "uv.lock").read_text(encoding="utf-8")
        sorties["verrou"] = re.findall(r'^name = "(.+)"\nversion = "(.+)"$', verrou, re.M)

        with open(Path(tmp) / "serveur.log", "w+") as journal:
            serveur = subprocess.Popen(
                ["uv", "run", "mlflow", "server", "--backend-store-uri", "sqlite:///mlflow.db", "--host", "127.0.0.1", "--port", str(PORT)],
                cwd=copie, env=env, stdout=journal, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                attendre(f"{URL}/health")
                with sync_playwright() as p:
                    interface = Interface(p)
                    photos_vide(interface)
                    # le notebook, sur le serveur des captures
                    config = copie / "config/config.yaml"
                    config.write_text(config.read_text(encoding="utf-8").replace("5001", str(PORT)), encoding="utf-8")
                    nb = json.loads((copie / NOTEBOOK).read_text(encoding="utf-8"))
                    nb["cells"].append({"cell_type": "code", "id": "valeurs", "metadata": {}, "outputs": [], "execution_count": None, "source": CELLULE})
                    (copie / NOTEBOOK).write_text(json.dumps(nb), encoding="utf-8")
                    lancer("uv", "run", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", NOTEBOOK)
                    (SORTIE / "donnees.json").write_text((copie / "donnees.json").read_text(encoding="utf-8"), encoding="utf-8")
                    photos_remplie(interface)
                    (SORTIE / "zones.json").write_text(json.dumps(interface.zones, indent=1), encoding="utf-8")
                    interface.navigateur.close()
            finally:
                os.killpg(serveur.pid, signal.SIGTERM)
                serveur.wait(timeout=30)
            journal.seek(0)
            sorties["serveur"] = "\n".join(nettoyer(journal.read(), copie).splitlines()[:40])
    (SORTIE / "terminal.json").write_text(json.dumps(sorties, ensure_ascii=False, indent=1), encoding="utf-8")
    print("captures :", ", ".join(sorted(p.name for p in SORTIE.iterdir())))


if __name__ == "__main__":
    main()
