"""Étape 0, point de départ : l'installation, les fichiers du projet, la démarche du notebook, les essais dans MLflow.
Les sorties, les valeurs et l'interface affichées viennent de captures.py (captures/), la voix de narration.py.

    uv run --no-project --with manim manim -r 1920,1080 --frame_rate 30 --disable_caching -o etape_0.mp4 etape_0.py Etape0

Pour un brouillon de quelques séquences : SEQUENCES=6-9 devant la commande (temps.json n'est alors pas écrit).
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, ORIGIN, RIGHT, UL, UP, UR, Arrow, Create, CurvedArrow, Dot, Ellipse, FadeIn, FadeOut, Group, GrowFromEdge, LaggedStart, Line,
    Rectangle, RoundedRectangle, Square, Triangle, VGroup, interpolate_color, ManimColor,
)

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_ecran import (  # noqa: E402
    BARRE, FOND, VERT, Bloc, cadenas, cadre_sur, clic, curseur, entourer, fenetre, image, poser, python, taper, yaml, zone,
)
from outils_manim import BLEU, CLAIR, GRIS, JAUNE, ORANGE, SceneNarree, texte  # noqa: E402

ROUGE = "#ff5c6c"
CAPTURES = json.loads((ICI / "captures" / "terminal.json").read_text(encoding="utf-8"))
D = json.loads((ICI / "captures" / "donnees.json").read_text(encoding="utf-8"))
ZONES = json.loads((ICI / "captures" / "zones.json").read_text(encoding="utf-8"))
CHECKOUT, SYNC = CAPTURES["checkout"].splitlines(), CAPTURES["sync"].splitlines()
FICHIERS = {k: v.rstrip().splitlines() for k, v in CAPTURES["fichiers"].items()}
VERSIONS = dict(CAPTURES["verrou"])
PYTHON = re.search(r"CPython (\S+)", CAPTURES["sync"]).group(1)
SCORES = {n: (m, e) for n, m, e in D["comparaison"]}

# ce que dit la narration, vérifié sur les valeurs du notebook
assert (D["lignes"], len(D["cultures"]), len(D["variables"]), D["entrainement"], D["test"]) == (2200, 22, 7, 1760, 440)
assert D["meilleurs"] == {"max_depth": None, "n_estimators": 200} and D["erreurs"] == [["blackgram", "maize"], ["rice", "jute"]]
assert round(SCORES["forêt aléatoire"][0] * 100, 1) == 99.4 and round(D["test_metrics"]["test_accuracy"] * 100, 1) == 99.5
assert abs(np.mean(D["plis"]) - SCORES["forêt aléatoire"][0]) < 1e-9
assert sorted(D["importances"], key=D["importances"].get)[::-1][:4] == ["rainfall", "humidity", "K", "P"]


def pc(x, n=1):
    return f"{x * 100:.{n}f}".replace(".", ",") + " %"


def boite(contenu, couleur=BLEU, largeur=None, hauteur=0.8, taille=24, fond=FOND):
    t = texte(contenu, taille, couleur if couleur != GRIS else CLAIR)
    r = RoundedRectangle(width=largeur or t.width + 0.6, height=hauteur, corner_radius=0.12, stroke_color=couleur, stroke_width=2.5, fill_color=fond, fill_opacity=1)
    return VGroup(r, t.move_to(r))


def ligne_serveur(motif):
    li = next(x for x in CAPTURES["serveur"].splitlines() if motif in x)
    return re.sub(r"^\S+ \S+ (?=INFO)", "", li)


class Etape0(SceneNarree):
    DOSSIER = ICI

    def construct(self):
        self.titre = None
        demande = os.environ.get("SEQUENCES")
        a, b = map(int, demande.split("-")) if demande else (0, len(self.narration) - 1)
        for k in range(a, b + 1):
            getattr(self, f"s{k}")()
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
        if not demande:
            self.ecrire_temps()

    # ------------------------------------------------------------------ gestes communs
    def vider(self, *garder):
        """Efface l'écran, sauf le titre et ce qu'on garde."""
        gardes = {id(m) for g in (self.titre, *garder) if g is not None for m in g.get_family()}
        restes = [m for m in self.mobjects if id(m) not in gardes and not any(id(x) in gardes for x in m.get_family())]
        return [FadeOut(Group(*restes))] if restes else []

    def intituler(self, t):
        ancien, self.titre = self.titre, texte(f"Étape 0 · {t}", 26, GRIS).to_edge(UP, buff=0.25)
        return ([FadeOut(ancien)] if ancien else []) + [FadeIn(self.titre)]

    def navigateur(self, nom):
        """Une fenêtre de navigateur et la capture demandée."""
        nav = fenetre(11.7, 7.02, "").move_to(DOWN * 0.36)
        adresse = Bloc(["http://127.0.0.1:5001"], 0.12).move_to(nav[1])
        return nav, adresse, self.capture(nom, nav)

    def capture(self, nom, nav):
        return image(ICI / "captures" / f"mlflow_{nom}.png", 11.62).next_to(nav[1], DOWN, buff=0.01)

    # ------------------------------------------------------------------ introduction
    def s0(self):
        grand = VGroup(texte("Étape 0", 64, JAUNE, gras=True), texte("Point de départ", 40)).arrange(DOWN, buff=0.35)
        noms = ["azote", "phosphore", "potassium", "température", "humidité", "pH", "pluie"]
        entrees = VGroup(*[boite(n, BLEU, 2.3, 0.5, 20) for n in noms]).arrange(DOWN, buff=0.14).move_to([-4.6, 0.75, 0])
        modele = boite("modèle", JAUNE, 2.4, 1.3, 30).move_to([0, 0.75, 0])
        cultures = VGroup(*[boite(n, VERT if n == "riz" else GRIS, 2.1, 0.5, 20) for n in ["maïs", "riz", "café", "coton", "banane"]]).arrange(DOWN, buff=0.14)
        sortie = VGroup(cultures, texte("… 22 cultures", 22, GRIS)).arrange(DOWN, buff=0.2).move_to([4.6, 0.75, 0])
        fl1 = VGroup(*[Line(e.get_right(), modele.get_left(), color=GRIS, stroke_width=2) for e in entrees])
        fl2 = Arrow(modele.get_right(), cultures[1].get_left(), color=VERT, buff=0.12, stroke_width=4)
        chaine = VGroup(*[boite(n, GRIS, 2.75, 0.8, 22) for n in ["notebook", "code testé", "modèle servi", "surveillance"]]).arrange(RIGHT, buff=0.55).to_edge(DOWN, buff=0.7)
        liens = VGroup(*[Arrow(chaine[i].get_right(), chaine[i + 1].get_left(), color=GRIS, buff=0.05, stroke_width=4) for i in range(3)])
        actif = boite("notebook", JAUNE, 2.75, 0.8, 22).move_to(chaine[0])
        self.sequence(0, [
            ((0, 0.0), [FadeIn(grand, shift=UP * 0.2)], 0.8),
            ((1, 0.0), lambda: [FadeOut(grand), *self.intituler("Point de départ")], 0.5),
            ((1, 0.9), [FadeIn(modele)], 0.4),
            ((1, 2.0), [FadeIn(sortie), Create(fl2)], 0.7),
            ((1, 3.6), [LaggedStart(*[FadeIn(e, shift=RIGHT * 0.2) for e in entrees], lag_ratio=0.2), Create(fl1)], 1.4),
            ((2, 0.0), [FadeIn(actif, shift=UP * 0.2)], 0.6),
            ((3, 0.3), [LaggedStart(*[FadeIn(Group(liens[i], chaine[i + 1]), shift=RIGHT * 0.2) for i in range(3)], lag_ratio=0.6)], 2.4),
        ])

    def s1(self):
        points = ["Installer l'étape", "Comprendre les fichiers du projet", "Dérouler le notebook", "Retrouver chaque essai dans MLflow"]
        lignes = VGroup()
        for k, p in enumerate(points):
            rond = VGroup(Dot(radius=0.32, color=BLEU), texte(str(k + 1), 28, gras=True))
            lignes.add(VGroup(rond, texte(p, 34)).arrange(RIGHT, buff=0.4))
        lignes.arrange(DOWN, buff=0.6, aligned_edge=LEFT)
        self.sequence(1, [
            ((0, 0.0), self.vider, 0.5),
            ((0, 0.8), [FadeIn(lignes[0], shift=RIGHT * 0.2)], 0.5),
            *[((k, 0.0), [FadeIn(lignes[k], shift=RIGHT * 0.2)], 0.5) for k in (1, 2, 3)],
        ])

    # ------------------------------------------------------------------ passer à l'étape
    def s2(self):
        t1 = fenetre(12.6, 6.95, "Terminal 1").move_to(DOWN * 0.35)
        a = poser(Bloc(["% git checkout -f etape-0", *CHECKOUT]), t1)
        a.ligne(0).set_color(JAUNE)
        a.ligne(1, len(a.lignes)).set_color(GRIS)
        fin = a.ligne(len(a.lignes) - 1)
        paquets = [x for x in SYNC if x.startswith(" + ")][:9]
        utiles = [x for x in SYNC if x.startswith(("Using", "Creating", "Resolved", "Installed"))]
        b = poser(Bloc([CHECKOUT[-1], "% uv sync", *utiles, *paquets, " …"]), t1)
        b.ligne(0).set_color(GRIS)
        b.ligne(1).set_color(JAUNE)
        n = 2 + len(utiles)
        b.ligne(n, len(b.lignes)).set_color(VERT)
        cadre_fin = entourer(fin)
        self.sequence(2, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Passer à l'étape"), FadeIn(t1)], 0.6),
            ((0, 2.0), [taper(a.ligne(0))], 1.6),
            ((1, 0.0), [FadeIn(a.ligne(1, len(a.lignes)))], 0.3),
            ((1, 2.6), lambda: [Create(cadre_fin), fin.animate.set_color(VERT)], 0.6),
            ((2, -0.6), lambda: [*self.vider(t1), FadeIn(b.ligne(0))], 0.5),
            ((2, 0.1), [taper(b.ligne(1))], 0.8),
            ((2, 1.2), [FadeIn(b.ligne(2, n - 1))], 0.3),
            ((3, 0.0), [FadeIn(b.ligne(n - 1))], 0.2),
            ((3, 0.3), [LaggedStart(*[FadeIn(b.ligne(i)) for i in range(n, len(b.lignes))], lag_ratio=0.4)], 1.6),
        ])

    def s3(self):
        noms = list(CAPTURES["venv"])
        dossiers = {".venv", "config", "data", "notebooks", "src"}
        noms.sort(key=lambda x: (x not in dossiers, x.lower()))
        explo = fenetre(4.0, 5.4, "Explorateur").to_edge(LEFT, buff=0.8).shift(DOWN * 0.2)
        arbre = poser(Bloc([("> " if x in dossiers else "  ") + x for x in noms], 0.16), explo)
        iv = noms.index(".venv")
        autres = VGroup(*[arbre.ligne(i) for i in range(len(noms)) if i != iv])
        venv = arbre.ligne(iv).set_color(JAUNE)
        cadre_venv = entourer(venv)

        def carte(nom, lignes, couleur):
            r = RoundedRectangle(width=3.7, height=3.5, corner_radius=0.15, stroke_color=couleur, stroke_width=2.5, fill_color=FOND, fill_opacity=1)
            tete = texte(nom, 24, couleur, gras=True).next_to(r.get_top(), DOWN, buff=0.25)
            return VGroup(r, tete, Bloc(lignes, 0.15).next_to(tete, DOWN, buff=0.4))

        def contenu(py, pandas, sk):
            return [f"Python {py}", "", f"pandas {pandas}", f"scikit-learn {sk}", "…"]

        ici = carte("Notre projet", contenu(PYTHON, VERSIONS["pandas"], VERSIONS["scikit-learn"]), BLEU)
        autre = carte("Un autre projet", contenu("3.11.9", "2.2.3", "1.5.2"), ORANGE)
        VGroup(ici, autre).arrange(RIGHT, buff=0.5).next_to(explo, RIGHT, buff=0.9).align_to(explo, UP)
        fleche = Arrow(cadre_venv.get_right(), [ici.get_left()[0], cadre_venv.get_y(), 0], color=JAUNE, buff=0.1, stroke_width=4)
        self.sequence(3, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(explo), FadeIn(autres)], 0.6),
            ((0, 0.8), [FadeIn(venv, shift=RIGHT * 0.2), Create(cadre_venv)], 0.6),
            ((1, 0.0), [Create(fleche), FadeIn(ici)], 0.8),
            ((2, 0.0), [FadeIn(autre)], 0.7),
            ((2, 1.6), [Create(entourer(ici[2].ligne(2), marge=0.04)), Create(entourer(autre[2].ligne(2), marge=0.04))], 0.7),
        ])

    def s4(self):
        t2 = fenetre(12.6, 5.0, "Terminal 2 (à laisser ouvert)").move_to(DOWN * 0.2)
        c = poser(Bloc(["% uv run mlflow server --backend-store-uri sqlite:///mlflow.db", "--host 127.0.0.1 --port 5001", "",
                        ligne_serveur("Registry store URI"), ligne_serveur("Uvicorn running"), ligne_serveur("Application startup complete")]), t2)
        c.ligne(0, 2).set_color(JAUNE)
        c.ligne(3, 6).set_color(GRIS)
        cadre_base, cadre_port = entourer(c.passage(0, "sqlite:///mlflow.db"), BLEU), entourer(c.passage(1, "--port 5001"), ORANGE)
        note_base = texte("les essais sont enregistrés dans le fichier mlflow.db", 26, BLEU)
        note_port = texte("le port 5000 est souvent déjà occupé", 26, ORANGE)
        VGroup(note_base, note_port).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to(t2[0]).align_to(t2[0], DOWN).shift(UP * 0.5)
        self.sequence(4, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(t2)], 0.6),
            ((0, 1.0), [taper(c.ligne(0, 2))], 2.6),
            ((0, 3.8), [FadeIn(c.ligne(3, 6))], 0.4),
            ((1, 0.3), [Create(cadre_base), FadeIn(note_base)], 0.7),
            ((2, 0.2), [Create(cadre_port), FadeIn(note_port)], 0.7),
        ])

    def s5(self):
        nav, url, vue = self.navigateur("vide")
        g, m, d = (ZONES["vide"][k] for k in ("genai", "mode", "defaut"))
        bascule = (g[0] - 0.015, g[1] - 0.012, m[2] + 0.015, m[3] + 0.012)
        mode = cadre_sur(vue, bascule, marge=0)
        loupe = image(ICI / "captures" / "mlflow_vide.png", 5.2, bascule).move_to([1.4, -2.75, 0])
        bord = entourer(loupe, ORANGE, 0.03)
        defaut = cadre_sur(vue, (d[0] - 0.05, d[1], 0.97, d[3]))
        self.sequence(5, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(nav)], 0.6),
            ((0, 0.7), [taper(url.ligne(0))], 1.0),
            ((0, 2.0), [FadeIn(vue)], 0.5),
            ((1, 0.3), [Create(mode)], 0.5),
            ((1, 0.9), [FadeIn(Group(loupe, bord), shift=DOWN * 0.2)], 0.5),
            ((2, 0.0), [FadeOut(Group(loupe, bord, mode)), Create(defaut)], 0.7),
        ])

    # ------------------------------------------------------------------ les fichiers du projet
    def s6(self):
        src = FICHIERS["pyproject.toml"]
        i = src.index("dependencies = [")
        deps = src[i:src.index("]", i) + 1]
        g = fenetre(6.0, 4.2, "pyproject.toml").move_to([-3.35, 0.95, 0])
        dep = poser(Bloc(deps, 0.165), g).colorer(r'"[^"]*"', "#c3e88d")
        im = next(k for k, li in enumerate(deps) if "mlflow" in li)
        mini = re.search(r"mlflow>=([\d.]+)", deps[im]).group(1)
        c_min = entourer(dep.passage(im, f">={mini}"), ORANGE)
        h = fenetre(6.0, 4.2, "uv.lock").move_to([3.35, 0.95, 0])
        lus = ["mlflow", "alembic", "numpy"]
        verrou = poser(Bloc([x for n in lus for x in (f'name = "{n}"', f'version = "{VERSIONS[n]}"', "")] + ["…"], 0.165), h).colorer(r'"[^"]*"', "#c3e88d")
        c_ver = entourer(verrou.passage(1, f'"{VERSIONS["mlflow"]}"'), VERT)
        tard = VGroup(boite(f"installé un jour : mlflow {mini}", ORANGE, 5.4, 0.7, 22), boite(f"installé plus tard : mlflow {VERSIONS['mlflow']}", ORANGE, 5.4, 0.7, 22)).arrange(DOWN, buff=0.2).move_to([-3.35, -2.35, 0])
        note = texte("vos bibliothèques…", 22, GRIS)
        note2 = texte("… et celles dont elles dépendent", 22, GRIS)
        VGroup(note, note2).arrange(DOWN, buff=0.15).move_to([3.35, -1.9, 0])
        postes = VGroup(*[boite(f"mlflow {VERSIONS['mlflow']}", VERT, 2.9, 0.8, 22) for _ in range(3)]).arrange(RIGHT, buff=0.6).move_to([0, -2.4, 0])
        self.sequence(6, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Les fichiers du projet")], 0.5),
            ((0, 2.4), [FadeIn(g), FadeIn(dep)], 0.6),
            ((0, 5.8), [Create(c_min)], 0.5),
            ((1, 0.8), [FadeIn(tard[0], shift=UP * 0.2)], 0.5),
            ((1, 2.6), [FadeIn(tard[1], shift=UP * 0.2)], 0.5),
            ((2, 0.8), [FadeIn(h), FadeIn(verrou)], 0.6),
            ((2, 2.4), [Create(c_ver), FadeIn(note)], 0.5),
            ((2, 4.2), [FadeIn(note2)], 0.5),
            ((3, 0.2), [FadeOut(VGroup(tard, note, note2)), LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in postes], lag_ratio=0.3)], 1.2),
        ])

    def s7(self):
        src = FICHIERS["config/config.yaml"]
        f = fenetre(7.4, 6.5, "config/config.yaml").move_to([-3.0, -0.35, 0])
        c = yaml(poser(Bloc(src, 0.165), f))
        debuts = [k for k, li in enumerate(src) if not li.startswith(" ")] + [len(src)]
        blocs = {src[a].rstrip(":"): (a, b) for a, b in zip(debuts, debuts[1:])}
        notes = {
            "dataset": ["où sont les données,", "quelle colonne prédire"],
            "split": ["20 % pour le test ;", "la graine 42 fige le hasard"],
            "mlflow": ["l'adresse du serveur,", "le nom de l'expérience"],
            "tuning": ["les réglages à essayer ;", "null : pas de limite"],
        }
        textes = {k: VGroup(*[texte(x, 26, JAUNE) for x in v]).arrange(DOWN, buff=0.15, aligned_edge=LEFT).next_to(f, RIGHT, buff=0.5).set_y(c.ligne(*blocs[k]).get_y()) for k, v in notes.items()}
        cles = list(notes)
        etapes = [((0, 0.0), lambda: [*self.vider(), FadeIn(f), FadeIn(c)], 0.7)]
        for k, cle in enumerate(cles):
            avant = [FadeOut(textes[cles[k - 1]])] if k else []
            etapes.append(((k + 1, 0.1), lambda cle=cle, avant=avant: [*c.viser(blocs[cle]), FadeIn(textes[cle]), *avant], 0.6))
        self.sequence(7, etapes)

    def s8(self):
        src = FICHIERS["src/crop_recommendation_tp/config.py"]
        f = fenetre(12.6, 6.6, "src/crop_recommendation_tp/config.py").move_to(DOWN * 0.4)
        c = python(poser(Bloc(src, 0.146), f))
        ir = next(k for k, li in enumerate(src) if li.startswith("ROOT"))
        isl = next(k for k, li in enumerate(src) if "safe_load" in li)
        racine = python(Bloc([src[ir]], 0.2)).move_to(UP * 2.5)
        etages = [("crop_recommendation_cours/", 0, "parents[2] : la racine du projet", VERT), ("src/", 1, "parents[1]", BLEU),
                  ("crop_recommendation_tp/", 2, "parents[0]", BLEU), ("config.py", 3, "__file__ : le fichier lui-même", JAUNE)]
        noms, notes = VGroup(), VGroup()
        for k, (nom, ret, note, coul) in enumerate(etages):
            b = Bloc([nom], 0.2)
            noms.add(b.move_to([-5.2 + 0.7 * ret, 1.1 - 1.15 * k, 0], aligned_edge=LEFT))
            notes.add(texte(note, 26, coul).move_to([2.0, 1.1 - 1.15 * k, 0], aligned_edge=LEFT))
        sauts = [CurvedArrow([1.6, noms[k].get_y(), 0], [1.6, noms[k - 1].get_y(), 0], angle=-1.6, color=etages[k - 1][3], stroke_width=4, tip_length=0.2) for k in (3, 2, 1)]
        cadres = [entourer(noms[k], etages[k][3], 0.12) for k in range(4)]
        lieux = VGroup(*[boite(n, GRIS, 3.0, 0.65, 22) for n in ("terminal", "notebook", "tests")]).arrange(RIGHT, buff=0.5).move_to([0, -3.35, 0])
        self.sequence(8, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(f), FadeIn(c)], 0.6),
            ((1, 0.3), lambda: c.viser((ir, ir + 1)), 0.6),
            ((2, -0.5), lambda: [*self.vider(), FadeIn(racine), FadeIn(noms)], 0.5),
            ((2, 0.2), [Create(cadres[3]), FadeIn(notes[3])], 0.5),
            ((2, 2.1), [Create(sauts[0]), Create(cadres[2]), FadeIn(notes[2])], 0.6),
            ((2, 3.4), [Create(sauts[1]), Create(cadres[1]), FadeIn(notes[1])], 0.6),
            ((2, 4.5), [Create(sauts[2]), Create(cadres[0]), FadeIn(notes[0])], 0.6),
            ((3, 0.6), [LaggedStart(*[FadeIn(x, shift=UP * 0.2) for x in lieux], lag_ratio=0.5)], 2.0),
            ((4, -0.4), lambda: [*self.vider(), FadeIn(f), FadeIn(c)], 0.6),
            ((4, 1.4), lambda: [*c.viser((isl, isl + 1)), Create(entourer(c.passage(isl, "safe_load"), VERT, 0.05))], 0.6),
        ])

    # ------------------------------------------------------------------ le notebook
    def s9(self):
        f = fenetre(12.6, 6.7, "VS Code").move_to(DOWN * 0.4)
        haut = f[1].get_bottom()[1]
        onglet = Rectangle(width=4.6, height=0.42, stroke_width=0, fill_color="#1a2c42", fill_opacity=1).move_to([f.get_left()[0] + 2.35, haut - 0.22, 0])
        nom = Bloc(["01_demarche_modelisation.ipynb"], 0.125).move_to(onglet)
        y = haut - 0.75
        tri = Triangle(color=VERT, fill_opacity=1, stroke_width=0).scale(0.11).rotate(-np.pi / 2)
        tout = VGroup(tri, texte("Run All", 22)).arrange(RIGHT, buff=0.15).move_to([f.get_left()[0] + 0.35, y, 0], aligned_edge=LEFT)
        noyau = texte("Sélectionner un noyau", 22, CLAIR).move_to([f.get_right()[0] - 0.35, y, 0], aligned_edge=RIGHT)
        choisi = texte(f".venv (Python {PYTHON})", 22, VERT).move_to(noyau, aligned_edge=RIGHT)
        cellules, coches = VGroup(), VGroup()
        for k, lignes in enumerate((["config = load_config()", 'target = config["dataset"]["target"]'], ['df = pd.read_csv(config["dataset"]["path"])', "print(df.shape)"], ['effectifs = df[target].value_counts()'])):
            r = RoundedRectangle(width=11.2, height=1.15, corner_radius=0.08, stroke_color="#33475f", stroke_width=1.5, fill_color="#16273a", fill_opacity=1).move_to([0.35, y - 1.15 - 1.4 * k, 0])
            t = python(Bloc(lignes, 0.15)).move_to(r.get_left() + RIGHT * 0.3, aligned_edge=LEFT)
            cellules.add(VGroup(r, t))
            coches.add(Bloc([f"[{k + 1}]"], 0.14, VERT).next_to(r, LEFT, buff=0.12))

        def menu(lignes, vise):
            r = RoundedRectangle(width=7.4, height=0.62 * len(lignes) + 0.3, corner_radius=0.1, stroke_color=GRIS, stroke_width=1.5, fill_color=BARRE, fill_opacity=1).move_to([0, y - 0.45, 0], aligned_edge=UP)
            textes = VGroup(*[texte(x, 24, CLAIR if k else GRIS).move_to(r.get_corner(UL) + RIGHT * 0.35 + DOWN * (0.46 + 0.62 * k), aligned_edge=LEFT) for k, x in enumerate(lignes)])
            fond = Rectangle(width=7.2, height=0.56, stroke_width=0, fill_color=BLEU, fill_opacity=0.45).move_to([0, textes[vise].get_y(), 0])
            return VGroup(r, fond, textes)

        m1 = menu(["Sélectionner un noyau", "Environnements Python…", "Serveur Jupyter existant…"], 1)
        m2 = menu(["Environnements Python", f".venv (Python {PYTHON})   recommandé", "Python du système"], 1)
        souris = curseur([2.5, -2.5, 0])
        note = texte("fenêtre redessinée : le libellé exact dépend de votre version de VS Code", 18, GRIS).move_to(f[0].get_bottom() + UP * 0.25)
        p_noyau, p_menu, p_tout = noyau.get_center() + DOWN * 0.05, m1[2][1].get_center() + RIGHT * 1.2, tout.get_center()
        coin = UL

        def aller(p):
            return souris.animate.shift(p - souris.get_corner(coin))

        self.sequence(9, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le notebook")], 0.4),
            ((0, 1.2), [FadeIn(VGroup(f, onglet, nom, tout, noyau, cellules, note))], 0.6),
            ((0, 2.6), [FadeIn(souris)], 0.3),
            ((0, 3.4), lambda: [aller(p_noyau), Create(entourer(noyau, JAUNE, 0.1))], 0.9),
            ((0, 5.6), [clic(p_noyau)], 0.4),
            ((1, -0.4), lambda: [FadeIn(m1), self.mobjects_devant(souris)], 0.3),
            ((1, 0.3), lambda: [aller(p_menu)], 0.8),
            ((1, 1.5), [clic(p_menu)], 0.3),
            ((1, 2.0), lambda: [FadeOut(m1), FadeIn(m2), self.mobjects_devant(souris)], 0.3),
            ((1, 4.0), [clic(p_menu)], 0.3),
            ((1, 4.4), [FadeOut(m2), FadeOut(noyau), FadeIn(choisi)], 0.4),
            ((2, 2.9), lambda: [aller(p_tout)], 0.8),
            ((2, 4.0), [clic(p_tout)], 0.3),
            ((2, 4.4), [LaggedStart(*[FadeIn(x) for x in coches], lag_ratio=0.8)], 1.3),
        ])

    def mobjects_devant(self, m):
        """Garde un objet au premier plan pendant une animation."""
        self.bring_to_front(m)
        m.set_z_index(10)
        return m.animate.shift(ORIGIN)

    def s10(self):
        larg = [5, 5, 5, 13, 10, 6, 10, 8]
        lignes = ["".join(str(x).rjust(w) for x, w in zip(li, larg)) for li in [D["colonnes"], *D["tete"]]]
        f = fenetre(11.6, 3.7, "les cinq premières parcelles").move_to([0, 0.95, 0])
        t = Bloc(lignes, 0.172).move_to(f[0]).shift(DOWN * 0.2)
        t.ligne(0).set_color(BLEU)
        cibles = VGroup(*[t.passage(k, "label" if k == 0 else D["tete"][k - 1][-1]) for k in range(6)])
        premiere = entourer(t.ligne(1), JAUNE)
        mesures = VGroup(*[t.passage(0, n) for n in D["colonnes"][3:7]])
        c_mes = entourer(VGroup(t.ligne(0)[:3], mesures), BLEU)
        c_cib = entourer(cibles, VERT)
        cartes = VGroup()
        for haut, bas in (("2 200", "parcelles"), ("100", "par culture"), ("0", "valeur manquante")):
            r = RoundedRectangle(width=3.5, height=1.7, corner_radius=0.15, stroke_color=GRIS, stroke_width=2, fill_color=FOND, fill_opacity=1)
            cartes.add(VGroup(r, VGroup(texte(haut, 44, JAUNE, gras=True), texte(bas, 24)).arrange(DOWN, buff=0.2).move_to(r)))
        cartes.arrange(RIGHT, buff=0.5).move_to([0, -2.35, 0])
        self.sequence(10, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(f), FadeIn(t)], 0.6),
            ((0, 1.6), [Create(premiere)], 0.6),
            ((1, 0.0), [FadeOut(premiere), Create(c_mes)], 0.7),
            ((2, 0.0), [FadeOut(c_mes), Create(c_cib), cibles.animate.set_color(VERT)], 0.7),
            ((3, 0.0), [FadeIn(cartes[0], shift=UP * 0.2)], 0.5),
            ((3, 1.9), [FadeIn(cartes[1], shift=UP * 0.2)], 0.5),
            ((3, 3.0), [FadeIn(cartes[2], shift=UP * 0.2)], 0.5),
        ])

    def s11(self):
        question = texte("À quoi reconnaît-on un bon modèle ?", 38, JAUNE)
        # exemple : 6 vraies parcelles de riz, 5 prédites « riz », dont 4 justes
        pr, ra = 4 / 5, 4 / 6
        f1 = 2 * pr * ra / (pr + ra)
        vrais = [(-3.95, 1.2), (-3.95, -0.1)]
        communs = [(-2.5, 1.3), (-1.9, 0.75), (-2.5, 0.3), (-1.9, -0.25)]
        faux = [(-0.45, 0.55)]
        pts_v, pts_c, pts_f = ([Dot([x, y, 0], radius=0.16, color=VERT if riz else ROUGE) for x, y in L] for L, riz in ((vrais, 1), (communs, 1), (faux, 0)))
        e_vrai = Ellipse(width=4.1, height=3.3, color=VERT, stroke_width=3).move_to([-3.0, 0.55, 0])
        e_pred = Ellipse(width=3.6, height=3.3, color=BLEU, stroke_width=3).move_to([-1.3, 0.55, 0])
        l_vrai = texte("vraies parcelles de riz", 22, VERT).move_to([-4.6, 2.6, 0])
        l_pred = texte("prédites « riz »", 22, BLEU).move_to([-0.4, 2.6, 0])
        ex = texte("un exemple inventé", 20, GRIS).move_to([-2.3, -1.6, 0])
        mesures = VGroup(texte(f"précision : 4 sur 5, soit {pc(pr, 0)}", 28, BLEU), texte(f"rappel : 4 sur 6, soit {pc(ra, 0)}", 28, VERT), texte(f"F1 : {pc(f1, 0)}", 34, JAUNE, gras=True)).arrange(DOWN, buff=0.5, aligned_edge=LEFT).move_to([1.6, 0.6, 0], aligned_edge=LEFT)
        barres = VGroup(*[Rectangle(width=0.36, height=0.3 + 0.5 * h, stroke_width=0, fill_color=JAUNE if k == 0 else GRIS, fill_opacity=1) for k, h in enumerate([f1, *np.abs(np.sin(np.arange(1, 22) * 1.7))])]).arrange(RIGHT, buff=0.1, aligned_edge=DOWN).move_to([-1.5, -2.75, 0])
        macro = texte("F1 macro = moyenne des 22", 24, JAUNE).next_to(barres, DOWN, buff=0.25)
        self.sequence(11, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(question)], 0.6),
            ((1, -0.3), [FadeOut(question), FadeIn(VGroup(e_pred, l_pred, *pts_c, *pts_f, ex))], 0.6),
            ((1, 2.8), [FadeIn(mesures[0], shift=RIGHT * 0.2)], 0.5),
            ((2, 0.2), [Create(e_vrai), FadeIn(VGroup(l_vrai, *pts_v))], 0.7),
            ((2, 2.0), [FadeIn(mesures[1], shift=RIGHT * 0.2)], 0.5),
            ((3, 0.4), [FadeIn(mesures[2], shift=RIGHT * 0.2)], 0.5),
            ((3, 2.4), [LaggedStart(*[GrowFromEdge(b, DOWN) for b in barres], lag_ratio=0.08)], 1.4),
            ((3, 4.2), [FadeIn(macro)], 0.5),
        ])

    def s12(self):
        Z, R, n = np.array(D["profil"]), np.array(D["corr"]), len(D["variables"])
        bleu, rouge, milieu = ManimColor("#2f6fde"), ManimColor("#e2483d"), ManimColor("#f5f7fa")

        def couleur(v):
            v = float(np.clip(v, -1, 1))
            return interpolate_color(milieu, rouge if v > 0 else bleu, abs(v))

        lc, hc = 0.66, 0.262
        x0, y0 = -4.6, 2.95
        cases = VGroup(*[Rectangle(width=lc, height=hc, stroke_width=0.4, stroke_color=FOND, fill_color=couleur(Z[i, j] / 3), fill_opacity=1).move_to([x0 + lc * j, y0 - hc * i, 0]) for i in range(len(Z)) for j in range(n)])
        lignes = VGroup(*[texte(c, 15, CLAIR).move_to([x0 - lc / 2 - 0.12, y0 - hc * i, 0], aligned_edge=RIGHT) for i, c in enumerate(D["cultures"])])
        cols = VGroup(*[texte({"temperature": "temp.", "humidity": "humid.", "rainfall": "pluie"}.get(v, v), 14, CLAIR).move_to([x0 + lc * j, y0 - hc * len(Z) - 0.1, 0]) for j, v in enumerate(D["variables"])])
        ir, jp = D["cultures"].index("rice"), D["variables"].index("rainfall")
        riz = cases[ir * n + jp]
        rangee = VGroup(*cases[ir * n:(ir + 1) * n], lignes[ir])
        assert Z[ir, jp] == Z[:, jp].max()
        echelle = VGroup(*[Rectangle(width=0.32, height=0.4, stroke_width=0, fill_color=couleur(v), fill_opacity=1) for v in np.linspace(-1, 1, 13)]).arrange(RIGHT, buff=0).move_to([3.5, 0.9, 0])
        leg = VGroup(echelle, texte("bien en dessous", 20, bleu).next_to(echelle, DOWN, buff=0.2).align_to(echelle, LEFT).shift(LEFT * 0.5), texte("bien au-dessus", 20, rouge).next_to(echelle, DOWN, buff=0.2).align_to(echelle, RIGHT).shift(RIGHT * 0.5), texte("par rapport à la moyenne des cultures", 22).next_to(echelle, UP, buff=0.3))
        note = texte("riz : beaucoup de pluie", 28, JAUNE).move_to([3.5, -1.0, 0])
        cc = 0.62
        cx, cy = 1.9, 1.75
        corr = VGroup(*[VGroup(Square(cc, stroke_width=0.6, stroke_color=FOND, fill_color=couleur(R[i, j]), fill_opacity=1), texte(f"{R[i, j]:.2f}".replace(".", ","), 14, "#101820" if abs(R[i, j]) < 0.8 else CLAIR)).move_to([cx + cc * j, cy - cc * i, 0]) for i in range(n) for j in range(n)])
        for g in corr:
            g[1].move_to(g[0])
        noms = VGroup(*[texte(v, 17).move_to([cx - cc / 2 - 0.12, cy - cc * i, 0], aligned_edge=RIGHT) for i, v in enumerate(D["variables"])])
        noms2 = VGroup(*[texte({"temperature": "temp.", "humidity": "humid.", "rainfall": "pluie"}.get(v, v), 15).move_to([cx + cc * j, cy + cc / 2 + 0.18, 0]) for j, v in enumerate(D["variables"])])
        iP, iK = D["variables"].index("P"), D["variables"].index("K")
        hors = np.abs(R - np.eye(n))
        assert hors.max() == abs(R[iP, iK])
        t_corr = texte(f"corrélation entre P et K : {R[iP, iK]:.2f}".replace(".", ","), 24, JAUNE).move_to([3.5, -2.95, 0])
        self.sequence(12, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(cases)], 0.7),
            ((0, 2.9), [LaggedStart(*[FadeIn(x) for x in lignes], lag_ratio=0.1)], 1.1),
            ((0, 4.6), [LaggedStart(*[FadeIn(x) for x in cols], lag_ratio=0.1)], 0.8),
            ((1, 0.0), [FadeIn(leg)], 0.5),
            ((1, 3.6), [Create(entourer(rangee, JAUNE, 0.03))], 0.5),
            ((1, 5.0), [Create(entourer(riz, ORANGE, 0.03)), FadeIn(note)], 0.5),
            ((3, -0.5), [FadeOut(VGroup(leg, note)), FadeIn(VGroup(corr, noms, noms2))], 0.6),
            ((3, 2.2), [Create(entourer(corr[iP * n + iK], JAUNE, 0.02)), Create(entourer(corr[iK * n + iP], JAUNE, 0.02)), FadeIn(t_corr)], 0.6),
        ])

    def s13(self):
        question = texte("Comment évaluer honnêtement ?", 40, JAUNE)
        L = 11.0
        train = Rectangle(width=L * 0.8, height=0.95, stroke_width=0, fill_color=BLEU, fill_opacity=1).move_to([-L / 2, 2.0, 0], aligned_edge=LEFT)
        test = Rectangle(width=L * 0.2, height=0.95, stroke_width=0, fill_color=ORANGE, fill_opacity=1).next_to(train, RIGHT, buff=0)
        tout = VGroup(train.copy(), test.copy().set_fill(BLEU))
        l0 = texte("2 200 parcelles", 28).move_to([0, 2.0, 0])
        l1 = texte("entraînement : 1 760", 26).move_to(train)
        l2 = texte("test : 440", 26, "#101820").move_to(test)
        groupe_test = VGroup(test, l2)
        clef = cadenas(0.5)
        colonnes = VGroup()
        for k in range(22):
            bas = Rectangle(width=0.36, height=1.6, stroke_width=0, fill_color=BLEU, fill_opacity=1)
            haut = Rectangle(width=0.36, height=0.4, stroke_width=0, fill_color=ORANGE, fill_opacity=1).next_to(bas, UP, buff=0.03)
            colonnes.add(VGroup(bas, haut))
        colonnes.arrange(RIGHT, buff=0.12).move_to([0, -1.15, 0])
        l_c = texte("22 cultures", 24).next_to(colonnes, DOWN, buff=0.25)
        l_h = texte("20 pour le test", 22, ORANGE).next_to(colonnes, UP, buff=0.2).align_to(colonnes, RIGHT)
        l_b = texte("80 pour l'entraînement", 22, BLEU).next_to(colonnes, UP, buff=0.2).align_to(colonnes, LEFT)
        self.sequence(13, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(question)], 0.6),
            ((1, -0.4), [FadeOut(question), FadeIn(tout), FadeIn(l0)], 0.6),
            ((1, 1.4), [FadeOut(tout), FadeOut(l0), FadeIn(train), FadeIn(test), FadeIn(l1), FadeIn(l2)], 0.6),
            ((1, 2.6), [groupe_test.animate.shift(RIGHT * 0.5)], 0.6),
            ((2, 0.2), lambda: [FadeIn(clef.next_to(groupe_test, DOWN, buff=0.2), shift=UP * 0.2)], 0.5),
            ((3, 0.3), [LaggedStart(*[GrowFromEdge(c, DOWN) for c in colonnes], lag_ratio=0.05), FadeIn(l_c)], 1.4),
            ((3, 3.6), [FadeIn(l_h), FadeIn(l_b)], 0.6),
        ])

    def s14(self):
        lf, hf = 1.5, 0.62
        x0, y0 = -5.3, 1.35
        haut = Rectangle(width=5 * lf, height=0.7, stroke_width=0, fill_color=BLEU, fill_opacity=1).move_to([x0 + 2 * lf, 2.6, 0])
        l_h = texte("entraînement : 1 760 parcelles", 24).move_to(haut)
        reserve = VGroup(Rectangle(width=2.0, height=0.7, stroke_width=0, fill_color=ORANGE, fill_opacity=0.35), texte("test", 24)).move_to([4.6, 2.6, 0])
        clef = cadenas(0.42).next_to(reserve, RIGHT, buff=0.2)
        coupes = VGroup(*[Line([x0 + (j + 0.5) * lf, 2.95, 0], [x0 + (j + 0.5) * lf, 2.25, 0], color=FOND, stroke_width=6) for j in range(4)])
        rangs, scores = [], VGroup()
        for i in range(5):
            r = VGroup()
            for j in range(5):
                c = Rectangle(width=lf - 0.08, height=hf - 0.08, stroke_width=0, fill_color=JAUNE if i == j else BLEU, fill_opacity=1 if i == j else 0.75)
                r.add(VGroup(c, texte("évalue" if i == j else "entraîne", 17, "#101820" if i == j else CLAIR).move_to(c)).move_to([x0 + lf * j, y0 - (hf + 0.12) * i, 0]))
            rangs.append(r)
            scores.add(texte(pc(D["plis"][i]), 26, JAUNE).next_to(r, RIGHT, buff=0.5))
        moy, ec = SCORES["forêt aléatoire"]
        t_s = texte("F1 macro (forêt aléatoire)", 20, GRIS).next_to(scores, UP, buff=0.25).align_to(scores, LEFT)
        acc = Line(scores.get_corner(UR) + RIGHT * 0.25, [scores.get_right()[0] + 0.25, scores.get_bottom()[1], 0], color=GRIS, stroke_width=3)
        res = VGroup(texte("moyenne", 22, GRIS), texte(pc(moy), 38, VERT, gras=True), texte("écart-type", 22, GRIS), texte(pc(ec), 30, VERT)).arrange(DOWN, buff=0.18).next_to(acc, RIGHT, buff=0.3)
        self.sequence(14, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(VGroup(haut, l_h, reserve, clef))], 0.7),
            ((1, 0.2), [FadeOut(l_h), Create(coupes)], 0.8),
            ((2, 0.0), [FadeIn(rangs[0]), FadeIn(t_s)], 0.6),
            ((2, 2.4), [FadeIn(scores[0], shift=RIGHT * 0.2)], 0.4),
            ((2, 3.4), [LaggedStart(*[FadeIn(VGroup(rangs[i], scores[i]), shift=DOWN * 0.15) for i in range(1, 5)], lag_ratio=0.7)], 2.8),
            ((3, 0.1), [Create(acc), FadeIn(res[:2])], 0.6),
            ((3, 2.8), [FadeIn(res[2:])], 0.6),
        ])

    def s15(self):
        g = RoundedRectangle(width=11.6, height=3.6, corner_radius=0.25, stroke_color=JAUNE, stroke_width=4, fill_color=FOND, fill_opacity=1).move_to(UP * 0.8)
        l1 = texte("Tous les choix se font en validation croisée.", 36).move_to(g).shift(UP * 0.6)
        l2 = texte("Le jeu de test ne sert qu'une fois, à la fin.", 36, JAUNE).move_to(g).shift(DOWN * 0.6)
        l3 = texte("choisir avec le test  →  score trop optimiste", 28, ROUGE).move_to(DOWN * 2.2)
        self.sequence(15, [
            ((0, 0.0), lambda: [*self.vider(), Create(g)], 0.9),
            ((1, 0.0), [FadeIn(l1)], 0.5),
            ((1, 2.6), [FadeIn(l2)], 0.5),
            ((2, 0.8), [FadeIn(l3, shift=UP * 0.2)], 0.6),
        ])

    def s16(self):
        f = fenetre(11.6, 2.9, "extrait de la fonction evaluer").move_to([0, 1.65, 0])
        c = python(poser(Bloc(["with mlflow.start_run(run_name=nom):", '    mlflow.set_tag("etape", "comparaison")', "    mlflow.log_params({…})", "    mlflow.log_metrics({…})"], 0.19), f))
        carte = RoundedRectangle(width=12.6, height=3.1, corner_radius=0.15, stroke_color=JAUNE, stroke_width=2.5, fill_color=FOND, fill_opacity=1).move_to([0, -1.95, 0])
        tete = texte("run « forêt aléatoire »", 26, JAUNE, gras=True).next_to(carte.get_top(), DOWN, buff=0.2)
        moy = SCORES["forêt aléatoire"][0]
        cont = [("tags", ["etape :", "comparaison"], BLEU), ("paramètres", ["n_estimators : 100", "random_state : 42"], ORANGE), ("métriques", ["cv_f1_macro_mean :", f"{moy:.4f}"], VERT), ("artefacts", ["figures, rapports,", "modèles…"], "#c792ea")]
        cols = VGroup()
        for k, (t, li, coul) in enumerate(cont):
            cols.add(VGroup(texte(t, 26, coul, gras=True), *[texte(x, 20) for x in li]).arrange(DOWN, buff=0.2).move_to([-4.6 + 3.07 * k, -2.2, 0]))
        self.sequence(16, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(f), FadeIn(c)], 0.7),
            ((1, 0.0), lambda: [*c.viser((0, 1)), FadeIn(carte), FadeIn(tete)], 0.7),
            ((2, 0.4), lambda: [*c.viser((1, 2)), FadeIn(cols[0], shift=DOWN * 0.2)], 0.6),
            ((3, 0.0), lambda: [*c.viser((2, 3)), FadeIn(cols[1], shift=DOWN * 0.2)], 0.6),
            ((4, 0.2), lambda: [*c.viser((3, 4)), FadeIn(cols[2], shift=DOWN * 0.2)], 0.6),
            ((5, 0.2), lambda: [*c.viser(), FadeIn(cols[3], shift=DOWN * 0.2)], 0.6),
        ])

    def s17(self):
        noms = ["régression logistique", "k plus proches voisins", "forêt aléatoire"]
        coul = [BLEU, ORANGE, VERT]
        cartes = VGroup(*[boite(n, c, 3.9, 0.85, 24) for n, c in zip(noms, coul)]).arrange(RIGHT, buff=0.35).move_to(UP * 2.5)
        ech = VGroup()
        for n, v, larg in (("pluie", "300", 9.0), ("pH", "10", 0.3)):
            b = Rectangle(width=larg, height=0.5, stroke_width=0, fill_color=JAUNE, fill_opacity=1)
            ech.add(VGroup(b, texte(n, 24), texte(v, 24, JAUNE)))
        for k, g in enumerate(ech):
            g[0].move_to([-4.3, 0.6 - 1.0 * k, 0], aligned_edge=LEFT)
            g[1].next_to(g[0], LEFT, buff=0.3)
            g[2].next_to(g[0], RIGHT, buff=0.2)
        pipe = RoundedRectangle(width=9.6, height=1.9, corner_radius=0.2, stroke_color=GRIS, stroke_width=2.5).move_to(DOWN * 0.1)
        l_p = texte("pipeline", 22, GRIS).next_to(pipe, UP, buff=0.12)
        et = VGroup(boite("même échelle", JAUNE, 3.6, 0.95), boite("modèle", BLEU, 3.6, 0.95)).arrange(RIGHT, buff=1.1).move_to(pipe)
        fl = Arrow(et[0].get_right(), et[1].get_left(), color=GRIS, buff=0.08)
        appr = VGroup(texte("appris sur les 4 plis d'entraînement", 24, BLEU), texte("appliqué au pli d'évaluation", 24, JAUNE)).arrange(RIGHT, buff=0.9).move_to(DOWN * 2.0)
        # barres : axe à partir de 90 %
        barres = VGroup()
        for k, (n, c) in enumerate(zip(noms, coul)):
            m = SCORES[n][0]
            b = Rectangle(width=2.0, height=(m - 0.9) * 38, stroke_width=0, fill_color=c, fill_opacity=1).move_to([cartes[k].get_x(), -2.6, 0], aligned_edge=DOWN)
            barres.add(VGroup(b, texte(pc(m), 30, c, gras=True).next_to(b, UP, buff=0.15)))
        axe = VGroup(Line([-6.2, -2.6, 0], [6.2, -2.6, 0], color=GRIS, stroke_width=2), texte("F1 macro en validation croisée (les barres partent de 90 %)", 20, GRIS).move_to([0, -2.95, 0]))
        self.sequence(17, [
            ((0, 0.0), lambda: [*self.vider(), LaggedStart(*[FadeIn(x, shift=UP * 0.2) for x in cartes], lag_ratio=0.3)], 1.4),
            ((1, 0.1), lambda: [cartes[2].animate.set_opacity(0.25)], 0.5),
            ((1, 2.3), [FadeIn(ech[0])], 0.5),
            ((1, 4.2), [FadeIn(ech[1])], 0.5),
            ((2, 0.0), lambda: [FadeOut(ech), FadeIn(VGroup(et[0], l_p)), Create(pipe)], 0.7),
            ((2, 1.6), [FadeIn(et[1]), Create(fl)], 0.5),
            ((2, 3.4), [FadeIn(appr[0])], 0.5),
            ((2, 6.0), [FadeIn(appr[1])], 0.5),
            ((3, -0.4), lambda: [FadeOut(VGroup(et, pipe, l_p, fl, appr)), cartes[2].animate.set_opacity(1), FadeIn(axe)], 0.6),
            ((3, 0.4), [LaggedStart(*[GrowFromEdge(b[0], DOWN) for b in barres], lag_ratio=0.3)], 1.2),
            ((3, 1.8), [FadeIn(VGroup(*[b[1] for b in barres])), Create(entourer(cartes[2], VERT, 0.12))], 0.6),
        ])

    def s18(self):
        arbres, prof = [50, 100, 200], [3, 5, 10, None]
        val = {(a, p): s for a, p, s in D["grille"]}
        assert len(val) == 12 and max(val, key=val.get) == (200, None)
        lo, hi = min(val.values()), max(val.values())
        cases = {}
        for j, a in enumerate(arbres):
            for i, p in enumerate(prof):
                r = RoundedRectangle(width=2.2, height=0.95, corner_radius=0.08, stroke_width=0, fill_color=interpolate_color(ManimColor("#233a55"), ManimColor(VERT), ((val[a, p] - lo) / (hi - lo)) ** 2), fill_opacity=1).move_to([-1.2 + 2.35 * j, 1.2 - 1.08 * i, 0])
                cases[a, p] = VGroup(r, texte(pc(val[a, p], 2), 24, "#101820" if val[a, p] > 0.97 else CLAIR).move_to(r))
        haut = VGroup(*[texte(f"{a} arbres", 24, BLEU).move_to([-1.2 + 2.35 * j, 2.1, 0]) for j, a in enumerate(arbres)])
        gauche = VGroup(*[texte(f"profondeur {p}" if p else "sans limite", 24, ORANGE).move_to([-2.7, 1.2 - 1.08 * i, 0], aligned_edge=RIGHT) for i, p in enumerate(prof)])
        bas = texte("F1 macro moyen sur les 5 plis", 22, GRIS).move_to([1.15, -3.0, 0])
        peu = entourer(VGroup(*[cases[a, 3] for a in arbres]), ROUGE, 0.06)
        best = entourer(cases[200, None], JAUNE, 0.06)
        self.sequence(18, [
            ((0, 0.0), self.vider, 0.4),
            ((0, 1.6), [FadeIn(haut)], 0.5),
            ((0, 2.7), [FadeIn(gauche)], 0.5),
            ((1, 0.0), [LaggedStart(*[FadeIn(c[0]) for c in cases.values()], lag_ratio=0.15)], 1.4),
            ((1, 1.9), [LaggedStart(*[FadeIn(c[1]) for c in cases.values()], lag_ratio=0.1), FadeIn(bas)], 1.2),
            ((2, 0.4), [Create(peu)], 0.6),
            ((3, 0.0), [FadeOut(peu), Create(best)], 0.7),
        ])

    def s19(self):
        clef = cadenas(1.4).move_to(UP * 0.2)
        pas_x, pas_y = 0.36, 0.215
        points = {}
        for i, c in enumerate(D["cultures"]):
            for j in range(20):
                points[c, j] = Dot([-6.1 + pas_x * i, 2.3 - pas_y * j, 0], radius=0.075, color=VERT)
        nuage = VGroup(*points.values())
        l_n = texte("jeu de test : une colonne par culture, 20 parcelles chacune", 20, GRIS).next_to(nuage, DOWN, buff=0.3)
        rates = [points[v, 9] for v, _ in D["erreurs"]]
        res = VGroup(texte("438 sur 440", 44, VERT, gras=True), texte(f"{pc(D['test_metrics']['test_accuracy'])} de bonnes réponses", 26), texte("2 erreurs", 30, ROUGE)).arrange(DOWN, buff=0.3).move_to([4.5, 1.3, 0])
        fr = {"blackgram": "blackgram", "maize": "maïs", "rice": "riz", "jute": "jute"}
        errs = VGroup(*[texte(f"{fr[v]} → prédit {fr[p]}", 24, ROUGE) for v, p in D["erreurs"]]).arrange(DOWN, buff=0.25).move_to([4.5, -0.75, 0])
        coh = VGroup(texte(f"validation croisée : {pc(D['grille'][0][2])}", 24, BLEU), texte(f"test : {pc(D['test_metrics']['test_accuracy'])}", 24, VERT)).arrange(DOWN, buff=0.2).move_to([4.5, -2.1, 0])
        self.sequence(19, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(clef)], 0.5),
            ((0, 2.0), lambda: [clef[1].animate.shift(UP * 0.3 + RIGHT * 0.25).rotate(-0.5)], 0.5),
            ((0, 2.8), [FadeOut(clef, scale=1.3), FadeIn(nuage), FadeIn(l_n)], 0.8),
            ((1, 1.9), [*[p.animate.set_color(ROUGE).scale(2) for p in rates]], 0.6),
            ((1, 2.7), [FadeIn(res)], 0.6),
            ((2, 0.1), [FadeIn(errs[0]), Create(entourer(VGroup(rates[0]), JAUNE, 0.08))], 0.6),
            ((2, 3.6), [FadeIn(errs[1]), Create(entourer(VGroup(rates[1]), JAUNE, 0.08))], 0.6),
            ((3, 0.2), [FadeIn(coh, shift=UP * 0.2)], 0.6),
        ])

    def s20(self):
        fr = {"rainfall": "pluie", "humidity": "humidité", "K": "potassium", "P": "phosphore", "N": "azote", "temperature": "température", "ph": "pH"}
        ordre = sorted(D["importances"].items(), key=lambda x: -x[1])
        lignes = VGroup()
        for k, (v, x) in enumerate(ordre):
            b = Rectangle(width=x * 33, height=0.5, stroke_width=0, fill_color=VERT if k < 4 else GRIS, fill_opacity=1).move_to([-3.4, 2.4 - 0.78 * k, 0], aligned_edge=LEFT)
            lignes.add(VGroup(texte(fr[v], 26).next_to(b, LEFT, buff=0.25), b, texte(pc(x, 0), 24).next_to(b, RIGHT, buff=0.2)))
        cadre = entourer(lignes[:4], JAUNE, 0.15)
        note = texte("à surveiller en priorité", 26, JAUNE).next_to(cadre, DOWN, buff=0.2).align_to(cadre, RIGHT)
        self.sequence(20, [
            ((0, 0.0), self.vider, 0.4),
            ((0, 0.6), [FadeIn(VGroup(*[g[0] for g in lignes]))], 0.5),
            ((0, 2.4), [LaggedStart(*[GrowFromEdge(g[1], LEFT) for g in lignes], lag_ratio=0.25)], 2.2),
            ((0, 4.8), [FadeIn(VGroup(*[g[2] for g in lignes]))], 0.5),
            ((1, 0.2), [Create(cadre), FadeIn(note)], 0.7),
        ])

    # ------------------------------------------------------------------ les essais dans MLflow
    def s21(self):
        nav, url, vue = self.navigateur("accueil")
        self.nav = nav
        runs = self.capture("runs", nav)
        e = ZONES["accueil"]["experience"]
        e = [e[0], e[1], min(e[2], 0.305), e[3]]
        p = zone(vue, e)
        souris = curseur([2.5, -2.8, 0])
        z = ZONES["runs"]
        trois = cadre_sur(runs, (z["run2"][0] - 0.02, z["run2"][1], 0.405, z["run4"][3]), BLEU, 0.03)
        regl = cadre_sur(runs, (z["run1"][0] - 0.02, z["run1"][1], 0.405, z["run1"][3]), ORANGE, 0.0)
        final = cadre_sur(runs, (z["run0"][0] - 0.02, z["run0"][1], 0.405, z["run0"][3]), VERT, 0.0)
        self.sequence(21, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Les essais dans MLflow"), FadeIn(nav), FadeIn(url), FadeIn(vue)], 0.7),
            ((0, 1.4), [Create(cadre_sur(vue, e)), FadeIn(souris)], 0.5),
            ((0, 2.6), lambda: [souris.animate.shift(p - souris.get_corner(UL))], 0.7),
            ((0, 3.6), [clic(p)], 0.3),
            ((1, -0.6), lambda: [*self.vider(nav, url), FadeIn(runs)], 0.5),
            ((1, 1.9), [Create(trois)], 0.5),
            ((1, 3.4), [Create(regl)], 0.4),
            ((1, 4.3), [Create(final)], 0.4),
        ])

    def s22(self):
        nav, url, avant = self.navigateur("runs")
        coches, comp = self.capture("coches", nav), self.capture("comparer", nav)
        z, m = ZONES["coches"], ZONES["comparer"]["metrique"]
        p = zone(coches, z["comparer"])
        souris = curseur(zone(coches, z["case4"]))
        etiq = VGroup()
        for x, n in zip((0.386, 0.587, 0.787), ("forêt aléatoire", "k voisins", "rég. logistique")):
            etiq.add(boite(n, BLEU, None, 0.42, 16).move_to(zone(comp, (x, 0.352, x, 0.352)), aligned_edge=LEFT))
        cadre = cadre_sur(comp, (m[0], m[1], 0.96, m[3]))
        self.sequence(22, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(nav), FadeIn(url), FadeIn(coches)], 0.5),
            ((0, 0.6), [Create(cadre_sur(coches, (z["case2"][0], z["case2"][1], z["case4"][2], z["case4"][3]))), FadeIn(souris)], 0.5),
            ((0, 1.5), lambda: [souris.animate.shift(p - souris.get_corner(UL)), Create(cadre_sur(coches, z["comparer"]))], 0.7),
            ((0, 2.6), [clic(p)], 0.3),
            ((1, 0.0), lambda: [*self.vider(nav, url), FadeIn(comp)], 0.5),
            ((1, 0.8), [FadeIn(etiq)], 0.5),
            ((1, 1.8), [Create(cadre)], 0.5),
        ], pause=0.8)

    def s23(self):
        nav, url, vue = self.navigateur("final")
        res, art = self.capture("resultats", nav), self.capture("artefacts", nav)
        z, a = ZONES["resultats"], ZONES["artefacts"]
        onglet = ZONES["final"]["artifacts"]
        po = zone(res, onglet)
        souris = curseur([2.5, -2.8, 0])
        self.sequence(23, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(nav), FadeIn(url), FadeIn(vue)], 0.5),
            ((0, 2.0), lambda: [*self.vider(nav, url), FadeIn(res)], 0.5),
            ((0, 3.0), [Create(cadre_sur(res, (z["accuracy"][0], z["accuracy"][1], 0.80, z["f1"][3]), VERT))], 0.5),
            ((0, 4.9), [Create(cadre_sur(res, (z["profondeur"][0], z["profondeur"][1], 0.43, z["arbres"][3]), ORANGE))], 0.5),
            ((1, -0.4), [FadeIn(souris)], 0.2),
            ((1, 0.0), lambda: [souris.animate.shift(po - souris.get_corner(UL))], 0.7),
            ((1, 0.9), [clic(po)], 0.3),
            ((1, 1.4), lambda: [*self.vider(nav, url), FadeIn(art)], 0.5),
            ((1, 2.2), [Create(cadre_sur(art, (a["premier"][0], a["premier"][1], a["dernier"][2], a["dernier"][3])))], 0.5),
        ])

    # ------------------------------------------------------------------ pièges et conclusion
    def s24(self):
        cas = [("ModuleNotFoundError", "mauvais noyau", "choisir le noyau .venv"), ("Connection refused", "serveur MLflow arrêté", "le relancer dans le second terminal"),
               ("Address already in use", "port déjà pris", "autre port, à reporter dans la config")]
        rangs = VGroup()
        for k, (e, c, s) in enumerate(cas):
            r = RoundedRectangle(width=12.4, height=1.7, corner_radius=0.15, stroke_color="#33475f", stroke_width=2, fill_color=FOND, fill_opacity=1).move_to([0, 2.0 - 2.05 * k, 0])
            t = Bloc([e], 0.2, ROUGE).move_to(r.get_left() + RIGHT * 0.4, aligned_edge=LEFT)
            d = VGroup(texte(c, 24, CLAIR), texte("→ " + s, 26, VERT)).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([-0.6, r.get_y(), 0], aligned_edge=LEFT)
            rangs.add(VGroup(r, t, d))
        etapes = [((0, 0.0), lambda: [*self.vider(), *self.intituler("Pièges fréquents")], 0.5)]
        for k, dec in enumerate((4.0, 3.3, 3.2)):
            etapes += [((k + 1, 0.0), [FadeIn(rangs[k][:2])], 0.5), ((k + 1, 1.6), [FadeIn(rangs[k][2][0])], 0.4), ((k + 1, dec), [FadeIn(rangs[k][2][1])], 0.4)]
        self.sequence(24, etapes)

    def s25(self):
        pts = ["un environnement identique pour tous", "les réglages dans un seul fichier", "un jeu de test utilisé une seule fois", "des essais tous enregistrés"]
        liste = VGroup(*[VGroup(Dot(radius=0.13, color=VERT), texte(p, 32)).arrange(RIGHT, buff=0.35) for p in pts]).arrange(DOWN, buff=0.5, aligned_edge=LEFT)
        hyp = texte("Et si les données étaient fausses ?", 38, JAUNE).move_to(UP * 2.2)
        larg = [5, 5, 5, 13, 10, 6, 10, 8]
        tete, li = D["colonnes"], list(D["tete"][0])
        li[5] = "25"
        t = Bloc(["".join(str(x).rjust(w) for x, w in zip(y, larg)) for y in (tete, li)], 0.172)
        f = RoundedRectangle(width=11.6, height=1.7, corner_radius=0.15, stroke_color=GRIS, stroke_width=1.5, fill_color=FOND, fill_opacity=1)
        t.move_to(f)
        t.ligne(0).set_color(BLEU)
        ph = t.passage(1, "    25")
        ph.set_color(ROUGE)
        pluie = VGroup(t.passage(0, "rainfall"), t.passage(1, li[6]))
        suite = VGroup(texte("Étape 1", 60, JAUNE, gras=True), texte("La validation des données", 38)).arrange(DOWN, buff=0.35).move_to(UP * 0.5)
        dev = texte("D'ici là : manipulations et questions du manuel, étape 0", 26, GRIS).move_to(DOWN * 2.0)
        self.sequence(25, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("En résumé")], 0.5),
            ((0, 1.2), [FadeIn(liste[0], shift=RIGHT * 0.2)], 0.5),
            ((0, 3.6), [FadeIn(liste[1], shift=RIGHT * 0.2)], 0.5),
            ((1, 0.0), [FadeIn(liste[2], shift=RIGHT * 0.2)], 0.5),
            ((1, 2.3), [FadeIn(liste[3], shift=RIGHT * 0.2)], 0.5),
            ((2, 0.2), lambda: [*self.vider(), FadeIn(hyp)], 0.6),
            ((2, 1.6), [FadeIn(f), FadeIn(t)], 0.5),
            ((3, 0.8), [Create(entourer(ph, ROUGE, 0.1))], 0.5),
            ((3, 2.3), [pluie.animate.set_opacity(0.08)], 0.6),
            ((4, 0.0), lambda: [*self.vider(), FadeIn(suite, shift=UP * 0.2)], 0.7),
            ((5, 0.5), [FadeIn(dev)], 0.6),
        ], pause=1.2)
