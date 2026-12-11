"""L'application : ce qu'elle fait, comment elle est construite (points d'entrée, socle commun, ressources), et comment on s'en
sert, de docker compose up au rapport de dérive. À voir avant la séance 1 : c'est l'état final du dépôt (main).
Les sorties des commandes, les réponses de l'API et les captures d'écran sont réelles (captures.py) ; le schéma est redessiné.

    uv run --no-project --with manim manim -r 1920,1080 --frame_rate 30 --disable_caching -o application.mp4 application.py Application
"""
import json
import sys
from pathlib import Path

import numpy as np
from manim import (
    DL, DOWN, LEFT, RIGHT, UL, UP, Arrow, Create, CurvedArrow, FadeIn, FadeOut, LaggedStart, Line, RoundedRectangle, VGroup,
)

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_ecran import FOND, VERT, Bloc, cadre_sur, entourer, fenetre, image, poser, taper, yaml  # noqa: E402
from outils_manim import BLEU, CLAIR, GRIS, JAUNE, ORANGE, texte  # noqa: E402
from outils_scene import SceneCours, boite  # noqa: E402

ROUGE, VIOLET, CADRE = "#ff5c6c", "#c792ea", "#33475f"
CAPTURES = ICI / "captures"
T = json.loads((CAPTURES / "terminal.json").read_text(encoding="utf-8"))
ZONES = json.loads((CAPTURES / "zones.json").read_text(encoding="utf-8"))

# les trois activités et leurs commandes (le schéma de la diapo « Architecture logicielle »)
ACTIVITES = {"Entraîner": (BLEU, ["tune", "train", "promote"]), "Servir": (ORANGE, ["api"]), "Surveiller": (VERT, ["simulate", "drift"])}
MODULES = ["config", "validation", "data", "tracking", "monitoring"]
IMPORTS = {   # les modules du socle importés par chaque point d'entrée (vérifié dans le code de main)
    "tune": ["config", "data", "tracking"], "train": ["config", "data", "tracking"], "promote": ["config", "tracking"],
    "api": ["config", "tracking", "monitoring"], "simulate": ["config", "data"], "drift": ["config", "data", "monitoring"],
}


def carte(larg, haut, couleur, fond=FOND):
    return RoundedRectangle(width=larg, height=haut, corner_radius=0.15, stroke_color=couleur, stroke_width=2.5, fill_color=fond, fill_opacity=1)


def bande(larg, haut, titre, couleur=CADRE):
    r = RoundedRectangle(width=larg, height=haut, corner_radius=0.15, stroke_color=couleur, stroke_width=2, fill_color="#0f2235", fill_opacity=1)
    t = texte(titre, 20, GRIS).next_to(r.get_corner(DL), UP + RIGHT, buff=0.12)
    return VGroup(r, t)


def boite2(l1, l2, couleur, larg, haut=0.95):
    """Une boîte de deux lignes : le nom, puis une précision."""
    r = RoundedRectangle(width=larg, height=haut, corner_radius=0.12, stroke_color=couleur, stroke_width=2.5, fill_color=FOND, fill_opacity=1)
    return VGroup(r, VGroup(texte(l1, 21, couleur), texte(l2, 17, GRIS)).arrange(DOWN, buff=0.07).move_to(r))


class Schema:
    """Le schéma d'architecture : points d'entrée (en haut), socle commun (au milieu), ressources (en bas)."""

    def __init__(self):
        # points d'entrée
        self.groupes, self.commandes = VGroup(), {}
        for nom, (couleur, cmds) in ACTIVITES.items():
            boites = VGroup(*[boite(c, couleur, 1.75, 0.62, 24) for c in cmds]).arrange(RIGHT, buff=0.18)
            for c, b in zip(cmds, boites):
                self.commandes[c] = b
            titre = texte(nom, 24, couleur, gras=True)
            self.groupes.add(VGroup(titre, boites).arrange(DOWN, buff=0.18))
        self.groupes.arrange(RIGHT, buff=0.9).move_to(UP * 2.35)
        # socle commun
        self.modules = {m: boite(f"{m}.py", JAUNE, 2.3, 0.62, 22) for m in MODULES}
        rangee = VGroup(*self.modules.values()).arrange(RIGHT, buff=0.28).move_to(UP * 0.05)
        self.socle = bande(rangee.width + 0.5, 1.45, "socle commun").move_to(rangee).shift(DOWN * 0.2)
        # le titre entre les deux premières flèches vers les ressources
        self.socle[1].move_to([(self.modules["config"].get_x() + self.modules["validation"].get_x()) / 2, self.socle[1].get_y(), 0])
        self.imports = {c: VGroup(*[Line(self.commandes[c].get_bottom(), self.modules[m].get_top(), color=GRIS, stroke_width=1.6, stroke_opacity=0.55)
                                    for m in IMPORTS[c]]) for c in IMPORTS}
        # ressources
        self.ressources = {
            "config": (boite2("config.yaml · schema.yaml", "réglages et schéma des données", BLEU, 4.85), ("config", "validation")),
            "data": (boite2("données", "CSV versionné", BLEU, 2.3), ("data",)),
            "tracking": (boite2("serveur MLflow", "+ base de données", BLEU, 2.3), ("tracking",)),
            "monitoring": (boite2("journal", "des demandes", BLEU, 2.3), ("monitoring",)),
        }
        for r, mods in self.ressources.values():
            x = sum(self.modules[m].get_x() for m in mods) / len(mods)
            r.move_to([x, -2.3, 0])
        ligne = VGroup(*[r for r, _ in self.ressources.values()])
        self.bas = bande(ligne.get_right()[0] - ligne.get_left()[0] + 0.5, 1.55, "ressources").move_to(ligne).shift(DOWN * 0.2)
        self.liens = {k: VGroup(*[Arrow(self.modules[m].get_bottom(), [self.modules[m].get_x(), r.get_top()[1], 0], color=BLEU, buff=0.05,
                                        stroke_width=3, max_tip_length_to_length_ratio=0.25) for m in mods])
                      for k, (r, mods) in self.ressources.items()}


class Application(SceneCours):
    DOSSIER = ICI
    PREFIXE = "L'application"
    schema = None

    def le_schema(self):
        if self.schema is None:
            self.schema = Schema()
        return self.schema

    # ------------------------------------------------------------------ ce qu'elle fait
    def s0(self):
        rappel = texte("Introduction : la coopérative et son modèle", 28, GRIS).move_to(UP * 2.6)
        titre = texte("L'application", 70, JAUNE, gras=True).move_to(UP * 0.9)
        sous = texte("à la fin du cours", 34).next_to(titre, DOWN, buff=0.3)
        plan = VGroup(*[boite(t, c, 4.4, 0.8, 24) for t, c in (("ce qu'elle fait", BLEU), ("comment elle est construite", ORANGE), ("comment s'en servir", VERT))])
        plan.arrange(RIGHT, buff=0.25).move_to(DOWN * 2.1)
        self.sequence(0, [
            ((0, 0.3), [FadeIn(rappel)], 0.6),
            ((1, 0.0), [FadeIn(titre, shift=UP * 0.2), FadeIn(sous)], 0.8),
            ((2, 0.3), [LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in plan], lag_ratio=0.7)], 2.6),
        ])

    def s1(self):
        noms = ["azote (N)", "phosphore (P)", "potassium (K)", "température", "humidité", "pH", "pluie"]
        mes = VGroup(*[boite(n, BLEU, 2.7, 0.5, 20) for n in noms]).arrange(DOWN, buff=0.12).move_to([-4.6, -0.3, 0])
        app = boite("application", JAUNE, 2.9, 1.3, 30).move_to([0, -0.3, 0])
        rep = VGroup(boite("riz", VERT, 2.4, 0.9, 32), texte("parmi 22 cultures", 22, GRIS)).arrange(DOWN, buff=0.2).move_to([4.6, -0.4, 0])
        f1, f2 = Arrow(mes.get_right(), app.get_left(), color=GRIS, buff=0.15), Arrow(app.get_right(), [3.3, -0.3, 0], color=VERT, buff=0.15)
        sol, climat = VGroup(*mes[:3]), VGroup(*mes[3:])
        self.sequence(1, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Ce qu'elle fait")], 0.5),
            ((0, 2.0), [FadeIn(app)], 0.5),
            ((1, 0.0), [LaggedStart(*[FadeIn(x, shift=RIGHT * 0.2) for x in sol], lag_ratio=0.5)], 1.6),
            ((1, 2.6), [LaggedStart(*[FadeIn(x, shift=RIGHT * 0.2) for x in climat], lag_ratio=0.5)], 2.2),
            ((1, 5.0), [Create(f1)], 0.5),
            ((2, 0.4), [Create(f2), FadeIn(rep)], 0.6),
        ])

    def s2(self):
        cartes = VGroup()
        for (nom, (couleur, _)), phrase in zip(ACTIVITES.items(), ("fabriquer un modèle,\nchoisir le meilleur", "répondre aux demandes,\nà tout moment", "comparer les demandes\naux données d'apprentissage")):
            r = carte(4.25, 2.6, couleur)
            contenu = VGroup(texte(nom, 40, couleur, gras=True), VGroup(*[texte(li, 24) for li in phrase.split("\n")]).arrange(DOWN, buff=0.12)).arrange(DOWN, buff=0.4)
            contenu[1].scale_to_fit_width(min(contenu[1].width, 3.8))
            cartes.add(VGroup(r, contenu.move_to(r)))
        cartes.arrange(RIGHT, buff=0.3).move_to(DOWN * 0.1)
        self.sequence(2, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Trois activités")], 0.5),
            *[((k + 1, 0.0), [FadeIn(cartes[k], shift=UP * 0.2)], 0.6) for k in range(3)],
        ])

    # ------------------------------------------------------------------ comment elle est construite
    def s3(self):
        s = self.le_schema()
        cmd = s.commandes
        api_note = texte("service web, en permanence", 20, ORANGE).next_to(cmd["api"], DOWN, buff=0.15)
        self.api_note = api_note
        self.sequence(3, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Comment elle est construite")], 0.5),
            ((0, 0.9), [FadeIn(s.groupes[0][0])], 0.4),
            ((0, 2.6), [LaggedStart(*[FadeIn(cmd[c], shift=DOWN * 0.15) for c in ("tune", "train", "promote")], lag_ratio=0.6)], 1.6),
            ((1, 0.0), [FadeIn(s.groupes[1][0]), FadeIn(cmd["api"], shift=DOWN * 0.15)], 0.5),
            ((1, 1.4), [FadeIn(api_note)], 0.4),
            ((2, 0.0), [FadeIn(s.groupes[2][0])], 0.4),
            ((2, 0.9), [FadeIn(cmd["simulate"], shift=DOWN * 0.15)], 0.4),
            ((2, 3.6), [FadeIn(cmd["drift"], shift=DOWN * 0.15)], 0.4),
        ])

    def s4(self):
        s = self.le_schema()
        mods = s.modules
        tous = VGroup(*s.imports.values())
        vers_data = VGroup(*[li for c, g in s.imports.items() for m, li in zip(IMPORTS[c], g) if m == "data"])
        self.sequence(4, [
            ((0, 0.0), [FadeOut(self.api_note)], 0.3),
            ((0, 2.4), [FadeIn(s.socle)], 0.5),
            ((1, 0.0), [FadeIn(mods["config"], shift=UP * 0.15)], 0.4),
            ((1, 1.4), [FadeIn(mods["validation"], shift=UP * 0.15)], 0.4),
            ((1, 2.9), [FadeIn(mods["data"], shift=UP * 0.15)], 0.4),
            ((2, 0.0), [FadeIn(mods["tracking"], shift=UP * 0.15)], 0.4),
            ((2, 2.4), [FadeIn(mods["monitoring"], shift=UP * 0.15)], 0.4),
            ((3, 0.0), [LaggedStart(*[Create(g) for g in s.imports.values()], lag_ratio=0.3)], 1.8),
            ((3, 3.2), lambda: [vers_data.animate.set_stroke(JAUNE, width=3.5, opacity=1), mods["data"][0].animate.set_fill(CADRE)], 0.6),
            ((3, 5.4), lambda: [vers_data.animate.set_stroke(GRIS, width=1.6, opacity=0.55), mods["data"][0].animate.set_fill(FOND), tous.animate.set_stroke(opacity=0.35)], 0.6),
        ])

    def s5(self):
        s = self.le_schema()
        r = s.ressources
        self.sequence(5, [
            ((0, 0.0), [FadeIn(s.bas)], 0.4),
            ((0, 1.4), [FadeIn(r["config"][0], shift=UP * 0.15), Create(s.liens["config"])], 0.6),
            ((1, 0.0), [FadeIn(r["data"][0], shift=UP * 0.15), Create(s.liens["data"])], 0.6),
            ((2, 0.0), [FadeIn(r["tracking"][0], shift=UP * 0.15), Create(s.liens["tracking"])], 0.6),
            ((3, 0.0), [FadeIn(r["monitoring"][0], shift=UP * 0.15), Create(s.liens["monitoring"])], 0.6),
        ], pause=0.8)

    # ------------------------------------------------------------------ comment s'en servir
    def terminal(self, lignes, larg=12.6, haut=4.0, centre=UP * 0.9, car=0.15, titre="Terminal"):
        f = fenetre(larg, haut, titre).move_to(centre)
        b = poser(Bloc(lignes, car), f)
        for i, li in enumerate(lignes):
            if li.startswith("% "):
                b.ligne(i).set_color(JAUNE)
        return f, b

    def navigateur(self, nom, adresse):
        nav = fenetre(11.7, 7.02, "").move_to(DOWN * 0.36)
        url = Bloc([adresse], 0.12).move_to(nav[1])
        return nav, url, self.capture(nom, nav)

    def capture(self, nom, nav):
        return image(CAPTURES / f"{nom}.png", 11.62).next_to(nav[1], DOWN, buff=0.01)

    def s6(self):
        up = [li.strip() for li in T["up"].splitlines() if li.strip().endswith(("Started", "Healthy")) and "Container" in li]
        ps = T["ps_avant"].splitlines()
        lignes = ["% docker compose up -d", *up, "", "% docker compose ps -a", *ps]
        f, b = self.terminal(lignes, 12.6, 4.75, UP * 0.85, 0.122)
        n = len(up)
        i_api = next(i for i, li in enumerate(lignes) if li.startswith("api "))
        services = VGroup(*[boite(t, c, 3.2, 0.75, 24) for t, c in (("base de données", BLEU), ("MLflow", BLEU), ("API", ORANGE))]).arrange(RIGHT, buff=1.0).move_to(DOWN * 2.6)
        fl = VGroup(Arrow(services[2].get_left(), services[1].get_right(), color=GRIS, buff=0.1), Arrow(services[1].get_left(), services[0].get_right(), color=GRIS, buff=0.1))
        arret = texte("arrêtée : aucun modèle à servir", 24, ROUGE).next_to(services[2], DOWN, buff=0.15)
        self.sequence(6, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Démarrer les services"), FadeIn(f)], 0.5),
            ((0, 3.4), [taper(b.ligne(0))], 1.0),
            ((1, 0.0), [LaggedStart(*[FadeIn(b.ligne(i)) for i in range(1, n + 1)], lag_ratio=0.4)], 2.0),
            ((1, 2.4), [LaggedStart(*[FadeIn(s, shift=UP * 0.15) for s in services], lag_ratio=0.5), Create(fl)], 1.6),
            ((2, 0.0), [FadeIn(b.ligne(n + 2, len(lignes)))], 0.4),
            ((2, 1.0), lambda: [b.ligne(i_api).animate.set_color(ROUGE), services[2][0].animate.set_stroke(ROUGE), FadeIn(arret)], 0.6),
        ])

    def s7(self):
        sortie = [li for li in T["tune"].splitlines() if li.startswith(("Run ", "Meilleurs", "Reporter"))]
        f, b = self.terminal(["% uv run tune", *sortie], 12.6, 2.1, UP * 2.05, 0.122)
        i_best = 2
        grille = VGroup()
        for e in (50, 100, 200):
            for d in ("3", "5", "10", "null"):
                grille.add(boite(f"{e} · {d}", GRIS, 1.45, 0.5, 18))
        grille.arrange_in_grid(3, 4, buff=0.12).move_to([-3.3, -1.7, 0])
        legende = texte("arbres · profondeur max", 20, GRIS).next_to(grille, UP, buff=0.15)
        meilleur = grille[11]
        c = fenetre(5.4, 2.1, "config/config.yaml").move_to([3.6, -1.7, 0])
        y = yaml(poser(Bloc(["model:", "    params:", "        n_estimators: 200", "        max_depth: null"], 0.15), c))
        assert "n_estimators: 200" in T["config"] and "max_depth: null" in T["config"]
        fl = Arrow(meilleur.get_right(), c[0].get_left(), color=VERT, buff=0.15)
        self.sequence(7, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Entraîner : tune"), FadeIn(f)], 0.5),
            ((0, 1.6), [taper(b.ligne(0))], 0.8),
            ((0, 3.2), [FadeIn(legende), LaggedStart(*[FadeIn(g) for g in grille], lag_ratio=0.15)], 1.8),
            ((1, 0.0), [FadeIn(b.ligne(1, 4))], 0.4),
            ((1, 0.8), lambda: [meilleur[0].animate.set_stroke(VERT, width=4), meilleur[1].animate.set_color(VERT), b.ligne(i_best).animate.set_color(VERT)], 0.6),
            ((2, 0.0), [FadeIn(c), FadeIn(y), Create(fl)], 0.7),
            ((2, 1.6), [Create(entourer(y.ligne(2, 4), VERT))], 0.5),
        ])

    def s8(self):
        ligne = next(li for li in T["train"].splitlines() if li.startswith("Run "))
        tete, mesures = ligne.split(" : ", 1)
        mesures = [m.strip() + ("," if k < 3 else "") for k, m in enumerate(mesures.strip("{}").split(","))]
        f, b = self.terminal(["% uv run train", tete + " :", *["  " + m for m in mesures]], 12.6, 2.9, UP * 1.7, 0.122)
        m = dict(x.rstrip(",").replace("'", "").split(": ") for x in mesures)
        cv, acc = float(m["cv_f1_macro_mean"]), float(m["accuracy"])
        assert round(cv, 3) == 0.994 and round(acc, 3) == 0.995
        scores = VGroup()
        for t, v, c in (("validation croisée", cv, BLEU), ("jeu de test", acc, VERT)):
            r = carte(4.0, 1.7, c)
            scores.add(VGroup(r, VGroup(texte(t, 26, c), texte(f"{v:.3f}".replace(".", ","), 44, gras=True)).arrange(DOWN, buff=0.2).move_to(r)))
        scores.arrange(RIGHT, buff=0.6).move_to([-2.2, -1.9, 0])
        run = boite("MLflow : un run", JAUNE, 3.2, 0.9, 26).move_to([4.7, -1.9, 0])
        self.sequence(8, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Entraîner : train"), FadeIn(f)], 0.5),
            ((0, 0.6), [taper(b.ligne(0))], 0.8),
            ((1, 0.0), [FadeIn(b.ligne(1, len(b.lignes)))], 0.4),
            ((1, 0.8), [FadeIn(scores[0], shift=UP * 0.15), b.passage(2, "cv_f1_macro_mean").animate.set_color(BLEU)], 0.5),
            ((1, 3.0), [FadeIn(scores[1], shift=UP * 0.15), b.passage(4, "accuracy").animate.set_color(VERT)], 0.5),
            ((2, 0.4), [FadeIn(run, shift=LEFT * 0.2), b.ligne(1).animate.set_color(JAUNE)], 0.6),
        ])

    def s9(self):
        nav, url, mesures = self.navigateur("mlflow_mesures", "http://127.0.0.1:5001")
        run = self.capture("mlflow_run", nav)
        zm, zr = ZONES["mlflow_mesures"], ZONES["mlflow_run"]
        cadres_m = [cadre_sur(mesures, (zm[k][0], zm[k][1], 0.66, zm[k][3]), VERT) for k in ("cv", "accuracy")]
        cadres_r = [cadre_sur(run, zr[k], ORANGE) for k in ("md5", "commit")]
        note = VGroup(texte("quelles données ?", 26, ORANGE), texte("quel code ?", 26, ORANGE)).arrange(RIGHT, buff=1.2)
        fond = RoundedRectangle(width=note.width + 0.8, height=0.8, corner_radius=0.12, stroke_color=ORANGE, stroke_width=2, fill_color=FOND, fill_opacity=1)
        bulle = VGroup(fond, note.move_to(fond)).move_to(DOWN * 3.2)
        self.sequence(9, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le run dans MLflow"), FadeIn(nav), FadeIn(url), FadeIn(mesures)], 0.6),
            ((0, 3.0), [Create(cadres_m[0]), Create(cadres_m[1])], 0.5),
            ((1, -0.3), lambda: [FadeOut(VGroup(*cadres_m)), FadeOut(mesures), FadeIn(run)], 0.5),
            ((1, 1.6), [Create(cadres_r[0])], 0.4),
            ((1, 2.9), [Create(cadres_r[1])], 0.4),
            ((2, 0.0), [FadeIn(bulle, shift=UP * 0.15)], 0.5),
        ])

    def s10(self):
        sortie = [li for li in T["promote"].splitlines() if li.startswith(("Version", "Successfully", "Created version"))]
        assert sortie[0] == "Version 1 promue champion (score 0.9943)."
        f, b = self.terminal(["% uv run promote", *sortie], 12.6, 1.9, UP * 2.15, 0.122)
        z = ZONES["mlflow_registre"]
        vue = image(CAPTURES / "mlflow_registre.png", 11.62, (0.16, 0.42, 1.0, 0.66))
        nav = fenetre(11.7, vue.height + 0.5, "").move_to(DOWN * 0.45)
        vue.next_to(nav[1], DOWN, buff=0.03)
        champion = cadre_sur(vue, [(z["champion"][0] - 0.16) / 0.84, (z["champion"][1] - 0.42) / 0.24, (z["champion"][2] - 0.16) / 0.84, (z["champion"][3] - 0.42) / 0.24], VERT)
        regle = texte("plus tard : un candidat ne remplace le champion que s'il fait mieux", 26, GRIS).move_to(DOWN * 2.6)
        self.sequence(10, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Entraîner : promote"), FadeIn(f)], 0.5),
            ((0, 2.6), [taper(b.ligne(0))], 0.9),
            ((1, 0.0), [FadeIn(b.ligne(1, len(b.lignes)))], 0.4),
            ((1, 0.6), lambda: [b.ligne(1).animate.set_color(VERT), FadeIn(nav), FadeIn(vue)], 0.6),
            ((1, 3.0), [Create(champion)], 0.5),
            ((2, 0.0), [FadeIn(regle)], 0.5),
        ])

    def s11(self):
        lignes = ["% docker compose restart api", *[li.strip() for li in T["restart"].splitlines()], "", "% docker compose ps -a", *T["ps_apres"].splitlines()]
        f, b = self.terminal(lignes, 12.6, 3.3, UP * 1.55, 0.13)
        i_api = next(i for i, li in enumerate(lignes) if li.startswith("api "))
        api = boite("API", ORANGE, 2.6, 0.9, 28).move_to([-3.6, -2.4, 0])
        mlf = boite("MLflow", BLEU, 2.6, 0.9, 28).move_to([3.6, -2.4, 0])
        q = Arrow(api.get_right(), mlf.get_left(), color=GRIS, buff=0.15).shift(UP * 0.22)
        r = Arrow(mlf.get_left(), api.get_right(), color=VERT, buff=0.15).shift(DOWN * 0.22)
        tq = texte("quelle version est champion ?", 22, GRIS).next_to(q, UP, buff=0.1)
        tr = texte("la version 1", 22, VERT).next_to(r, DOWN, buff=0.1)
        self.sequence(11, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Servir : l'API"), FadeIn(f), FadeIn(api), FadeIn(mlf)], 0.5),
            ((0, 0.4), [taper(b.ligne(0))], 1.0),
            ((0, 1.6), [FadeIn(b.ligne(1, 3))], 0.3),
            ((0, 2.6), [Create(q), FadeIn(tq)], 0.6),
            ((0, 5.0), [Create(r), FadeIn(tr)], 0.6),
            ((1, 0.0), [FadeIn(b.ligne(4, len(lignes)))], 0.4),
            ((1, 0.8), lambda: [b.ligne(i_api).animate.set_color(VERT), api[0].animate.set_stroke(VERT)], 0.5),
        ])

    def s12(self):
        code, rep = T["riz"]
        assert code == 200 and rep == {"culture": "rice", "version": "1"}
        lignes = ["% curl -X POST http://127.0.0.1:8000/predict \\", "    -H \"Content-Type: application/json\" \\",
                  "    -d '{\"N\": 90, \"P\": 42, \"K\": 43, \"temperature\": 20.8,", "         \"humidity\": 82.0, \"ph\": 6.5, \"rainfall\": 202.9}'",
                  json.dumps(rep)]
        f, b = self.terminal(lignes, 12.6, 2.6, UP * 1.9, 0.13)
        VGroup(b.ligne(1), b.ligne(2), b.ligne(3)).set_color(JAUNE)
        z = ZONES["api_essai"]["reponse"]
        zoom = image(CAPTURES / "api_essai.png", 7.0, (0.03, z[1] - 0.075, 0.42, z[3] + 0.02))
        nav = fenetre(7.1, zoom.height + 0.5, "").move_to(DOWN * 1.75)
        url = Bloc(["http://127.0.0.1:8000/docs"], 0.12).move_to(nav[1])
        zoom.next_to(nav[1], DOWN, buff=0.03)
        self.sequence(12, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Servir : interroger l'API"), FadeIn(f)], 0.5),
            ((0, 1.2), [taper(b.ligne(0))], 1.2),
            ((1, 0.0), [FadeIn(b.ligne(1, 4))], 0.5),
            ((1, 2.4), [FadeIn(b.ligne(4)), b.ligne(4).animate.set_color(VERT)], 0.4),
            ((1, 3.4), [Create(entourer(b.passage(4, '"culture": "rice"'), VERT)), Create(entourer(b.passage(4, '"version": "1"'), BLEU))], 0.5),
            ((2, 0.0), [FadeIn(nav), FadeIn(url), FadeIn(zoom)], 0.6),
        ])

    def s13(self):
        code, rep = T["panne"]
        d = rep["detail"][0]
        assert code == 422 and d["loc"] == ["body", "ph"] and d["msg"] == "Input should be less than or equal to 14"
        lignes = ["% curl … -d '{… \"ph\": 15.0, …}'", "HTTP 422", '{"detail": [{"loc": ["body", "ph"],', f'             "msg": "{d["msg"]}",', f'             "input": {d["input"]}}}]}}']
        f, b = self.terminal(lignes, 12.6, 2.4, UP * 1.95, 0.15)
        b.ligne(1, 5).set_color(ROUGE)
        dem = boite("demande", BLEU, 2.4, 0.8, 24).move_to([-4.8, -2.0, 0])
        val = boite("validation", JAUNE, 2.6, 0.8, 24).move_to([-0.9, -2.0, 0])
        mod = boite("modèle", GRIS, 2.4, 0.8, 24).move_to([3.4, -2.0, 0])
        f1 = Arrow(dem.get_right(), val.get_left(), color=GRIS, buff=0.12)
        f2 = Arrow(val.get_right(), mod.get_left(), color=GRIS, buff=0.12)
        x = VGroup(Line([-0.25, -0.25, 0], [0.25, 0.25, 0], color=ROUGE, stroke_width=8), Line([-0.25, 0.25, 0], [0.25, -0.25, 0], color=ROUGE, stroke_width=8)).move_to(f2)
        jamais = texte("jamais appelé", 22, GRIS).next_to(mod, DOWN, buff=0.15)
        self.sequence(13, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Servir : une donnée invalide"), FadeIn(f)], 0.5),
            ((0, 1.0), [taper(b.ligne(0))], 1.0),
            ((1, 0.0), [FadeIn(b.ligne(1, 5))], 0.4),
            ((1, 3.0), [Create(entourer(b.passage(2, '"ph"'), ORANGE)), Create(entourer(b.passage(3, "less than or equal to 14"), ORANGE))], 0.5),
            ((2, 0.0), [FadeIn(dem), FadeIn(val), FadeIn(mod), Create(f1), Create(f2)], 0.6),
            ((2, 1.2), [FadeIn(x), FadeIn(jamais)], 0.5),
        ])

    def s14(self):
        ligne = json.loads(T["journal"].splitlines()[-1])
        cles = list(ligne)
        assert cles[0] == "timestamp" and cles[-2:] == ["prediction", "model_version"] and len(cles) == 10
        lignes = ["% docker compose exec api tail -n 1 logs/requests.jsonl", "{"] + [f'  "{k}": {json.dumps(v)},' for k, v in ligne.items()] + ["}"]
        lignes[-2] = lignes[-2].rstrip(",")
        f, b = self.terminal(lignes, 9.6, 5.5, [-1.9, -0.2, 0], 0.14, "Terminal")
        groupes = [((2, 3), "date", BLEU), ((3, 10), "les 7 mesures", CLAIR), ((10, 11), "culture prédite", VERT), ((11, 12), "version du modèle", JAUNE)]
        notes = VGroup()
        for (a, z), t, c in groupes:
            notes.add(texte(t, 24, c).move_to([3.9, (b.ligne(a).get_y() + b.ligne(z - 1).get_y()) / 2, 0], aligned_edge=LEFT))
        notes[2].shift(UP * 0.12)
        notes[3].shift(DOWN * 0.14)
        self.sequence(14, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le journal des demandes"), FadeIn(f)], 0.5),
            ((0, 0.8), [taper(b.ligne(0))], 1.4),
            ((0, 2.6), [FadeIn(b.ligne(1, len(lignes)))], 0.4),
            *[((1, 0.5 + 0.9 * k), [FadeIn(notes[k]), b.ligne(*groupes[k][0]).animate.set_color(groupes[k][2])], 0.4) for k in range(4)],
        ])

    # ------------------------------------------------------------------ surveiller
    def s15(self):
        sortie = T["simulate"].splitlines()
        sortie[2] = sortie[2][:sortie[2].index(", 'maize'")] + ", …}"   # les deux cultures les plus fréquentes
        assert sortie[1] == "200 requêtes envoyées, 0 rejetée(s)."
        f, b = self.terminal(["% uv run simulate --scenario region-chaude", *sortie], 12.6, 2.2, UP * 1.9, 0.122)
        sim = boite("simulate", VERT, 2.6, 0.9, 26).move_to([-4.0, -1.9, 0])
        api = boite("API", ORANGE, 2.6, 0.9, 26).move_to([3.6, -1.9, 0])
        fl = Arrow(sim.get_right(), api.get_left(), color=GRIS, buff=0.15)
        n = texte("200 demandes", 24, GRIS).next_to(fl, UP, buff=0.1)
        chaud = texte("+10 °C", 56, ORANGE, gras=True).move_to([0, -3.1, 0])
        self.sequence(15, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Surveiller : simulate"), FadeIn(f), FadeIn(sim), FadeIn(api)], 0.5),
            ((0, 2.8), [taper(b.ligne(0))], 1.2),
            ((0, 4.2), [Create(fl), FadeIn(n), FadeIn(b.ligne(1, 4))], 0.6),
            ((1, 0.4), [Create(entourer(b.passage(1, "10 °C plus chaude"), ORANGE)), FadeIn(chaud, scale=0.8)], 0.6),
        ])

    def s16(self):
        sortie = [li for li in T["drift"].splitlines() if li.startswith(("200 ", "  ", "Variables", "Dérive")) and "Warning" not in li and '"""' not in li]
        f, b = self.terminal(["% uv run drift", *sortie], 12.6, 4.6, UP * 0.6, 0.13)
        i_t = next(i for i, li in enumerate(b.lignes) if li.strip().startswith("temperature"))
        assert b.lignes[i_t].endswith("DÉRIVE") and sum(li.endswith(": ok") for li in b.lignes) == 6
        oks = [i for i, li in enumerate(b.lignes) if li.endswith(": ok")]
        conclusion = texte("data drift : détecté sans connaître la bonne réponse", 28, ORANGE).move_to(DOWN * 3.3)
        self.sequence(16, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Surveiller : drift"), FadeIn(f)], 0.5),
            ((0, 0.8), [taper(b.ligne(0))], 0.7),
            ((0, 2.2), [FadeIn(b.ligne(1, len(b.lignes)))], 0.5),
            ((1, 0.0), [b.ligne(i_t).animate.set_color(ROUGE), Create(entourer(b.ligne(i_t), ROUGE))], 0.6),
            ((1, 2.2), lambda: [*[b.ligne(i).animate.set_color(VERT) for i in oks]], 0.6),
            ((2, 0.2), [FadeIn(conclusion)], 0.5),
        ])

    def histogramme(self, valeurs, couleur, bornes=(5, 55), pas=2.5, larg=10.0, haut=3.6, bas=-2.9):
        """Les barres d'une distribution (en proportion), sur l'axe des températures de la séquence 17."""
        a, b = bornes
        n = int((b - a) / pas)
        compte = np.histogram(valeurs, bins=n, range=bornes)[0] / len(valeurs)
        w = larg / n
        barres = VGroup(*[RoundedRectangle(width=w * 0.92, height=max(c / 0.25 * haut, 0.001), corner_radius=0.03, stroke_width=0,
                                           fill_color=couleur, fill_opacity=0.65).move_to([-larg / 2 + (k + 0.5) * w, bas, 0], aligned_edge=DOWN)
                          for k, c in enumerate(compte)])
        return barres

    def s17(self):
        nav, url, tableau = self.navigateur("rapport_tableau", "reports/drift_report.html")
        zt = ZONES["rapport_tableau"]["temperature"]
        ligne_t = cadre_sur(tableau, (0.04, zt[1] - 0.04, 0.96, zt[3] + 0.04), ROUGE)
        temp = json.loads((CAPTURES / "temperatures.json").read_text(encoding="utf-8"))
        assert len(temp["demandes"]) == 200 and abs(np.mean(temp["demandes"]) - np.mean(temp["reference"]) - 10) < 0.5
        ref, dem = self.histogramme(temp["reference"], BLEU), self.histogramme(temp["demandes"], ORANGE)
        axe = Line([-5.2, -2.9, 0], [5.2, -2.9, 0], color=GRIS, stroke_width=2)
        graduations = VGroup(*[texte(f"{t} °C", 20, GRIS).move_to([-5 + (t - 5) / 50 * 10, -3.25, 0]) for t in range(10, 55, 10)])
        legende = VGroup(VGroup(RoundedRectangle(width=0.4, height=0.3, corner_radius=0.05, stroke_width=0, fill_color=BLEU, fill_opacity=0.8), texte("entraînement", 24, BLEU)).arrange(RIGHT, buff=0.15),
                         VGroup(RoundedRectangle(width=0.4, height=0.3, corner_radius=0.05, stroke_width=0, fill_color=ORANGE, fill_opacity=0.8), texte("demandes reçues", 24, ORANGE)).arrange(RIGHT, buff=0.15)).arrange(RIGHT, buff=0.8).move_to(UP * 2.6)
        decalage = Arrow([-0.2, 1.7, 0], [1.8, 1.7, 0], color=ORANGE, buff=0, stroke_width=6)
        self.sequence(17, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le rapport de dérive"), FadeIn(nav), FadeIn(url), FadeIn(tableau)], 0.6),
            ((0, 3.2), [Create(ligne_t)], 0.5),
            ((1, -0.2), lambda: [*self.vider(), *self.intituler("La température, superposée"), Create(axe), FadeIn(graduations), FadeIn(legende[0]), LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in ref], lag_ratio=0.05)], 1.0),
            ((1, 1.6), [FadeIn(legende[1]), LaggedStart(*[FadeIn(r, shift=UP * 0.1) for r in dem], lag_ratio=0.05)], 1.0),
            ((1, 3.4), [Create(decalage)], 0.6),
        ])

    # ------------------------------------------------------------------ la boucle et la suite
    def s18(self):
        etapes = [("nouvelles données", BLEU), ("train", BLEU), ("promote", BLEU), ("l'API redémarre", ORANGE), ("simulate · drift", VERT)]
        def point(a):
            return np.array([4.7 * np.cos(a), 2.45 * np.sin(a) - 0.45, 0])

        angles = [np.pi / 2 - 2 * np.pi * k / len(etapes) for k in range(len(etapes))]
        boites = VGroup(*[boite(t, c, 3.2, 0.85, 26).move_to(point(a)) for (t, c), a in zip(etapes, angles)])
        fleches = VGroup(*[CurvedArrow(point(angles[k] - 0.42), point(angles[k] - 2 * np.pi / 5 + 0.42), angle=-0.35, color=GRIS, stroke_width=4)
                           for k in range(5)])
        centre = texte("la boucle", 34, JAUNE, gras=True).move_to(DOWN * 0.4)
        self.sequence(18, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Et ensuite ?"), FadeIn(boites[4]), FadeIn(boites[0])], 0.5),
            ((0, 1.6), [Create(fleches[4])], 0.6),
            ((1, 0.0), [FadeIn(boites[1]), Create(fleches[0])], 0.5),
            ((1, 1.2), [FadeIn(boites[2]), Create(fleches[1])], 0.5),
            ((2, 0.0), [FadeIn(boites[3]), Create(fleches[2])], 0.5),
            ((2, 2.0), [Create(fleches[3]), FadeIn(centre)], 0.6),
        ])

    def s19(self):
        phases = [("Phase 1", "projet reproductible", ["configuration", "validation", "données versionnées", "tests", "entraînement"], BLEU, "étapes 0 à 6"),
                  ("Phase 2", "services", ["suivi des essais", "choix du modèle", "API, conteneurs"], ORANGE, "étapes 7 à 10"),
                  ("Phase 3", "production", ["surveillance", "livraison"], VERT, "étapes 11 à 13")]
        cols = VGroup()
        for t, s, items, c, e in phases:
            r = carte(4.0, 4.3, c)
            tete = VGroup(texte(t, 34, c, gras=True), texte(s, 24, c), texte(e, 20, GRIS)).arrange(DOWN, buff=0.12)
            corps = VGroup(*[texte(i, 24) for i in items]).arrange(DOWN, buff=0.16)
            cols.add(VGroup(r, VGroup(tete, corps).arrange(DOWN, buff=0.35).move_to(r).align_to(r, UP).shift(DOWN * 0.3)))
        cols.arrange(RIGHT, buff=0.4).move_to(UP * 0.35)
        fin = texte("Rendez-vous à l'étape 0", 42, JAUNE, gras=True).move_to(DOWN * 3.05)
        self.sequence(19, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le plan du cours")], 0.5),
            ((1, 0.0), [FadeIn(cols[0], shift=UP * 0.2)], 0.6),
            ((2, 0.0), [FadeIn(cols[1], shift=UP * 0.2)], 0.6),
            ((2, 3.6), [FadeIn(cols[2], shift=UP * 0.2)], 0.6),
            ((3, 0.6), [FadeIn(fin, shift=UP * 0.2)], 0.6),
        ], pause=1.5)
