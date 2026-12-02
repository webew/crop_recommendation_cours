"""Introduction : qu'est-ce que le MLOps ? Un modèle mis en service dans une coopérative, et ce qui peut lui arriver : résultat
impossible à refaire, donnée invalide, data drift, concept drift. Les deux dérives sont expliquées sur la même carte
(température, pluie) : dans l'une les points bougent, dans l'autre c'est la frontière.
Les parcelles, les températures et les réponses du modèle sont réelles (donnees.py) ; la frontière est simplifiée.

    uv run --no-project --with manim manim -r 1920,1080 --frame_rate 30 --disable_caching -o introduction.mp4 introduction.py Introduction
"""
import json
import sys
from pathlib import Path

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Circle, Create, CurvedArrow, DashedLine, Dot, Ellipse, FadeIn, FadeOut, GrowFromEdge, LaggedStart, Line,
    Rectangle, RoundedRectangle, VGroup, rate_functions,
)

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_ecran import FOND, VERT, Bloc, entourer, fenetre, poser, python  # noqa: E402
from outils_manim import BLEU, CLAIR, GRIS, JAUNE, ORANGE, texte  # noqa: E402
from outils_scene import SceneCours, boite  # noqa: E402

ROUGE, VIOLET, CADRE = "#ff5c6c", "#c792ea", "#33475f"
D = json.loads((ICI / "donnees.json").read_text(encoding="utf-8"))
ANCIENNE, NOUVELLE = 146, 235   # la frontière (mm de pluie) : celle que le modèle a apprise, puis la vraie après la restriction d'eau

# ce que dit la narration, vérifié
assert round(D["accuracy"] * 100, 1) == 99.5 and D["reponse"] == D["reponse_58"] == "rice"
assert D["temp_max"] < 44 and round(D["memes_reponses"] * 100) == 99
assert D["pluie"]["maize"][1] < ANCIENNE < D["pluie"]["rice"][0] < NOUVELLE < D["pluie"]["rice"][1]


class Carte(VGroup):
    """La carte : une parcelle = un point (température, pluie)."""
    T, P = (8, 48), (30, 320)

    def __init__(self, larg=9.6, haut=5.6, rayon=0.085, taille=22):
        super().__init__()
        self.cadre = Rectangle(width=larg, height=haut, stroke_color=GRIS, stroke_width=1.5, fill_color=FOND, fill_opacity=1)
        self.larg, self.haut = larg, haut
        self.lx = texte("température →", taille, GRIS).next_to(self.cadre, DOWN, buff=0.12).align_to(self.cadre, RIGHT)
        self.ly = texte("pluie →", taille, GRIS).rotate(np.pi / 2).next_to(self.cadre, LEFT, buff=0.12).align_to(self.cadre, UP)
        self.riz, self.mais = (VGroup(*[Dot(self.pt(t, p), radius=rayon, color=c) for t, p in D["points"][n]]) for n, c in (("rice", VERT), ("maize", JAUNE)))
        self.ligne = self.frontiere(ANCIENNE, BLEU)
        self.add(self.cadre, self.lx, self.ly, self.riz, self.mais, self.ligne)

    def pt(self, t, p):
        x = (t - self.T[0]) / (self.T[1] - self.T[0]) - 0.5
        y = (p - self.P[0]) / (self.P[1] - self.P[0]) - 0.5
        return self.cadre.get_center() + np.array([x * self.larg, y * self.haut, 0])

    def degres(self, d):
        return RIGHT * d / (self.T[1] - self.T[0]) * self.larg

    def frontiere(self, p, couleur, pointille=False):
        a, b = self.pt(self.T[0], p), self.pt(self.T[1], p)
        return DashedLine(a, b, color=couleur, stroke_width=5, dash_length=0.18) if pointille else Line(a, b, color=couleur, stroke_width=5)

    def basculent(self):
        """Les parcelles de riz entre les deux frontières : la bonne réponse devient le maïs."""
        return VGroup(*[d for d, (_, p) in zip(self.riz, D["points"]["rice"]) if p < NOUVELLE])


def pousse(taille=1.0):
    tige = Line([0, -1, 0], [0, 0.1, 0], color=VERT, stroke_width=14)
    f1 = Ellipse(width=1.25, height=0.55, stroke_width=0, fill_color=VERT, fill_opacity=1).rotate(-0.6).move_to([-0.52, 0.36, 0])
    f2 = Ellipse(width=1.25, height=0.55, stroke_width=0, fill_color="#97d8a4", fill_opacity=1).rotate(0.6).move_to([0.52, 0.5, 0])
    return VGroup(tige, f1, f2).scale(taille)


def personne(couleur=BLEU, taille=1.0):
    tete = Circle(0.35, stroke_width=0, fill_color=couleur, fill_opacity=1).move_to([0, 0.75, 0])
    corps = RoundedRectangle(width=1.2, height=0.95, corner_radius=0.35, stroke_width=0, fill_color=couleur, fill_opacity=1).move_to([0, -0.15, 0])
    return VGroup(tete, corps).scale(taille)


def coche(couleur=VERT, taille=0.3):
    return VGroup(Line([-0.5, 0, 0], [-0.1, -0.4, 0], color=couleur, stroke_width=7), Line([-0.1, -0.4, 0], [0.6, 0.5, 0], color=couleur, stroke_width=7)).scale(taille / 0.6)


def croix(couleur=ROUGE, taille=0.3):
    return VGroup(Line([-0.5, -0.5, 0], [0.5, 0.5, 0], color=couleur, stroke_width=7), Line([-0.5, 0.5, 0], [0.5, -0.5, 0], color=couleur, stroke_width=7)).scale(taille / 0.6)


def panneau(larg, haut, couleur=CADRE):
    return RoundedRectangle(width=larg, height=haut, corner_radius=0.15, stroke_color=couleur, stroke_width=2.5, fill_color=FOND, fill_opacity=1)


class Introduction(SceneCours):
    DOSSIER = ICI
    PREFIXE = "Introduction"
    carte = None

    def la_carte(self):
        if self.carte is None:   # brouillon commencé après la séquence 8
            self.carte = Carte().move_to([-1.6, -0.25, 0])
            self.add(self.carte)
        return self.carte

    # ------------------------------------------------------------------ pourquoi le MLOps
    def s0(self):
        score = texte("99,5 %", 110, VERT, gras=True).move_to(UP * 0.9)
        sous = texte("de bonnes réponses", 34).next_to(score, DOWN, buff=0.35)
        q = texte("Terminé ?", 46, JAUNE).move_to(DOWN * 1.9)
        titre = texte("Qu'est-ce que le MLOps ?", 60, gras=True).move_to(DOWN * 0.9)
        logo = pousse(1.1).next_to(titre, UP, buff=0.6)
        pc = fenetre(5.2, 3.2, "votre ordinateur").move_to([-3.4, 0.2, 0])
        m = boite("modèle", JAUNE, 2.2, 1.0, 28).move_to(pc[0]).shift(DOWN * 0.15)
        dehors = texte("?", 130, ORANGE, gras=True).move_to([4.2, 0.2, 0])
        self.sequence(0, [
            ((0, 0.8), [FadeIn(score, scale=0.8)], 0.7),
            ((0, 2.8), [FadeIn(sous)], 0.5),
            ((1, 0.1), [FadeIn(q, shift=UP * 0.2)], 0.5),
            ((2, -0.4), [FadeOut(VGroup(score, sous, q)), FadeIn(VGroup(pc, m))], 0.6),
            ((2, 1.1), lambda: [m.animate.move_to([1.5, 0.05, 0])], 1.2),
            ((2, 2.4), [FadeIn(dehors)], 0.4),
            ((3, -0.2), lambda: [*self.vider(), FadeIn(logo, shift=UP * 0.2), FadeIn(titre)], 0.7),
        ], pause=0.6)

    def s1(self):
        coop = VGroup(*[personne(c, 0.6) for c in (VERT, "#97d8a4", VERT)]).arrange(RIGHT, buff=0.25)
        coop = VGroup(coop, texte("coopérative agricole", 26)).arrange(DOWN, buff=0.3).move_to([0, 2.15, 0])
        noms = ["azote", "phosphore", "potassium", "température", "humidité", "pH", "pluie"]
        mes = VGroup(*[boite(n, BLEU, 2.2, 0.46, 19) for n in noms]).arrange(DOWN, buff=0.1).move_to([-4.6, -1.1, 0])
        mod = boite("modèle", JAUNE, 2.4, 1.3, 30).move_to([0, -1.1, 0])
        rep = VGroup(boite("riz", VERT, 2.4, 0.9, 30), texte("parmi 22 cultures", 22, GRIS)).arrange(DOWN, buff=0.2).move_to([4.6, -1.2, 0])
        f1, f2 = Arrow(mes.get_right(), mod.get_left(), color=GRIS, buff=0.15), Arrow(mod.get_right(), [3.4, -1.1, 0], color=VERT, buff=0.15)
        nb = texte("mis au point dans un notebook", 24, JAUNE).next_to(mod, DOWN, buff=0.3)
        self.sequence(1, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Pourquoi le MLOps ?")], 0.5),
            ((0, 1.6), [FadeIn(coop, shift=UP * 0.2)], 0.6),
            ((1, 0.6), [LaggedStart(*[FadeIn(x, shift=RIGHT * 0.2) for x in mes], lag_ratio=0.25)], 1.6),
            ((2, 0.0), [FadeIn(mod), Create(f1)], 0.6),
            ((2, 1.5), [FadeIn(rep), Create(f2)], 0.6),
            ((3, 0.3), [FadeIn(nb)], 0.5),
        ])

    def s2(self):
        code = ["modele = RandomForestClassifier()", "modele.fit(X, y)", "modele.score(X_test, y_test)"]
        g, h = (fenetre(5.9, 3.3, n).move_to([x, 0.7, 0]) for n, x in (("mon ordinateur", -3.3), ("celui d'un collègue", 3.3)))
        cg, ch = (python(poser(Bloc(code, 0.15), f)) for f in (g, h))
        rg, rh = texte("99,5 %", 44, VERT, gras=True).move_to([-3.3, -0.3, 0]), texte("97,1 %", 44, ORANGE, gras=True).move_to([3.3, -0.3, 0])
        ex = texte("exemple inventé", 18, GRIS).move_to([3.3, -1.25, 0])
        meme = texte("même code", 30, BLEU).move_to([0, -2.1, 0])
        diff = texte("résultats différents ?", 34, JAUNE).move_to([0, -2.9, 0])
        self.sequence(2, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(VGroup(g, cg))], 0.6),
            ((0, 1.6), [FadeIn(rg)], 0.4),
            ((1, 0.2), [FadeIn(VGroup(h, ch))], 0.6),
            ((1, 2.9), [FadeIn(rh, scale=0.8), FadeIn(ex)], 0.5),
            ((2, 0.5), [FadeIn(meme), Create(entourer(cg, BLEU, 0.1)), Create(entourer(ch, BLEU, 0.1))], 0.7),
            ((2, 2.8), [FadeIn(diff)], 0.5),
        ])

    def s3(self):
        cartes = VGroup()
        for t, a, n, c in (("le code", "la recette", "quelles étapes ?", BLEU), ("les données", "les ingrédients", "quel fichier exactement ?", VERT), ("l'environnement", "le four", "quelles versions ?", ORANGE)):
            r = panneau(4.2, 2.7, c)
            cartes.add(VGroup(r, VGroup(texte(t, 34, c, gras=True), texte(a, 28), texte(n, 21, GRIS)).arrange(DOWN, buff=0.32).move_to(r)))
        cartes.arrange(RIGHT, buff=0.25).move_to(UP * 1.4)
        mod = boite("le même modèle", JAUNE, 4.4, 1.1, 32).move_to(DOWN * 2.3)
        fl = VGroup(*[Arrow(c.get_bottom(), mod.get_top() + RIGHT * 1.2 * k, color=GRIS, buff=0.15, stroke_width=4) for k, c in zip((-1, 0, 1), cartes)])
        gateau = VGroup(Rectangle(width=2.6, height=0.65, stroke_width=0, fill_color="#c98a4b", fill_opacity=1), Rectangle(width=2.6, height=0.16, stroke_width=0, fill_color=CLAIR, fill_opacity=1), Rectangle(width=2.6, height=0.65, stroke_width=0, fill_color="#c98a4b", fill_opacity=1)).arrange(UP, buff=0)
        cerise = Dot(radius=0.16, color=ROUGE).next_to(gateau, UP, buff=0)
        gateau = VGroup(gateau, cerise).move_to(ORIGINE)
        self.sequence(3, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(gateau, shift=UP * 0.2)], 0.6),
            ((1, -0.4), [FadeOut(gateau), FadeIn(cartes[0], shift=UP * 0.2)], 0.5),
            ((2, 0.1), [FadeIn(cartes[1], shift=UP * 0.2)], 0.5),
            ((3, 0.2), [FadeIn(cartes[2], shift=UP * 0.2)], 0.5),
            ((4, 0.1), [Create(fl), FadeIn(mod)], 0.9),
        ])

    def s4(self):
        centre = boite("notebook", JAUNE, 2.6, 1.0, 30)
        noms = [("Données", "versionnées"), ("Validation", "des données"), ("Configuration", "externalisée"), ("Environnement", "reproductible"), ("Suivi", "des essais"), ("Choix", "du modèle"), ("Service", "API"), ("Surveillance", "en production"), ("Tests", "et CI/CD")]
        blocs = VGroup()
        for k, (a, b) in enumerate(noms):
            an = np.pi / 2 - 2 * np.pi * k / 9
            r = panneau(2.6, 0.98, VERT if k < 4 else BLEU if k < 7 else ORANGE)
            blocs.add(VGroup(r, VGroup(texte(a, 23, gras=True), texte(b, 18, GRIS)).arrange(DOWN, buff=0.1).move_to(r)).move_to([5.0 * np.cos(an), 2.45 * np.sin(an), 0]))
        VGroup(centre, blocs).shift(DOWN * 0.15)
        fin = texte("MLOps", 40, JAUNE, gras=True).next_to(centre, DOWN, buff=0.3)
        self.sequence(4, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(centre, scale=1.6)], 0.8),
            ((1, 0.9), [FadeIn(blocs[0], scale=0.8)], 0.4),
            ((1, 2.5), [FadeIn(blocs[1], scale=0.8)], 0.4),
            ((1, 3.6), [FadeIn(blocs[2], scale=0.8)], 0.4),
            ((1, 4.9), [FadeIn(blocs[3], scale=0.8)], 0.4),
            ((2, 0.0), [FadeIn(blocs[4], scale=0.8)], 0.4),
            ((2, 1.1), [FadeIn(blocs[5], scale=0.8)], 0.4),
            ((2, 2.2), [FadeIn(blocs[6], scale=0.8)], 0.4),
            ((3, 0.1), [FadeIn(blocs[7], scale=0.8)], 0.4),
            ((3, 1.2), [FadeIn(blocs[8], scale=0.8)], 0.4),
            ((4, 0.3), lambda: [*[b[0].animate.set_stroke(JAUNE) for b in blocs]], 0.7),
            ((4, 1.9), [FadeIn(fin)], 0.5),
        ])

    def s5(self):
        t = VGroup(texte("MLOps", 54, JAUNE, gras=True), texte("Machine Learning Operations", 30, GRIS)).arrange(DOWN, buff=0.2).move_to(UP * 2.4)
        L = VGroup()
        for a, b, c in (("reproductible", "on peut refaire le même modèle", BLEU), ("traçable", "on sait d'où il vient", VERT), ("vérifié", "les erreurs se voient tôt", ORANGE), ("déployable", "on s'en sert, et on le met à jour sans crainte", VIOLET)):
            L.add(VGroup(texte(a, 34, c, gras=True), texte(b, 28)))
        for k, g in enumerate(L):
            y = 0.65 - 0.95 * k
            g[0].move_to([-2.4, y, 0], aligned_edge=RIGHT)
            g[1].move_to([-2.0, y, 0], aligned_edge=LEFT)
        self.sequence(5, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(t)], 0.6),
            *[((k + 1, 0.0), [FadeIn(L[k], shift=RIGHT * 0.2)], 0.5) for k in range(4)],
        ])

    # ------------------------------------------------------------------ le modèle en service
    def s6(self):
        ag = VGroup(personne(VERT, 0.9), texte("agriculteur", 24)).arrange(DOWN, buff=0.25).move_to([-5.4, 0.9, 0])
        mod = boite("modèle en service", JAUNE, 3.6, 1.4, 28).move_to([4.6, 0.9, 0])
        p = D["parcelle"]

        def demande(temp, coul):
            r = panneau(4.0, 1.35, coul)
            return VGroup(r, VGroup(texte(f"azote {p['N']:.0f}, pH {str(p['ph']).replace('.', ',')}…", 22), texte(f"température {temp} °C", 26, coul, gras=True)).arrange(DOWN, buff=0.18).move_to(r)).move_to([-0.75, 2.1, 0])

        d1, d2 = demande("20,9", BLEU), demande("58", ROUGE)
        al = Arrow([-4.4, 1.15, 0], [2.6, 1.15, 0], color=GRIS, buff=0.1, stroke_width=4)
        re = Arrow([2.6, 0.45, 0], [-4.4, 0.45, 0], color=VERT, buff=0.1, stroke_width=4)
        riz = boite("riz", VERT, 1.8, 0.75, 28).move_to([-0.75, -0.2, 0])
        riz2 = riz.copy()
        jauge = Line([-5.5, -2.0, 0], [5.5, -2.0, 0], color=GRIS, stroke_width=3)

        def x(t):
            return -5.5 + 11 * t / 65

        connu = Rectangle(width=x(D["temp_max"]) - x(8.8), height=0.4, stroke_width=0, fill_color=BLEU, fill_opacity=0.8).move_to([(x(D["temp_max"]) + x(8.8)) / 2, -2.0, 0])
        l_c = texte("températures vues à l'entraînement", 22, BLEU).next_to(connu, UP, buff=0.15)
        p44 = texte("44 °C", 22).move_to([x(D["temp_max"]), -2.5, 0])
        p58 = VGroup(Dot([x(58), -2.0, 0], radius=0.16, color=ROUGE), texte("58 °C", 24, ROUGE).move_to([x(58), -2.5, 0]))
        morale = texte("Un modèle répond toujours, même quand il ne sait pas.", 32, JAUNE).move_to(DOWN * 3.3)
        self.sequence(6, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le modèle en service"), FadeIn(mod)], 0.6),
            ((1, 0.0), [FadeIn(ag)], 0.4),
            ((1, 0.7), [FadeIn(d1, shift=RIGHT * 0.3), Create(al)], 0.8),
            ((1, 2.7), [Create(re), FadeIn(riz)], 0.7),
            ((2, 1.2), [FadeOut(VGroup(riz, re)), FadeOut(d1), FadeIn(d2)], 0.6),
            ((3, 0.1), [Create(re.copy()), FadeIn(riz2)], 0.7),
            ((4, 0.0), [Create(jauge), FadeIn(VGroup(connu, l_c, p44))], 0.7),
            ((4, 1.6), [FadeIn(p58, scale=1.5)], 0.5),
            ((4, 3.6), [FadeIn(morale, shift=UP * 0.2)], 0.6),
        ])

    def s7(self):
        ech = Line([-4.6, 1.6, 0], [4.6, 1.6, 0], color=GRIS, stroke_width=3)

        def x(v):
            return -4.6 + 9.2 * v / 16

        bon = Rectangle(width=x(14) - x(0), height=0.45, stroke_width=0, fill_color=VERT, fill_opacity=0.8).move_to([(x(0) + x(14)) / 2, 1.6, 0])
        reps = VGroup(*[texte(str(v), 24).move_to([x(v), 1.05, 0]) for v in (0, 7, 14)])
        quinze = VGroup(Dot([x(15), 1.6, 0], radius=0.17, color=ROUGE), texte("pH 15", 28, ROUGE, gras=True).move_to([x(15), 2.2, 0]))
        impossible = texte("impossible", 26, ROUGE).move_to([5.7, 1.6, 0])
        porte = boite("validation", ORANGE, 2.6, 1.6, 28).move_to([0, -1.3, 0])
        mod = boite("modèle", JAUNE, 2.2, 1.0, 28).move_to([4.8, -1.3, 0])
        fl = Arrow(porte.get_right(), mod.get_left(), color=VERT, buff=0.15)
        envois = VGroup(*[boite(f"pH {v}", c, 1.7, 0.55, 22).move_to([-3.9, -0.5 - 0.8 * k, 0]) for k, (v, c) in enumerate((("6,5", BLEU), ("15", ROUGE), ("7,1", BLEU)))])
        non = croix(ROUGE, 0.35).move_to([-2.1, -1.3, 0])
        ok = VGroup(coche().move_to([-2.1, -0.5, 0]), coche().move_to([-2.1, -2.1, 0]))
        lim = VGroup(texte("impossible : rejeté", 28, VERT), texte("inhabituel : accepté…", 28, ORANGE)).arrange(RIGHT, buff=1.2).move_to(DOWN * 3.2)
        self.sequence(7, [
            ((0, 0.0), self.vider, 0.5),
            ((0, 2.9), [FadeIn(quinze, scale=1.3)], 0.5),
            ((1, 0.0), [Create(ech), FadeIn(bon), FadeIn(reps)], 0.7),
            ((1, 2.6), [FadeIn(impossible)], 0.4),
            ((2, 0.8), [FadeIn(porte), FadeIn(mod), Create(fl)], 0.7),
            ((2, 2.4), [FadeIn(envois[1], shift=RIGHT * 0.3)], 0.5),
            ((2, 3.2), [FadeIn(non, scale=1.4)], 0.4),
            ((3, 0.1), [FadeIn(VGroup(envois[0], envois[2])), FadeIn(ok)], 0.7),
            ((3, 2.0), [FadeIn(lim[0])], 0.4),
            ((4, 0.6), [FadeIn(lim[1])], 0.5),
        ])

    # ------------------------------------------------------------------ data drift
    def s8(self):
        c = self.carte = Carte().move_to([-1.6, -0.25, 0])
        leg = VGroup(*[VGroup(Dot(radius=0.12, color=k), texte(n, 26)).arrange(RIGHT, buff=0.2) for n, k in (("riz", VERT), ("maïs", JAUNE))]).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([4.1, 2.2, 0], aligned_edge=LEFT)
        l_f = VGroup(texte("la frontière", 26, BLEU), texte("du modèle", 26, BLEU)).arrange(DOWN, buff=0.12, aligned_edge=LEFT).move_to([4.1, c.ligne.get_y(), 0], aligned_edge=LEFT)
        haut = texte("réponse : riz", 30, VERT).move_to(c.pt(39, 250))
        bas = texte("réponse : maïs", 30, JAUNE).move_to(c.pt(39, 80))
        note = VGroup(texte("vraies parcelles,", 18, GRIS), texte("frontière simplifiée", 18, GRIS)).arrange(DOWN, buff=0.08, aligned_edge=LEFT).move_to([4.1, -2.9, 0], aligned_edge=LEFT)
        self.sequence(8, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le data drift"), FadeIn(c.cadre)], 0.6),
            ((0, 2.6), [FadeIn(c.lx, shift=RIGHT * 0.3)], 0.6),
            ((0, 5.0), [FadeIn(c.ly, shift=UP * 0.3)], 0.6),
            ((1, 1.9), [LaggedStart(*[FadeIn(d, scale=2) for d in c.riz], lag_ratio=0.05), FadeIn(leg[0])], 1.3),
            ((1, 4.2), [LaggedStart(*[FadeIn(d, scale=2) for d in c.mais], lag_ratio=0.05), FadeIn(leg[1])], 1.3),
            ((2, 1.0), [Create(c.ligne), FadeIn(l_f), FadeIn(note)], 1.0),
            ((3, 0.4), [FadeIn(haut)], 0.4),
            ((3, 3.0), [FadeIn(bas)], 0.4),
            ((4, 0.5), [FadeOut(VGroup(haut, bas))], 0.5),
        ])

    def s9(self):
        c = self.la_carte()
        pts = VGroup(c.riz, c.mais)
        fant = VGroup(*[Circle(0.085, color=GRIS, stroke_width=1.2, stroke_opacity=0.6).move_to(d) for g in pts for d in g])
        chaud = boite("+ 10 °C", ORANGE, 2.2, 0.8, 32).move_to([5.25, 0.9, 0])
        fl = VGroup(*[Arrow(c.pt(29, p), c.pt(34, p), color=ORANGE, buff=0, stroke_width=6) for p in (285, 60)])
        z = Rectangle(width=c.degres(7)[0], height=c.haut - 0.1, stroke_width=0, fill_color=ORANGE, fill_opacity=0.12).move_to(c.pt(33.5, 175))
        fr = entourer(c.ligne, BLEU, 0.12)
        self.sequence(9, [
            ((0, 2.2), [FadeIn(chaud, scale=1.2)], 0.5),
            ((1, 0.0), lambda: [FadeIn(fant), FadeIn(fl)], 0.4),
            ((1, 0.7), lambda: [g.animate(rate_func=rate_functions.smooth).shift(c.degres(10)) for g in pts], 2.2),
            ((2, 0.0), [FadeOut(fl), Create(fr)], 0.6),
            ((2, 2.4), [FadeOut(fr), FadeIn(z)], 0.6),
            ((3, 0.2), lambda: [FadeIn(self.etiquette("data drift", "les points bougent", ORANGE))], 0.6),
        ], pause=0.5)

    def etiquette(self, a, b, coul):
        r = panneau(3.0, 1.15, coul)
        return VGroup(r, VGroup(texte(a, 30, coul, gras=True), texte(b, 21)).arrange(DOWN, buff=0.14).move_to(r)).move_to([5.3, -1.9, 0])

    def s10(self):
        el = VGroup(personne(BLEU, 1.3), texte("l'élève", 26)).arrange(DOWN, buff=0.3).move_to([-4.6, 0, 0])
        livre = panneau(4.6, 4.6).move_to([1.0, 0, 0])
        ch = VGroup()
        for k in range(5):
            y = 1.7 - 0.85 * k
            vu = k < 4
            ch.add(VGroup(texte(f"chapitre {k + 1}", 28, CLAIR if vu else ORANGE).move_to([-0.8, y, 0], aligned_edge=LEFT), (coche() if vu else texte("?", 34, ORANGE, gras=True)).move_to([2.6, y, 0])))
        q = boite("question", ORANGE, 2.2, 0.8, 26).move_to([5.4, ch[4].get_y(), 0])
        fl = Arrow(q.get_left(), [3.35, ch[4].get_y(), 0], color=ORANGE, buff=0.05)
        g = texte("peut-être juste, sans garantie", 30, JAUNE).move_to(DOWN * 3.1)
        self.sequence(10, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(el), FadeIn(livre), FadeIn(ch[:4])], 0.6),
            ((0, 1.6), [FadeIn(ch[4]), FadeIn(q), Create(fl)], 0.6),
            ((1, 0.2), [FadeIn(g)], 0.5),
        ])

    def histogramme(self, valeurs, couleur, opacite):
        b, g = D["bornes"], VGroup()
        for a, v in zip(b, valeurs):
            if v > 0:
                g.add(Rectangle(width=0.47, height=v * 16, stroke_color=couleur, stroke_width=1.5, fill_color=couleur, fill_opacity=opacite).move_to([-5.9 + 0.5 * (a - b[0]) / 2 + 0.25, -2.0, 0], aligned_edge=DOWN))
        return g

    def s11(self):
        e, r = self.histogramme(D["entrainement"], BLEU, 0.6), self.histogramme(D["recues"], ORANGE, 0.6)
        axe = Line([-6.0, -2.0, 0], [5.8, -2.0, 0], color=GRIS, stroke_width=2)
        grad = VGroup(*[texte(str(t), 20, GRIS).move_to([-5.9 + 0.25 * (t - 8), -2.3, 0]) for t in (10, 20, 30, 40, 50)], texte("température (°C)", 20, GRIS).move_to([4.6, -2.7, 0]))
        le, lr = texte("vues à l'entraînement", 26, BLEU).move_to([-3.9, 2.3, 0]), texte("demandes reçues", 26, ORANGE).move_to([2.2, 2.3, 0])
        al = boite("alerte : data drift", ROUGE, 4.2, 0.9, 30).move_to([4.4, 1.2, 0])
        note = texte("aucune bonne réponse nécessaire : on le voit vite", 30, JAUNE).move_to(DOWN * 3.25)
        self.sequence(11, [
            ((0, 0.0), lambda: [*self.vider(), Create(axe), FadeIn(grad)], 0.7),
            ((0, 2.0), [FadeIn(le), FadeIn(lr)], 0.5),
            ((1, 0.0), [LaggedStart(*[GrowFromEdge(x, DOWN) for x in e], lag_ratio=0.06)], 1.3),
            ((1, 2.6), [LaggedStart(*[GrowFromEdge(x, DOWN) for x in r], lag_ratio=0.06)], 1.3),
            ((2, 1.9), [FadeIn(al, scale=1.2)], 0.5),
            ((3, 1.5), [FadeIn(note)], 0.6),
        ])

    def s12(self):
        a, b = texte("dérive", 48, ORANGE, gras=True).move_to([-3.0, 2.3, 0]), texte("erreur", 48, ROUGE, gras=True).move_to([3.0, 2.3, 0])
        eg = VGroup(Line([-0.4, 0.15, 0], [0.4, 0.15, 0], color=CLAIR, stroke_width=7), Line([-0.4, -0.15, 0], [0.4, -0.15, 0], color=CLAIR, stroke_width=7), Line([-0.25, -0.4, 0], [0.25, 0.4, 0], color=JAUNE, stroke_width=7)).move_to([0, 2.3, 0])
        pts = VGroup(*[Dot(radius=0.11, color=ORANGE if k == 99 else VERT) for k in range(100)]).arrange_in_grid(5, 20, buff=0.2).move_to(UP * 0.1)
        l = texte("avec 10 °C de plus : 99 recommandations sur 100 sont les mêmes", 26).next_to(pts, DOWN, buff=0.35)
        q = VGroup(texte("Justes ? Personne ne le sait.", 30, GRIS), texte("Ce qui est perdu, c'est la garantie.", 34, JAUNE)).arrange(DOWN, buff=0.25).move_to(DOWN * 2.7)
        self.sequence(12, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(a)], 0.5),
            ((0, 2.6), [FadeIn(b), Create(eg)], 0.6),
            ((1, 0.3), [LaggedStart(*[FadeIn(p) for p in pts], lag_ratio=0.02)], 1.6),
            ((1, 2.5), [FadeIn(l)], 0.5),
            ((2, 0.3), [FadeIn(q[0])], 0.5),
            ((2, 2.8), [FadeIn(q[1])], 0.5),
        ])

    # ------------------------------------------------------------------ concept drift
    def s13(self):
        c = self.carte = Carte().move_to([-1.6, -0.25, 0])
        eau = boite("irrigation", BLEU, 2.2, 0.7, 24).move_to([5.05, 2.5, 0])
        barre = croix(ROUGE, 0.25).next_to(eau, RIGHT, buff=0.15)
        memes = VGroup(*[texte(x, 24) for x in ("même sol", "même température", "même pluie")]).arrange(DOWN, buff=0.2).move_to([5.3, 1.0, 0])
        leg = VGroup(*[VGroup(Dot(radius=0.12, color=k), texte(n, 24)).arrange(RIGHT, buff=0.15) for n, k in (("riz", VERT), ("maïs", JAUNE))]).arrange(RIGHT, buff=0.5).move_to([5.3, -0.4, 0])
        bas = c.basculent()
        vraie = c.frontiere(ANCIENNE, VIOLET, True)
        dep = c.pt(0, NOUVELLE)[1] - c.pt(0, ANCIENNE)[1]
        bande = Rectangle(width=c.larg, height=dep, stroke_width=0, fill_color=ROUGE, fill_opacity=0.2).move_to((c.pt(28, ANCIENNE) + c.pt(28, NOUVELLE)) / 2)
        l_v = texte("vraie frontière", 22, VIOLET).move_to(c.pt(41.5, NOUVELLE + 14))
        l_a = texte("frontière du modèle", 22, BLEU).move_to(c.pt(40.5, ANCIENNE - 14))
        err = VGroup(texte("modèle : riz", 24, VERT), texte("bonne réponse : maïs", 24, JAUNE)).arrange(DOWN, buff=0.12).move_to(bande).shift(RIGHT * 2.6)
        self.sequence(13, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le concept drift"), FadeIn(c), FadeIn(leg)], 0.7),
            ((0, 2.6), [FadeIn(eau)], 0.4),
            ((0, 3.6), [Create(barre)], 0.4),
            ((1, 0.9), [LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in memes], lag_ratio=0.8)], 2.4),
            ((2, 2.0), lambda: [*[Create(Circle(0.14, color=ROUGE, stroke_width=3).move_to(d)) for d in bas]], 0.8),
            ((2, 4.4), lambda: [*[d.animate.set_color(JAUNE) for d in bas]], 0.8),
            ((3, 1.6), [FadeIn(vraie)], 0.3),
            ((3, 2.1), lambda: [vraie.animate.shift(UP * dep)], 1.6),
            ((4, -0.4), [FadeIn(l_v)], 0.3),
            ((4, 0.3), [FadeIn(l_a)], 0.5),
            ((4, 2.4), [FadeIn(bande), FadeIn(err)], 0.6),
            ((5, 0.2), lambda: [FadeIn(self.etiquette("concept drift", "la frontière bouge", VIOLET))], 0.6),
        ], pause=0.5)

    def s14(self):
        el = VGroup(personne(BLEU, 1.3), texte("l'élève", 26)).arrange(DOWN, buff=0.3).move_to([-5.0, 0, 0])
        copie, bar = panneau(3.8, 3.6).move_to([-1.2, 0.2, 0]), panneau(3.8, 3.6, VIOLET).move_to([3.6, 0.2, 0])
        tc, tb = texte("sa copie", 26, GRIS).next_to(copie, UP, buff=0.15), texte("le barème", 26, VIOLET).next_to(bar, UP, buff=0.15)
        rep = VGroup(*[texte(f"question {k + 1} : {r}", 27) for k, r in enumerate("ABC")]).arrange(DOWN, buff=0.6).move_to(copie)
        b1 = VGroup(*[texte(f"question {k + 1} : {r}", 27) for k, r in enumerate("ABC")]).arrange(DOWN, buff=0.6).move_to(bar)
        b2 = texte("question 2 : C", 27, ROUGE).move_to(b1[1])
        ok = VGroup(*[coche().move_to([1.2, r.get_y(), 0]) for r in rep])
        non = croix().move_to(ok[1])
        self.sequence(14, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(el)], 0.5),
            ((0, 1.2), [FadeIn(VGroup(copie, tc, rep))], 0.5),
            ((0, 2.4), [FadeIn(VGroup(bar, tb, b1)), FadeIn(ok)], 0.6),
            ((1, 0.9), [FadeOut(b1[1]), FadeIn(b2), Create(entourer(b2, ROUGE, 0.12))], 0.6),
            ((1, 4.3), [FadeOut(ok[1]), FadeIn(non, scale=1.5)], 0.5),
        ])

    def s15(self):
        mini = VGroup()
        for coul, n in ((BLEU, "entraînement"), (ORANGE, "demandes reçues")):
            h = VGroup(*[Rectangle(width=0.2, height=max(v * 7, 0.02), stroke_width=0, fill_color=coul, fill_opacity=0.8) for v in D["entrainement"][:18]]).arrange(RIGHT, buff=0.03, aligned_edge=DOWN)
            mini.add(VGroup(h, texte(n, 22, coul)).arrange(DOWN, buff=0.2))
        mini.arrange(RIGHT, buff=1.8).move_to(UP * 1.9)
        eg = texte("=", 54).move_to(mini).shift(UP * 0.1)
        rien = texte("rien à signaler", 26, GRIS).next_to(mini, DOWN, buff=0.15)
        xs = [-4.8, -2.88, 4.8]   # avril, mai, septembre : à l'échelle
        fr = Line([-5.6, -1.0, 0], [5.6, -1.0, 0], color=GRIS, stroke_width=4)
        et = VGroup()
        for x, m, t, c in zip(xs, ("avril", "mai", "septembre"), ("recommandation", "semis", "récolte"), (BLEU, JAUNE, VERT)):
            et.add(VGroup(Dot([x, -1.0, 0], radius=0.2, color=c), texte(m, 28, c, gras=True).move_to([x, -0.45, 0]), texte(t, 23).move_to([x, -1.5, 0])))
        acc = CurvedArrow([-4.8, -1.75, 0], [3.3, -1.75, 0], angle=0.3, color=JAUNE, stroke_width=4)
        cinq = texte("5 mois", 30, JAUNE, gras=True).move_to([-0.75, -2.65, 0])
        bilan = texte("culture adaptée ?", 23, VIOLET).move_to([4.8, -1.95, 0])
        vt = texte("vérité terrain : la bonne réponse, constatée sur place", 28, VIOLET).move_to([0, -3.35, 0])
        self.sequence(15, [
            ((0, 0.0), self.vider, 0.4),
            ((0, 1.5), [FadeIn(mini)], 0.6),
            ((0, 3.4), [FadeIn(eg), FadeIn(rien)], 0.5),
            ((1, 1.9), [Create(fr)], 0.8),
            ((2, 0.1), [FadeIn(et[0], scale=0.8)], 0.4),
            ((2, 2.4), [FadeIn(et[1], scale=0.8)], 0.4),
            ((2, 4.2), [FadeIn(et[2], scale=0.8)], 0.4),
            ((3, 0.8), [FadeIn(bilan, scale=1.2)], 0.5),
            ((3, 3.2), [Create(acc), FadeIn(cinq)], 0.8),
            ((4, 1.6), [FadeIn(vt)], 0.6),
        ])

    # ------------------------------------------------------------------ comparer
    def s16(self):
        g, d = Carte(4.9, 2.9, 0.05, 16).move_to([-3.4, 0.95, 0]), Carte(4.9, 2.9, 0.05, 16).move_to([3.6, 0.95, 0])
        tg, td = texte("data drift", 34, ORANGE, gras=True).next_to(g.cadre, UP, buff=0.15), texte("concept drift", 34, VIOLET, gras=True).next_to(d.cadre, UP, buff=0.15)
        pts = VGroup(g.riz, g.mais)
        vraie = d.frontiere(ANCIENNE, VIOLET, True)
        dep = d.pt(0, NOUVELLE)[1] - d.pt(0, ANCIENNE)[1]

        def lignes(x, L, c):
            return VGroup(*[texte(t, 26, c if k == 0 else CLAIR) for k, t in enumerate(L)]).arrange(DOWN, buff=0.25).move_to([x, -2.1, 0])

        lg = lignes(g.cadre.get_x(), ["les points bougent", "se voit vite", "dans les entrées"], ORANGE)
        ld = lignes(d.cadre.get_x(), ["la frontière bouge", "se voit tard", "avec la vérité terrain"], VIOLET)
        deux = texte("possibles en même temps", 28, JAUNE).move_to(DOWN * 3.5)
        self.sequence(16, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Les deux dérives"), FadeIn(g), FadeIn(d)], 0.7),
            ((1, 0.0), [FadeIn(tg)], 0.4),
            ((1, 0.8), lambda: [pts.animate.shift(g.degres(10)), FadeIn(lg[0])], 1.2),
            ((1, 2.4), [FadeIn(lg[1:])], 0.5),
            ((2, 0.0), [FadeIn(td), FadeIn(vraie)], 0.4),
            ((2, 0.9), lambda: [vraie.animate.shift(UP * dep), FadeIn(ld[0]), *[x.animate.set_color(JAUNE) for x in d.basculent()]], 1.2),
            ((2, 2.6), [FadeIn(ld[1:])], 0.5),
            ((3, 0.5), [FadeIn(deux)], 0.5),
        ], pause=0.6)

    def question(self, k, num, lignes, debut, intro=()):
        """Une question du quiz, puis un silence pour réfléchir, avec une barre qui se vide."""
        t = texte(f"Situation {num}", 34, JAUNE, gras=True).move_to(UP * 2.6)
        r = panneau(12.4, 1.9).move_to(UP * 1.05)
        q = VGroup(*[texte(x, 32) for x in lignes]).arrange(DOWN, buff=0.22).move_to(r)
        self.choix = VGroup(*[boite(n, c, 3.6, 0.95, 27) for n, c in (("data drift", ORANGE), ("concept drift", VIOLET), ("ni l'un ni l'autre", BLEU))]).arrange(RIGHT, buff=0.4).move_to(DOWN * 1.25)
        fond = Rectangle(width=8, height=0.16, stroke_width=0, fill_color=CADRE, fill_opacity=1).move_to(DOWN * 2.8)
        plein = Rectangle(width=8, height=0.16, stroke_width=0, fill_color=JAUNE, fill_opacity=1).move_to(fond)
        n = len(self.narration[k]["debuts"]) - 1
        fin = self.narration[k]["duree"] - self.narration[k]["debuts"][n]
        self.sequence(k, [
            *intro,
            ((n, debut), lambda: [*self.vider(), FadeIn(VGroup(t, r, q))], 0.6),
            ((n, debut + 1.6), [FadeIn(self.choix)], 0.5),
            ((n, fin - 0.3), [FadeIn(fond), FadeIn(plein)], 0.3),
            ((n, fin), lambda: [plein.animate(rate_func=rate_functions.linear).stretch_to_fit_width(0.01).align_to(fond, LEFT)], 4.0),
        ], pause=4.1)

    def reponse(self, k, bonne, explication):
        ex = texte(explication, 30, VERT).move_to(DOWN * 2.8)
        ch = self.choix
        autres = [c for j, c in enumerate(ch) if j != bonne]
        barre = [m for m in self.mobjects if isinstance(m, Rectangle) and not isinstance(m, RoundedRectangle) and abs(m.get_y() + 2.8) < 0.05]
        self.sequence(k, [
            ((0, 0.0), lambda: [*[c.animate.set_opacity(0.2) for c in autres], Create(entourer(ch[bonne], VERT, 0.12)), *[FadeOut(b) for b in barre]], 0.5),
            ((0, 1.2), [FadeIn(ex)], 0.5),
        ], pause=0.9)

    def s17(self):
        t = VGroup(texte("À vous de jouer !", 52, JAUNE, gras=True), texte("data drift, concept drift, ou ni l'un ni l'autre ?", 32)).arrange(DOWN, buff=0.5)
        self.question(17, 1, ["Des agriculteurs de montagne rejoignent la coopérative.", "Leurs parcelles sont plus froides."], 0.0,
                      intro=[((0, 0.0), lambda: [*self.vider(), *self.intituler("Quiz"), FadeIn(t[0])], 0.6), ((0, 3.2), [FadeIn(t[1])], 0.5)])

    def s18(self):
        self.reponse(18, 0, "les entrées changent")

    def s19(self):
        self.question(19, 2, ["Une nouvelle maladie frappe le maïs.", "Sur des parcelles identiques, il ne pousse plus."], 0.0)

    def s20(self):
        self.reponse(20, 1, "mêmes mesures, autre bonne réponse")

    def s21(self):
        self.question(21, 3, ["Un capteur envoie une humidité de 140 %."], 0.0)

    def s22(self):
        self.reponse(22, 2, "donnée invalide : la validation la rejette")

    # ------------------------------------------------------------------ réagir
    def s23(self):
        al = boite("dérive détectée", ROUGE, 3.8, 0.9, 28).move_to(UP * 2.4)
        dem = VGroup(boite("demandes reçues", GRIS, 3.8, 0.9, 27), texte("7 mesures, sans la bonne réponse", 22, GRIS)).arrange(DOWN, buff=0.2).move_to([-3.6, 0.6, 0])
        nouv = VGroup(boite("nouvelles données", VERT, 3.8, 0.9, 27), texte("7 mesures + culture réellement adaptée", 22, VERT)).arrange(DOWN, buff=0.2).move_to([3.6, 0.6, 0])
        non, oui = croix(ROUGE, 0.35).next_to(dem[0], LEFT, buff=0.25), coche(VERT, 0.35).next_to(nouv[0], LEFT, buff=0.25)
        ch = VGroup(*[boite(n, c, 3.6, 0.9, 26) for n, c in (("réentraîner", BLEU), ("comparer à l'ancien", ORANGE), ("garder le meilleur", JAUNE))]).arrange(RIGHT, buff=0.7).move_to(DOWN * 2.2)
        fl = VGroup(*[Arrow(ch[i].get_right(), ch[i + 1].get_left(), color=GRIS, buff=0.05) for i in range(2)])
        self.sequence(23, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Réagir"), FadeIn(al)], 0.6),
            ((1, 0.2), [FadeIn(dem)], 0.5),
            ((1, 2.0), [FadeIn(non, scale=1.4)], 0.4),
            ((2, 0.5), [FadeIn(nouv)], 0.5),
            ((2, 2.8), [FadeIn(oui, scale=1.4)], 0.4),
            ((3, 1.1), [FadeIn(ch[0])], 0.4),
            ((3, 2.1), [Create(fl[0]), FadeIn(ch[1])], 0.5),
            ((3, 4.0), [Create(fl[1]), FadeIn(ch[2])], 0.5),
        ])

    def s24(self):
        noms = [("Données", VERT), ("Validation", VERT), ("Entraînement", BLEU), ("Choix du modèle", BLEU), ("Mise en service", JAUNE), ("Surveillance", ORANGE)]
        R = (4.8, 2.45)
        ang = [np.pi / 2 - 2 * np.pi * k / 6 for k in range(6)]
        pos = [np.array([R[0] * np.cos(a), R[1] * np.sin(a) - 0.2, 0]) for a in ang]
        bl = VGroup(*[boite(n, c, 2.8, 0.95, 23).move_to(p) for (n, c), p in zip(noms, pos)])
        fl = VGroup()
        for k in range(6):
            a, b = pos[k], pos[(k + 1) % 6]
            u = b - a
            if abs(u[0]) < 0.1:
                fl.add(Arrow(a + np.sign(u[1]) * UP * 0.5, b - np.sign(u[1]) * UP * 0.5, color=GRIS, buff=0.08, stroke_width=5))
            else:
                fl.add(Arrow(a + u * 0.37, a + u * 0.63, color=GRIS, buff=0, stroke_width=5))
        centre = VGroup(texte("Un modèle", 34, JAUNE, gras=True), texte("n'est jamais terminé", 34, JAUNE, gras=True)).arrange(DOWN, buff=0.2).move_to(DOWN * 0.2)
        tour = VGroup(*[f.copy().set_color(JAUNE) for f in fl])
        self.sequence(24, [
            ((0, 0.0), self.vider, 0.4),
            ((0, 1.2), [FadeIn(bl[0])], 0.4),
            ((0, 2.1), [Create(fl[0]), FadeIn(bl[1])], 0.5),
            ((1, 0.0), [Create(fl[1]), FadeIn(bl[2])], 0.5),
            ((1, 1.2), [Create(fl[2]), FadeIn(bl[3])], 0.5),
            ((2, 0.0), [Create(fl[3]), FadeIn(bl[4])], 0.5),
            ((2, 1.2), [Create(fl[4]), FadeIn(bl[5])], 0.5),
            ((3, 0.2), [Create(fl[5])], 0.5),
            ((3, 0.9), [LaggedStart(*[FadeIn(f) for f in tour], lag_ratio=0.5)], 1.6),
            ((4, 0.1), [FadeIn(centre, scale=0.9)], 0.6),
        ], pause=0.6)

    def s25(self):
        ph = VGroup()
        for k, (t, L, c) in enumerate((("Un projet reproductible", ["environnement", "données", "code et tests"], VERT), ("Suivre, choisir, servir", ["suivi des essais", "choix du modèle", "service de prédiction"], BLEU), ("Vers la production", ["surveiller", "livrer", "automatiser"], ORANGE))):
            r = panneau(4.1, 4.0, c)
            ph.add(VGroup(r, VGroup(texte(f"Phase {k + 1}", 24, GRIS), texte(t, 24, c, gras=True), VGroup(*[texte(x, 24) for x in L]).arrange(DOWN, buff=0.25)).arrange(DOWN, buff=0.4).move_to(r)))
        ph.arrange(RIGHT, buff=0.3).move_to(UP * 0.4)
        nb = boite("notebook", JAUNE, 2.6, 0.9, 28).move_to([-3.2, -2.7, 0])
        sv = texte("Rendez-vous à l'étape 0", 36, JAUNE, gras=True).move_to([2.2, -2.7, 0])
        fl = Arrow(nb.get_right(), sv.get_left(), color=JAUNE, buff=0.2)
        self.sequence(25, [
            ((0, 0.0), lambda: self.intituler("Le plan du cours"), 0.5),   # la boucle reste à l'écran
            ((1, -0.4), self.vider, 0.4),
            *[((k + 1, 0.0), [FadeIn(ph[k], shift=UP * 0.2)], 0.6) for k in range(3)],
            ((4, 0.9), [FadeIn(nb)], 0.5),
            ((4, 2.4), [Create(fl), FadeIn(sv)], 0.6),
        ], pause=1.2)


ORIGINE = np.zeros(3)
