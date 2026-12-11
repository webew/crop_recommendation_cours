"""Les écrans redessinés des vidéos (commun à toutes les vidéos) : terminal, explorateur de fichiers, navigateur, loupe."""
import re
import sys

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UL, UP, Arc, Circle, ImageMobject, Polygon, Rectangle, RoundedRectangle, ShowIncreasingSubsets,
    ShowPassingFlash, SurroundingRectangle, Text, VGroup, rate_functions,
)
from PIL import Image

from outils_manim import CLAIR, GRIS, JAUNE, texte

MONO = "Menlo" if sys.platform == "darwin" else "Consolas"   # la police à chasse fixe du système (absente, elle serait remplacée)
FOND, BARRE, VERT = "#111f30", "#22344a", "#3ecf8e"


class Bloc(VGroup):
    """Du texte à chasse fixe : un seul objet Text (alignement exact), dont on retrouve chaque ligne et chaque passage."""

    def __init__(self, lignes, largeur_car=0.146, couleur=CLAIR):
        super().__init__()
        self.lignes = list(lignes)
        etalon = Text("M" * 41, font=MONO, font_size=24, disable_ligatures=True)
        pas = (etalon[40].get_x() - etalon[0].get_x()) / 40
        self.texte = Text("\n".join(self.lignes), font=MONO, font_size=24, color=couleur, disable_ligatures=True, line_spacing=0.75)
        self.texte.scale(largeur_car / pas)
        # selon la version de Manim, les blancs comptent ou non comme des glyphes : on ne garde que les caractères visibles
        brut, attendu = "\n".join(self.lignes), sum(len("".join(li.split())) for li in self.lignes)
        glyphes = list(self.texte)
        if len(glyphes) == len(brut):
            glyphes = [g for g, car in zip(glyphes, brut) if not car.isspace()]
        assert len(glyphes) == attendu, f"{len(glyphes)} glyphes, {attendu} caractères"
        self.texte = VGroup(*glyphes)
        self.add(self.texte)

    def ligne(self, i, j=None):
        """Les glyphes des lignes i à j (exclue)."""
        compte = [len("".join(li.split())) for li in self.lignes]
        j = i + 1 if j is None else j
        return self.texte[sum(compte[:i]):sum(compte[:j])]

    def passage(self, i, motif):
        """Les glyphes d'un passage de la ligne i."""
        debut = self.lignes[i].index(motif)
        a = len("".join(self.lignes[i][:debut].split()))
        return self.ligne(i)[a:a + len("".join(motif.split()))]

    def colorer(self, motif, couleur):
        """Colore chaque passage qui correspond à une expression régulière (le groupe 1 s'il existe)."""
        for i, li in enumerate(self.lignes):
            for m in re.finditer(motif, li):
                a, b = m.span(1) if m.re.groups else m.span()
                d = len("".join(li[:a].split()))
                self.ligne(i)[d:d + len("".join(li[a:b].split()))].set_color(couleur)
        return self

    def viser(self, *plages):
        """Animations : met en valeur les lignes [a, b) des plages données, estompe les autres. Sans plage : tout revient."""
        gestes = []
        for i, li in enumerate(self.lignes):
            if li.strip():
                clair = not plages or any(a <= i < b for a, b in plages)
                gestes.append(self.ligne(i).animate.set_opacity(1 if clair else 0.22))
        return gestes


def python(bloc):
    bloc.colorer(r"\b(from|import|def|return|with|as|for|in)\b", "#c792ea").colorer(r"\b(load_yaml|load_config|open|Path|safe_load|resolve|start_run|set_tag|log_params|log_metrics)\b", "#82aaff")
    return bloc.colorer(r'"[^"]*"', "#c3e88d").colorer(r'""".*"""', GRIS)


def yaml(bloc):
    return bloc.colorer(r"^\s*([\w]+:)", "#82aaff").colorer(r"^\s*\w+: (.+)$", "#c3e88d")


def cadenas(taille=0.5, couleur=JAUNE):
    corps = RoundedRectangle(width=taille, height=taille * 0.75, corner_radius=taille * 0.1, stroke_width=0, fill_color=couleur, fill_opacity=1)
    anse = Arc(radius=taille * 0.3, start_angle=0, angle=np.pi, color=couleur, stroke_width=taille * 12).next_to(corps, UP, buff=-0.02)
    trou = Circle(taille * 0.09, stroke_width=0, fill_color=FOND, fill_opacity=1).move_to(corps)
    return VGroup(corps, anse, trou)


def curseur(point):
    """Un pointeur de souris dont la pointe est sur le point donné."""
    forme = np.array([(0, 0), (0, -1), (0.24, -0.78), (0.4, -1.13), (0.55, -1.06), (0.4, -0.72), (0.7, -0.7)]) * 0.36
    return Polygon(*[(x, y, 0) for x, y in forme], color="#000000", stroke_width=2, fill_color="#ffffff", fill_opacity=1).shift(point)


def clic(point):
    return ShowPassingFlash(Circle(0.22, color=JAUNE, stroke_width=5).move_to(point), time_width=1)


def zone(capture, z):
    """Le centre d'une zone (fractions) d'une capture affichée."""
    x0, y0, x1, y1 = z
    return capture.get_corner(UL) + RIGHT * (x0 + x1) / 2 * capture.width + DOWN * (y0 + y1) / 2 * capture.height


def fenetre(largeur, hauteur, titre, fond=FOND):
    cadre = RoundedRectangle(width=largeur, height=hauteur, corner_radius=0.14, stroke_color=GRIS, stroke_width=1.2, fill_color=fond, fill_opacity=1)
    barre = Rectangle(width=largeur - 0.03, height=0.42, stroke_width=0, fill_color=BARRE, fill_opacity=1).align_to(cadre, UP).shift(DOWN * 0.02)
    ronds = VGroup(*[Circle(0.065, stroke_width=0, fill_color=c, fill_opacity=1) for c in ("#ff5f57", "#febc2e", "#28c840")]).arrange(RIGHT, buff=0.1)
    ronds.move_to(barre).align_to(cadre, LEFT).shift(RIGHT * 0.22)
    nom = texte(titre, 18, GRIS).move_to(barre)
    return VGroup(cadre, barre, ronds, nom)


def poser(bloc, cadre):
    """Place un bloc de texte en haut à gauche d'une fenêtre."""
    return bloc.move_to(cadre[0].get_corner(UL) + RIGHT * 0.3 + DOWN * 0.62, aligned_edge=UL)


def taper(glyphes):
    """La saisie au clavier, caractère par caractère (run_time donne la vitesse)."""
    return ShowIncreasingSubsets(VGroup(*glyphes), rate_func=rate_functions.linear)


def entourer(objet, couleur=JAUNE, marge=0.07):
    return SurroundingRectangle(objet, color=couleur, buff=marge, corner_radius=0.06, stroke_width=3)


def image(chemin, largeur, zone=None):
    """Une capture (ou une zone x0, y0, x1, y1 de la capture, en fractions de sa taille)."""
    im = Image.open(chemin).convert("RGB")
    if zone:
        x0, y0, x1, y1 = zone
        im = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
    m = ImageMobject(np.array(im))
    m.width = largeur
    return m


def cadre_sur(capture, z, couleur="#ff8a3d", marge=0.06):
    """Un cadre posé autour d'une zone (fractions) d'une capture affichée."""
    r = RoundedRectangle(width=(z[2] - z[0]) * capture.width + 2 * marge, height=(z[3] - z[1]) * capture.height + 2 * marge,
                         corner_radius=0.06, color=couleur, stroke_width=4)
    return r.move_to(zone(capture, z))
