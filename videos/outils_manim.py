"""Les outils Manim des vidéos (commun à toutes les vidéos) : couleurs, textes, grilles, et la scène calée sur la narration.

Chaque séquence de narration (voix/NN.wav) est faite de fragments dont on connaît le début (voix/durees.json) :
chaque geste de l'animation est placé sur le fragment qui en parle, (n, décalage en secondes).
"""
import json
from pathlib import Path

import numpy as np
from manim import (
    BLACK, DOWN, UP, WHITE, AnimationGroup, FadeIn, FadeOut, Indicate, Scene, Square, Succession, Text, VGroup, config, rate_functions,
)

config.background_color = "#0d1b2a"
POLICE = "Segoe UI"
BLEU, ORANGE, JAUNE, GRIS, CLAIR, SOMBRE = "#4c8dff", "#ff8a3d", "#ffd35c", "#8c9bb0", "#f5f7fa", "#22344a"


def texte(t, taille=26, couleur=WHITE, gras=False):
    return Text(t, font=POLICE, font_size=taille, color=couleur, weight="BOLD" if gras else "NORMAL")


def grille(valeurs, cote, couleur_case, chiffres=True, taille=20):
    """Une grille de cases (une VGroup par case : le carré, puis son nombre si chiffres)."""
    n, m = valeurs.shape
    cases = VGroup()
    for i in range(n):
        for j in range(m):
            v = valeurs[i, j]
            c = Square(side_length=cote, stroke_color=GRIS, stroke_width=1.2)
            c.set_fill(couleur_case(v), opacity=1)
            c.move_to(np.array([(j - (m - 1) / 2) * cote, ((n - 1) / 2 - i) * cote, 0]))
            groupe = VGroup(c)
            if chiffres:
                groupe.add(texte(str(v).replace("-", "−"), taille, BLACK if couleur_case(v) in (CLAIR, JAUNE) else WHITE).move_to(c))
            cases.add(groupe)
    return cases


def indiquer(groupe, couleur, facteur):
    """Met en évidence chaque élément d'un groupe sur place (et non le groupe entier, qui s'écarterait de son centre)."""
    return AnimationGroup(*[Indicate(c, color=couleur, scale_factor=facteur) for c in groupe])


def parcours(fenetre, centres, cases=None, arc=False):
    """La fenêtre du filtre passe par une suite de centres ; à chaque arrêt, la case correspondante (cases[k]) peut apparaître.
    À jouer avec self.play(parcours(...), run_time=...) : la durée se répartit entre les arrêts."""
    etapes = []
    for k, c in enumerate(centres):
        gestes = [fenetre.animate(path_arc=-1.2 if arc else 0).move_to(c)]
        if cases is not None and k < len(cases):
            gestes.append(FadeIn(cases[k]))
        etapes.append(AnimationGroup(*gestes, rate_func=rate_functions.smooth))
    return Succession(*etapes)


class SceneNarree(Scene):
    """Une scène calée sur la narration du dossier de la vidéo (la sous-classe définit DOSSIER)."""
    DOSSIER: Path

    def setup(self):
        self.narration = json.loads((self.DOSSIER / "voix" / "durees.json").read_text(encoding="utf-8"))["sequences"]
        self.temps = []   # début de chaque séquence de narration dans la vidéo (pour les sous-titres)
        self.sous_titre = None

    def commencer(self, k):
        """Lance la voix de la séquence k ; renvoie son début et sa durée."""
        debut = self.renderer.time
        self.temps.append(round(debut, 3))
        self.add_sound(str(self.DOSSIER / "voix" / f"{k:02d}.wav"))
        return debut, self.narration[k]["duree"]

    def attendre_jusqu_a(self, instant):
        attente = instant - self.renderer.time
        if attente > 0.02:
            self.wait(attente)

    def sequence(self, k, etapes, pause=0.2):
        """Joue la narration k et, au début de chaque fragment (n, décalage), les animations prévues : [((n, d), animations, durée)].
        Un nombre seul est une fraction de la durée de la séquence. Les animations peuvent être une fonction (appelée au moment voulu)."""
        debut, duree = self.commencer(k)
        debuts = self.narration[k]["debuts"]
        for quand, animations, run_time in etapes:
            moment = debuts[quand[0]] + quand[1] if isinstance(quand, tuple) else quand * duree
            self.attendre_jusqu_a(debut + moment)
            animations = animations() if callable(animations) else animations
            if animations:
                self.play(*animations, run_time=run_time)
        self.attendre_jusqu_a(debut + duree + pause)

    def legende(self, t):
        nouveau = texte(t, 30).to_edge(DOWN, buff=0.4)
        ancien, self.sous_titre = self.sous_titre, nouveau
        if ancien is None:
            return FadeIn(nouveau, shift=UP * 0.15)
        return AnimationGroup(FadeOut(ancien), FadeIn(nouveau))   # fondu enchaîné : jamais de lettres déformées

    def ecrire_temps(self):
        (self.DOSSIER / "temps.json").write_text(json.dumps({"sequences": self.temps, "fin": round(self.renderer.time, 3)}), encoding="utf-8")
