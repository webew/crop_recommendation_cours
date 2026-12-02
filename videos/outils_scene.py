"""La scène commune aux vidéos du cours : une méthode s0, s1… par séquence de narration, un titre courant, des gestes partagés."""
import os

from manim import UP, FadeIn, FadeOut, Group, RoundedRectangle, VGroup

from outils_ecran import FOND
from outils_manim import BLEU, CLAIR, GRIS, SceneNarree, texte


def boite(contenu, couleur=BLEU, largeur=None, hauteur=0.8, taille=24, fond=FOND):
    t = texte(contenu, taille, couleur if couleur != GRIS else CLAIR)
    r = RoundedRectangle(width=largeur or t.width + 0.6, height=hauteur, corner_radius=0.12, stroke_color=couleur, stroke_width=2.5, fill_color=fond, fill_opacity=1)
    return VGroup(r, t.move_to(r))


class SceneCours(SceneNarree):
    PREFIXE = ""   # « Étape 0 », placé devant chaque titre

    def construct(self):
        """Toutes les séquences, ou seulement SEQUENCES=a-b (brouillon : temps.json n'est alors pas écrit)."""
        self.titre = None
        demande = os.environ.get("SEQUENCES")
        a, b = map(int, demande.split("-")) if demande else (0, len(self.narration) - 1)
        for k in range(a, b + 1):
            getattr(self, f"s{k}")()
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
        if not demande:
            self.ecrire_temps()

    def vider(self, *garder):
        """Efface l'écran, sauf le titre et ce qu'on garde."""
        gardes = {id(m) for g in (self.titre, *garder) if g is not None for m in g.get_family()}
        restes = [m for m in self.mobjects if id(m) not in gardes and not any(id(x) in gardes for x in m.get_family())]
        return [FadeOut(Group(*restes))] if restes else []

    def intituler(self, t):
        ancien, self.titre = self.titre, texte(f"{self.PREFIXE} · {t}", 26, GRIS).to_edge(UP, buff=0.25)
        return ([FadeOut(ancien)] if ancien else []) + [FadeIn(self.titre)]
