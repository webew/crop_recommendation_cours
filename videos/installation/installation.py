"""Installation et étapes : installer Git, uv et VS Code, cloner le dépôt, puis passer d'une étape à l'autre avec Git.
Les sorties des commandes et les listes de fichiers sont réelles (captures.py) ; l'explorateur et VS Code sont redessinés.

    uv run --no-project --with manim manim -r 1920,1080 --frame_rate 30 --disable_caching -o installation.mp4 installation.py Installation
"""
import json
import sys
from pathlib import Path

from manim import (
    DOWN, LEFT, RIGHT, UP, Arrow, Create, Dot, FadeIn, FadeOut, LaggedStart, Line, Rectangle, RoundedRectangle, VGroup,
)

ICI = Path(__file__).parent
sys.path.insert(0, str(ICI.parent))
from outils_ecran import BARRE, FOND, VERT, Bloc, entourer, fenetre, poser, taper, yaml  # noqa: E402
from outils_manim import BLEU, CLAIR, GRIS, JAUNE, ORANGE, texte  # noqa: E402
from outils_scene import SceneCours, boite  # noqa: E402

ROUGE, VIOLET = "#ff5c6c", "#c792ea"
T = json.loads((ICI / "terminal.json").read_text(encoding="utf-8"))
DEPOT = "https://github.com/webew/crop_recommendation_cours"
APPORTS = ["config/schema.yaml", "validation.py"]   # les deux fichiers créés par l'étape 1

# ce que dit la narration, vérifié
assert T["tags"].split("\n") == [f"etape-{k}" for k in range(14)]
assert T["refus"]["etape"] == 1 and T["notes_restent"] and T["modification_perdue"]
assert all(a in T["diff_01"] for a in APPORTS)
assert [li for li in T["diff_config"].splitlines() if li[0] in "+-" and li[:3] not in ("+++", "---")] == ["+    schema: config/schema.yaml"]
assert "docs" not in T["fichiers_0"] and "docs" in T["fichiers_main"]


def carte(larg, haut, couleur):
    return RoundedRectangle(width=larg, height=haut, corner_radius=0.15, stroke_color=couleur, stroke_width=2.5, fill_color=FOND, fill_opacity=1)


class Installation(SceneCours):
    DOSSIER = ICI
    PREFIXE = "Installation"

    # ------------------------------------------------------------------ installer
    def s0(self):
        grand = VGroup(texte("Installation", 64, JAUNE, gras=True), texte("et passage d'une étape à l'autre", 40)).arrange(DOWN, buff=0.35)
        rail = Line([-5.5, -2.2, 0], [5.5, -2.2, 0], color=GRIS, stroke_width=3)
        pts = VGroup(*[Dot([-5.5 + 11 * k / 13, -2.2, 0], radius=0.15, color=BLEU) for k in range(14)])
        nums = VGroup(*[texte(str(k), 22, GRIS).next_to(p, DOWN, buff=0.15) for k, p in enumerate(pts)])
        actif = Dot(pts[0].get_center(), radius=0.24, color=JAUNE)
        self.sequence(0, [
            ((0, 0.0), [FadeIn(grand, shift=UP * 0.2)], 0.8),
            ((1, 0.0), lambda: [Create(rail), FadeIn(pts), FadeIn(nums), FadeIn(actif)], 0.7),
            ((1, 1.2), lambda: [actif.animate.move_to(pts[1])], 0.6),
            ((1, 2.0), lambda: [actif.animate.move_to(pts[2])], 0.6),
            ((1, 2.8), lambda: [actif.animate.move_to(pts[3])], 0.6),
        ])

    def s1(self):
        L = VGroup()
        for n, a, b, c in (("Git", "l'historique", "du projet", ORANGE), ("uv", "Python et", "les bibliothèques", VIOLET), ("VS Code", "le code et", "le notebook", BLEU)):
            r = carte(3.7, 2.9, c)
            L.add(VGroup(r, VGroup(texte(n, 46, c, gras=True), VGroup(texte(a, 27), texte(b, 27)).arrange(DOWN, buff=0.15)).arrange(DOWN, buff=0.45).move_to(r)))
        L.arrange(RIGHT, buff=0.5).move_to(UP * 0.9)
        d = VGroup(boite("Docker", GRIS, 2.4, 0.8, 28), texte("plus tard, à l'étape 7", 28, GRIS)).arrange(RIGHT, buff=0.4).move_to(DOWN * 2.3)
        self.sequence(1, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Les outils")], 0.5),
            *[((k + 1, 0.0), [FadeIn(L[k], shift=UP * 0.2)], 0.5) for k in range(3)],
            ((4, 0.0), [FadeIn(d)], 0.6),
        ])

    def s2(self):
        w = fenetre(12.4, 2.6, "Windows : PowerShell").move_to(UP * 1.75)
        bw = poser(Bloc(["PS> winget install --id Git.Git -e", "PS> winget install --id astral-sh.uv -e", "PS> winget install --id Microsoft.VisualStudioCode -e"], 0.2), w).set_color(JAUNE)
        m = fenetre(12.4, 2.6, "Mac : Terminal").move_to(DOWN * 1.15)
        bm = poser(Bloc(["% xcode-select --install", "% curl -LsSf https://astral.sh/uv/install.sh | sh"], 0.2), m).set_color(JAUNE)
        nom_git = texte("Git", 26, ORANGE, gras=True).move_to([5.3, bm.ligne(0).get_y(), 0])
        nom_uv = texte("uv", 26, VIOLET, gras=True).move_to([5.3, bm.ligne(1).get_y(), 0])
        vs = texte("VS Code : code.visualstudio.com", 24, BLEU).move_to(m[0]).align_to(bm, LEFT).shift(DOWN * 0.85)
        pause = VGroup(Rectangle(width=0.13, height=0.42, stroke_width=0, fill_color=CLAIR, fill_opacity=1), Rectangle(width=0.13, height=0.42, stroke_width=0, fill_color=CLAIR, fill_opacity=1)).arrange(RIGHT, buff=0.12)
        pause = VGroup(pause, texte("pause pour recopier", 26)).arrange(RIGHT, buff=0.3).move_to(DOWN * 3.2)
        self.sequence(2, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Installer les outils"), FadeIn(w)], 0.6),
            ((0, 1.6), [LaggedStart(*[FadeIn(bw.ligne(i)) for i in range(3)], lag_ratio=0.6)], 1.2),
            ((0, 4.2), [FadeIn(pause)], 0.5),
            ((1, 0.0), [FadeIn(m)], 0.5),
            ((1, 0.9), [FadeIn(bm.ligne(0)), FadeIn(nom_git)], 0.5),
            ((1, 2.8), [FadeIn(bm.ligne(1)), FadeIn(nom_uv)], 0.5),
            ((1, 4.6), [FadeIn(vs)], 0.5),
        ], pause=1.5)

    def s3(self):
        vieux = fenetre(5.0, 2.6, "Terminal").move_to([-3.4, 1.6, 0])
        e = poser(Bloc(["% uv --version", "command not found: uv"], 0.17), vieux)
        e.ligne(0).set_color(JAUNE)
        e.ligne(1).set_color(ROUGE)
        t = fenetre(11.0, 3.2, "Nouveau terminal").move_to(UP * 0.5)
        b = poser(Bloc(["% git --version", " ".join(T["git_version"].split()[:3]), "% uv --version", " ".join(T["uv_version"].split()[:2])], 0.22), t)
        VGroup(b.ligne(0), b.ligne(2)).set_color(JAUNE)
        ok = texte("un numéro s'affiche : c'est prêt", 30, VERT).move_to(DOWN * 2.0)
        self.sequence(3, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(VGroup(vieux, e).move_to(UP * 0.6))], 0.6),
            ((0, 2.2), lambda: [VGroup(vieux, e).animate.set_opacity(0).scale(0.8)], 0.5),
            ((0, 3.0), [FadeIn(t, scale=0.9)], 0.5),
            ((1, 0.5), [taper(b.ligne(0))], 0.8),
            ((1, 1.4), [FadeIn(b.ligne(1))], 0.2),
            ((1, 2.0), [taper(b.ligne(2))], 0.8),
            ((1, 2.9), [FadeIn(b.ligne(3))], 0.2),
            ((2, 0.2), [Create(entourer(b.passage(1, b.lignes[1].split()[-1]), VERT)), Create(entourer(b.passage(3, b.lignes[3].split()[-1]), VERT)), FadeIn(ok)], 0.6),
        ])

    # ------------------------------------------------------------------ le projet
    def s4(self):
        t = fenetre(12.6, 4.3, "Terminal").move_to(UP * 0.95)
        b = poser(Bloc([f"% git clone {DEPOT}.git", *T["clone"].splitlines()], 0.152), t)
        b.ligne(0).set_color(JAUNE)
        b.ligne(1, len(b.lignes)).set_color(GRIS)
        g = boite("GitHub", GRIS, 2.8, 0.9, 28).move_to([-4.2, -2.4, 0])
        d = boite("crop_recommendation_cours", BLEU, 5.2, 0.9, 26).move_to([3.4, -2.4, 0])
        f = Arrow(g.get_right(), d.get_left(), color=VERT, buff=0.15)
        self.sequence(4, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Récupérer le projet"), FadeIn(t)], 0.5),
            ((0, 1.6), [taper(b.ligne(0))], 1.8),
            ((0, 3.6), [FadeIn(b.ligne(1, len(b.lignes))), FadeIn(g)], 0.5),
            ((1, 0.0), [Create(f), FadeIn(d, shift=RIGHT * 0.3)], 0.8),
        ])

    def vscode(self):
        v = fenetre(12.6, 6.7, "crop_recommendation_cours").move_to(DOWN * 0.3)
        g, h = v[0].get_corner(UP + LEFT), v[0].get_corner(DOWN + RIGHT)
        sep = VGroup(Line([g[0] + 3.7, g[1] - 0.44, 0], [g[0] + 3.7, h[1], 0], color=BARRE, stroke_width=3))
        noms = [x for x in T["fichiers_main"] if not x.startswith(".")]
        noms.sort(key=lambda x: ("." in x or x.startswith("Docker"), x.lower()))
        arbre = Bloc([("  " if "." in x or x.startswith("Docker") else "> ") + x for x in noms], 0.135).move_to([g[0] + 0.25, g[1] - 0.75, 0], aligned_edge=UP + LEFT)
        return v, sep, arbre

    def s5(self):
        v, sep, arbre = self.vscode()
        x0 = sep.get_x()
        menu = texte("Fichier › Ouvrir le dossier…", 28, JAUNE).move_to([x0 + 4.4, 2.1, 0])
        ext = VGroup()
        for n, c in (("Python", BLEU), ("Jupyter", ORANGE), ("Ruff", VIOLET)):
            r = carte(2.5, 1.0, c)
            ext.add(VGroup(r, texte(n, 27, c, gras=True).move_to(r)))
        ext.arrange(RIGHT, buff=0.25).move_to([x0 + 4.4, 0.75, 0])
        t_ext = texte("Extensions", 22, GRIS).next_to(ext, UP, buff=0.15).align_to(ext, LEFT)
        bas = v[0].get_corner(DOWN + RIGHT)
        haut_t = -1.1
        panneau = Rectangle(width=bas[0] - x0 - 0.05, height=haut_t - bas[1] - 0.1, stroke_width=0, fill_color="#0a1522", fill_opacity=1).move_to([(bas[0] + x0) / 2, (haut_t + bas[1]) / 2 + 0.02, 0])
        tt = texte("Terminal › Nouveau terminal", 22, JAUNE).next_to(panneau, UP, buff=0.12).align_to(panneau, LEFT).shift(RIGHT * 0.2)
        inv = Bloc(["crop_recommendation_cours %"], 0.2, VERT).move_to(panneau).align_to(panneau, LEFT).shift(RIGHT * 0.3 + UP * 0.5)
        self.sequence(5, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Ouvrir le projet dans VS Code"), FadeIn(v[0]), FadeIn(v[1]), FadeIn(v[2]), FadeIn(sep)], 0.6),
            ((0, 1.6), [FadeIn(menu)], 0.4),
            ((0, 2.4), [FadeIn(arbre), FadeIn(v[3])], 0.5),
            ((1, 0.0), [FadeIn(t_ext)], 0.4),
            ((1, 1.3), [LaggedStart(*[FadeIn(e, shift=UP * 0.2) for e in ext], lag_ratio=0.6)], 1.6),
            ((2, 0.2), [FadeIn(panneau), FadeIn(tt)], 0.5),
            ((2, 2.6), [FadeIn(inv)], 0.4),
            ((2, 3.4), [Create(entourer(inv, VERT))], 0.5),
        ])

    def s6(self):
        git, uv = T["hors_projet"]
        t = fenetre(12.4, 4.0, "Terminal, dans un autre dossier").move_to(UP * 0.5)
        b = poser(Bloc(["Documents % git checkout -f etape-0", git, "", "Documents % uv sync", uv.split(" in current")[0], "  in current" + uv.split(" in current")[1]], 0.172), t)
        VGroup(b.ligne(0), b.ligne(3)).set_color(JAUNE)
        VGroup(b.ligne(1), b.ligne(4, 6)).set_color(ROUGE)
        r = texte("Revenir dans le dossier du projet, et relancer la commande", 30, VERT).move_to(DOWN * 2.7)
        self.sequence(6, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(t)], 0.5),
            ((0, 1.4), [FadeIn(b.ligne(0)), FadeIn(b.ligne(1))], 0.4),
            ((0, 2.6), [FadeIn(b.ligne(3)), FadeIn(b.ligne(4, 6))], 0.4),
            ((1, 2.2), [FadeIn(r)], 0.6),
        ])

    # ------------------------------------------------------------------ les étapes
    def photo(self, k, couleur=GRIS, larg=1.45):
        r = RoundedRectangle(width=larg, height=larg * 1.05, corner_radius=0.08, stroke_color=couleur, stroke_width=2.5, fill_color=FOND, fill_opacity=1)
        n = 2 + min(k, 13) // 3
        li = VGroup(*[Line([0, 0, 0], [larg * 0.55, 0, 0], color=couleur, stroke_width=3) for _ in range(n)]).arrange(DOWN, buff=0.14).move_to(r)
        return VGroup(r, li)

    def s7(self):
        ph = VGroup(*[self.photo(k) for k in range(14)]).arrange_in_grid(2, 7, buff=(0.32, 1.1)).move_to(DOWN * 0.1)
        et = VGroup(*[VGroup(r := RoundedRectangle(width=1.45, height=0.42, corner_radius=0.08, stroke_width=0, fill_color=JAUNE, fill_opacity=1), texte(f"etape-{k}", 20, "#0d1b2a", gras=True).move_to(r)).next_to(p, DOWN, buff=0.1) for k, p in enumerate(ph)])
        c = VGroup(texte("une photo du projet = un commit", 30, BLEU), texte("son étiquette = un tag", 30, JAUNE)).arrange(RIGHT, buff=1.0).move_to(DOWN * 3.3)
        self.sequence(7, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Les étapes du cours")], 0.5),
            ((0, 0.8), [LaggedStart(*[FadeIn(p, shift=UP * 0.2) for p in ph], lag_ratio=0.2)], 2.6),
            ((1, 1.2), lambda: [*[p[0].animate.set_stroke(BLEU) for p in ph]], 0.6),
            ((1, 3.6), [FadeIn(c[0])], 0.5),
            ((2, 0.6), [LaggedStart(*[FadeIn(e, shift=UP * 0.1) for e in et], lag_ratio=0.1)], 1.6),
            ((2, 2.6), [FadeIn(c[1])], 0.5),
        ])

    def s8(self):
        e0, e1 = self.photo(0, BLEU, 1.7).move_to([-5.2, 1.2, 0]), self.photo(1, BLEU, 1.7).move_to([-5.2, -1.7, 0])
        n0, n1 = (texte(f"etape-{k}", 24, JAUNE).next_to(p, DOWN, buff=0.12) for k, p in enumerate((e0, e1)))
        ex = fenetre(7.6, 5.9, "le dossier du projet").move_to([2.6, -0.15, 0])
        lignes = ["> config", "    config.yaml", "    schema.yaml", "> data", "> notebooks", "> src", "    config.py", "    validation.py", "  README.md", "  pyproject.toml", "  uv.lock"]
        b = poser(Bloc(lignes, 0.19), ex)
        neufs = VGroup(b.ligne(2), b.ligne(7)).set_color(VERT)
        base = VGroup(*[b.ligne(i) for i in range(len(lignes)) if i not in (2, 7)])
        a0 = Arrow(e0.get_right(), [ex[0].get_left()[0], 1.2, 0], color=JAUNE, buff=0.12)
        a1 = Arrow(e1.get_right(), [ex[0].get_left()[0], -1.7, 0], color=JAUNE, buff=0.12)
        self.sequence(8, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(ex), FadeIn(VGroup(e0, n0, e1, n1))], 0.6),
            ((1, 0.0), [Create(a0), FadeIn(base)], 0.7),
            ((2, 0.0), [FadeOut(a0), Create(a1)], 0.6),
            ((2, 1.4), [FadeIn(neufs, shift=RIGHT * 0.3)], 0.5),
            ((2, 2.1), [Create(entourer(neufs[0], VERT)), Create(entourer(neufs[1], VERT))], 0.5),
        ])

    def s9(self):
        t = fenetre(11.6, 4.6, "À chaque étape").move_to(UP * 0.35)
        b = poser(Bloc(["% git checkout -f etape-2", "", "% uv sync", "", "% uv run dvc pull"], 0.26), t).set_color(JAUNE)
        notes = VGroup(*[texte(x, 26, c) for x, c in (("les fichiers", BLEU), ("les bibliothèques", VIOLET), ("les données, à partir de l'étape 2", VERT))])
        for n, i in zip(notes, (0, 2, 4)):
            n.move_to([t[0].get_right()[0] - 0.4, b.ligne(i).get_y(), 0], aligned_edge=RIGHT)
        notes[2].next_to(b.ligne(4), DOWN, buff=0.25).align_to(b.ligne(4), LEFT).shift(RIGHT * 0.5)
        self.sequence(9, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("À chaque étape"), FadeIn(t)], 0.5),
            ((0, 2.0), [taper(b.ligne(0))], 1.4),
            ((0, 3.8), [FadeIn(notes[0])], 0.4),
            ((1, 0.0), [taper(b.ligne(2))], 0.7),
            ((1, 1.2), [FadeIn(notes[1])], 0.4),
            ((2, 2.5), [FadeIn(notes[2])], 0.4),
            ((2, 4.0), [taper(b.ligne(4))], 1.2),
        ])

    # ------------------------------------------------------------------ les surprises
    def s10(self):
        li = T["checkout_0"].splitlines()
        t = fenetre(12.6, 6.4, "Terminal").move_to(DOWN * 0.3)
        b = poser(Bloc(["% git checkout -f etape-0", *li], 0.138), t).set_color(GRIS)
        b.ligne(0).set_color(JAUNE)
        i = next(k for k, x in enumerate(b.lignes) if "detached HEAD" in x)
        dh = b.passage(i, "'detached HEAD'")
        c1 = entourer(dh, ORANGE)
        fin = b.ligne(len(b.lignes) - 1)
        n = VGroup(texte("« detached HEAD » :", 25, ORANGE), texte("je regarde une photo précise", 25, ORANGE)).arrange(DOWN, buff=0.12)
        bulle = carte(5.2, 1.25, ORANGE)
        bulle = VGroup(bulle, n.move_to(bulle)).move_to([3.4, -1.35, 0])
        self.sequence(10, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Les surprises"), FadeIn(t)], 0.5),
            ((0, 0.8), [taper(b.ligne(0))], 1.2),
            ((0, 2.6), [FadeIn(b.ligne(1, len(b.lignes)))], 0.4),
            ((0, 4.7), lambda: [Create(c1), dh.animate.set_color(ORANGE)], 0.6),
            ((1, 0.3), [FadeIn(bulle)], 0.5),
            ((2, 1.6), lambda: [fin.animate.set_color(VERT), Create(entourer(fin, VERT))], 0.6),
        ])

    def s11(self):
        c = fenetre(4.9, 2.2, "config/config.yaml").move_to([-3.75, 2.05, 0])
        b = yaml(poser(Bloc(["split:", "    test_size: 0.2", "    random_seed: 42"], 0.18), c))
        neuf = Bloc(["0.3"], 0.18, ORANGE).move_to(b.passage(1, "0.2"))
        mod = texte("modifié", 26, ORANGE).next_to(c, RIGHT, buff=0.4)
        perdu = texte("modification perdue", 26, ROUGE).next_to(c, RIGHT, buff=0.4)
        refus = T["refus"]["sortie"].replace("\t", "    ").splitlines()
        t = fenetre(12.6, 4.35, "Terminal").move_to(DOWN * 1.5)
        r = poser(Bloc(["% git checkout etape-1", *refus, "", "% git checkout -f etape-1", *T["checkout_1"].splitlines()[1:]], 0.142), t)
        n = len(refus) + 1
        r.ligne(0).set_color(JAUNE)
        r.ligne(1, n).set_color(ROUGE)
        r.ligne(n + 1).set_color(JAUNE)
        r.ligne(n + 2).set_color(VERT)
        vieux = b.passage(1, "0.2").copy()
        self.sequence(11, [
            ((0, 0.0), lambda: [*self.vider(), FadeIn(c), FadeIn(b)], 0.5),
            ((0, 2.2), [FadeOut(b.passage(1, "0.2")), FadeIn(neuf), FadeIn(mod)], 0.5),
            ((0, 4.2), [FadeIn(t)], 0.4),
            ((1, 0.0), [taper(r.ligne(0))], 0.8),
            ((1, 1.2), [FadeIn(r.ligne(1, n))], 0.3),
            ((2, 0.0), [taper(r.ligne(n + 1))], 1.0),
            ((2, 2.4), [FadeIn(r.ligne(n + 2))], 0.3),
            ((2, 4.2), [FadeOut(neuf), FadeIn(vieux), FadeOut(mod), FadeIn(perdu)], 0.6),
        ])

    def s12(self):
        ex = fenetre(7.0, 4.6, "le dossier du projet").move_to([-2.6, 0.3, 0])
        b = poser(Bloc(["> config", "    config.yaml", "    config_essai.yaml", "> data", "> notebooks", "> src", "  mes_notes.md"], 0.21), ex)
        b.ligne(2).set_color(VERT)
        b.ligne(6).set_color(VERT)
        base = VGroup(*[b.ligne(i) for i in (0, 1, 3, 4, 5)])
        n1 = texte("ma copie", 28, VERT).move_to([3.0, b.ligne(2).get_y(), 0], aligned_edge=LEFT)
        n2 = texte("mon fichier", 28, VERT).move_to([3.0, b.ligne(6).get_y(), 0], aligned_edge=LEFT)
        f = VGroup(*[Arrow(n.get_left(), [1.0, n.get_y(), 0], color=VERT, buff=0.15) for n in (n1, n2)])
        note = texte("(sauf si l'étape contient un fichier du même nom)", 24, GRIS).move_to(DOWN * 3.1)
        ch = texte("git checkout -f etape-1", 26, JAUNE).move_to([4.6, 2.2, 0])
        self.sequence(12, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Garder son travail"), FadeIn(ex), FadeIn(base)], 0.5),
            ((0, 1.4), [FadeIn(b.ligne(2), shift=DOWN * 0.2), FadeIn(n1), Create(f[0])], 0.7),
            ((1, 0.2), [FadeIn(b.ligne(6), shift=DOWN * 0.2), FadeIn(n2), Create(f[1])], 0.6),
            ((1, 1.8), [FadeIn(ch)], 0.4),
            ((1, 2.6), [Create(entourer(b.ligne(2), VERT)), Create(entourer(b.ligne(6), VERT)), FadeIn(note)], 0.6),
        ])

    # ------------------------------------------------------------------ apprendre avec git diff
    def s13(self):
        t = fenetre(12.6, 6.5, "Terminal").move_to(DOWN * 0.35)
        d = [x for x in T["diff_config"].splitlines() if x[:3] not in ("dif", "ind", "---", "+++")][:6]
        a = ["% git diff --stat etape-0 etape-1", *T["diff_01"].splitlines()]
        b = poser(Bloc([*a, "", "% git diff etape-0 etape-1 -- config/config.yaml", *d], 0.172), t).set_color(CLAIR)
        n = len(a)
        b.ligne(0).set_color(JAUNE)
        b.ligne(n + 1).set_color(JAUNE)
        b.ligne(n + 2).set_color(GRIS)
        ip = next(k for k in range(n + 2, len(b.lignes)) if b.lignes[k].startswith("+"))
        b.ligne(ip).set_color(VERT)
        neufs = [k for k in range(1, n) if any(x in b.lignes[k] for x in APPORTS)]
        self.sequence(13, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Voir ce qu'une étape apporte"), FadeIn(t)], 0.5),
            ((0, 2.4), [taper(b.ligne(0))], 1.8),
            ((1, 1.0), [FadeIn(b.ligne(1, n))], 0.4),
            ((1, 2.2), lambda: [*[b.ligne(k).animate.set_color(VERT) for k in neufs]], 0.5),
            ((2, 0.0), [taper(b.ligne(n + 1))], 1.4),
            ((2, 1.9), [FadeIn(b.ligne(n + 2, len(b.lignes)))], 0.4),
            ((2, 3.4), [Create(entourer(b.ligne(ip), VERT))], 0.5),
        ])

    def s14(self):
        ex = fenetre(4.2, 4.7, "etape-0").move_to([-4.4, -0.1, 0])
        noms = sorted((x for x in T["fichiers_0"] if not x.startswith(".")), key=lambda x: ("." in x, x.lower()))
        b = poser(Bloc([("  " if "." in x else "> ") + x for x in noms], 0.19), ex)
        pas = texte("pas de manuel", 26, ORANGE).next_to(ex, DOWN, buff=0.2)
        nav = fenetre(7.4, 4.7, "navigateur").move_to([2.6, -0.1, 0])
        url = Bloc([DEPOT.removeprefix("https://")], 0.155, BLEU).move_to(nav[0].get_top() + DOWN * 0.85)
        L = VGroup(boite("Manuel étudiant", VERT, 4.6, 0.8, 27), boite("Vidéos du cours", JAUNE, 4.6, 0.8, 27)).arrange(DOWN, buff=0.4).move_to(nav[0]).shift(DOWN * 0.45)
        g = texte("à garder ouverte", 26, VERT).next_to(nav, DOWN, buff=0.2)
        self.sequence(14, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("Le manuel et les vidéos"), FadeIn(ex), FadeIn(b)], 0.6),
            ((0, 3.2), [FadeIn(pas)], 0.5),
            ((1, 0.2), [FadeIn(nav), FadeIn(url)], 0.6),
            ((1, 1.5), [FadeIn(L, shift=UP * 0.2), FadeIn(g)], 0.6),
        ])

    def s15(self):
        g, d = carte(5.9, 3.7, BLEU).move_to([-3.2, 1.0, 0]), carte(5.9, 3.7, JAUNE).move_to([3.2, 1.0, 0])
        tg, td = texte("Une seule fois", 32, BLEU, gras=True).next_to(g.get_top(), DOWN, buff=0.35), texte("À chaque étape", 32, JAUNE, gras=True).next_to(d.get_top(), DOWN, buff=0.35)
        cg = VGroup(texte("installer Git, uv et VS Code", 27), Bloc(["git clone …"], 0.22)).arrange(DOWN, buff=0.45).move_to(g).shift(DOWN * 0.3)
        cd = Bloc(["git checkout -f etape-N", "uv sync", "uv run dvc pull"], 0.21).move_to(d).shift(DOWN * 0.2)
        cd.ligne(2).set_color(GRIS)
        nb = texte("à partir de l'étape 2", 21, GRIS).next_to(cd, DOWN, buff=0.15).align_to(cd, LEFT)
        p = texte("Perdu ? Relancer ces deux commandes.", 32, VERT).move_to(DOWN * 1.9)
        fin = texte("Rendez-vous à l'étape 0", 42, JAUNE, gras=True).move_to(DOWN * 3.0)
        self.sequence(15, [
            ((0, 0.0), lambda: [*self.vider(), *self.intituler("En résumé")], 0.5),
            ((0, 1.0), [FadeIn(VGroup(g, tg, cg))], 0.6),
            ((1, 0.0), [FadeIn(VGroup(d, td)), FadeIn(cd), FadeIn(nb)], 0.6),
            ((2, 0.2), [FadeIn(p)], 0.5),
            ((2, 1.6), [Create(entourer(cd.ligne(0, 2), VERT))], 0.5),
            ((3, 0.6), [FadeIn(fin, shift=UP * 0.2)], 0.6),
        ], pause=1.2)
