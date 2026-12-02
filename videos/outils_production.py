"""La version publiée d'une vidéo (commun à toutes les vidéos) : vidéo compressée, image d'aperçu, sous-titres.

À lancer après la narration et le rendu Manim (qui écrit temps.json : le début de chaque séquence dans la vidéo).
Écrit dans videos/dist/<nom>/ : <nom>.mp4, <nom>.jpg, <nom>.fr.vtt, et <nom>.en.vtt si une traduction est fournie.
"""
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg

COURS = Path(__file__).parent / "dist"


def horodatage(t: float) -> str:
    h, reste = divmod(t, 3600)
    m, s = divmod(reste, 60)
    return f"{int(h):02d}:{int(m):02d}:{s:06.3f}"


def sous_titres(narration: dict, temps: dict, anglais: list[list[str]] | None) -> str:
    """Un sous-titre par fragment : du début du fragment au début du suivant (ou à la fin de la voix de la séquence).
    Sans traduction (anglais=None), le texte français de la narration."""
    lignes = ["WEBVTT", ""]
    for k, seq in enumerate(narration["sequences"]):
        t0 = temps["sequences"][k]
        textes = seq["textes"] if anglais is None else anglais[k]
        assert len(textes) == len(seq["debuts"]), f"séquence {k} : {len(textes)} sous-titres pour {len(seq['debuts'])} fragments"
        fins = seq["debuts"][1:] + [seq["duree"] - 0.5]   # la séquence se termine par une demi-seconde de silence
        for texte, debut, fin in zip(textes, seq["debuts"], fins):
            lignes += [f"{horodatage(t0 + debut)} --> {horodatage(t0 + fin - 0.05)}", texte, ""]
    return "\n".join(lignes)


def produire(ici: Path, nom: str, anglais: list[list[str]] | None, apercu: tuple[int, float], chapitres: dict[int, str] | None = None):
    """apercu = (séquence, décalage en secondes) : l'instant de l'image d'aperçu (choisir un moment où rien ne bouge).
    chapitres = {première séquence : titre}, inscrits dans le fichier vidéo et dans <nom>.chapitres.txt."""
    narration = json.loads((ici / "voix" / "durees.json").read_text(encoding="utf-8"))
    temps = json.loads((ici / "temps.json").read_text(encoding="utf-8"))
    rendu = ici / "media" / "videos" / nom / "1080p30" / f"{nom}.mp4"
    sortie = COURS / nom
    sortie.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    meta, options = ici / "media" / "chapitres.ffmeta", []
    if chapitres:
        debuts = [temps["sequences"][k] for k in chapitres] + [temps["fin"]]
        debuts[0] = 0
        meta.write_text(";FFMETADATA1\n" + "".join(
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a * 1000)}\nEND={int(b * 1000)}\ntitle={t}\n" for t, a, b in zip(chapitres.values(), debuts, debuts[1:])), encoding="utf-8")
        (sortie / f"{nom}.chapitres.txt").write_text("".join(f"{int(a // 60)}:{int(a % 60):02d} {t}\n" for t, a in zip(chapitres.values(), debuts)), encoding="utf-8")
        options = ["-i", str(meta), "-map_metadata", "1", "-map_chapters", "1"]

    # vidéo compressée : H.264 réglé pour l'animation (aplats, peu de mouvement), démarrage rapide en ligne
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(rendu), *options, "-map", "0:v", "-map", "0:a", "-c:v", "libx264", "-preset", "slow", "-crf", "26",
                    "-tune", "animation", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart",
                    str(sortie / f"{nom}.mp4")], check=True)
    instant = temps["sequences"][apercu[0]] + apercu[1]
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-ss", f"{instant:.2f}", "-i", str(rendu), "-frames:v", "1",
                    "-vf", "scale=1280:-1", "-q:v", "4", str(sortie / f"{nom}.jpg")], check=True)
    (sortie / f"{nom}.fr.vtt").write_text(sous_titres(narration, temps, None), encoding="utf-8")
    if anglais is not None:
        (sortie / f"{nom}.en.vtt").write_text(sous_titres(narration, temps, anglais), encoding="utf-8")
    for f in sorted(sortie.iterdir()):
        print(f"{f.name:28} {f.stat().st_size / 1e6:6.2f} Mo")
    print(f"durée : {temps['fin']:.0f} s ({int(temps['fin'] // 60)} min {round(temps['fin'] % 60):02d})")
