"""La voix des vidéos : synthèse de la narration, séquence par séquence (commun à toutes les vidéos).

Chaque séquence est synthétisée d'un seul tenant, avec un réglage unique pour toutes les vidéos : une seule voix,
une intonation continue. La variété vient du texte : questions, mots de liaison, renvois au schéma.

Une séquence est une liste de fragments ; le service renvoie l'instant de chaque mot prononcé, d'où le début
de chaque fragment, sur lequel l'animation se cale (voix/durees.json).

Deux services, la même voix (Vivienne, de Microsoft) :
- Azure Speech, si les variables d'environnement AZURE_SPEECH_KEY et AZURE_SPEECH_REGION existent. On lui envoie
  du SSML : les mots anglais y sont balisés <lang xml:lang="en-US">, et la voix les dit en anglais ;
- sinon edge-tts (accès gratuit, texte brut seulement) : les mots anglais y sont remplacés par une écriture
  française qui sonne pareil.

Prononciation : les séquences sont écrites normalement (elles servent aussi aux sous-titres). Les dictionnaires
FRANCAIS et ANGLAIS ne changent que le texte envoyé à la voix. Pour edge-tts, chaque remplacement garde le même
nombre de mots (le calage en dépend) ; avec Azure, le calage suit les caractères prononcés.
"""
import asyncio
import io
import json
import os
import re
import wave
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

# la voix (une autre se choisit avec la variable d'environnement VOIX_VIDEOS, par exemple fr-FR-JosephineNeural)
VOIX = os.environ.get("VOIX_VIDEOS", "fr-FR-VivienneMultilingualNeural")
REGLAGES = {
    "fr-FR-VivienneMultilingualNeural": {"rate": "-8%", "pitch": "-6Hz"},   # un peu plus lente et plus grave que l'originale
}
REGLAGE = REGLAGES.get(VOIX, {"rate": "-8%", "pitch": "+0Hz"})
MULTILINGUE = "Multilingual" in VOIX   # seules ces voix savent dire un mot en anglais (<lang>)
TAUX = 24000

# ce que la voix prononce mal en français → ce qu'on lui envoie à la place (pour les deux services)
FRANCAIS = {
    "neurones": "neurônes",            # o fermé, comme « au »
    "moins un": "moins zun",           # la liaison de « moins » devant un nombre
    "plus le motif": "plu le motif",   # le s de « plus » ne se prononce pas devant une consonne
    "Vérifions": "Vérifion",           # le s ne se prononce pas
    "Huit :": "Huite :",               # le t final se prononce en fin de groupe
    "ReLU": "rélu",                    # le sigle se dit comme un mot, à la française
    "l'appelle a ": "l'appelle, a ",   # sinon « on l'appela » : la lettre a se colle au verbe
    "b moins a": "b moins, a",         # sinon « b mointa » : pas de liaison devant la lettre a
    "k plus proches": "k plu proches",   # le s de « plus » ne se prononce pas devant une consonne
    "src": "source",
    "quatre-vingt-un": "quatre-vin-un",  # sinon « quatre vintun » : le t ne se prononce pas
}

# les mots anglais : (écriture française pour edge-tts, transcription phonétique internationale, pour mémoire)
ANGLAIS = {
    # le cours MLOps (les expressions longues d'abord)
    "detached HEAD": ("ditatchte hède", "dɪˈtætʃt hɛd"),
    "git clone": ("guite klône", "ɡɪt kloʊn"),
    "git diff": ("guite dife", "ɡɪt dɪf"),
    "git version": ("guite veurjeune", "ɡɪt ˈvɜːrʒən"),
    "uv version": ("youvi veurjeune", "juː viː ˈvɜːrʒən"),
    "uv run dvc pull": ("youvi reune dividici poule", "juː viː rʌn diː viː siː pʊl"),
    "uv run tune": ("youvi reune tioune", "juː viː rʌn tjuːn"),
    "uv run train": ("youvi reune tréïne", "juː viː rʌn treɪn"),
    "uv run promote": ("youvi reune promôte", "juː viː rʌn prəˈmoʊt"),
    "uv run simulate": ("youvi reune simiouleïte", "juː viː rʌn ˈsɪmjəleɪt"),
    "uv run drift": ("youvi reune drifte", "juː viː rʌn drɪft"),
    "docker compose up": ("dokeur kompôze eupe", "ˈdɒkər kəmˈpoʊz ʌp"),
    "git checkout": ("guite tchékaoute", "ɡɪt ˈtʃɛkaʊt"),
    "Machine Learning Operations": ("machine leurningue opereïcheunse", "məˈʃiːn ˈlɜːrnɪŋ ˌɒpəˈreɪʃənz"),
    "MLOps": ("èmèlopse", "ɛm ɛl ɒps"),
    "Data drift": ("deïta drifte", "ˈdeɪtə drɪft"),
    "data drift": ("deïta drifte", "ˈdeɪtə drɪft"),
    "Concept drift": ("konncepte drifte", "ˈkɒnsɛpt drɪft"),
    "concept drift": ("konncepte drifte", "ˈkɒnsɛpt drɪft"),
    "Git": ("guite", "ɡɪt"),
    "git": ("guite", "ɡɪt"),
    "uv.lock": ("youvi-loke", "juː viː lɒk"),
    "uv sync": ("youvi sinnke", "juː viː sɪŋk"),
    "uv": ("youvi", "juː viː"),
    "GitHub": ("guite-heube", "ˈɡɪthʌb"),
    "PowerShell": ("paoueur-chèle", "ˈpaʊərʃɛl"),
    "Docker": ("dokeur", "ˈdɒkər"),
    "Windows": ("ouinndôze", "ˈwɪndoʊz"),
    "Python": ("païsseune", "ˈpaɪθɒn"),
    "Jupyter": ("djoupiteur", "ˈdʒuːpɪtər"),
    "Ruff": ("reufe", "rʌf"),
    "Model training": ("modeule tréïningue", "ˈmɒdəl ˈtreɪnɪŋ"),
    "MLflow": ("èmèlflo", "ɛm ɛl floʊ"),
    "SQLite": ("èskiouèl-laïte", "ɛs kjuː ɛl laɪt"),
    "notebook": ("nôtebouk", "ˈnoʊtbʊk"),
    "pyproject": ("païprodjecte", "ˈpaɪˌprɒdʒɛkt"),
    "VS Code": ("viesse kode", "viː ɛs koʊd"),
    "venv": ("vi-ennve", "viː ɛnv"),
    "Start run": ("starte reune", "stɑːrt rʌn"),
    "Run All": ("reune ole", "rʌn ɔːl"),
    "runs": ("reunze", "rʌnz"),
    "run": ("reune", "rʌn"),
    "tags": ("tagze", "tæɡz"),
    "pipeline": ("païplaïne", "ˈpaɪplaɪn"),
    "safe load": ("seïfe lôde", "seɪf loʊd"),
    "null": ("neule", "nʌl"),
    "Compare": ("kommpère", "kəmˈpɛr"),
    "Artifacts": ("artifaktse", "ˈɑːrtɪfækts"),
    "blackgram": ("blakgrame", "ˈblækɡræm"),
    "Module not found": ("modioule notte faounde", "ˈmɒdʒuːl nɒt faʊnd"),
    "Connection refused": ("konekcheune rifiouzde", "kəˈnɛkʃən rɪˈfjuːzd"),
    "Address already in use": ("adresse olrédi ine iousse", "ˈædrɛs ɔːlˈrɛdi ɪn juːs"),
    "feature maps": ("fitcheur mapse", "ˈfiːtʃər mæps"),
    "feature map": ("fitcheur mape", "ˈfiːtʃər mæp"),
    "max pooling": ("maxe poulingue", "mæks ˈpuːlɪŋ"),          # avant « pooling » : les expressions longues d'abord
    "average pooling": ("aveuridje poulingue", "ˈævərɪdʒ ˈpuːlɪŋ"),
    "pooling": ("poulingue", "ˈpuːlɪŋ"),
    "padding": ("padingue", "ˈpædɪŋ"),
    "Keras": ("Kerasse", "ˈkɛrəs"),
    "same": ("sayme", "seɪm"),
    "stride": ("straillede", "straɪd"),
    # clustering (k-means++ s'écrit « k-means plus plus » dans les narrations)
    "clustering": ("cleusteuringue", "ˈklʌstərɪŋ"),
    "k-means": ("ké-minze", "keɪ miːnz"),
    "centroids": ("senntroïdes", "ˈsɛntrɔɪdz"),
    "centroid": ("senntroïde", "ˈsɛntrɔɪd"),
    "DBSCAN": ("dibiscanne", "ˈdiːbiːskæn"),
    "Ward": ("Ouorde", "wɔːrd"),
    "core points": ("kor poïnntse", "kɔːr pɔɪnts"),
    "core point": ("kor poïnnte", "kɔːr pɔɪnt"),
    "border points": ("bordeur poïnntse", "ˈbɔːrdər pɔɪnts"),
    "border point": ("bordeur poïnnte", "ˈbɔːrdər pɔɪnt"),
    "noise points": ("noïze poïnntse", "nɔɪz pɔɪnts"),
    "noise point": ("noïze poïnnte", "nɔɪz pɔɪnt"),
    # l'application (après « data drift » : les expressions longues d'abord)
    "tune": ("tioune", "tjuːn"),
    "train": ("tréïne", "treɪn"),
    "promote": ("promôte", "prəˈmoʊt"),
    "simulate": ("simiouleïte", "ˈsɪmjəleɪt"),
    "drift": ("drifte", "drɪft"),
    "tracking": ("trakingue", "ˈtrækɪŋ"),
    "monitoring": ("monitoringue", "ˈmɒnɪtərɪŋ"),
    "data": ("deïta", "ˈdeɪtə"),
    "YAML": ("yameule", "ˈjæməl"),
}

# les mots anglais que la voix lit mal même en anglais : ce qu'elle doit dire à la place (Azure seulement, balise <sub>)
ALIAS = {
    "SQLite": "S Q L Light",
    "MLOps": "M L Ops",
    "uv.lock": "U V lock",
    "uv": "U V",
    "uv version": "U V version",
    "uv run dvc pull": "U V run D V C pull",
    "uv run tune": "U V run tune",
    "uv run train": "U V run train",
    "uv run promote": "U V run promote",
    "uv run simulate": "U V run simulate",
    "uv run drift": "U V run drift",
    "pyproject": "pie project",
    "VS": "V S",
    "venv": "V env",
}

# les mots dont il faut imposer un son (Azure seulement) : les balises exactes
BALISES = {
    # le « o » américain de « Code » sonne « conde » avec cette voix : on impose un « o » ouvert
    "VS Code": '<sub alias="V S">VS</sub> <phoneme alphabet="ipa" ph="kɔːd">Code</phoneme>',
}


def azure() -> bool:
    return bool(os.environ.get("AZURE_SPEECH_KEY") and os.environ.get("AZURE_SPEECH_REGION"))


def _francais(texte: str) -> str:
    for ecrit, dit in FRANCAIS.items():
        texte = texte.replace(ecrit, dit)
    return texte


def _anglais(texte: str, remplacer) -> str:
    """Applique remplacer(mot) à chaque mot anglais du dictionnaire (mot entier seulement)."""
    for mot in ANGLAIS:
        texte = re.sub(rf"\b{re.escape(mot)}\b", lambda m: remplacer(m.group(0)), texte)
    return texte


def pour_la_voix(texte: str) -> str:
    """Le texte brut envoyé à edge-tts."""
    return _anglais(_francais(texte), lambda mot: ANGLAIS[mot][0])


def _alias(mot: str) -> str:
    if mot in BALISES:
        return BALISES[mot]
    return f'<sub alias="{ALIAS[mot]}">{mot}</sub>' if mot in ALIAS else mot


def ssml(texte: str) -> str:
    """Le SSML envoyé à Azure : mêmes corrections françaises ; mots anglais dits en anglais par une voix multilingue,
    sinon écrits comme ils se prononcent."""
    if MULTILINGUE:
        # tout est balisé : le français en fr-FR, l'anglais en en-US. Sans balise fr-FR, la voix devine la langue
        # phrase par phrase, et une phrase courte avec un mot anglais (« Comparez les deux feature maps. ») part en anglais.
        motif = "|".join(rf"\b{re.escape(mot)}\b" for mot in ANGLAIS)
        morceaux = re.split(f"({motif})", escape(_francais(texte)))
        corps = "".join(f'<lang xml:lang="{"en-US" if k % 2 else "fr-FR"}">{_alias(m)}</lang>'
                        for k, m in enumerate(morceaux) if m.strip())
    else:
        corps = escape(pour_la_voix(texte))
    return ('<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xmlns:mstts="https://www.w3.org/2001/mstts" '
            f'xml:lang="fr-FR"><voice name="{VOIX}"><prosody rate="{REGLAGE["rate"]}" pitch="{REGLAGE["pitch"]}">'
            f'{corps}</prosody></voice></speak>')


def mots(texte: str) -> int:
    """Nombre de mots, comptés comme le service de synthèse (séparés par des espaces, ponctuation seule exclue)."""
    return sum(1 for m in texte.split() if re.search(r"\w", m))


def decoder(mp3: bytes) -> np.ndarray:
    import av
    morceaux = []
    with av.open(io.BytesIO(mp3)) as c:
        reech = av.AudioResampler(format="flt", layout="mono", rate=TAUX)
        for trame in c.decode(audio=0):
            for t in reech.resample(trame):
                morceaux.append(t.to_ndarray().reshape(-1))
    return np.concatenate(morceaux)


def debuts_fragments(fragments: list[str], instants: list[float]) -> list[float]:
    """Début de chaque fragment : l'instant de son premier mot."""
    debuts, n = [], 0
    for f in fragments:
        debuts.append(round(instants[min(n, len(instants) - 1)], 2))
        n += mots(f)
    if n != len(instants):
        print(f"  attention : {n} mots comptés, {len(instants)} prononcés")
    return debuts


def debuts_par_caracteres(fragments: list[str], prononces: list[tuple[float, str]]) -> list[float]:
    """Début de chaque fragment, en suivant les lettres et chiffres prononcés. Compter les mots ne suffit pas avec Azure :
    un alias en ajoute (« S Q L Light »), et le service en regroupe parfois deux (« 5000 est »).
    Après un alias, il laisse parfois un reste de balise, avec le mot d'origine (« ">uv installe ») : on l'enlève."""
    def nu(t: str) -> str:
        return re.sub(r"[\W_]", "", t).lower()

    def dit(t: str) -> str:
        t = _francais(t) if MULTILINGUE else pour_la_voix(t)
        if MULTILINGUE:
            motif = "|".join(rf"\b{re.escape(mot)}\b" for mot in ANGLAIS)   # même découpage que ssml()
            t = re.sub(motif, lambda m: ALIAS.get(m.group(0), m.group(0)), t)
        return nu(t)

    restes = "|".join(re.escape(m) for m in sorted(ALIAS, key=len, reverse=True))
    prononces = [(instant, re.sub(rf'^">(?:{restes})', "", mot)) for instant, mot in prononces]
    attendu, entendu = "".join(map(dit, fragments)), "".join(nu(m) for _, m in prononces)
    if attendu != entendu:
        print(f"  ATTENTION, calage à vérifier :\n    attendu {attendu}\n    entendu {entendu}")
    debuts, vus, k = [], 0, 0
    for f in fragments:
        while k < len(prononces) - 1 and vus < len("".join(map(dit, fragments[:len(debuts)]))):
            vus += len(nu(prononces[k][1]))
            k += 1
        debuts.append(round(prononces[k][0], 2))
    return debuts


async def sequence_edge(fragments: list[str]) -> tuple[np.ndarray, list[float]]:
    import edge_tts
    audio, instants = b"", []
    async for bloc in edge_tts.Communicate(pour_la_voix(" ".join(fragments)), VOIX, boundary="WordBoundary", **REGLAGE).stream():
        if bloc["type"] == "audio":
            audio += bloc["data"]
        elif bloc["type"] == "WordBoundary":
            instants.append(bloc["offset"] / 1e7)
    return decoder(audio), debuts_fragments(fragments, instants)


def sequence_azure(fragments: list[str]) -> tuple[np.ndarray, list[float]]:
    import azure.cognitiveservices.speech as sdk
    config = sdk.SpeechConfig(subscription=os.environ["AZURE_SPEECH_KEY"], region=os.environ["AZURE_SPEECH_REGION"])
    config.set_speech_synthesis_output_format(sdk.SpeechSynthesisOutputFormat.Riff24Khz16BitMonoPcm)
    voix = sdk.SpeechSynthesizer(speech_config=config, audio_config=None)
    instants = []
    voix.synthesis_word_boundary.connect(
        lambda e: instants.append((e.audio_offset / 1e7, e.text)) if e.boundary_type == sdk.SpeechSynthesisBoundaryType.Word else None)
    resultat = voix.speak_ssml_async(ssml(" ".join(fragments))).get()
    if resultat.reason != sdk.ResultReason.SynthesizingAudioCompleted:
        d = resultat.cancellation_details
        raise RuntimeError(f"Azure Speech : {d.reason} {d.error_details}")
    with wave.open(io.BytesIO(resultat.audio_data)) as w:
        assert w.getframerate() == TAUX and w.getnchannels() == 1
        son = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    return son, debuts_par_caracteres(fragments, instants)


async def sequence(fragments: list[str]) -> tuple[np.ndarray, list[float]]:
    if azure():
        for essai in range(6):   # le service échoue parfois sans raison (« Codec decoding is not started within 2s »)
            try:
                return sequence_azure(fragments)
            except RuntimeError as e:
                if essai == 5:
                    raise
                print("  nouvel essai :", e)
                await asyncio.sleep(3 * (essai + 1))
    return await sequence_edge(fragments)


async def _synthese(sequences: list[list[str]], dossier: Path):
    dossier.mkdir(exist_ok=True)
    for vieux in dossier.glob("*"):
        vieux.unlink()
    infos = []
    for k, fragments in enumerate(sequences):
        son, debuts = await sequence(fragments)
        son = np.concatenate([son, np.zeros(int(TAUX * 0.5), dtype=np.float32)])   # un temps de respiration à la fin
        with wave.open(str(dossier / f"{k:02d}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(TAUX)
            w.writeframes((np.clip(son, -1, 1) * 32767).astype("<i2").tobytes())
        infos.append({"duree": round(len(son) / TAUX, 2), "debuts": debuts, "textes": fragments})
        print(k, infos[-1]["duree"], "s", debuts)
    service = "azure" if azure() else "edge-tts"
    (dossier / "durees.json").write_text(json.dumps({"voix": VOIX, "service": service, "sequences": infos}), encoding="utf-8")
    print("total", round(sum(i["duree"] for i in infos), 1), "s")


def synthese(sequences: list[list[str]], ici: Path):
    """Écrit ici/voix/NN.wav (une séquence chacun) et ici/voix/durees.json."""
    print("service :", "Azure Speech" if azure() else "edge-tts")
    asyncio.run(_synthese(sequences, ici / "voix"))
