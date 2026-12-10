"""Assemblage d'un reel : fiche montage.json -> rendu Remotion (composition « Reel ») -> mastering -> contrôles.

Dossier du reel (après tools/reel.py) :
  montage.json        la fiche (format : studio/src/reel/Reel.tsx, type Montage) ;
                      chemins de scènes relatifs au dossier du reel (ex. "scenes/s01-wide.mp4")
  scenes/             scènes rendues à part (wide 1080x960 pour le format A, tall 1080x1920 pour le plein écran)
  work/cut_eyes.mp4   visage, regard corrigé ; work/words.json : mots calés
Sorties : work/props.json, work/brut.mp4, final.mp4 (voix traitée seule, puis -10 LUFS visé, crête ≤ -1,5 dB,
au plus 11 dB écrasés par le limiteur), work/controle/ (zones masquées en rouge).

Usage : python tools/assemble.py <dossier_du_reel> [<dossier_du_reel> ...]
  plusieurs reels : rendus l'un après l'autre, puis tools/controle.py sur chacun.
"""
import argparse
import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
STUDIO = Path(os.environ.get("MOTION_LAB_STUDIO", ROOT / "studio"))  # projet Remotion attendu
PUBLIC_REELS = STUDIO / "public" / "reels"

MODES = {"visage", "A", "plein"}
HOLD_TOLERANCE = 2  # images tenues tolérées en fin de scène avant la coupe
SONS_KIT_D = frozenset({"ouverture", "ligne-titre", "bandeau", "mot-cle", "transition", "carte", "validation",
                        "fin", "fin-carillon"})  # kit D : studio/src/da/sfx.tsx (un test garde l'accord)
SONS_PLUS = frozenset({"tick", "pluck", "plume", "plume-2", "ouvre", "etiquette", "tampon", "tampon-leger",
                       "ecriture"})  # sfx-plus : studio/src/da/ReelLaitB1Etiquette.tsx
DENSITE_FENETRE = 18.0  # s : fenêtre glissante où l'on compte les sons
# 3 sons par DENSITE_FENETRE, soit ≈ 1 son / 6 s (un son trop fréquent devient du bruit).
# Un son ne marque qu'un événement important montré à l'écran.
DENSITE_SONS_MAX = 3
SON_PAR_FICHIER_MAX = 3  # un même fichier au plus 3 fois par reel
# Seuls les sons de assets/sfx/connus/ (sons que tout le monde reconnaît : whoosh, pop, clic, notification,
# validation, erreur, impact, clavier, photo, caisse ; origine et licence dans SOURCES.md) sont permis dans la fiche.
# Le kit D reste joué par l'ouverture et le carton de fin.
SONS_POOL = "connus"
BANQUE_DOSSIER = "da/sfx-banque"  # sous studio/public/ : copies normalisées de assets/sfx (régénérables)
BANQUE_DUREE_MAX = 2.5  # s : un bruitage de banque ne dépasse pas ça
BANQUE_FONDU = 0.2  # s de fondu de sortie sur la copie
# LUFS momentané max (fenêtre 400 ms, ce que l'oreille entend) de la copie, avant le bus des sons (0,6 = -4,4 dB) :
# ~ -26 LUFS-M dans le mix, comme carte / ouvre du kit D, ~10 dB sous la voix. Le RMS écartait de 18 dB
# un clic et un whoosh : le whoosh passait au-dessus de la voix.
# La voix est calée à VOIX_LUFS avant le mix ; à -20,5 les sons passent 6 dB
# plus bas face à la voix et leurs crêtes ne bloquent plus le gain du master.
BANQUE_LUFS_M_CIBLE = -20.5
# dBFS : crête maximale de la copie. À -2, un clic (tout en crête) passait au-dessus des crêtes de la
# voix calée et bridait encore le master (-11,1 LUFS) ; -6 le garde sous la voix après le bus.
BANQUE_PIC_MAX = -6.0
SONS_DU_CARTON = {"fin", "fin-carillon"}  # déjà joués par CartonFinSource : les remettre les double
SON_ECART_DOUBLON = 0.1  # s : « transition » à moins de ça du début ou de la sortie double celle de l'ouverture
PHRASE_MOTS = (3, 9)  # mots de l'accroche écrite de l'ouverture : deux lignes lisibles dans la zone haute
PHRASE_LECTURE_S = 1.2  # s : temps minimal à l'écran pour lire la phrase avant la coupe (maquette validée à 1,5 s)
# Ouverture B / C : l'outil dès 0 s, sans aplat de couleur.
# b : léger recul de la zone haute jusqu'à « sortie » (fin de la 1re phrase) ; c : poussée sur « detail » [x, y]
# (pixels de la scène) puis retour plein cadre en coupe à « retour » s.
OUVERTURE_MODES = ("b", "c")
OUVERTURE_ZOOM_C = (1.1, 3.0)  # agrandissement de la poussée : en dessous on ne la voit pas, au-delà l'image se défait
OUVERTURE_ZOOM_C_DEFAUT = 1.6  # comme ZOOM_C dans Reel.tsx
OUVERTURE_RETOUR_C_DEFAUT = 1.5  # s, comme RETOUR_C dans Reel.tsx
SCENE_TAILLES = {"A": (1080, 960), "plein": (1080, 1920)}  # pixels d'une scène wide / tall : repère de « detail »
FIN_MARGE = 0.3  # s après le dernier mot avant le carton, si la fiche ne fixe pas finVoix
CARTON = 1.8  # s, comme CARTON_DUREE dans Reel.tsx
TOLERANCE = 0.02  # s entre deux plans qui se suivent
# Mastering : gain puis limiteur, -12 visé (un reel trop doux plafonnait à -13,4).
# La voix est traitée seule
# avant le mix (VOIX_TRAITEMENT), puis le mix passe en gain et limiteur rapide, -10 LUFS. Au-delà de LIMITE_MAX_DB
# écrasés sur les crêtes, on s'arrête avant.
LUFS = -10
PLAFOND_DBFS = -2.0  # plafond du limiteur ; l'AAC remonte la crête de ~0,2 dB (mesuré -1,8)
LIMITE_MAX_DB = 11.0
# Avec la voix calée, le limiteur mange ~1 dB par passe ; 3 passes laissaient le reel à -10,7 LUFS.
MASTER_PASSES = 6
# Crête vraie +0,5 dBFS après l'AAC sur un mix très limité : au-dessus de CRETE_MAX_DBFS,
# le gain baisse de l'excès plus une marge et le reel est réencodé une fois.
CRETE_MAX_DBFS = -1.0
CRETE_MARGE_DB = 0.5
# Voix seule, réglée en mesurant l'écart à plusieurs voix de référence : la voix brute avait +4 à +10 dB de graves
# et -6 à -10 dB de présence et d'air. Coupe des graves et du flou, compresseur, présence (3,5 kHz) et air (7 kHz),
# harmoniques légères, mots faibles remontés. Écart restant aux références : ±2,5 dB.
# Souffle mesuré dans les aigus (voix à 0,5-2,7 dB au-dessus au-delà de 8 kHz), retiré avant la chaîne par
# DeepFilterNet (debruiter) ; coupe-bas 140 -> 100 Hz et 250 Hz -4 -> -2 dB, +5 dB vers 8 kHz en fin de chaîne
# (air emporté avec le souffle). Choisi à l'aveugle parmi 5 tests ; IA génératives écartées
# (resemble-enhance déformait des mots), ClearerVoice sans effet, expandeur et compression en plus inutiles.
# De-esser de fin de chaîne retiré : il baissait tout 4,5-10 kHz d'environ 4 dB et poussait les S vers les CH.
# Test à l'aveugle : la voix brute sonne mieux que la chaîne complète, il ne lui manquait que du volume. Exciter,
# speechnorm, de-esser et aigus poussés (+8 dB vers 7-8 kHz) retirés ; graves allégés et présence pour la rendre
# aussi forte au téléphone (bande 400 Hz-12 kHz : -12,6 contre -12,3 pour l'ancienne chaîne, -13,3 pour la brute).
VOIX_TRAITEMENT = ("highpass=f=100:poles=2,equalizer=f=250:t=q:w=1.5:g=-4,"
                   "acompressor=threshold=0.1:ratio=3:attack=5:release=80,equalizer=f=1500:t=q:w=1:g=2,"
                   "equalizer=f=3500:t=q:w=1:g=4")
# Même -10 LUFS, mais la voix du Dictaphone a
# +1,4 dB sous 250 Hz et -1,1 dB entre 250 Hz et 1 kHz face aux rushs iPhone ; le haut-parleur du téléphone perd
# ces graves. Mesuré sur trois prises : la correction ramène chaque bande à moins de 1 dB des face caméra.
# Activée par "micro": "dictaphone" dans montage.json.
VOIX_CORRECTION_DICTAPHONE = "equalizer=f=150:t=q:w=0.9:g=-4,equalizer=f=600:t=q:w=1.2:g=2"
MICROS = {"dictaphone": VOIX_CORRECTION_DICTAPHONE}
# Spectre moyen de reels face caméra comparé à celui de voix de référence : +3 dB entre 500 Hz et 1 kHz,
# -1,5 dB vers 180 Hz, -1 à -5 dB vers 3 kHz, -2 à -9 dB au-dessus de 8 kHz. Version corrigée préférée à l'écoute (A/B).
# Micro DJI seulement (sans « micro » dans montage.json) : mesuré sur ses prises.
VOIX_CORRECTION_DJI = ("equalizer=f=180:t=q:w=0.8:g=2,equalizer=f=700:t=q:w=1.0:g=-3,"
                       "equalizer=f=3200:t=q:w=1.0:g=2.5,highshelf=f=9000:g=4")
# DeepFilterNet 0.5.6, binaire officiel (github.com/Rikorose/DeepFilterNet, MIT/Apache-2.0)
DEEP_FILTER = Path(os.environ.get("DEEP_FILTER") or shutil.which("deep-filter") or "deep-filter")
# Ventilateur audible dans les blancs sans débruitage (-42,8 dB après master contre -50,1 en plein).
# Réglage « plein » conservé ; à comparer au mode limité (ajouter "-a", "12") et à aucun (None).
DEBRUITAGE = ["-D", "--pf"]
# Voix calée avant le mix. Sur des rushs à -25 LUFS, les crêtes des sons dépassaient de ~10 dB celles
# de la voix et arrêtaient le gain du master : finals à -12/-14 LUFS au lieu de -10.
VOIX_LUFS = -18.0
VOIX_PLAFOND_DBFS = -1.5
VOIX_FICHIER = "voix.wav"   # dans public/reels/<reel>/, lue par Reel.tsx (prop voix)
LIMITEUR_RELACHE_MS = 15   # rapide : à 60 ms, le limiteur baissait des syllabes entières (-4 dB de volume perdus)
LRA = 11
# Zones masquées par Instagram / TikTok (zones masquées par les réseaux)
ZONE_BAS_Y = 1520
ZONE_DROITE_X = 960
ZONE_DROITE_Y = 960
# Transitions (durée en s) et gestes de studio/src/reel/transitions.ts ; un test vérifie qu'ils restent identiques.
ENTREES = {"recul": 0.45, "centre": 0.5, "fenetre": 0.45, "montee": 0.5, "cote": 0.45, "glisse": 0.4, "deplie": 0.35}
GESTES = {"sec", "lent", "marches", "aparte", "regard"}
MAX_MEME_ENTREE = 2  # variété des transitions
REEL_ID = re.compile(r"[\w.-]+")  # nom du dossier du reel, sert de dossier dans public/reels
CONTROL_MARGIN = 0.05  # s avant la fin du film pour la dernière image de contrôle
SCENE_GOP = 15  # images entre deux images clés dans les copies de scènes (rendu Remotion fiable)
RENDER_ATTEMPTS = 2  # Remotion échoue parfois au hasard (« No frame found ») même seul : on relance une fois
DELAI_RENDU = 1800  # s : un rendu Remotion bloqué ne tient pas le verrou indéfiniment
RENDER_CONCURRENCY = 4  # sans limite, un rendu a pu être stoppé par manque de mémoire


# --- fiche -----------------------------------------------------------------

def _safe_rel(path: str) -> bool:
    p = PurePosixPath(path.replace("\\", "/"))
    return not p.is_absolute() and ".." not in p.parts and ":" not in path


def _num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _validate_extras(m: dict) -> list[str]:
    """Bandeaux, volets et sons : la composition plante sur un type inattendu."""
    errors = []
    for i, b in enumerate(m.get("bandeaux") or [], 1):
        if not (isinstance(b, dict) and isinstance(b.get("texte"), str) and _num(b.get("de")) and _num(b.get("a"))):
            errors.append(f"bandeau {i} : {{\"texte\": \"…\", \"de\": s, \"a\": s}} attendu")
    if not all(_num(v) for v in m.get("volets") or []):
        errors.append("volets : liste d'instants en secondes attendue")
    return errors


def est_banque(nom: str) -> bool:
    """Un son de la banque est cité par son id (« dossier/nom ») ; kit D et sfx-plus par leur nom court."""
    return "/" in nom


def _validate_gestes(p: dict, i: int) -> list[str]:
    """Transition et gestes d'un plan : un nom inconnu ferait planter la composition en plein rendu."""
    errors = []
    if p.get("entree") is not None and not (isinstance(p["entree"], str) and p["entree"] in ENTREES):
        errors.append(f"plan {i} : transition inconnue « {p['entree']} » ({', '.join(sorted(ENTREES))})")
    if p.get("gestes") and p.get("mode") == "A":
        errors.append(f"plan {i} : gestes sans effet en format A, plan visage ou plein attendu")
    for g in p.get("gestes") or []:
        if not isinstance(g, dict) or g.get("type") not in GESTES or not _num(g.get("de")):
            types = ', '.join(sorted(GESTES))
            errors.append(f"plan {i} : geste mal formé {g!r} (type parmi {types}, « de » en secondes)")
    return errors


def _duree_entree(p: dict) -> float:
    e = p.get("entree")
    return ENTREES.get(e, 0.0) if isinstance(e, str) else 0.0


def _validate_durees_transitions(plans: list[dict]) -> list[str]:
    """Un plan plus court que ses deux transitions les mélangerait : saut visible."""
    errors = []
    if not all(isinstance(p, dict) for p in plans):
        return errors  # les plans mal formés sont signalés par validate
    for i, p in enumerate(plans, 1):
        requis = _duree_entree(p) + (_duree_entree(plans[i]) if i < len(plans) else 0)
        if _num(p.get("de")) and _num(p.get("a")) and p["a"] - p["de"] < requis:
            errors.append(f"plan {i} : {p['a'] - p['de']:.2f} s, trop court pour ses transitions ({requis:.2f} s)")
    return errors


def _validate_variete(plans: list[dict]) -> list[str]:
    """Règle de variété des transitions : la même transition deux fois au plus par reel, jamais à la suite."""
    entrees = [p.get("entree") for p in plans if isinstance(p, dict) and isinstance(p.get("entree"), str)]
    trop = sorted({e for e in entrees if entrees.count(e) > MAX_MEME_ENTREE})
    errors = [f"transition « {e} » utilisée {entrees.count(e)} fois (2 au plus)" for e in trop]
    suite = [p.get("entree") for p in plans if isinstance(p, dict)]
    errors += [f"transition « {a} » deux fois à la suite" for a, b in zip(suite, suite[1:]) if a and a == b]
    return errors


def _validate_sons(m: dict, fin_voix: float, banque: dict) -> list[str]:
    """Chaque son mal formé est signalé ; les sons bien formés passent aux contrôles de nom, de doublon
    et de densité."""
    errors, valides = [], []
    for i, s in enumerate(m.get("sons") or [], 1):
        if isinstance(s, list) and len(s) == 2 and _num(s[0]) and isinstance(s[1], str):
            valides.append(s)
        else:
            errors.append(f"son {i} mal formé {s!r} : [instant, \"nom\"] attendu")
    connus = {nom for nom in banque if nom.startswith(f"{SONS_POOL}/")}
    errors += [f"son « {nom} » hors des sons connus (ids {SONS_POOL}/… de assets/sfx/index.json, SOURCES.md)"
               for _, nom in valides if nom not in connus]
    return errors + sound_doubles(valides, _sortie(m)) + sound_density_errors(valides, fin_voix)


def _sortie(m: dict) -> float | None:
    """Instant où l'ouverture joue sa « transition » ; None en mode b/c, qui ne joue que le choc de 0 s."""
    ouv = m.get("ouverture")
    if isinstance(ouv, dict) and "mode" in ouv:
        return None
    return ouv["sortie"] if isinstance(ouv, dict) and _num(ouv.get("sortie")) else 0.0


def _validate_mode(ouv: dict, plan1: dict | None) -> list[str]:
    """Ouverture B / C : un mode connu, pas d'aplat, l'outil dès 0 s et toute la caméra dans le 1er plan."""
    mode = ouv["mode"]
    if mode not in OUVERTURE_MODES:
        return [f"ouverture : « mode » « {mode} » inconnu ({', '.join(OUVERTURE_MODES)})"]
    errors = []
    if "phrase" in ouv or "mots" in ouv:
        errors.append("ouverture : mode b/c sans aplat, retirer « phrase » et « mots »")
    if not isinstance(plan1, dict) or not _num(plan1.get("a")):
        return errors
    if not plan1.get("scene"):
        errors.append("ouverture : 1er plan sans scène, l'outil doit être là dès 0 s")
    if mode == "b" and _num(ouv.get("sortie")) and ouv["sortie"] > plan1["a"] + TOLERANCE:
        errors.append(f"ouverture : « sortie » au-delà du 1er plan (fin à {plan1['a']} s), le recul finirait ailleurs")
    return errors + (_validate_c(ouv, plan1) if mode == "c" else [])


def _validate_c(ouv: dict, plan1: dict) -> list[str]:
    """Poussée C : détail dans la scène du 1er plan, agrandissement lisible, retour avant la fin du 1er plan."""
    errors = []
    detail = ouv.get("detail")
    largeur, hauteur = SCENE_TAILLES.get(plan1.get("mode"), SCENE_TAILLES["plein"])
    if not (isinstance(detail, list) and len(detail) == 2 and all(_num(v) for v in detail)):
        errors.append("ouverture : mode c, « detail » [x, y] (pixels de la scène) attendu")
    elif not (0 <= detail[0] <= largeur and 0 <= detail[1] <= hauteur):
        errors.append(f"ouverture : « detail » {detail} hors de la scène ({largeur} x {hauteur})")
    zoom = ouv.get("zoom", OUVERTURE_ZOOM_C_DEFAUT)
    if not (_num(zoom) and OUVERTURE_ZOOM_C[0] <= zoom <= OUVERTURE_ZOOM_C[1]):
        errors.append(f"ouverture : « zoom » entre {OUVERTURE_ZOOM_C[0]} et {OUVERTURE_ZOOM_C[1]}")
    retour = ouv.get("retour", OUVERTURE_RETOUR_C_DEFAUT)
    if not (_num(retour) and retour > 0):
        errors.append("ouverture : « retour » (s) positif attendu")
    elif retour > plan1["a"] + TOLERANCE:
        errors.append(f"ouverture : « retour » à {retour} s, au-delà du 1er plan (fin à {plan1['a']} s)")
    return errors


def _validate_phrase(ouv: dict, sortie: float) -> list[str]:
    """Ouverture « accroche » : la phrase écrite doit tenir sur deux lignes et rester lisible."""
    if "phrase" not in ouv:
        return []
    phrase = ouv["phrase"]
    if not isinstance(phrase, str) or not PHRASE_MOTS[0] <= len(phrase.split()) <= PHRASE_MOTS[1]:
        return [f"ouverture : « phrase » de {PHRASE_MOTS[0]} à {PHRASE_MOTS[1]} mots"]
    if sortie and sortie < PHRASE_LECTURE_S:
        return [
            f"ouverture : « sortie » à {sortie} s, la phrase n'a pas le temps d'être lue "
            f"(au moins {PHRASE_LECTURE_S} s)"
        ]
    return []


def validate(m: dict, fin_voix: float, banque: dict | None = None) -> list[str]:
    """Problèmes de la fiche, en français ; liste vide si elle est bonne. `banque` : index des sons de assets/sfx."""
    errors = []
    ouv = m.get("ouverture")
    sortie = 0.0
    if not isinstance(ouv, dict):
        errors.append("ouverture manquante : {\"mots\": [...], \"sortie\": 0.9}")
    else:
        mots = ouv.get("mots")
        if "mode" not in ouv and not (
            isinstance(mots, list) and 1 <= len(mots) <= 3 and all(isinstance(w, str) for w in mots)
        ):
            errors.append("ouverture : 1 à 3 mots (règle d'ouverture)")
        if not _num(ouv.get("sortie")):
            errors.append("ouverture : « sortie » (s) manquante")
        else:
            sortie = ouv["sortie"]
        premier = (m.get("plans") or [None])[0]
        errors += _validate_mode(ouv, premier) if "mode" in ouv else _validate_phrase(ouv, sortie)
    outil_des_zero = isinstance(ouv, dict) and "mode" in ouv
    errors += _validate_extras(m)
    if m.get("micro") is not None and (not isinstance(m["micro"], str) or m["micro"] not in MICROS):
        errors.append(f"micro inconnu : {m['micro']!r} (connus : {', '.join(sorted(MICROS))})")
    errors += _validate_sons(m, fin_voix, banque or {})
    plans = m.get("plans") or []
    errors += _validate_durees_transitions(plans) + _validate_variete(plans)
    if not plans:
        errors.append("aucun plan")
        return errors
    cursor = 0.0
    for i, p in enumerate(plans, 1):
        if not isinstance(p, dict) or not _num(p.get("de")) or not _num(p.get("a")):
            errors.append(f"plan {i} : {{\"de\": s, \"a\": s, \"mode\": …}} attendu")
            continue
        de, a, mode = p["de"], p["a"], p.get("mode")
        if mode == "A" and not p.get("scene") and (de >= sortie or outil_des_zero):
            errors.append(f"plan {i} : format A sans scène (zone haute vide) hors de l'ouverture")
        if mode not in MODES:
            errors.append(f"plan {i} : mode « {mode} » inconnu ({', '.join(sorted(MODES))})")
        if a <= de:
            errors.append(f"plan {i} : fin avant le début ({de} -> {a})")
        if abs(de - cursor) > TOLERANCE:
            errors.append(f"plan {i} : trou ou chevauchement, commence à {de} s au lieu de {cursor} s")
        if mode == "plein" and not p.get("scene"):
            errors.append(f"plan {i} : plein sans scène (utiliser « visage »)")
        errors += _validate_gestes(p, i)
        if p.get("scene") and not _safe_rel(p["scene"]):
            errors.append(f"plan {i} : chemin de scène interdit « {p['scene']} » (relatif au dossier du reel)")
        cursor = a
    if cursor + TOLERANCE < fin_voix:
        errors.append(f"les plans s'arrêtent à {cursor} s, avant le carton ({fin_voix} s)")
    return errors


def default_fin_voix(words: list[dict]) -> float:
    return words[-1]["endMs"] / 1000 + FIN_MARGE if words else 0.0


def build_props(m: dict, reel_id: str, words: list[dict], face_frames: int, scene_frames: dict[str, int],
                attaques: dict[str, float] | None = None, decalages: dict[int, int] | None = None) -> dict:
    """Props de la composition Reel : chemins dans public/, nombre d'images, mots calés, sons avancés de leur attaque.

    `attaques` : secondes de choc de chaque son (mesurées sur le fichier joué). Le son part `attaque` s avant sa fiche,
    pour que le choc tombe sur l'image. Un son avancé avant 0 s part à 0 s.
    `decalages` : indice de plan A -> décalage du visage en px (cadrage.py), écrit en « decalageVisage ».
    """
    props = copy.deepcopy(m)
    base = f"reels/{reel_id}"
    props["face"] = f"{base}/face.mp4"
    props["faceFrames"] = face_frames
    props["mots"] = words
    props.setdefault("finVoix", default_fin_voix(words))
    # Remotion fusionne ces props avec les defaultProps de la composition (le reel lait) : un champ absent
    # reprendrait la voix, le bandeau ou les sons du lait. Chaque champ optionnel est donc écrit.
    props.setdefault("voix", f"{base}/{VOIX_FICHIER}")
    props.setdefault("premiereImage", 0)
    props.setdefault("fin", {})
    for key in ("volets", "bandeaux"):
        props.setdefault(key, [])
    avance = attaques or {}
    sons = [(max(0.0, round(t - avance.get(nom, 0.0), 3)), nom) for t, nom in m.get("sons") or []]
    props["sons"] = [[t, nom] for t, nom in sons if not est_banque(nom)]
    props["sonsBanque"] = [{"at": t, "src": f"{BANQUE_DOSSIER}/{nom}.mp3"} for t, nom in sons if est_banque(nom)]
    # le carton naît sur le dernier plan : s'il s'arrête avant la fin du carton, l'aplat grandit sur du noir
    last = props["plans"][-1]
    last["a"] = max(last["a"], round(props["finVoix"] + CARTON, 3))
    for i, decalage in (decalages or {}).items():
        props["plans"][i]["decalageVisage"] = decalage
    for p in props["plans"]:
        if p.get("scene"):
            p["frames"] = scene_frames[p["scene"]]
            p["scene"] = f"{base}/{p['scene'].replace(chr(92), '/')}"
    return props


# --- mastering et contrôles ------------------------------------------------

def parse_loudnorm(stderr: str) -> dict:
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr)
    if not blocks:
        raise ValueError("mesure loudnorm introuvable dans la sortie de ffmpeg")
    m = json.loads(blocks[-1])
    if not math.isfinite(float(m["input_i"])):
        raise ValueError("son muet : loudnorm ne peut pas normaliser (voix absente du rendu ?)")
    return m


def gain_max(crete_dbfs: float) -> float:
    """Gain (dB) au-delà duquel le limiteur écraserait plus de LIMITE_MAX_DB sur les crêtes."""
    return PLAFOND_DBFS + LIMITE_MAX_DB - crete_dbfs


def gain_master(lufs: float, crete_dbfs: float) -> float:
    """Gain (dB) vers LUFS, borné pour que le limiteur n'écrase pas plus de LIMITE_MAX_DB sur les crêtes."""
    return min(LUFS - lufs, gain_max(crete_dbfs))


def held_plans(plans: list[dict], fin_voix: float, fps: int = 30) -> list[str]:
    """Plans dont la scène s'arrête avant la coupe : le montage tient la dernière image, ça se voit comme un gel.

    Le dernier plan est jugé jusqu'au début du carton seulement (le carton le recouvre ensuite).
    """
    out = []
    for i, p in enumerate(plans):
        if not p.get("scene"):
            continue
        end = min(p["a"], fin_voix) if i == len(plans) - 1 else p["a"]
        offset = round((p["de"] - p.get("t0", p["de"])) * fps)
        held = round(end * fps) - round(p["de"] * fps) - (p["frames"] - 1 - offset)
        if held > HOLD_TOLERANCE:
            out.append(f"plan {i} ({p['de']}-{p['a']} s) : scène trop courte de {held} images, dernière image tenue")
    return out


def _doubled_sound(t: float, nom: str, sortie: float | None) -> str | None:
    if nom in SONS_DU_CARTON:
        return "le carton"
    ecart = abs(t) if sortie is None else min(abs(t), abs(t - sortie))
    if nom == "ouverture" or (nom == "transition" and ecart < SON_ECART_DOUBLON):
        return "l'ouverture"
    return None


def sound_doubles(sons: list[list], sortie: float | None) -> list[str]:
    """Sons déjà joués par l'ouverture ou le carton : le coup sonne deux fois."""
    return [f"son « {nom} » à {t} s : {qui} le joue déjà"
            for t, nom in sons if (qui := _doubled_sound(t, nom, sortie))]


def sound_density_errors(sons: list[list], fin_voix: float) -> list[str]:
    """Plafond de densité et répétition d'un même fichier.

    Sur une fenêtre de DENSITE_FENETRE s (ou sur tout le reel s'il est plus court, au prorata), au plus
    DENSITE_SONS_MAX sons. Un son ne doit porter qu'un événement visible : le silence est permis, les trous aussi.
    """
    errors = []
    horizon = min(DENSITE_FENETRE, fin_voix) if fin_voix > 0 else DENSITE_FENETRE
    plafond = max(1, math.floor(horizon * DENSITE_SONS_MAX / DENSITE_FENETRE))
    instants = sorted(t for t, _ in sons)
    for debut in instants:
        n = sum(1 for t in instants if debut <= t < debut + horizon)
        if n > plafond:
            errors.append(
                f"trop de sons : {n} entre {debut:.1f} et {debut + horizon:.1f} s "
                f"(plafond {plafond} par {horizon:.1f} s)"
            )
            break
    for nom, n in Counter(nom for _, nom in sons).items():
        if n > SON_PAR_FICHIER_MAX:
            errors.append(f"« {nom} » joué {n} fois (maximum {SON_PAR_FICHIER_MAX} par reel)")
    return errors


def gain_banque(lufs_m: float, pic_db: float) -> float:
    """Gain (dB) qui ramène un son de banque au volume perçu visé, sans dépasser la crête maximale."""
    return min(BANQUE_LUFS_M_CIBLE - lufs_m, BANQUE_PIC_MAX - pic_db)


def lufs_momentane_max(path: Path) -> float:
    """Volume perçu maximal (LUFS momentané, fenêtre 400 ms) ; le son est prolongé de silence pour la remplir."""
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "apad=pad_dur=0.5,ebur128", "-f", "null", "-"],
        capture_output=True, encoding="utf-8", errors="replace", check=True,
    )
    valeurs = [float(v) for v in re.findall(r" M:\s*(-?[\d.]+)", r.stderr)]
    if not valeurs:
        raise ValueError(f"{path} : volume momentané introuvable dans la sortie de ffmpeg")
    return max(valeurs)


def load_banque() -> dict[str, dict]:
    """Index des sons de assets/sfx (id -> entrée) ; vide si tools/sfx_index.py n'a pas encore tourné."""
    import sfx_index  # importé ici : python -I ne met pas tools/ dans le chemin avant main()

    if not sfx_index.INDEX_PATH.exists():
        return {}
    try:
        data = json.loads(sfx_index.INDEX_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{sfx_index.INDEX_PATH} : JSON invalide ({e}) : relancer tools/sfx_index.py") from e
    return {e["id"]: e for e in data["sons"]}


def _copie_banque(source: Path, dst: Path, gain_db: float) -> None:
    """Coupe le son à BANQUE_DUREE_MAX, fondu de sortie, gain `gain_db`, encodage mp3."""
    fondu_debut = BANQUE_DUREE_MAX - BANQUE_FONDU
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-vn", "-af",
         f"atrim=0:{BANQUE_DUREE_MAX},afade=t=out:st={fondu_debut}:d={BANQUE_FONDU},volume={gain_db:.2f}dB",
         "-ac", "2", "-ar", "48000", "-b:a", "128k", str(dst)],
        check=True,
    )


def copy_banque(noms: list[str], index: dict[str, dict], dossier: Path) -> None:
    """Copies mp3 normalisées des sons de banque cités par la fiche, dans studio/public/da/sfx-banque/.

    Le gain se mesure sur la copie coupée (pas sur le fichier entier) : c'est ce qui sera joué.
    """
    import sfx_index

    racine_banque, racine_copies = sfx_index.SFX_DIR.resolve(), dossier.resolve()
    for nom in noms:
        entree = index[nom]
        source = (sfx_index.SFX_DIR / entree["chemin"]).resolve()
        dst = (dossier / f"{nom}.mp3").resolve()
        if not source.is_relative_to(racine_banque):
            raise ValueError(f"son de banque hors de assets/sfx : {entree['chemin']}")
        if not dst.is_relative_to(racine_copies):
            raise ValueError(f"copie hors de {dossier} : {nom}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            essai = Path(tmp) / "essai.mp3"
            _copie_banque(source, essai, 0.0)
            gain = gain_banque(lufs_momentane_max(essai), sfx_index.mesure(essai)["pic_dbfs"])
        _copie_banque(source, dst, gain)


def sons_en_retard(sons: list[list], attaques: dict[str, float]) -> list[str]:
    """Sons dont le choc tombe avant 0 s : bornés à 0 s, ils partent après l'instant prévu."""
    return [f"son « {nom} » à {t} s, attaque {attaques[nom]} s : part avant 0 s, joué en retard"
            for t, nom in sons if t - attaques.get(nom, 0.0) < 0]


def check_times(plans: list[dict], fin_voix: float) -> list[float]:
    """Un instant au milieu de chaque plan, plus le carton de fin, sans dépasser la fin du film."""
    last = fin_voix + CARTON - CONTROL_MARGIN
    return [min(round((p["de"] + p["a"]) / 2, 3), last) for p in plans] + [fin_voix + CARTON / 2]


def zones_filter() -> str:
    red = "red@0.35:t=fill"
    return (
        f"drawbox=x=0:y={ZONE_BAS_Y}:w=iw:h=ih-{ZONE_BAS_Y}:color={red},"
        f"drawbox=x={ZONE_DROITE_X}:y={ZONE_DROITE_Y}:w=iw-{ZONE_DROITE_X}:h={ZONE_BAS_Y - ZONE_DROITE_Y}:color={red}"
    )


# --- E/S -------------------------------------------------------------------

def seekable_copy(src: Path, dst: Path) -> None:
    """Copie une scène en H.264 facile à parcourir : une image clé toutes les 15 images, sans images B.

    Les scènes animate n'ont qu'une image clé et des images B : les workers de Remotion échouent alors au hasard
    (« No frame found »). Qualité quasi sans perte (CRF 12), mêmes images.
    """
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-an", "-c:v", "libx264", "-crf", "12", "-preset", "fast",
         "-g", str(SCENE_GOP), "-bf", "0", "-pix_fmt", "yuv420p", str(dst)],
        check=True,
    )


def count_frames(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
         "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, encoding="utf-8", errors="replace", check=True,
    )
    value = out.stdout.strip().split(",")[0]  # « 309, » quand le flux porte des données annexes (rendus Remotion)
    if not value.isdigit():
        raise ValueError(f"pas de flux vidéo lisible dans {path}")
    return int(value)


def debruiter(wav: Path, dossier: Path) -> Path:
    """Souffle et ventilo retirés par DeepFilterNet (options DEBRUITAGE, décalage compensé) ; renvoie le wav."""
    if not DEEP_FILTER.exists():
        raise FileNotFoundError(
            f"DeepFilterNet introuvable : {DEEP_FILTER} (variable DEEP_FILTER pour un autre chemin)"
        )
    try:
        subprocess.run([str(DEEP_FILTER), *DEBRUITAGE, "-o", str(dossier), str(wav)], check=True,
                       capture_output=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"DeepFilterNet a échoué sur {wav} : {e.stderr.decode(errors='replace')}") from e
    sortie = dossier / wav.name
    if not sortie.exists():
        raise RuntimeError(f"DeepFilterNet n'a écrit aucun fichier : {sortie} attendu")
    return sortie


def filtre_voix(micro: str | None) -> str:
    """VOIX_TRAITEMENT, suivi de la correction du micro : MICROS[micro], ou celle du DJI par défaut."""
    return VOIX_TRAITEMENT + "," + (MICROS[micro] if micro else VOIX_CORRECTION_DJI)


def traiter_voix(src: Path, out: Path, micro: str | None = None) -> None:
    """Piste voix seule débruitée (sauf DEBRUITAGE None), traitée (filtre_voix) puis calée à VOIX_LUFS,
    wav 48 kHz mono."""
    with tempfile.TemporaryDirectory() as tmp:
        brut = Path(tmp) / "voix.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "48000", str(brut)],
                       check=True)
        propre = debruiter(brut, Path(tmp) / "dfn") if DEBRUITAGE is not None else brut
        traitee = Path(tmp) / "traitee.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(propre), "-af", filtre_voix(micro), "-ar", "48000",
                        str(traitee)], check=True)
        gain = VOIX_LUFS - float(mesure_loudnorm(traitee)["input_i"])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(traitee), "-af", chaine_voix(gain), "-ar", "48000",
                        str(out)], check=True)


def chaine_voix(gain_db: float) -> str:
    """Gain qui cale la voix à VOIX_LUFS, puis limiteur rapide sur ses rares crêtes (VOIX_PLAFOND_DBFS)."""
    return (f"volume={gain_db:.2f}dB,alimiter=limit={10 ** (VOIX_PLAFOND_DBFS / 20):.4f}:attack=1:"
            f"release={LIMITEUR_RELACHE_MS}:level=false")


def chaine_master(gain_db: float) -> str:
    """Filtre audio du mastering : gain puis limiteur rapide (plafond PLAFOND_DBFS) ; la voix est déjà traitée."""
    return (f"volume={gain_db:.2f}dB,alimiter=limit={10 ** (PLAFOND_DBFS / 20):.4f}:attack=1:"
            f"release={LIMITEUR_RELACHE_MS}:level=false,aresample=48000")


def mesure_loudnorm(path: Path) -> dict:
    probe = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", f"loudnorm=I={LUFS}:LRA={LRA}:print_format=json",
         "-f", "null", "-"],
        capture_output=True, encoding="utf-8", errors="replace", check=True,
    )
    return parse_loudnorm(probe.stderr)


def gain_sous_crete(gain_db: float, crete_obtenue_dbfs: float) -> float:
    """Gain baissé quand la crête vraie après encodage dépasse CRETE_MAX_DBFS ; inchangé sinon."""
    if crete_obtenue_dbfs <= CRETE_MAX_DBFS:
        return gain_db
    return gain_db - (crete_obtenue_dbfs - CRETE_MAX_DBFS) - CRETE_MARGE_DB


def encoder_master(src: Path, out: Path, gain_db: float) -> dict:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-c:v", "copy", "-af", chaine_master(gain_db),
         "-c:a", "aac", "-b:a", "192k", str(out)],
        check=True,
    )
    return mesure_loudnorm(out)


def master(src: Path, out: Path) -> dict:
    """Gain puis limiteur (crête PLAFOND_DBFS), image copiée telle quelle. Des passes suivantes
    corrigent le volume perdu dans le limiteur, toujours dans la limite de LIMITE_MAX_DB, puis
    une passe baisse le gain si l'AAC remonte la crête au-dessus de CRETE_MAX_DBFS.
    Renvoie le niveau et la crête."""
    m = mesure_loudnorm(src)
    lufs, crete = float(m["input_i"]), float(m["input_tp"])
    gain = gain_master(lufs, crete)
    for passe in range(MASTER_PASSES):
        obtenu = encoder_master(src, out, gain)
        manque = LUFS - float(obtenu["input_i"])
        gain_suivant = min(gain + manque, gain_max(crete))   # gain_master bornait à la cible : rien n'était rattrapé
        if manque < 0.3 or gain_suivant <= gain + 0.1 or passe == MASTER_PASSES - 1:
            break  # dernière passe : pas de gain suivant sans réencodage
        gain = gain_suivant
    gain_corrige = gain_sous_crete(gain, float(obtenu["input_tp"]))
    if gain_corrige != gain:
        gain = gain_corrige
        obtenu = encoder_master(src, out, gain)
    bilan = {"lufs": float(obtenu["input_i"]), "crete_dbfs": float(obtenu["input_tp"]), "gain_db": round(gain, 2)}
    print(f"mastering : {bilan['lufs']:.1f} LUFS (visé {LUFS}), crête {bilan['crete_dbfs']:.1f} dB, "
          f"gain {bilan['gain_db']:+.1f} dB")
    return bilan


def controls(final: Path, times: list[float], out_dir: Path, duration: float) -> None:
    """Images clés avec les zones masquées teintées."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(times, 1):
        png = out_dir / f"zones-{i:02d}.png"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(final), "-frames:v", "1",
             "-vf", zones_filter(), str(png)],
            check=True,
        )
        if not png.exists():
            print(f"image de contrôle non produite à {t:.2f} s", file=sys.stderr)


def render(props_path: Path, out: Path) -> None:
    npx = shutil.which("npx")
    if npx is None:
        raise FileNotFoundError("npx introuvable (Node.js)")
    from verrou_rendu import lancer_rendu  # tue l'arbre de processus si le délai est dépassé

    cmd = [npx, "remotion", "render", "Reel", str(out), f"--props={props_path}", "--log=error",
           f"--concurrency={RENDER_CONCURRENCY}"]
    for attempt in range(1, RENDER_ATTEMPTS + 1):
        try:
            lancer_rendu(cmd, STUDIO, DELAI_RENDU)
            return
        except subprocess.CalledProcessError:
            if attempt == RENDER_ATTEMPTS:
                raise
            print(f"rendu Remotion échoué (essai {attempt}/{RENDER_ATTEMPTS}), nouvel essai", file=sys.stderr)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossiers", type=Path, nargs="+")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I : tools/ n'est pas dans le chemin
    import controle  # importé ici : controle importe assemble

    code = 0
    for folder in args.dossiers:  # à la file : deux rendus Remotion simultanés échouent
        print(f"== {folder.name}")
        try:
            if assemble_one(folder.resolve()) != 0:
                code = 1
                continue
        except (subprocess.SubprocessError, ValueError, OSError, RuntimeError) as err:
            print(f"{folder.name} : {err}", file=sys.stderr)
            if not isinstance(err, subprocess.SubprocessError):
                traceback.print_exc()  # un vrai bug ne doit pas se cacher derrière le message
            code = 1
            continue
        code = controle.main([str(folder)]) or code
    return code


def sound_path(nom: str, public: Path) -> Path:
    """Fichier joué par Remotion pour un son de la fiche (copie de banque incluse)."""
    if est_banque(nom):
        return public / BANQUE_DOSSIER / f"{nom}.mp3"
    dossier = "sfx" if nom in SONS_KIT_D else "sfx-plus"
    return STUDIO / "public" / "da" / dossier / f"{nom}.mp3"


def prepare_sons(m: dict, index: dict[str, dict]) -> dict[str, float]:
    """Copie les sons de banque cités, puis mesure l'attaque de chaque son réellement joué."""
    import sfx_index

    noms = sorted({nom for _, nom in m.get("sons") or []})
    copy_banque([n for n in noms if est_banque(n)], index, STUDIO / "public" / BANQUE_DOSSIER)
    return {nom: sfx_index.mesure(sound_path(nom, STUDIO / "public"))["attaque"] for nom in noms}


def assemble_one(folder: Path) -> int:
    work = folder / "work"
    needed = [folder / "montage.json", work / "words.json", work / "cut_eyes.mp4"]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        print("fichiers manquants : " + ", ".join(missing), file=sys.stderr)
        return 1

    m = json.loads((folder / "montage.json").read_text(encoding="utf-8"))
    words = json.loads((work / "words.json").read_text(encoding="utf-8"))
    fin_voix = m.get("finVoix", default_fin_voix(words))
    index = load_banque()
    errors = validate(m, fin_voix, banque=index)
    if errors:
        print("montage.json à corriger :\n- " + "\n- ".join(errors), file=sys.stderr)
        return 1

    reel_id = folder.name
    public = PUBLIC_REELS / reel_id
    if not REEL_ID.fullmatch(reel_id) or public.resolve().parent != PUBLIC_REELS.resolve():
        print(f"nom de dossier de reel refusé : « {reel_id} » (lettres, chiffres, - . _)", file=sys.stderr)
        return 1
    scenes = sorted({p["scene"] for p in m["plans"] if p.get("scene")})
    absent = [str(folder / s) for s in scenes if not (folder / s).exists()]
    if absent:
        print("scènes manquantes : " + ", ".join(absent), file=sys.stderr)
        return 1

    if public.exists():
        shutil.rmtree(public)  # copie de travail régénérée à chaque assemblage
    public.mkdir(parents=True)
    shutil.copy2(work / "cut_eyes.mp4", public / "face.mp4")
    traiter_voix(work / "cut_eyes.mp4", public / VOIX_FICHIER, m.get("micro"))
    scene_frames = {}
    for scene in scenes:
        dst = public / scene
        dst.parent.mkdir(parents=True, exist_ok=True)
        seekable_copy(folder / scene, dst)
        scene_frames[scene] = count_frames(dst)

    attaques = prepare_sons(m, index)
    for alerte in sons_en_retard(m.get("sons") or [], attaques):
        print(f"ATTENTION {alerte}", file=sys.stderr)
    import cadrage  # importé ici : mediapipe est lourd et absent sous python -I

    try:
        decalages, alertes_cadrage = cadrage.decalages_plans(work / "cut_eyes.mp4", m["plans"])
    except ImportError as err:  # mediapipe absent (python -I) : décalage par défaut, controle.py le signalera
        decalages, alertes_cadrage = {}, [f"cadrage du visage non mesuré ({err}) : lancer sans -I"]
    for alerte in alertes_cadrage:
        print(f"ATTENTION {alerte}", file=sys.stderr)
    props = build_props(m, reel_id, words, count_frames(work / "cut_eyes.mp4"), scene_frames, attaques, decalages)
    for warning in held_plans(props["plans"], props["finVoix"]):
        print(f"ATTENTION {warning}", file=sys.stderr)
    props_path = work / "props.json"
    props_path.write_text(json.dumps(props, ensure_ascii=False, indent=1), encoding="utf-8")
    brut, final = work / "brut.mp4", folder / "final.mp4"
    from verrou_rendu import verrou  # un seul Remotion à la fois ; attend la fin d'une autre scène

    with verrou():
        render(props_path, brut)
    master(brut, final)
    controls(final, check_times(props["plans"], props["finVoix"]), work / "controle", props["finVoix"] + CARTON)
    print(f"reel : {final}\ncontrôles : {work / 'controle'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
