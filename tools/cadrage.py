"""Cadrage du visage dans la moitié basse des plans A.

Sur certains rushs, trop d'espace au-dessus de la tête ; avec le décalage fixe de 200 px, les yeux
tombaient vers y 1550, sous la ligne 1520 masquée par l'appli, menton coupé, sous-titres sur les cheveux.
On mesure la hauteur des yeux (MediaPipe) sur chaque plan A, les prises par blocs ne gardant pas le même cadre,
et on décale la vidéo pour poser les yeux à YEUX_CIBLE_A : front sous les sous-titres (y 1005),
bouche au-dessus de 1520.

Sans -I : numpy et mediapipe sont dans le site-packages utilisateur.
"""
import atexit
import functools
import statistics
import subprocess
from pathlib import Path

import numpy as np

DELAI_ANALYSE = 120  # s : ffmpeg bloqué, on abandonne
MODELE = Path(__file__).parent / "modeles" / "face_landmarker.task"
H = 1920  # hauteur du reel et de work/cut_eyes.mp4 affiché plein cadre
ZONE = 960  # haut de la moitié basse
YEUX_CIBLE_A = 1300  # px du reel : yeux posés là dans un plan A (1250 laissait le haut de la tête dépasser)
YEUX_TOLERANCE = 70  # px d'écart toléré au contrôle (une prise qui bouge un peu dans le plan)
DECALAGE_DEFAUT = 200  # px, ancien décalage fixe (Reel.tsx FACE_OFFSET_A), gardé si aucun visage n'est trouvé
ECHANTILLONS = 5  # images mesurées par plan
BORD_PLAN = 0.2  # s ignorées au début et à la fin du plan (transitions)
LARGEUR_MESURE, HAUTEUR_MESURE = 540, 960
COINS_YEUX = (33, 263)  # coins extérieurs des yeux dans le maillage MediaPipe


def instants_mesure(de: float, a: float, n: int = ECHANTILLONS) -> list[float]:
    """`n` instants répartis dans le plan, hors de ses bords."""
    debut, fin = de + BORD_PLAN, a - BORD_PLAN
    if fin <= debut:
        return [round((de + a) / 2, 3)]
    pas = (fin - debut) / (n - 1) if n > 1 else 0.0
    return [round(debut + i * pas, 3) for i in range(n)]


def _image(video: Path, t: float) -> np.ndarray | None:
    brut = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
         "-vf", f"scale={LARGEUR_MESURE}:{HAUTEUR_MESURE}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True, timeout=DELAI_ANALYSE).stdout
    if len(brut) != LARGEUR_MESURE * HAUTEUR_MESURE * 3:
        return None
    return np.frombuffer(brut, np.uint8).reshape(HAUTEUR_MESURE, LARGEUR_MESURE, 3)


@functools.cache
def _detecteur():
    """FaceLandmarker créé une seule fois par processus."""
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODELE)), num_faces=1)
    return vision.FaceLandmarker.create_from_options(options)

def _liberer() -> None:
    """Ferme le détecteur s'il a été créé (sinon __del__ trace une erreur à l'arrêt de l'interpréteur)."""
    if _detecteur.cache_info().currsize:
        _detecteur().close()
    _detecteur.cache_clear()


atexit.register(_liberer)


def hauteur_yeux(video: Path, de: float, a: float) -> float | None:
    """Hauteur médiane des yeux (px du cadre 1080x1920) pendant le plan ; None si aucun visage n'est trouvé."""
    import mediapipe as mp

    det = _detecteur()
    hauteurs = []
    for t in instants_mesure(de, a):
        img = _image(video, t)
        if img is None:
            continue
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        if res.face_landmarks:
            points = res.face_landmarks[0]
            hauteurs.append(sum(points[i].y for i in COINS_YEUX) / len(COINS_YEUX) * H)
    return statistics.median(hauteurs) if hauteurs else None


def decalage_visage(y_yeux: float) -> int:
    """Décalage vers le haut (px) de la vidéo du visage dans la moitié basse pour poser les yeux à YEUX_CIBLE_A,
    borné pour que la vidéo couvre toute la moitié basse."""
    return int(min(max(round(y_yeux - (YEUX_CIBLE_A - ZONE)), 0), H - ZONE))


def yeux_a_l_ecran(y_yeux: float, decalage: int) -> float:
    """Hauteur des yeux dans le reel pour un plan A décalé de `decalage`."""
    return ZONE + y_yeux - decalage


def decalages_plans(video: Path, plans: list[dict]) -> tuple[dict[int, int], list[str]]:
    """Décalage de chaque plan A (indice -> px) et alertes pour les plans sans visage trouvé."""
    decalages, alertes = {}, []
    for i, p in enumerate(plans):
        if p.get("mode") != "A":
            continue
        y = hauteur_yeux(video, p["de"], p["a"])
        if y is None:
            alertes.append(f"plan {i + 1} ({p['de']}-{p['a']} s) : visage introuvable, décalage par défaut")
            decalages[i] = DECALAGE_DEFAUT
        else:
            decalages[i] = decalage_visage(y)
    return decalages, alertes


def controle_cadrage(video: Path, plans: list[dict], fin: float | None = None) -> list[str]:
    """Échecs : plan A dont les yeux sortent de YEUX_CIBLE_A ± YEUX_TOLERANCE (ou sans visage), avec le décalage
    écrit dans props.json. `fin` : fin de la voix ; le dernier plan, prolongé sous le carton dans props.json, est
    mesuré sur les mêmes bornes qu'à l'assemblage."""
    echecs = []
    for i, p in enumerate(plans):
        if p.get("mode") != "A":
            continue
        y = hauteur_yeux(video, p["de"], min(p["a"], fin) if fin is not None else p["a"])
        if y is None:
            echecs.append(f"plan A {i + 1} ({p['de']} s) : visage introuvable dans la moitié basse")
            continue
        ecran = yeux_a_l_ecran(y, p.get("decalageVisage", DECALAGE_DEFAUT))
        if abs(ecran - YEUX_CIBLE_A) > YEUX_TOLERANCE and decalage_visage(y) in (0, H - ZONE):
            echecs.append(f"plan A {i + 1} ({p['de']} s) : yeux à y {ecran:.0f}, visage trop près du bord du rush "
                          "pour être recadré : plan visage ou plein plutôt que A")
        elif abs(ecran - YEUX_CIBLE_A) > YEUX_TOLERANCE:
            echecs.append(f"plan A {i + 1} ({p['de']} s) : yeux à y {ecran:.0f} (visé {YEUX_CIBLE_A} ± "
                          f"{YEUX_TOLERANCE}) : visage trop bas ou trop haut, relancer assemble.py")
    return echecs
