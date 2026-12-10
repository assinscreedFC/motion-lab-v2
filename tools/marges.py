"""Marges des scènes, mesurées sur le rendu (zones masquées par les réseaux) :
contenu dans x 85-995, y 260-1520, x <= 960 sous y 960.

Le contenu est ce qui s'écarte de la couleur du fond, lue sur les bords de la scène. Une ligne qui touche les deux bords
est du décor (sol, rail, mur). Un objet qui sort du cadre traverse la marge : seul un débordement tenu sur au moins
MIN_TENU mesures compte. Déclarations dans montage.json, toujours avec la raison :
  "margesIgnore": [[de, a, "raison"]]              plage non mesurée (gros plan du visage, par exemple) ;
  "margesIgnore": [[de, a, "raison", "panneaux"]]  décor qui déborde (capture n8n) : seuls les panneaux clairs comptent.

Usage : python -I tools/marges.py <dossier_du_reel> [...]
"""
import itertools
import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import numpy as np

DELAI_ANALYSE = 600  # s : ffmpeg bloqué, on abandonne ; compte aussi le temps de mesure côté consommateur
W, H = 1080, 1920
ECHELLE = 2  # mesure à mi-définition : ±2 px, assez pour une marge
IMAGES_PAR_S = 5
PAS = 1 / IMAGES_PAR_S
MARGE_G, MARGE_D = 85, 995
HAUT = 260
BAS = 1520
DROITE_BASSE_X, DROITE_BASSE_Y = 960, 960
ZONE_A = 940  # bas de la zone de scène en format A, au-dessus du sous-titre posé sur la couture
BORD = 40  # px : bandes latérales où se lit la couleur du fond
BORD_DECOR = 8  # px : un trait présent dans ces deux bandes traverse le cadre, c'est du décor
LARGEUR_SOL = 0.7  # part de la largeur du cadre
EPAISSEUR_SOL = 10  # px : au-delà, c'est un panneau, même très large
SEUIL_PANNEAU = 215  # /255 sur le canal le plus faible : blanc ou presque
MIN_PIXELS_PANNEAU = 40  # pixels (mesure) par colonne ou ligne : une fiche, pas le libellé d'un nœud
SEUIL_ECART = 70  # /255, sur papier : les hachures légères du décor restent sous ce seuil, l'encre le dépasse
SEUIL_ECART_SOMBRE = 26  # /255, sur fond sombre : voit une carte sombre, reste au-dessus des points de n8n
FOND_SOMBRE = 80  # luminosité sous laquelle le fond est sombre
MIN_PIXELS = 3  # pixels (mesure) par colonne ou ligne : un filet de 6 px compte, le bruit de compression non
TOLERANCE = 2  # px
MIN_TENU = 3  # mesures consécutives, soit 0,4 s
ENTREES = {"recul": 0.45, "centre": 0.5, "fenetre": 0.45, "montee": 0.5, "cote": 0.45, "glisse": 0.4, "deplie": 0.35}
SENS_MIN = {"gauche", "haut"}  # côtés où le pire est la plus petite valeur


def fond(image: np.ndarray) -> np.ndarray:
    """Couleur dominante, à 8 niveaux près."""
    q = (image.reshape(-1, 3) >> 3).astype(np.int64)
    code = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    dominant = int(np.bincount(code).argmax())
    return np.array([dominant // 1024, (dominant // 32) % 32, dominant % 32], dtype=np.int16) * 8 + 4


def _bornes(presents: np.ndarray) -> tuple[int, int] | None:
    """Premier et dernier index où `presents` est vrai, à la définition du reel."""
    idx = np.flatnonzero(presents)
    return (int(idx[0]) * ECHELLE, int(idx[-1]) * ECHELLE) if idx.size else None


def _masque_contenu(scene: np.ndarray, panneaux: bool) -> np.ndarray:
    """Pixels de contenu, sans les lignes de décor qui traversent tout le cadre."""
    if panneaux:
        return scene.min(axis=2) > SEUIL_PANNEAU
    # le fond se lit sur les bords : un grand panneau peut couvrir plus de surface que lui
    bords = np.concatenate([scene[:, :BORD // ECHELLE], scene[:, -BORD // ECHELLE:]], axis=1)
    couleur = fond(bords)
    seuil = SEUIL_ECART_SOMBRE if couleur.mean() < FOND_SOMBRE else SEUIL_ECART
    masque = np.abs(scene.astype(np.int16) - couleur).max(axis=2) > seuil
    bord = BORD_DECOR // ECHELLE
    traverse = masque[:, :bord].any(axis=1) & masque[:, -bord:].any(axis=1)
    return masque & ~(traverse | _traits_de_sol(masque))[:, None]


def _traits_de_sol(masque: np.ndarray) -> np.ndarray:
    """Lignes d'un trait mince et presque aussi large que le cadre : un sol qui s'arrête avant le bord,
    pas un panneau."""
    large = masque.sum(axis=1) >= LARGEUR_SOL * masque.shape[1]
    sol = np.zeros(len(large), dtype=bool)
    i = 0
    while i < len(large):
        if not large[i]:
            i += 1
            continue
        fin = i
        while fin < len(large) and large[fin]:
            fin += 1
        sol[max(0, i - 1):fin + 1] = fin - i <= EPAISSEUR_SOL // ECHELLE
        i = fin
    return sol


def debordements(image: np.ndarray, mode: str, panneaux: bool = False) -> dict[str, int]:
    """Côtés franchis par le contenu d'une image (mi-définition) : {côté: position atteinte, en px du reel}."""
    zone = ZONE_A if mode == "A" else H
    masque = _masque_contenu(image[:zone // ECHELLE], panneaux)
    minimum = MIN_PIXELS_PANNEAU if panneaux else MIN_PIXELS
    out: dict[str, int] = {}
    colonnes = _bornes(masque.sum(axis=0) >= minimum)
    lignes = _bornes(masque.sum(axis=1) >= minimum)
    if colonnes:
        if colonnes[0] < MARGE_G - TOLERANCE:
            out["gauche"] = colonnes[0]
        if colonnes[1] > MARGE_D + TOLERANCE:
            out["droite"] = colonnes[1]
    if lignes:
        if lignes[0] < HAUT - TOLERANCE:
            out["haut"] = lignes[0]
        if mode != "A" and lignes[1] > BAS + TOLERANCE:
            out["bas"] = lignes[1]
    if mode != "A":
        y1, y2 = DROITE_BASSE_Y // ECHELLE, BAS // ECHELLE
        bas_droit = _bornes(masque[y1:y2].sum(axis=0) >= minimum)
        if bas_droit and DROITE_BASSE_X + TOLERANCE < bas_droit[1] <= MARGE_D + TOLERANCE:
            out["droite basse"] = bas_droit[1]
    return out


def tenus(mesures: list[dict[str, int]], temps: list[float]) -> dict[str, tuple[int, float]]:
    """Pire position de chaque côté franchi sur au moins MIN_TENU mesures de suite : {côté: (position, instant)}."""
    out: dict[str, tuple[int, float]] = {}
    for cote in {c for m in mesures for c in m}:
        serie: list[tuple[int, float]] = []
        for m, t in [*zip(mesures, temps), ({}, 0.0)]:
            if cote in m:
                serie.append((m[cote], t))
                continue
            if len(serie) >= MIN_TENU:
                pire = (min if cote in SENS_MIN else max)(serie, key=lambda s: s[0])
                ancien = out.get(cote)
                meilleur = ancien is None or (pire[0] < ancien[0] if cote in SENS_MIN else pire[0] > ancien[0])
                if meilleur:
                    out[cote] = pire
            serie = []
    return out


def plans_a_mesurer(plans: list[dict], ignores: list, fin_voix: float = float("inf")) -> list[tuple[int, float, float]]:
    """(index, début, fin) des plans à scène, sans leur transition d'entrée, le carton de fin ni les plans ignorés."""
    for ignore in ignores:
        bornes = len(ignore) >= 3 and all(isinstance(b, (int, float)) for b in ignore[:2])
        valide = (bornes and len(ignore) in (3, 4) and str(ignore[2]).strip()
                  and (len(ignore) == 3 or ignore[3] == "panneaux"))
        if not valide:
            raise ValueError(f"margesIgnore mal formé {ignore!r} : [de, a, \"raison\"] ou [..., \"panneaux\"] attendu")
    sautes = [ig for ig in ignores if len(ig) == 3]
    out = []
    for i, p in enumerate(plans):
        if not p.get("scene"):
            continue
        de = p["de"] + ENTREES.get(p.get("entree"), 0.0) + 2 * PAS
        fin = min(p["a"], fin_voix)
        if de < fin and not any(ig[0] <= p["de"] and fin <= ig[1] for ig in sautes):
            out.append((i, de, fin))
    return out


def panneaux_a(t: float, ignores: list) -> bool:
    """Vrai si l'instant est déclaré décor débordant : seuls les panneaux clairs y comptent."""
    return any(len(ig) == 4 and ig[0] <= t <= ig[1] for ig in ignores)


def _images(video: Path, de: float, a: float) -> Iterator[tuple[np.ndarray, float]]:
    """Images du plan (échantillonnées à IMAGES_PAR_S) et leur instant, lues en flux : une seule image en mémoire."""
    largeur, hauteur = W // ECHELLE, H // ECHELLE
    taille = largeur * hauteur * 3
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{de:.3f}", "-t", f"{a - de:.3f}", "-i", str(video),
           "-vf", f"fps={IMAGES_PAR_S},scale={largeur}:{hauteur}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    expire = threading.Event()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        def tuer() -> None:
            expire.set()
            try:
                proc.kill()
            except OSError:
                pass  # déjà terminé

        minuteur = threading.Timer(DELAI_ANALYSE, tuer)
        minuteur.start()
        try:
            for k in itertools.count():
                brut = proc.stdout.read(taille)
                if len(brut) < taille:
                    break
                yield np.frombuffer(brut, np.uint8).reshape(hauteur, largeur, 3), de + k * PAS
            proc.wait()
        except BaseException:
            proc.kill()  # générateur abandonné ou erreur : pas de ffmpeg orphelin
            raise
        finally:
            minuteur.cancel()
    if expire.is_set():
        raise subprocess.TimeoutExpired(cmd, DELAI_ANALYSE)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _dans_ignore(t: float, ignores: list) -> bool:
    return any(len(ig) == 3 and ig[0] <= t <= ig[1] for ig in ignores)


def controle_marges(video: Path, plans: list[dict], ignores: list, fin_voix: float = float("inf")) -> list[str]:
    """Une ligne par plan dont le contenu sort des marges."""
    out = []
    for i, de, a in plans_a_mesurer(plans, ignores, fin_voix):
        p = plans[i]
        temps, mesures = [], []
        for img, t in _images(video, de, a):  # une image à la fois : seules les mesures restent en mémoire
            temps.append(t)
            mesures.append({} if _dans_ignore(t, ignores) else debordements(img, p["mode"], panneaux_a(t, ignores)))
        franchis = tenus(mesures, temps)
        if franchis:
            detail = ", ".join(f"{c} {v} à {t:.1f} s" for c, (v, t) in sorted(franchis.items()))
            out.append(f"plan {i + 1} {p['scene']} ({p['de']}-{p['a']} s) hors marges : {detail}")
    return out


def lire_ignores(folder: Path) -> list:
    fiche = folder / "montage.json"
    return json.loads(fiche.read_text(encoding="utf-8")).get("margesIgnore") or [] if fiche.exists() else []


def main(argv: list[str]) -> int:
    code = 0
    for dossier in argv:
        folder = Path(dossier).resolve()
        props = json.loads((folder / "work" / "props.json").read_text(encoding="utf-8"))
        echecs = controle_marges(folder / "final.mp4", props["plans"], lire_ignores(folder), props["finVoix"])
        print(f"{folder.name} : marges {'ÉCHEC' if echecs else 'OK'}")
        for ligne in echecs:
            print(f"  - {ligne}")
        code = code or int(bool(echecs))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
