"""Clignements juste après un saut de prise : détection et avance de la prise.

Les clignements sont fréquents en début de prise. Un saut de prise (jonction de deux plages de `cuts.json`) visible
à l'écran (plan A ou visage) suivi d'un clignement dans les 0,2 s se lit comme un raté.

Correction neutre pour le montage : la prise démarre plus tôt dans le rush, sur un silence où les yeux
sont ouverts, et la plage précédente perd autant à sa fin (dans son silence après le dernier mot). Tous les
mots, plans et sons gardent leurs temps ; seul l'instant du saut recule.

Au dérush (pas encore de montage.json ni de words.json) : tous les sauts de prise sont vérifiés et le silence retirable
se mesure sur le son du rush. C'est l'étape « clignements » de tools/reel.py, entre le dérush et le calage des mots ;
les sauts qui restent fautifs sont listés dans work/clignements.txt : pas de coupe de plan vers le visage sur eux.
Après le montage : seuls les sauts où le visage est à l'écran (plan A ou visage).

    python tools/clignements.py reels/<a> [reels/<b> ...]            # rapport
    python tools/clignements.py reels/<a> --appliquer [--rendre]     # réécrit cuts.json (sauvegarde), re-rend cut.mp4
Sans -I : numpy et mediapipe sont dans le site-packages utilisateur.
"""
import argparse
import atexit
import functools
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FPS = 30
DELAI_ANALYSE = 120  # s : ffmpeg bloqué, on abandonne
MODELE = Path(__file__).parent / "modeles" / "face_landmarker.task"
SEUIL_FERME = 0.45        # score « eyeBlink » (max des deux yeux) au-dessus duquel l'œil compte comme fermé
DELAI_MIN = 0.2           # un clignement qui commence au moins 0,2 s après le saut passe
AVANCE_MAX = 0.6          # on ne recule pas une prise de plus de 0,6 s
SILENCE_DB = -45.0        # crête RMS (fenêtres de 50 ms) sous laquelle le rush est muet
MARGE_APRES_MOT = 0.15    # silence gardé après le dernier mot de la plage précédente
FENETRE_AVANT = 0.8       # analyse du rush avant le début de la prise
FENETRE_APRES = 0.4
LARGEUR, HAUTEUR = 540, 960
VISAGE_VISIBLE = {"A", "visage"}


@dataclass(frozen=True)
class Saut:
    index: int            # indice de la plage qui commence au saut
    t: float              # instant du saut dans cut.mp4
    debut_rush: float     # début de la plage dans le rush
    fin_rush_prec: float  # fin de la plage précédente dans le rush


@dataclass(frozen=True)
class Choix:
    saut: Saut
    defaut: bool
    avance: float          # secondes de rush ajoutées avant la prise (0 = rien à faire)
    raison: str


def ferme_dans_delai(scores: list[float]) -> int | None:
    """Première image à l'œil fermé dans les DELAI_MIN s après une coupe (scores depuis la coupe), sinon None."""
    if not scores:
        raise ValueError("aucune image mesurée : ffmpeg n'a rien rendu")
    for i, x in enumerate(scores[:round(DELAI_MIN * FPS)]):
        if x > SEUIL_FERME:
            return i
    return None


def choisir_avance(fermes: list[bool], muets: list[bool], i_debut: int, disponible: float) -> tuple[bool, float, str]:
    """fermes/muets : une valeur par image du rush, i_debut = image du début de la prise.

    Rend (défaut, avance en s, raison). Avance minimale telle que les yeux restent ouverts 0,2 s après le
    nouveau début et que le rush ajouté soit muet ; limitée par `disponible` (silence de la plage précédente).
    """
    n_min = round(DELAI_MIN * FPS)
    if len(fermes) <= i_debut:
        raise ValueError(f"{len(fermes)} images mesurées, aucune après la prise (image {i_debut}) : "
                         "ffmpeg n'a pas rendu assez d'images")
    if not any(fermes[i_debut:i_debut + n_min]):
        return False, 0.0, "yeux ouverts"
    for k in range(1, round(AVANCE_MAX * FPS) + 1):
        i = i_debut - k
        if i < 0 or k / FPS > disponible + 1e-6:
            break
        if not all(muets[i:i_debut]):
            break
        if not any(fermes[i:i + n_min]):
            return True, round(k / FPS, 3), "avance"
    if disponible < 1 / FPS:
        return True, 0.0, "pas de silence à retirer à la plage précédente"
    return True, 0.0, "pas de rush muet aux yeux ouverts avant la prise"


def sauts_a_verifier(reel: Path) -> list[Saut]:
    """Sauts de prise à vérifier : tous au dérush (pas de montage.json), sinon ceux où le visage est à l'écran."""
    fiche = reel / "montage.json"
    plans = json.loads(fiche.read_text(encoding="utf-8"))["plans"] if fiche.exists() else None
    keep = json.loads((reel / "work" / "cuts.json").read_text(encoding="utf-8"))["keep"]
    t, out = 0.0, []
    for i, k in enumerate(keep):
        visible = plans is None or any(p["de"] <= t + 0.02 < p["a"] and p["mode"] in VISAGE_VISIBLE for p in plans)
        if i and visible:
            out.append(Saut(i, round(t, 3), k["start"], keep[i - 1]["end"]))
        t += k["end"] - k["start"]
    return out


def silence_disponible(reel: Path, saut: Saut) -> float:
    """Silence retirable à la fin de la plage précédente (après son dernier mot, moins une marge).

    Mots calés (words.json) s'ils existent ; au dérush, mesuré sur le son du rush (`silence_fin_rush`)."""
    chemin = reel / "work" / "words.json"
    if not chemin.exists():
        return silence_fin_rush(source(reel), saut.fin_rush_prec)
    words = json.loads(chemin.read_text(encoding="utf-8"))
    fin_mot = max((w["endMs"] / 1000 for w in words if w["endMs"] / 1000 <= saut.t + 0.05), default=0.0)
    return max(0.0, saut.t - fin_mot - MARGE_APRES_MOT)


def silence_fin_rush(video: Path, fin: float) -> float:
    n = round((AVANCE_MAX + MARGE_APRES_MOT) * FPS)
    return silence_final(muets_rush(video, fin - n / FPS, n))


def silence_final(muets: list[bool]) -> float:
    """Silence retirable à la fin d'une plage : images muettes à la fin, moins MARGE_APRES_MOT."""
    n = 0
    for muet in reversed(muets):
        if not muet:
            break
        n += 1
    return max(0.0, n / FPS - MARGE_APRES_MOT)


def recul_avant_joint(rush: Path, debut: float) -> float:
    """Recul possible avant `debut` sans entrer dans le clip précédent d'un rush assemblé (rush/clips.json)."""
    from derush import lire_joints

    return round(debut - max((j for j in lire_joints(rush) if j <= debut), default=0.0), 3)


def source(reel: Path) -> Path:
    s = json.loads((reel / "work" / "cuts.json").read_text(encoding="utf-8"))["source"]
    return Path(s) if Path(s).exists() else reel / s


@functools.cache
def _detecteur():
    """FaceLandmarker (avec blendshapes) créé une seule fois par processus."""
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODELE)),
                                           output_face_blendshapes=True, num_faces=1)
    return vision.FaceLandmarker.create_from_options(options)

def _liberer() -> None:
    """Ferme le détecteur s'il a été créé (sinon __del__ trace une erreur à l'arrêt de l'interpréteur)."""
    if _detecteur.cache_info().currsize:
        _detecteur().close()
    _detecteur.cache_clear()


atexit.register(_liberer)


def scores_yeux(video: Path, t0: float, duree: float) -> list[float]:
    import mediapipe as mp

    brut = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-i", str(video), "-t", f"{duree:.3f}",
         "-vf", f"fps={FPS},scale={LARGEUR}:{HAUTEUR}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True, timeout=DELAI_ANALYSE).stdout
    images = np.frombuffer(brut, np.uint8).reshape(-1, HAUTEUR, LARGEUR, 3)
    det = _detecteur()
    scores = []
    for img in images:
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        if not res.face_blendshapes:
            scores.append(1.0)
            continue
        b = {c.category_name: c.score for c in res.face_blendshapes[0]}
        scores.append(max(b["eyeBlinkLeft"], b["eyeBlinkRight"]))
    return scores


def muets_rush(video: Path, t0: float, n: int) -> list[bool]:
    brut = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t0):.3f}", "-i", str(video), "-t", f"{n / FPS + 0.1:.3f}",
         "-vn", "-af", "pan=mono|c0=c0", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=DELAI_ANALYSE).stdout
    a = np.frombuffer(brut, np.float32)
    par_image = 16000 // FPS
    out = []
    for i in range(n):
        seg = a[max(0, i * par_image - 400): i * par_image + par_image + 400]
        rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
        out.append(20 * np.log10(rms + 1e-9) < SILENCE_DB)
    return out


def analyser(reel: Path) -> list[Choix]:
    src = source(reel)
    choix = []
    for s in sauts_a_verifier(reel):
        t0 = s.debut_rush - FENETRE_AVANT
        scores = scores_yeux(src, t0, FENETRE_AVANT + FENETRE_APRES)
        fermes = [x > SEUIL_FERME for x in scores]
        muets = muets_rush(src, t0, len(fermes))
        i_debut = round((s.debut_rush - max(0.0, t0)) * FPS)
        # Prise placée hors de l'ordre du rush (retouches.json « remplacer ») : reculer prendrait autre chose qu'un
        # silence de la plage précédente.
        hors_ordre = s.debut_rush < s.fin_rush_prec
        disponible = 0.0 if hors_ordre else min(silence_disponible(reel, s), recul_avant_joint(src, s.debut_rush))
        defaut, avance, raison = choisir_avance(fermes, muets, i_debut, disponible)
        choix.append(Choix(s, defaut, avance, raison))
    return choix


def appliquer(reel: Path, choix: list[Choix]) -> int:
    cuts_path = reel / "work" / "cuts.json"
    sauvegarde = cuts_path.with_name("cuts.avant-clignements.json")
    if not sauvegarde.exists():
        shutil.copy(cuts_path, sauvegarde)
    cuts = json.loads(cuts_path.read_text(encoding="utf-8"))
    n = 0
    for c in choix:
        if c.avance <= 0:
            continue
        i = c.saut.index
        cuts["keep"][i]["start"] = round(cuts["keep"][i]["start"] - c.avance, 3)
        cuts["keep"][i - 1]["end"] = round(cuts["keep"][i - 1]["end"] - c.avance, 3)
        n += 1
    cuts_path.write_text(json.dumps(cuts, ensure_ascii=False, indent=2), encoding="utf-8")
    return n


def rendre(reel: Path) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import derush

    cuts = json.loads((reel / "work" / "cuts.json").read_text(encoding="utf-8"))
    derush.render(source(reel), [(k["start"], k["end"]) for k in cuts["keep"]], reel / "work" / "cut.mp4")
    if (reel / "work" / "cut_eyes.mp4").exists():  # au dérush, l'étape « regard » de reel.py le fera
        shutil.copy(reel / "work" / "cut.mp4", reel / "work" / "cut_eyes.mp4")


def ecrire_rapport(reel: Path, choix: list[Choix]) -> Path:
    """work/clignements.txt : sauts encore fautifs (instant dans cut.mp4), pas de coupe vers le visage sur eux."""
    lignes = ["# sauts de prise suivis d'un clignement, non corrigés : pas de coupe de plan vers le visage ici"]
    lignes += [f"{c.saut.t:.2f} {c.raison}" for c in choix if c.defaut and c.avance <= 0]
    chemin = reel / "work" / "clignements.txt"
    chemin.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return chemin


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reels", nargs="+", type=Path)
    p.add_argument("--appliquer", action="store_true",
                   help="réécrit cuts.json (sauvegarde cuts.avant-clignements.json)")
    p.add_argument("--rendre", action="store_true", help="re-rend cut.mp4 et cut_eyes.mp4 après --appliquer")
    args = p.parse_args(argv)
    reste = 0
    for reel in args.reels:
        choix = analyser(reel)
        for c in choix:
            if c.defaut:
                print(f"{reel.name} saut {c.saut.t:6.2f} s : clignement -> {c.raison}"
                      + (f" {c.avance:.2f} s" if c.avance else ""))
                reste += c.avance == 0
        if args.appliquer:
            n = appliquer(reel, choix)
            print(f"{reel.name} : {n} prise(s) avancée(s), reste : {ecrire_rapport(reel, choix)}")
            if args.rendre and n:
                rendre(reel)
                print(f"{reel.name} : cut.mp4 re-rendu")
    # en correction, ce qui reste n'arrête pas la chaîne : c'est listé pour le plan des scènes
    return 1 if reste and not args.appliquer else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
