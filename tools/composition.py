"""Planches de composition, une par plan à scène.

Des défauts (texte sur un bouton, pastille sur un cadre, éléments collés, apparition coupée
par la coupe) ne sont pas mesurés : on les voit sur ces planches, sans les fabriquer à la main.

Pour chaque plan de `final.mp4` qui a une scène : work/controle/audit/composition/plan-<n>.png
  - une vignette toutes les 1/6 s sur toute la durée du plan, dans la zone de la scène (format A : y 0-930 ;
    plein : y 0-1340, comme ZONES de aveugle.py), étiquetée avec son temps ;
  - si le plan est suivi d'une coupe : 10 vignettes à 10 i/s sur la seconde qui précède la coupe.
Le dernier plan n'a pas de coupe (il finit sous le carton).

Usage (appelé par controle.py) : planches(final, plans, dossier_de_sortie) -> liste des PNG écrits.
"""
import math
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # lancé avec python -I : tools/ n'est pas dans le chemin
import planche  # noqa: E402

LARGEUR_CADRE = 1080
ZONE_H = {"A": 930, "plein": 1340}  # hauteur de la zone de la scène selon le mode du plan
FPS_PLAN = 6  # images par seconde sur toute la durée du plan
FPS_COUPE = 10  # images par seconde sur la seconde avant chaque coupe
SECONDE_AVANT_COUPE = 1.0  # s
VIGNETTE_PLAN_W = 180  # px : 6 vignettes par ligne = 1080 px
COLONNES_PLAN = 6
VIGNETTE_COUPE_W = 216  # px : 5 vignettes par ligne = 1080 px, 10 images = 2 lignes
COLONNES_COUPE = 5
ENTETE_H = 60  # px
DELAI_FFMPEG_S = 120  # s
ETIQUETTE_TAILLE = 22  # px


def zone_crop(mode: str) -> str:
    """Filtre crop qui garde la zone de la scène (haut du cadre seulement)."""
    if mode not in ZONE_H:
        raise ValueError(f"mode de plan inconnu pour la planche de composition : {mode}")
    return f"crop={LARGEUR_CADRE}:{ZONE_H[mode]}:0:0"


def nombre_images(duree: float, fps: int) -> int:
    """Nombre de vignettes d'un intervalle à `fps` (au moins une)."""
    return max(1, round(duree * fps))


def _etiquette(texte: str) -> str:
    """Filtre drawtext fixe (libellé d'une bande ou d'un en-tête)."""
    return (f"drawtext=fontfile={planche.FONT}:text='{planche.escape_drawtext(texte)}':"
            f"fontcolor={planche.INK}:fontsize={ETIQUETTE_TAILLE}:x=12:y=16")


def _grille(final: Path, debut: float, duree: float, fps: int, mode: str, largeur: int, cols: int,
            out: Path) -> None:
    """Vignettes d'un intervalle, chacune étiquetée de son temps absolu (s), en grille de `cols` colonnes."""
    images = nombre_images(duree, fps)
    rows = math.ceil(images / cols)
    # setpts ramène les temps à l'instant absolu du film (le -ss d'entrée les remettrait à 0)
    vf = (f"setpts=PTS+{debut:.3f}/TB,fps={fps},{zone_crop(mode)},scale={largeur}:-1,"
          f"drawtext=fontfile={planche.FONT}:text='%{{eif\\:floor(t)\\:d}}.%{{eif\\:round((t-floor(t))*100)\\:d\\:2}}s':fontcolor={planche.INK}:fontsize=20:"
          f"x=6:y=6:box=1:boxcolor={planche.PAPER}@0.85,tile={cols}x{rows}")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{debut:.3f}", "-t", f"{duree:.3f}", "-i", str(final),
         "-vf", vf, "-frames:v", "1", str(out)],
        check=True, timeout=DELAI_FFMPEG_S, cwd=planche.FONTS,  # police en chemin relatif (« D: » de Windows)
    )


def _entete(texte: str, out: Path) -> None:
    """Bandeau clair avec un libellé."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={planche.PAPER}:s={LARGEUR_CADRE}x{ENTETE_H}",
         "-vf", _etiquette(texte), "-frames:v", "1", str(out)],
        check=True, timeout=DELAI_FFMPEG_S, cwd=planche.FONTS,
    )


def _bande_coupe(final: Path, coupe: float, mode: str, out: Path) -> None:
    """10 vignettes à 10 i/s sur la seconde qui précède la coupe."""
    _grille(final, coupe - SECONDE_AVANT_COUPE, SECONDE_AVANT_COUPE, FPS_COUPE, mode, VIGNETTE_COUPE_W,
            COLONNES_COUPE, out)


def planche_plan(final: Path, plans: list[dict], n: int, tmp: Path, out: Path) -> None:
    """Planche du plan n (1-based) : en-tête, vignettes à 6 i/s, et la bande de la coupe qui le suit."""
    plan = plans[n - 1]
    parties = [tmp / f"entete-{n}.png", tmp / f"plan-{n}.png"]
    _entete(planche.label(n, plan), parties[0])
    _grille(final, plan["de"], plan["a"] - plan["de"], FPS_PLAN, plan["mode"], VIGNETTE_PLAN_W, COLONNES_PLAN,
            parties[1])
    if n < len(plans):
        bande = tmp / f"coupe-{n}.png"
        _entete(f"coupe à {plan['a']:.2f} s : 10 images/s, la seconde avant", tmp / f"coupe-{n}-entete.png")
        _bande_coupe(final, plan["a"], plan["mode"], bande)
        parties += [tmp / f"coupe-{n}-entete.png", bande]
    planche._stack(parties, out)


def planches(final: Path, plans: list[dict], dossier: Path) -> list[Path]:
    """Une planche par plan à scène ; un plan sans scène (visage seul) n'en a pas."""
    dossier.mkdir(parents=True, exist_ok=True)
    sorties = []
    with tempfile.TemporaryDirectory() as tmp:
        for n, plan in enumerate(plans, 1):
            if not plan.get("scene"):
                continue
            out = dossier / f"plan-{n}.png"
            planche_plan(final, plans, n, Path(tmp), out)
            sorties.append(out)
    return sorties
