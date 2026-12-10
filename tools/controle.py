"""Contrôle d'un ou plusieurs reels assemblés, avant livraison.

Mesuré (échec = code de sortie 1) :
  - scène plus courte que son plan (dernière image tenue) ;
  - image immobile avant une coupe (gel ressenti) ;
  - dernier plan qui s'arrête avant la fin du carton (carton sur du noir) ;
  - contenu d'une scène hors des marges (marges.py) ;
  - yeux fermés dans les 0,2 s après la 1re image et après chaque coupe de plan vers le visage (plan A ou visage, depuis
    n'importe quel plan), mesurés sur work/cut_eyes.mp4 (clignements.py, MediaPipe : une mesure, pas une
    déclaration « yeux vérifiés »). Les sauts de prise à l'intérieur d'un plan ne comptent
    pas (choix de conception) ;
  - volume du final sous LUFS - VOLUME_TOLERANCE (finals à -12/-16 LUFS, trop faibles en défilant) ;
  - yeux hors de YEUX_CIBLE_A ± YEUX_TOLERANCE dans un plan A (cadrage.py, visage trop bas, menton
    sous l'interface de l'appli).
À regarder (planches PNG dans work/controle/audit/) :
  - marges.png  2 images/s, zones à éviter teintées (côtés, coins, haut, bas, droite de la moitié basse) ;
  - coupes.png  6 images avant / 6 après chaque coupe (volet à moitié, image vide, mauvais plan) ;
  - yeux.png    yeux en gros plan sur les 12 premières images et à chaque coupe vers le visage (clignements).
  - composition/plan-<n>.png  par plan à scène : vignettes à 6 i/s étiquetées en secondes, et 10 i/s la seconde
    avant chaque coupe (composition.py) ;
  - frise.png   lignes de 6 s : images, onde, mots dits, sons (nom) et coupes ; un son doit tomber sur un événement.

Usage : python tools/controle.py <dossier_du_reel> [<dossier_du_reel> ...]
"""
import argparse
import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

# sans -I (numpy et mediapipe sont dans le site-packages utilisateur) ; tools/ ajouté si importé d'ailleurs
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cadrage  # noqa: E402
import clignements  # noqa: E402
from assemble import (  # noqa: E402
    CARTON,
    HOLD_TOLERANCE,
    LUFS,
    ZONE_BAS_Y,
    ZONE_DROITE_X,
    ZONE_DROITE_Y,
    held_plans,
    mesure_loudnorm,
)
from composition import planches as planches_composition  # noqa: E402
from frise import frise  # noqa: E402
from marges import controle_marges, lire_ignores  # noqa: E402

FPS = 30
DELAI_ANALYSE = 120  # s : ffmpeg bloqué, on abandonne
DELAI_PLANCHES = 600  # s : planches de contrôle (une bande par coupe), plus longues que la mesure de mouvement
BLOC_IMAGES = 300  # images lues à la fois pour la mesure de mouvement
W, H = 1080, 1920
MARGE_X = 85  # Instagram rogne ~55 px par côté (zones masquées)
COIN_W, COIN_H = 200, 260  # icônes retour / caméra
HAUT_H = 260  # barre d'état + icônes et titre ou onglets entre elles
SOUS_TITRES_Y = 1340  # haut de la bande des sous-titres plein cadre
STILL_DIFF = 0.15  # écart moyen /255 sous lequel deux images sont « identiques » (le trait des hachures bouge plus)
SMALL_W, SMALL_H = 108, 192  # définition de la mesure de mouvement
STRIP = 6  # images avant / après chaque coupe
EYES_CROP = "crop=iw*0.6:ih*0.12:iw*0.2:ih*0.28"  # bande des yeux sur work/cut_eyes.mp4
FIRST_FRAMES = 12
VISAGE = ("A", "visage")
# LU sous la cible du master. 1,0 et non 0,5 : sur une voix dense, la passe anti-crête de l'AAC reprend ~0,7 dB
# (faux-brad-pitt, -10,6 LUFS), inaudible ; le défaut visé était -12 à -16 LUFS.
VOLUME_TOLERANCE = 1.0


# --- mesures ---------------------------------------------------------------

def cut_times(plans: list[dict]) -> list[float]:
    """Instants des changements de plan."""
    return [p["de"] for p in plans[1:]]


def entrees_visage(plans: list[dict]) -> list[float]:
    """Coupes de plan vers le visage (plan A ou visage), depuis n'importe quel plan : risque de clignement.
    Remplace « retours après un plan plein » (les retours depuis A et visage/A étaient ratés)."""
    return [p["de"] for p in plans[1:] if p["mode"] in VISAGE]


def mesure_yeux(video: Path, t: float) -> list[float]:
    """Score « œil fermé » image par image pendant les DELAI_MIN s qui suivent `t` (1.0 si aucun visage)."""
    return clignements.scores_yeux(video, t, clignements.DELAI_MIN)


def yeux_aux_coupes(video: Path, instants: list[float]) -> list[str]:
    out = []
    for t in instants:
        i = clignements.ferme_dans_delai(mesure_yeux(video, t))
        if i is not None:
            out.append(f"coupe {t} s : yeux fermés (ou visage perdu) {i} image(s) après : déplacer la coupe de "
                       "montage.json après le clignement (scène prolongée) ou avancer la prise (clignements.py)")
    return out


def volume_trop_faible(final: Path) -> list[str]:
    try:
        lufs = float(mesure_loudnorm(final)["input_i"])
    except ValueError as err:  # final muet : loudnorm ne mesure rien
        return [f"volume non mesurable : {err}"]
    if lufs < LUFS - VOLUME_TOLERANCE:
        return [f"volume {lufs:.1f} LUFS, sous {LUFS} visé : crêtes trop hautes face à la voix (sons ?)"]
    return []


def still_before(diffs: np.ndarray, cut_frame: int, start_frame: int) -> int:
    """Nombre d'images immobiles juste avant `cut_frame` (diffs[k] = écart entre l'image k et k-1)."""
    n = 0
    for k in range(cut_frame - 1, start_frame, -1):
        if diffs[k] >= STILL_DIFF:
            break
        n += 1
    return n


def freezes(plans: list[dict], diffs_top: np.ndarray, diffs_scene: np.ndarray) -> list[str]:
    """Gels avant chaque coupe d'un plan animé (le dernier plan finit sous le carton)."""
    out = []
    for p in plans[:-1]:
        if p["mode"] == "visage":
            continue
        diffs = diffs_top if p["mode"] == "A" else diffs_scene
        n = still_before(diffs, round(p["a"] * FPS), round(p["de"] * FPS))
        if n > HOLD_TOLERANCE:
            out.append(f"coupe {p['a']} s : image immobile {n} images avant ({p['mode']})")
    return out


def end_card_covered(plans: list[dict], fin_voix: float) -> list[str]:
    end = fin_voix + CARTON
    if plans[-1]["a"] < end - 1 / FPS:
        return [f"dernier plan fini à {plans[-1]['a']} s, carton jusqu'à {end:.2f} s : carton sur du noir"]
    return []


def frame_diffs(video: Path) -> tuple[np.ndarray, np.ndarray]:
    """Écart moyen image à image, sur la moitié haute (format A) et au-dessus des sous-titres (plein écran).

    Les images vont dans un fichier temporaire, relu par blocs de BLOC_IMAGES en gardant la dernière image du bloc
    précédent : la mémoire ne dépend pas de la durée."""
    taille = SMALL_W * SMALL_H
    top, scene = SMALL_H // 2, round(SMALL_H * SOUS_TITRES_Y / H)
    with tempfile.TemporaryDirectory() as tmp:
        brut = Path(tmp) / "gris.raw"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", f"scale={SMALL_W}:{SMALL_H},format=gray",
             "-f", "rawvideo", str(brut)],
            check=True, timeout=DELAI_ANALYSE,
        )
        n = brut.stat().st_size // taille
        diffs_top, diffs_scene = np.zeros(n), np.zeros(n)
        precedente = None
        with brut.open("rb") as f:
            for debut in range(0, n, BLOC_IMAGES):
                bloc = np.fromfile(f, np.uint8, count=min(BLOC_IMAGES, n - debut) * taille)
                bloc = bloc.reshape(-1, SMALL_H, SMALL_W).astype(np.int16)
                suite = bloc if precedente is None else np.concatenate([precedente[None], bloc])
                premiere = debut + (1 if precedente is None else 0)  # l'image 0 n'a pas de précédente
                diffs_top[premiere:premiere + len(suite) - 1] = (
                    np.abs(np.diff(suite[:, :top], axis=0)).mean(axis=(1, 2)))
                diffs_scene[premiere:premiere + len(suite) - 1] = np.abs(
                    np.diff(suite[:, :scene], axis=0)).mean(axis=(1, 2))
                precedente = bloc[-1]
    return diffs_top, diffs_scene


# --- planches --------------------------------------------------------------

def zones_overlay() -> str:
    """Zones à éviter : côtés et bas en rouge, coins / haut / droite basse en orange."""
    red, orange = "red@0.35:t=fill", "orange@0.4:t=fill"
    return ",".join([
        f"drawbox=x=0:y=0:w={MARGE_X}:h=ih:color={red}",
        f"drawbox=x={W - MARGE_X}:y=0:w={MARGE_X}:h=ih:color={red}",
        f"drawbox=x=0:y={ZONE_BAS_Y}:w=iw:h=ih-{ZONE_BAS_Y}:color={red}",
        f"drawbox=x=0:y=0:w=iw:h={HAUT_H}:color={orange}",
        f"drawbox=x=0:y=0:w={COIN_W}:h={COIN_H}:color={orange}",
        f"drawbox=x={W - COIN_W}:y=0:w={COIN_W}:h={COIN_H}:color={orange}",
        f"drawbox=x={ZONE_DROITE_X}:y={ZONE_DROITE_Y}:w=iw-{ZONE_DROITE_X}"
        f":h={ZONE_BAS_Y - ZONE_DROITE_Y}:color={orange}",
    ])


def _ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, timeout=DELAI_PLANCHES)


def _stack(parts: list[Path], out: Path) -> None:
    if len(parts) == 1:
        parts[0].replace(out)
        return
    inputs = [a for p in parts for a in ("-i", str(p))]
    _ffmpeg([*inputs, "-filter_complex", f"vstack={len(parts)}", "-update", "1", str(out)])
    for p in parts:
        p.unlink()


def sheet_margins(video: Path, duration: float, out: Path) -> None:
    rows = max(1, int(duration * 2) // 10 + 1)
    _ffmpeg(["-i", str(video), "-vf", f"fps=2,{zones_overlay()},scale=200:-1,tile=10x{rows}",
             "-frames:v", "1", "-update", "1", str(out)])


def sheet_strips(video: Path, times: list[float], crop: str, width: int, out: Path, before: int = STRIP) -> None:
    """Une bande de 2 x STRIP images par instant (`before` images avant lui), empilées."""
    parts = []
    for i, t in enumerate(times):
        part = out.with_name(f"{out.stem}_{i}.png")
        start = max(0.0, t - before / FPS)
        vf = f"{crop + ',' if crop else ''}scale={width}:-1,tile={2 * STRIP}x1"
        _ffmpeg(["-ss", f"{start:.3f}", "-i", str(video), "-vf", vf, "-frames:v", "1", "-update", "1", str(part)])
        parts.append(part)
    if parts:
        _stack(parts, out)


# --- reel ------------------------------------------------------------------

def check_reel(folder: Path) -> tuple[list[str], list[Path]]:
    """Mesures (liste des échecs) et planches à regarder pour un reel assemblé."""
    work = folder / "work"
    props = json.loads((work / "props.json").read_text(encoding="utf-8"))
    plans, fin_voix = props["plans"], props["finVoix"]
    final = folder / "final.mp4"
    out = work / "controle" / "audit"
    out.mkdir(parents=True, exist_ok=True)

    diffs_top, diffs_scene = frame_diffs(final)
    failures = held_plans(plans, fin_voix) + freezes(plans, diffs_top, diffs_scene) + end_card_covered(plans, fin_voix)
    failures += controle_marges(final, plans, lire_ignores(folder), fin_voix)
    first = (props.get("premiereImage") or 0) / FPS
    face_cuts = ([first] if plans[0]["mode"] in VISAGE else []) + entrees_visage(plans)
    failures += yeux_aux_coupes(work / "cut_eyes.mp4", face_cuts)
    failures += volume_trop_faible(final) + cadrage.controle_cadrage(work / "cut_eyes.mp4", plans, fin_voix)

    sheets = [out / "marges.png", out / "coupes.png", out / "yeux.png"]
    sheet_margins(final, len(diffs_top) / FPS, sheets[0])
    sheet_strips(final, cut_times(plans), "", 180, sheets[1])
    # seulement ce qui est à l'écran : à partir de la 1re image montrée et de chaque coupe vers le visage
    sheet_strips(work / "cut_eyes.mp4", face_cuts, EYES_CROP, 160, sheets[2], before=0)
    mots, sons = read_json(work / "words.json", []), read_sons(folder)
    try:
        frise(final, plans, mots, sons, out / "frise.png")
        sheets.append(out / "frise.png")
    except (subprocess.CalledProcessError, OSError, ValueError) as err:
        # la frise est une aide visuelle : son échec n'annule pas les mesures
        print(f"{folder.name} : frise non générée ({err})", file=sys.stderr)
    try:
        composition_sheets = planches_composition(final, plans, out / "composition")
        sheets += composition_sheets
    except (subprocess.CalledProcessError, OSError, ValueError) as err:
        # même règle que la frise : les planches ne font pas perdre les mesures
        print(f"{folder.name} : planches de composition non générées ({err})", file=sys.stderr)
    return failures, sheets


def read_json(path: Path, default: object) -> object:
    """Contenu JSON d'un fichier du reel, ou `default` s'il n'existe pas."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def read_sons(folder: Path) -> list[tuple[float, str]]:
    """Sons de montage.json (fiche) : (instant s, nom). Vide si la fiche n'a pas de sons ;
    un son mal formé lève ValueError."""
    fiche = read_json(folder / "montage.json", {})
    sons = []
    for son in fiche.get("sons") or []:
        if not (isinstance(son, list) and len(son) == 2 and isinstance(son[0], (int, float))
                and isinstance(son[1], str)):
            raise ValueError(f"son mal formé {son!r} dans {folder / 'montage.json'} (attendu [t, nom])")
        sons.append((float(son[0]), son[1]))
    return sons


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossiers", type=Path, nargs="+")
    args = parser.parse_args(argv)
    code = 0
    for folder in args.dossiers:
        folder = folder.resolve()
        if not (folder / "work" / "props.json").exists() or not (folder / "final.mp4").exists():
            print(f"{folder.name} : pas assemblé (work/props.json ou final.mp4 absent)", file=sys.stderr)
            code = 1
            continue
        try:
            failures, sheets = check_reel(folder)
        except (subprocess.SubprocessError, ValueError, OSError, RuntimeError) as err:
            print(f"{folder.name} : {err}", file=sys.stderr)
            if not isinstance(err, subprocess.SubprocessError):
                traceback.print_exc()  # un vrai bug ne doit pas se cacher derrière le message
            code = 1
            continue
        status = "ÉCHEC" if failures else "OK"
        print(f"{folder.name} : mesures {status}")
        for f in failures:
            print(f"  - {f}")
        print("  à regarder : " + ", ".join(str(s) for s in sheets))
        code = code or int(bool(failures))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
