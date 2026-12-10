"""Scènes Remotion d'un reel (projet Remotion : src/reels/<code>/Scenes.tsx), à la file : un seul Remotion à la fois.

Attend un projet Remotion dans studio/ (variable d'environnement MOTION_LAB_STUDIO pour un autre chemin), avec les
compositions « <code>-Scene-Tall » et « <code>-Scene-Wide ».

  python -I tools/scene_remotion.py rendre P9 H02:tall H05:wide     -> reels/<dossier>/scenes/v2/H02-tall.mp4 ...
  python -I tools/scene_remotion.py planche P9 H02:tall [--pas 0.5] -> reels/<dossier>/work/planches/H02-tall.png
  python -I tools/scene_remotion.py image P9 H02:tall --t 3.4 --sortie k3a.png -> image fixe (t depuis le début)

La planche montre la scène à mi-définition, les zones sûres en rouge (zones masquées par les réseaux),
le temps depuis le début de la scène. Le reel <code> est le dossier reels/<code>.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I : tools/ n'est pas dans le chemin
from verrou_rendu import lancer_rendu, verrou  # noqa: E402

RACINE = Path(__file__).resolve().parent.parent
STUDIO = Path(os.environ.get("MOTION_LAB_STUDIO", RACINE / "studio"))
ATTENTE_MAX = 35 * 60  # s : une attente abandonne après ce délai (verrou partagé avec assemble.py)
CONCURRENCE = 4
DELAI_RENDU = 1800  # s : un Remotion bloqué ne tient pas le verrou indéfiniment
DELAI_ANALYSE = 120  # s : ffmpeg de la planche
CRF = 16
FPS = 30
LARGEUR_VIGNETTE = 270
COLONNES = 6


def dossier_reel(code: str) -> Path:
    """Dossier du reel : reels/<code> à la racine du dépôt."""
    dossier = RACINE / "reels" / code
    if not dossier.is_dir():
        raise ValueError(f"reel introuvable : {dossier}")
    return dossier


def lire_scene(texte: str) -> tuple[str, str]:
    """« H02:tall » -> (scène, format)."""
    scene, _, fmt = texte.partition(":")
    if not scene.isalnum() or fmt not in ("tall", "wide"):
        raise ValueError(f"scène mal formée {texte!r} : H02:tall ou H02:wide attendu")
    return scene, fmt


def composition(code: str, fmt: str) -> str:
    return f"{code}-Scene-{fmt.capitalize()}"


def commande_rendu(npx: str, code: str, scene: str, fmt: str, sortie: Path) -> list[str]:
    return [npx, "remotion", "render", "src/index.ts", composition(code, fmt), str(sortie),
            f'--props={{"scene":"{scene}"}}', f"--concurrency={CONCURRENCE}", "--log=error", f"--crf={CRF}"]


def commande_images(npx: str, code: str, scene: str, fmt: str, dossier: Path, pas: float) -> list[str]:
    return [npx, "remotion", "render", "src/index.ts", composition(code, fmt), str(dossier), "--sequence",
            "--image-format=jpeg", f"--every-nth-frame={max(1, round(pas * FPS))}", "--scale=0.5",
            f'--props={{"scene":"{scene}"}}', "--concurrency=2", "--log=error"]


def commande_image(npx: str, code: str, scene: str, fmt: str, t: float, sortie: Path) -> list[str]:
    return [npx, "remotion", "still", "src/index.ts", composition(code, fmt), str(sortie), f"--frame={round(t * FPS)}",
            f'--props={{"scene":"{scene}"}}', "--log=error"]


def filtre_zones(fmt: str, largeur: int = LARGEUR_VIGNETTE) -> str:
    """Traits rouges des zones sûres, à l'échelle de la vignette (image source en 1080 de large)."""
    k = 1080 / largeur
    trait = "color=red@0.9:t=fill"
    lignes = [f"drawbox=x={round(85 / k)}:y=0:w=1:h=ih:{trait}", f"drawbox=x={round(995 / k)}:y=0:w=1:h=ih:{trait}",
              f"drawbox=x=0:y={round(260 / k)}:w=iw:h=1:{trait}"]
    if fmt == "tall":
        lignes += [f"drawbox=x=0:y={round(1520 / k)}:w=iw:h=1:{trait}",
                   f"drawbox=x={round(960 / k)}:y={round(960 / k)}:w=1:h={round(560 / k)}:color=orange@0.9:t=fill"]
    return ",".join(lignes)


def _npx() -> str:
    npx = shutil.which("npx")
    if npx is None:
        raise FileNotFoundError("npx introuvable (Node.js)")
    return npx


def rendre(code: str, scenes: list[str]) -> None:
    sortie = dossier_reel(code) / "scenes" / "v2"
    sortie.mkdir(parents=True, exist_ok=True)
    for texte in scenes:
        scene, fmt = lire_scene(texte)
        cible = sortie / f"{scene}-{fmt}.mp4"
        with verrou(attente_max=ATTENTE_MAX):
            lancer_rendu(commande_rendu(_npx(), code, scene, fmt, cible), STUDIO, DELAI_RENDU)
        print(f"rendu : {cible}")


def _assembler_planche(images: Path, fmt: str, pas: float, sortie: Path) -> None:
    fichiers = sorted(images.glob("*.jpeg"))
    if not fichiers:
        raise FileNotFoundError(f"aucune image dans {images}")
    liste = images / "liste.txt"
    liste.write_text("".join(f"file '{f.as_posix()}'\nduration {pas}\n" for f in fichiers), encoding="utf-8")
    lignes = len(fichiers) // COLONNES + 1
    vf = f"scale={LARGEUR_VIGNETTE}:-1,{filtre_zones(fmt)},tile={COLONNES}x{lignes}:padding=4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(liste), "-vf", vf,
                    "-frames:v", "1", "-update", "1", str(sortie)], check=True, timeout=DELAI_ANALYSE)


def planche(code: str, scenes: list[str], pas: float) -> None:
    dossier = dossier_reel(code) / "work" / "planches"
    dossier.mkdir(parents=True, exist_ok=True)
    for texte in scenes:
        scene, fmt = lire_scene(texte)
        with tempfile.TemporaryDirectory() as tmp:
            with verrou(attente_max=ATTENTE_MAX):
                lancer_rendu(commande_images(_npx(), code, scene, fmt, Path(tmp), pas), STUDIO, DELAI_RENDU)
            cible = dossier / f"{scene}-{fmt}.png"
            _assembler_planche(Path(tmp), fmt, pas, cible)
        print(f"planche : {cible} (une image toutes les {pas} s depuis le début de la scène)")


def image(code: str, texte: str, t: float, sortie: Path) -> None:
    scene, fmt = lire_scene(texte)
    with verrou(attente_max=ATTENTE_MAX):
        lancer_rendu(commande_image(_npx(), code, scene, fmt, t, sortie.resolve()), STUDIO, DELAI_RENDU)
    print(f"image : {sortie}")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["rendre", "planche", "image"])
    parser.add_argument("code")
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--pas", type=float, default=0.5)
    parser.add_argument("--t", type=float, default=0.0, help="image : instant depuis le début de la scène (s)")
    parser.add_argument("--sortie", type=Path, help="image : fichier PNG")
    args = parser.parse_args(argv)
    try:
        if args.action == "rendre":
            rendre(args.code, args.scenes)
        elif args.action == "planche":
            planche(args.code, args.scenes, args.pas)
        else:
            if args.sortie is None:
                raise ValueError("image : --sortie obligatoire")
            image(args.code, args.scenes[0], args.t, args.sortie)
    except (ValueError, TimeoutError, FileNotFoundError, subprocess.SubprocessError) as err:
        print(f"{args.code} : {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
