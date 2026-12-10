"""Test à l'aveugle du sens des scènes .

Prépare, pour un relecteur sans contexte, une image toutes les ~2,5 s de chaque plan à scène (2 au moins), prises dans
final.mp4 : zone de la scène seule (ni visage ni sous-titre), réduite à la largeur d'un téléphone,
noms neutres (p1a.png, p1b.png…) dans un
dossier hors du reel, pour que rien ne souffle le sujet. La clé (plan, instants, phrase dite) reste dans
work/aveugle-cle.json : le fil principal compare ensuite ce que le relecteur a compris à la phrase dite.

Avant l'animation, le même test se fait sur le storyboard : images clés fixes nommées k<plan><lettre>.png
(k1a.png, k1b.png, k2a.png…), réduites et renommées p1a.png… (--storyboard).

Usage : python -I tools/aveugle.py <dossier_du_reel> --out <dossier vide hors du reel>
        python -I tools/aveugle.py --storyboard <dossier des images clés> --out <dossier vide neutre>
"""
import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))  # python -I ne met pas tools/ dans le chemin
import phrases as ph  # noqa: E402

LARGEUR_TELEPHONE = 360  # px : ce qu'un écran de téléphone montre d'une image de 1080
MARGE_COUPE_S = 0.25  # s : la 2e image est prise avant la coupe, une fois les apparitions finies
PAS_IMAGE_S = 2.5  # s : une image par tranche de cette durée, 2 au moins (dont une juste avant la coupe)
CHEVAUCHEMENT_MIN_S = 0.3  # s : une phrase qui ne déborde que de moins sur le plan n'en fait pas partie
# w, h, x, y : scène sans visage ni sous-titre (le pavé du sous-titre monte à ~y 940 en format A)
ZONES = {"A": (1080, 930, 0, 0), "plein": (1080, 1340, 0, 0)}
DELAI_FFMPEG_S = 60
NOM_STORYBOARD = re.compile(r"k(\d+)([a-z])")  # k1a.png : plan 1, image a


def plans_a_tester(plans: list[dict]) -> list[dict]:
    """Plans qui montrent une scène (le visage seul n'a rien à comprendre)."""
    return [p for p in plans if p.get("scene")]


def instants(de: float, a: float) -> tuple[float, ...]:
    """Instants à montrer : répartis dans le plan, le dernier juste avant la coupe."""
    fin = a - MARGE_COUPE_S
    n = max(2, math.ceil((a - de) / PAS_IMAGE_S))
    return tuple(de + (fin - de) * k / n for k in range(1, n)) + (fin,)


def zone_scene(mode: str) -> tuple[int, int, int, int]:
    """Rectangle (w, h, x, y) de la scène dans l'image 1080x1920 selon le mode du plan."""
    if mode not in ZONES:
        raise ValueError(f"mode de plan inconnu pour le test à l'aveugle : {mode}")
    return ZONES[mode]


def phrase_du_plan(phrases: list[ph.Phrase], de: float, a: float) -> str:
    """Texte des phrases dites pendant le plan (celles qui le chevauchent d'au moins CHEVAUCHEMENT_MIN_S)."""
    return " ".join(texte for debut, fin, texte in phrases if min(fin, a) - max(debut, de) >= CHEVAUCHEMENT_MIN_S)


def verifier_sortie(reel: Path, sortie: Path) -> None:
    """Le dossier d'images doit être hors du reel (son nom souffle le sujet) et vide."""
    if sortie.resolve().is_relative_to(reel.resolve()):
        raise ValueError(f"{sortie} : le dossier d'images doit être hors du dossier du reel (nom = indice)")
    if sortie.exists() and any(sortie.iterdir()):
        raise ValueError(f"{sortie} : le dossier d'images doit être vide")


def preparer(reel: Path, sortie: Path) -> list[Path]:
    """Écrit les images neutres dans `sortie` et la clé dans work/aveugle-cle.json ; rend les images."""
    verifier_sortie(reel, sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    plans = json.loads((reel / "montage.json").read_text(encoding="utf-8"))["plans"]
    mots = json.loads((reel / "work" / "words.json").read_text(encoding="utf-8"))
    dites = ph.phrases(mots)
    images, cle = [], []
    for n, plan in enumerate(plans_a_tester(plans), 1):
        temps = instants(plan["de"], plan["a"])
        for lettre, t in zip("abcdefgh", temps):
            image = sortie / f"p{n}{lettre}.png"
            _extraire(reel / "final.mp4", t, zone_scene(plan["mode"]), image)
            images.append(image)
        cle.append({"plan": n, "de": plan["de"], "a": plan["a"], "instants": [round(t, 2) for t in temps],
                    "phrase": phrase_du_plan(dites, plan["de"], plan["a"])})
    (reel / "work" / "aveugle-cle.json").write_text(json.dumps(cle, ensure_ascii=False, indent=2), encoding="utf-8")
    return images


def preparer_storyboard(source: Path, sortie: Path) -> list[Path]:
    """Images clés fixes k<plan><lettre>.png réduites à la largeur d'un téléphone, renommées p<plan><lettre>.png."""
    cles = sorted(source.glob("*.png"), key=lambda p: p.stem)
    for image in cles:
        if not NOM_STORYBOARD.fullmatch(image.stem):
            raise ValueError(f"{image.name} : nom attendu k<plan><lettre>.png (aucun nom de sujet)")
    if sortie.exists() and any(sortie.iterdir()):
        raise ValueError(f"{sortie} : le dossier d'images doit être vide")
    sortie.mkdir(parents=True, exist_ok=True)
    images = []
    for image in cles:
        out = sortie / f"p{image.stem[1:]}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(image), "-vf", f"scale={LARGEUR_TELEPHONE}:-2",
                        str(out)], check=True, timeout=DELAI_FFMPEG_S)
        images.append(out)
    return images


def _extraire(video: Path, t: float, zone: tuple[int, int, int, int], out: Path) -> None:
    w, h, x, y = zone
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
         "-vf", f"crop={w}:{h}:{x}:{y},scale={LARGEUR_TELEPHONE}:-2", str(out)],
        check=True, timeout=DELAI_FFMPEG_S,
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reel", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--storyboard", type=Path, help="dossier des images clés fixes k<plan><lettre>.png")
    args = parser.parse_args(argv)
    if args.storyboard:
        try:
            images = preparer_storyboard(args.storyboard, args.out)
        except (ValueError, subprocess.CalledProcessError) as e:
            print(f"{args.storyboard} : {e}", file=sys.stderr)
            return 1
        print(f"{len(images)} images dans {args.out}")
        return 0
    if args.reel is None:
        parser.error("donner le dossier du reel, ou --storyboard")
    if not (args.reel / "final.mp4").exists():
        print(f"{args.reel} : final.mp4 absent", file=sys.stderr)
        return 1
    try:
        images = preparer(args.reel, args.out)
    except (ValueError, KeyError, json.JSONDecodeError, subprocess.CalledProcessError) as e:
        print(f"{args.reel} : {e}", file=sys.stderr)
        return 1
    print(f"{len(images)} images dans {args.out} ; clé : {args.reel / 'work' / 'aveugle-cle.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
