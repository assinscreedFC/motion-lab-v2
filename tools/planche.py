"""Planche de validation des scènes d'un reel : une ligne par scène, trois images (début, milieu, fin de la
partie montrée), étiquetées avec le plan, le mode et les temps. À regarder avant l'assemblage.

Usage : python -I tools/planche.py <dossier_du_reel>   ->   <dossier>/work/planche.png
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # lancé avec -I : tools/ n'est pas dans le path
from assemble import count_frames

ROOT = Path(__file__).resolve().parent.parent
FONTS = ROOT / "fonts"  # IBM Plex Mono (licence OFL, fonts/OFL.txt)
FONT = "IBMPlexMono-500.ttf"  # repères en Mono
FPS = 30
FRAME = 1 / FPS
END_MARGIN = 2 * FRAME  # s : se placer pile sur la dernière image ne renvoie rien à ffmpeg
THUMB_H = 400  # px, hauteur d'une image de la planche
LABEL_H = 56  # px
GAP = 8  # px entre les images
MIN_ROW_W = 760  # px : l'étiquette tient même sur une ligne de scènes hautes (étroite)
PAPER = "0xEFEDE8"
INK = "0x0B0B0F"


def scene_plans(plans: list[dict]) -> list[tuple[int, dict]]:
    """(numéro du plan, plan) pour chaque plan qui a une scène, dans l'ordre du montage."""
    return [(n, p) for n, p in enumerate(plans, 1) if p.get("scene")]


def sample_times(plan: dict, frames: int) -> list[float]:
    """Instants dans le fichier scène : début, milieu, fin de ce qui est montré (le fichier peut être tenu)."""
    start = max(0.0, plan["de"] - plan.get("t0", plan["de"]))
    end = min(frames / FPS, plan["a"] - plan.get("t0", plan["de"])) - END_MARGIN
    end = max(start, end)
    return [start, (start + end) / 2, end]


def label(n: int, plan: dict) -> str:
    return f"PLAN {n} · {plan['mode'].upper()} · {plan['de']:.2f}-{plan['a']:.2f} s · {Path(plan['scene']).name}"


def escape_drawtext(text: str) -> str:
    """Texte sûr pour drawtext entre apostrophes : une apostrophe ne s'y échappe pas, on la remplace par ’."""
    text = text.replace("'", "\u2019")
    for c in ("\\", ":", "%"):
        text = text.replace(c, "\\" + c)
    return text


def _row(scene: Path, times: list[float], text: str, out: Path) -> None:
    """Trois images côte à côte sous une étiquette."""
    inputs, chains = [], []
    for k, t in enumerate(times):
        inputs += ["-ss", f"{t:.3f}", "-i", str(scene)]
        chains.append(f"[{k}:v]scale=-2:{THUMB_H},pad=iw+{GAP}:ih:0:0:color={PAPER}[t{k}]")
    graph = ";".join(chains) + ";[t0][t1][t2]hstack=3," + (
        f"pad=w='max(iw,{MIN_ROW_W})':h=ih+{LABEL_H}:x=0:y={LABEL_H}:color={PAPER},"
        f"drawtext=fontfile={FONT}:text='{escape_drawtext(text)}':fontcolor={INK}:fontsize=26:x=12:y=16"
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", graph, "-frames:v", "1", str(out)],
        check=True, cwd=FONTS,  # police en chemin relatif : évite d'échapper le « D: » de Windows
    )


def _stack(rows: list[Path], out: Path) -> None:
    """Empile les lignes, chacune complétée à droite jusqu'à la plus large."""
    widths = []
    for r in rows:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=width", "-of", "csv=p=0", str(r)],
            capture_output=True, encoding="utf-8", errors="replace", check=True,
        )
        widths.append(int(probe.stdout.strip()))
    w = max(widths)
    inputs = [x for r in rows for x in ("-i", str(r))]
    pads = ";".join(f"[{k}:v]pad={w}:ih:0:0:color={PAPER}[r{k}]" for k in range(len(rows)))
    stack = "".join(f"[r{k}]" for k in range(len(rows))) + f"vstack={len(rows)}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", f"{pads};{stack}", "-frames:v", "1", str(out)],
        check=True,
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossier", type=Path)
    folder: Path = parser.parse_args(argv).dossier.resolve()
    fiche = folder / "montage.json"
    if not fiche.exists():
        print(f"montage.json manquant : {fiche}", file=sys.stderr)
        return 1
    plans = scene_plans(json.loads(fiche.read_text(encoding="utf-8")).get("plans", []))
    if not plans:
        print("aucune scène dans montage.json : rien à valider")
        return 0
    out = folder / "work" / "planche.png"
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        for n, plan in plans:
            scene = folder / plan["scene"]
            if not scene.exists():
                print(f"scène manquante : {scene}", file=sys.stderr)
                return 1
            row = Path(tmp) / f"row-{n:02d}.png"
            _row(scene, sample_times(plan, count_frames(scene)), label(n, plan), row)
            rows.append(row)
        _stack(rows, out)
    print(f"planche : {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
