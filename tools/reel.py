"""Chaîne d'un reel, de la prise brute au matériau de montage.

Dossier attendu : reels/<AAAA-MM-JJ>-<concept>/ avec rush/<une vidéo> et prompteur.txt.
Étapes (sorties dans work/) :
  1. dérush      -> cut.mp4, cuts.json, derush.txt   (tools/derush.py, .venv)
  2. clignements -> clignements.txt                  (tools/clignements.py, python système sans -I : mediapipe)
     prises qui démarrent sur un clignement avancées dans un silence du rush, cut.mp4 re-rendu ; les sauts qui restent
     fautifs sont listés : pas de coupe de plan vers le visage sur eux (yeux trouvés fermés après le rendu
     final, chaque correction relançait scènes et rendus).
  3. regard      -> cut_eyes.mp4                     (tools/eye_contact.py, Maxine, .venv)
  4. calage mots -> words.json                       (tools/align.py, .venv-matting)
Une étape dont la sortie existe déjà est sautée ; --force refait tout, --until <étape> s'arrête après elle.

Usage : python -I tools/reel.py <dossier_du_reel> [--force] [--until derush|clignements|regard|mots]
Après un prompteur recalé (dérush refait) : --force, pour que clignements, regard et mots suivent le nouveau cut.mp4.
"""
import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def interpreteur(variable: str, venv: str) -> Path:
    """Python d'une étape : variable d'environnement, sinon le venv s'il existe (Windows ou Linux/macOS),
    sinon l'interpréteur courant."""
    if os.environ.get(variable):
        return Path(os.environ[variable])
    for relatif in ("Scripts/python.exe", "bin/python"):
        if (ROOT / venv / relatif).exists():
            return ROOT / venv / relatif
    return Path(sys.executable)


PY_MAIN = interpreteur("MOTION_LAB_PYTHON", ".venv")
PY_TORCH = interpreteur("MOTION_LAB_PYTHON_TORCH", ".venv-matting")
PY_SYSTEME = sys.executable  # numpy et mediapipe : site-packages utilisateur, absent de .venv
VIDEO_EXT = {".mp4", ".mov", ".m4v"}
STEP_NAMES = ("derush", "clignements", "regard", "mots")


@dataclass(frozen=True)
class Step:
    name: str
    outputs: tuple[Path, ...]  # l'étape est faite quand toutes existent
    command: list[str]

    @property
    def done(self) -> bool:
        return all(p.exists() and p.stat().st_size > 0 for p in self.outputs)  # vide : Maxine surchargé


def find_rush(folder: Path) -> Path:
    """La vidéo brute du reel : une seule dans rush/."""
    videos = sorted(p for p in (folder / "rush").glob("*") if p.suffix.lower() in VIDEO_EXT)
    if not videos:
        raise FileNotFoundError(f"aucune vidéo dans {folder / 'rush'}")
    if len(videos) > 1:
        names = ", ".join(v.name for v in videos)
        raise ValueError(f"plusieurs vidéos dans {folder / 'rush'} ({names}) : n'en garder qu'une")
    return videos[0]


def steps(folder: Path) -> list[Step]:
    rush = find_rush(folder)
    prompteur = folder / "prompteur.txt"
    if not prompteur.exists():
        raise FileNotFoundError(f"prompteur manquant : {prompteur}")
    work = folder / "work"
    tools = ROOT / "tools"
    return [
        Step("derush", (work / "cuts.json", work / "cut.mp4"),
             [str(PY_MAIN), "-I", str(tools / "derush.py"), str(rush), str(prompteur), str(work)]),
        Step("clignements", (work / "clignements.txt",),
             [PY_SYSTEME, str(tools / "clignements.py"), str(folder), "--appliquer", "--rendre"]),
        Step("regard", (work / "cut_eyes.mp4",),
             [str(PY_MAIN), "-I", str(tools / "eye_contact.py"), str(work / "cut.mp4"), str(work / "cut_eyes.mp4")]),
        Step("mots", (work / "words.json",),
             [str(PY_TORCH), "-I", str(tools / "align.py"), str(work / "cut.mp4"), str(work / "cuts.json"),
              str(work / "words.json")]),
    ]


def to_run(all_steps: list[Step], force: bool, until: str | None) -> list[Step]:
    """Étapes à lancer : tout ce qui suit une étape refaite est refait aussi (les entrées ont changé)."""
    if until is not None:
        all_steps = all_steps[: STEP_NAMES.index(until) + 1]
    selected, redo = [], force
    for step in all_steps:
        redo = redo or not step.done
        if redo:
            selected.append(step)
    return selected


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossier", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--until", choices=STEP_NAMES)
    args = parser.parse_args(argv)
    folder: Path = args.dossier.resolve()  # les étapes tournent depuis la racine du projet
    try:
        plan = to_run(steps(folder), args.force, args.until)
    except (FileNotFoundError, ValueError) as err:
        print(err, file=sys.stderr)
        return 1
    if not plan:
        print("rien à refaire (--force pour tout relancer)")
        return 0
    (folder / "work").mkdir(exist_ok=True)
    for step in plan:
        print(f"--- {step.name}", flush=True)
        code = subprocess.run(step.command, cwd=ROOT, check=False).returncode
        if code != 0:
            print(f"échec de l'étape {step.name} (code {code})", file=sys.stderr)
            return code
        if not step.done:  # Maxine surchargé sort en code 0 avec un fichier vide
            manquants = ", ".join(p.name for p in step.outputs if not (p.exists() and p.stat().st_size > 0))
            print(f"étape {step.name} finie sans sortie : {manquants} (relancer reel.py)", file=sys.stderr)
            return 1
    print(f"prêt : {folder / 'work'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
