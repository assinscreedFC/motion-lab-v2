"""Transcript condensé par phrase, pour qui écrit les scènes (idée de browser-use/video-use, MIT).

Lit work/words.json (mots alignés, en ms) et écrit work/phrases.md : une ligne par phrase,
  [002.52-005.36] texte
La phrase se coupe sur un silence d'au moins PAUSE_S entre deux mots, ou après une ponctuation forte.

Usage : python -I tools/phrases.py <dossier_du_reel> [<dossier_du_reel> ...]
"""
import argparse
import json
import sys
from pathlib import Path

PAUSE_S = 0.5  # silence entre deux mots qui ferme la phrase
FIN_DE_PHRASE = (".", "!", "?", "…")
MS_PAR_S = 1000

Phrase = tuple[float, float, str]


def phrases(words: list[dict]) -> list[Phrase]:
    """Phrases (début s, fin s, texte) : coupure sur silence ≥ PAUSE_S ou sur ponctuation forte."""
    out: list[Phrase] = []
    courante: list[dict] = []
    for mot in words:
        if not mot["text"].strip():
            continue
        if courante and _pause(courante[-1], mot) >= PAUSE_S * MS_PAR_S:
            out.append(_assemble(courante))
            courante = []
        courante.append(mot)
        if mot["text"].strip().endswith(FIN_DE_PHRASE):
            out.append(_assemble(courante))
            courante = []
    if courante:
        out.append(_assemble(courante))
    return out


def formate(phrase: Phrase) -> str:
    debut, fin, texte = phrase
    return f"[{debut:06.2f}-{fin:06.2f}] {texte}"


def write_phrases(folder: Path) -> Path:
    """Écrit work/phrases.md à partir de work/words.json et renvoie son chemin."""
    words = json.loads((folder / "work" / "words.json").read_text(encoding="utf-8"))
    out = folder / "work" / "phrases.md"
    out.write_text("".join(formate(p) + "\n" for p in phrases(words)), encoding="utf-8")
    return out


def _pause(avant: dict, apres: dict) -> int:
    """Silence en ms entre la fin d'un mot et le début du suivant (négatif si ça se chevauche)."""
    return apres["startMs"] - avant["endMs"]


def _assemble(mots: list[dict]) -> Phrase:
    texte = " ".join(m["text"].strip() for m in mots)
    return mots[0]["startMs"] / MS_PAR_S, mots[-1]["endMs"] / MS_PAR_S, texte


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dossiers", type=Path, nargs="+")
    code = 0
    for folder in parser.parse_args(argv).dossiers:
        folder = folder.resolve()
        if not (folder / "work" / "words.json").exists():
            print(f"{folder.name} : work/words.json absent", file=sys.stderr)
            code = 1
            continue
        print(f"phrases : {write_phrases(folder)}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
