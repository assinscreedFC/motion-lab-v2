"""Mots d'un plan, découpés en syllabes, pour faire parler une marionnette (bouche calée sur la voix).

Lit <reel>/work/words.json (mots alignés, en ms), garde les mots du plan [de, a] (secondes du reel) et écrit
<pièce>/src/mots.js :
  const MOTS = [{ "w": "robot", "t0": 1.0, "t1": 1.4, "syl": [[t0, t1, ouverture, rond], ...] }, ...];
Temps absolus (secondes du reel), comme les instants des scènes ; la pièce les lit avec parleMots(MOTS, OFF)
(animate/styles/da-hachures/marionnette.js). Chaque mot est partagé à parts égales entre ses syllabes ; l'ouverture
de la bouche vient de la voyelle (a ouvert, o rond, i fermé). Ajouter "src/mots.js" au "build" de piece.json, avant
"src/scenes.js".

Usage : python -I tools/mots_piece.py <dossier_du_reel> <dossier_de_la_piece> --de 7.9 --a 11.6
"""
import argparse
import json
import re
import sys
from pathlib import Path

MS_PAR_S = 1000
DECIMALES = 3
VOYELLES = re.compile(r"[aeiouyàâäéèêëîïôöùûüœ]+")
# (motif dans le groupe de voyelles, ouverture 0..1, lèvres arrondies), du plus précis au plus général
TIMBRES = (
    ("ou", 0.4, True), ("eau", 0.8, True), ("au", 0.8, True), ("oi", 1.0, False), ("ai", 0.6, False),
    ("ei", 0.6, False), ("eu", 0.6, True), ("œ", 0.6, True), ("a", 1.0, False), ("à", 1.0, False),
    ("â", 1.0, False), ("o", 0.8, True), ("ô", 0.8, True), ("u", 0.4, True), ("ù", 0.4, True), ("û", 0.4, True),
    ("i", 0.4, False), ("y", 0.4, False), ("î", 0.4, False), ("ï", 0.4, False),
)
OUVERTURE_E = 0.6      # é, è, ê, e : bouche mi-ouverte
OUVERTURE_CHIFFRE = 0.6

Syllabe = tuple[float, bool]


def syllabes(texte: str) -> list[Syllabe]:
    """Syllabes d'un mot français : (ouverture, rond) par groupe de voyelles ; e muet final retiré ;
    un chiffre = une."""
    brut = texte.lower().strip()
    chiffres = re.sub(r"\D", "", brut)
    lettres = re.sub(r"[^a-zàâäéèêëîïôöùûüœç]", "", brut)
    if chiffres and not lettres:
        return [(OUVERTURE_CHIFFRE, False)] * len(chiffres)
    groupes = VOYELLES.findall(lettres)
    if len(groupes) > 1 and groupes[-1] == "e" and re.search(r"es?$", lettres):
        groupes = groupes[:-1]   # e muet : phrase, tâche, une
    return [_timbre(g) for g in groupes]


def _timbre(groupe: str) -> Syllabe:
    for motif, ouverture, rond in TIMBRES:
        if motif in groupe:
            return ouverture, rond
    return OUVERTURE_E, False


def mots_du_plan(words: list[dict], de: float, a: float) -> list[dict]:
    """Mots qui touchent le plan [de, a], chacun avec ses syllabes [t0, t1, ouverture, rond] (temps absolus, s)."""
    if a <= de:
        raise ValueError(f"plan vide ou à l'envers : de {de} a {a}")
    out = []
    for mot in words:
        t0, t1 = mot["startMs"] / MS_PAR_S, mot["endMs"] / MS_PAR_S
        syl = syllabes(mot["text"])
        if t1 <= de or t0 >= a or not syl:
            continue
        pas = (t1 - t0) / len(syl)
        out.append({
            "w": mot["text"].strip(), "t0": round(t0, DECIMALES), "t1": round(t1, DECIMALES),
            "syl": [[round(t0 + i * pas, DECIMALES), round(t0 + (i + 1) * pas, DECIMALES), ouv, int(rond)]
                    for i, (ouv, rond) in enumerate(syl)],
        })
    return out


def ecrire(reel: Path, piece: Path, de: float, a: float) -> Path:
    """Écrit <pièce>/src/mots.js pour le plan [de, a] du reel ; rend son chemin."""
    source = reel / "work" / "words.json"
    if not source.is_file():
        raise FileNotFoundError(f"pas de words.json : {source}")
    mots = mots_du_plan(json.loads(source.read_text(encoding="utf-8")), de, a)
    chemin = piece / "src" / "mots.js"
    chemin.parent.mkdir(parents=True, exist_ok=True)
    entete = (f"// Généré par tools/mots_piece.py depuis {source.as_posix()}, plan {de}-{a} s (temps du reel).\n"
              "// Ne pas éditer à la main : relancer l'outil.\n")
    chemin.write_text(entete + "const MOTS = " + json.dumps(mots, ensure_ascii=False) + ";\n", encoding="utf-8")
    return chemin


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reel", type=Path)
    parser.add_argument("piece", type=Path)
    parser.add_argument("--de", type=float, required=True, help="début du plan (s du reel)")
    parser.add_argument("--a", type=float, required=True, help="fin du plan (s du reel)")
    args = parser.parse_args(argv)
    chemin = ecrire(args.reel, args.piece, args.de, args.a)
    mots = json.loads(chemin.read_text(encoding="utf-8").split("const MOTS = ", 1)[1].rstrip().rstrip(";"))
    print(f"{chemin} : {len(mots)} mot(s), {sum(len(m['syl']) for m in mots)} syllabe(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
