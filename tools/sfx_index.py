"""Index de la banque de bruitages assets/sfx/** -> assets/sfx/index.json.

Chaque son reçoit un id stable et lisible (ex. « kenney-impact/impactWood_heavy_002 ») que la fiche montage.json
peut citer, avec son chemin, sa durée, son pic, son niveau moyen (RMS), son attaque et des tags tirés du dossier
et du nom. Une fiche ne peut citer qu'un son présent dans cet index.

Mesures faites sur un décodage stéréo à 16 kHz (précision 0,06 ms) :
  pic_dbfs   pic absolu, tous canaux confondus
  rms_dbfs   niveau moyen : RMS sur tous les échantillons
  attaque    temps du premier échantillon au-dessus de pic - 30 dB (le choc réel, pas le début du fichier)

Usage : .venv/Scripts/python.exe -I tools/sfx_index.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SFX_DIR = ROOT / "assets" / "sfx"
INDEX_PATH = SFX_DIR / "index.json"
EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac"}
ANALYSE_HZ = 16000  # Hz : suffisant pour l'attaque (62 µs par échantillon)
ATTAQUE_SEUIL_DB = -30.0  # dB sous le pic : au-dessus, le son est « arrivé »
SLUG_INVALIDES = re.compile(r"[^A-Za-z0-9_-]+")  # pas de point : un segment « .. » ferait sortir du dossier
SLUG_TIRETS = re.compile(r"-{2,}")
SLUG_VIDE = "son"  # nom entièrement hors ASCII : id de repli
TAG_MIN_LEN = 3
EMPREINTE_LONGUEUR = 8  # caractères du hash du chemin pour départager deux ids identiques
DELAI_FFMPEG_S = 120  # s : au-delà, ffmpeg est bloqué et la mesure lève une erreur


def slug(texte: str) -> str:
    """Morceau d'id sûr pour une URL et lisible : lettres et chiffres gardés, le reste devient « - »."""
    return SLUG_TIRETS.sub("-", SLUG_INVALIDES.sub("-", texte)).strip("-") or SLUG_VIDE


def tags_for(dossier: str, nom_fichier: str) -> list[str]:
    """Mots du dossier et du nom de fichier (coupés aux séparateurs et aux majuscules), sans chiffres ni extension."""
    stem = Path(nom_fichier).stem
    mots = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", f"{dossier} {stem}")
    tags: list[str] = []
    for mot in (m.lower() for m in mots):
        if len(mot) >= TAG_MIN_LEN and mot not in tags:
            tags.append(mot)
    return tags


def _decode(path: Path) -> np.ndarray:
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", str(ANALYSE_HZ), "-f", "f32le", "-"],
        capture_output=True, check=False, timeout=DELAI_FFMPEG_S,
    )
    if res.returncode != 0 or not res.stdout:
        raise ValueError(f"décodage impossible ({res.stderr.decode('utf-8', 'replace').strip() or 'sortie vide'})")
    return np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2)


def mesure(path: Path) -> dict:
    """Durée (s), pic et RMS (dBFS), attaque (s). Lève ValueError si le fichier est illisible ou silencieux."""
    samples = _decode(path)
    peak = float(np.max(np.abs(samples)))
    if peak <= 0.0:
        raise ValueError("silence : aucun échantillon non nul")
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    seuil = peak * 10 ** (ATTAQUE_SEUIL_DB / 20)
    premier = int(np.argmax(np.max(np.abs(samples), axis=1) >= seuil))
    return {
        "duree": round(len(samples) / ANALYSE_HZ, 3),
        "pic_dbfs": round(20 * np.log10(peak), 2),
        "rms_dbfs": round(20 * np.log10(rms), 2),
        "attaque": round(premier / ANALYSE_HZ, 3),
    }


def _ids(fichiers: list[Path], racine: Path) -> dict[Path, str]:
    """id = dossier/nom. Si deux fichiers ont le même id (même nom, autre extension, ou « a b » et « a-b »),
    l'extension s'ajoute ; s'il reste un doublon, un hash du chemin relatif le départage (stable)."""
    base = {f: "/".join(slug(p) for p in f.relative_to(racine).with_suffix("").parts) for f in fichiers}
    compte_base = _compte(base.values())
    avec_ext = {f: (f"{ident}{f.suffix.lower()}" if compte_base[ident] > 1 else ident)
                for f, ident in base.items()}
    compte = _compte(avec_ext.values())
    return {f: (ident if compte[ident] == 1 else f"{ident}~{_empreinte(f, racine)}") for f, ident in avec_ext.items()}


def _compte(valeurs) -> dict[str, int]:
    compte: dict[str, int] = {}
    for v in valeurs:
        compte[v] = compte.get(v, 0) + 1
    return compte


def _empreinte(f: Path, racine: Path) -> str:
    return hashlib.sha1(f.relative_to(racine).as_posix().encode("utf-8")).hexdigest()[:EMPREINTE_LONGUEUR]


def build_index(racine: Path = SFX_DIR) -> tuple[list[dict], list[str]]:
    """Mesure chaque son de `racine`. Renvoie (entrées triées par id, erreurs lisibles)."""
    fichiers = sorted(p for p in racine.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    ids = _ids(fichiers, racine)
    entries: list[dict] = []
    erreurs: list[str] = []
    for f in fichiers:
        chemin = f.relative_to(racine).as_posix()
        try:
            mesures = mesure(f)
        except ValueError as err:
            erreurs.append(f"{chemin} : {err}")
            continue
        dossier = f.relative_to(racine).parts[0]
        entries.append({"id": ids[f], "chemin": chemin, **mesures, "tags": tags_for(dossier, f.name)})
    return sorted(entries, key=lambda e: e["id"]), erreurs


def write_index(entries: list[dict], erreurs: list[str], out: Path) -> None:
    """Écrit l'index via un fichier temporaire : un échec en cours d'écriture garde l'ancien index."""
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps({"sons": entries, "erreurs": erreurs}, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)  # après os.replace, le temporaire n'existe plus


def main() -> int:
    debut = time.time()
    entries, erreurs = build_index(SFX_DIR)
    write_index(entries, erreurs, INDEX_PATH)
    print(f"{len(entries)} sons indexés en {time.time() - debut:.0f} s -> {INDEX_PATH}")
    for err in erreurs:
        print(f"ERREUR {err}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
