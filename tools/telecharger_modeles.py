"""Télécharge les modèles nécessaires aux outils (MediaPipe Face Landmarker, licence Apache 2.0).

Usage : python tools/telecharger_modeles.py
Le fichier est écrit dans tools/modeles/ et vérifié par sha256 ; un fichier déjà présent et valide est conservé.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent / "modeles"
FACE_LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                       "float16/1/face_landmarker.task")
FACE_LANDMARKER_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
DELAI_RESEAU = 60  # s


def sha256(chemin: Path) -> str:
    return hashlib.sha256(chemin.read_bytes()).hexdigest()


def telecharger(url: str, cible: Path, empreinte: str) -> Path:
    """Télécharge `url` vers `cible` ; lève ValueError si l'empreinte ne correspond pas (fichier supprimé)."""
    if cible.exists() and sha256(cible) == empreinte:
        return cible
    cible.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=DELAI_RESEAU) as reponse:  # noqa: S310 (URL fixe en https)
        cible.write_bytes(reponse.read())
    if sha256(cible) != empreinte:
        cible.unlink()
        raise ValueError(f"empreinte sha256 inattendue pour {url}")
    return cible


def main() -> int:
    try:
        chemin = telecharger(FACE_LANDMARKER_URL, DOSSIER / "face_landmarker.task", FACE_LANDMARKER_SHA256)
    except (OSError, ValueError) as err:
        print(f"échec du téléchargement : {err}", file=sys.stderr)
        return 1
    print(f"modèle prêt : {chemin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
