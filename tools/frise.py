"""Planche « frise » d'un reel assemblé : la vidéo finale en lignes de 6 s, pour voir d'un coup d'œil
si chaque son tombe sur un événement visible et un mot (idée de browser-use/video-use, MIT).

Par ligne, de haut en bas :
  - une image toutes les 0,5 s (bande de 12 images) ;
  - la forme d'onde du mix ;
  - les mots dits, à leur instant (voies pour qu'ils ne se chevauchent pas) ;
  - les sons de montage.json, avec leur nom (voies) ; chaque son trace aussi un trait sur la bande.
Les coupes de plans sont des traits verticaux pleine hauteur.

Usage : appelée par tools/controle.py (work/controle/audit/frise.png).
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # lancé avec python -I : tools/ n'est pas dans le chemin
import planche  # noqa: E402  (police, couleurs, empilement des lignes)

LIGNE_S = 6.0  # durée d'une ligne de la frise
PAS_IMAGE_S = 0.5  # une image de la bande toutes les 0,5 s
IMAGES_PAR_LIGNE = round(LIGNE_S / PAS_IMAGE_S)
LARGEUR = 1080  # px : largeur d'une ligne
HAUTEUR_IMAGE = 160  # px : bande d'images
HAUTEUR_ONDE = 90  # px : forme d'onde
TAILLE_TEXTE = 22  # px
LARG_CARACTERE = 0.6 * TAILLE_TEXTE  # police à chasse fixe : 0,6 em par caractère
ESPACE_ETIQUETTES = 8  # px entre deux étiquettes d'une même voie
MARGE_ETIQUETTE = 3  # px entre une étiquette et le bord droit
HAUTEUR_VOIE = 28  # px
MARGE_BAS = 12  # px
LARGEUR_TRAIT = 2  # px : coupes et sons
NOM_SON_MAX = 24  # caractères : les ids de banque (« dossier/…/fichier ») sont coupés au dernier segment
DELAI_FFMPEG_S = 120  # s : au-delà, un appel ffmpeg / ffprobe est bloqué et lève une erreur
MS_PAR_S = 1000
INK = planche.INK
PAPER = planche.PAPER
FOND_ONDE = "black"  # fond natif de showwavespic (sans option de couleur) : la complétion le reprend
ACCENT = "0x1F2BD8"  # bleu, seul accent : les sons

Son = tuple[float, str]
Etiquette = tuple[int, str, int, str]  # (x, texte, y, couleur), en px dans la ligne
Trait = tuple[int, int, int, str]  # (x, y, hauteur, couleur)


def segments(duree: float) -> list[tuple[float, float]]:
    """Lignes de LIGNE_S secondes qui couvrent toute la vidéo, sauf un reste plus court que PAS_IMAGE_S
    (aucune image à y mettre : fin du carton, sans voix)."""
    out = []
    debut = 0.0
    while debut < duree - PAS_IMAGE_S + 1e-6:
        out.append((debut, min(debut + LIGNE_S, duree)))
        debut += LIGNE_S
    return out


def marques_coupes(plans: list[dict]) -> list[float]:
    """Instants des changements de plan (le premier plan ne coupe rien)."""
    return [p["de"] for p in plans[1:]]


def cales(etiquettes: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Étiquettes (x px) ramenées dans la ligne si elles déborderaient à droite, triées par x."""
    out = []
    for x, texte in etiquettes:
        largeur = len(texte) * LARG_CARACTERE + MARGE_ETIQUETTE
        out.append((max(0, min(x, round(LARGEUR - largeur))), texte))
    return sorted(out)


def nom_court(nom: str) -> str:
    """Nom d'un son lisible sur la frise : dernier segment de l'id, NOM_SON_MAX caractères au plus."""
    return nom.rsplit("/", 1)[-1][:NOM_SON_MAX]


def traits(coupes: list[float], sons: list[tuple[float, str]], y_mots: int) -> list[Trait]:
    """Traits des coupes et des sons, à leur vrai instant (jamais à la place de l'étiquette recalée)."""
    return [(_x(t), 0, y_mots, INK) for t in coupes] + [(_x(t), 0, y_mots, ACCENT) for t, _ in sons]


def repartir_voies(etiquettes: list[tuple[int, str]]) -> list[int]:
    """Voie de chaque étiquette (x en px, triées par x) : la première voie libre à sa position."""
    libre_des: list[float] = []  # px où chaque voie se libère
    voies = []
    for x, texte in etiquettes:
        largeur = len(texte) * LARG_CARACTERE + ESPACE_ETIQUETTES
        voie = next((k for k, fin in enumerate(libre_des) if fin <= x), None)
        if voie is None:
            libre_des.append(0.0)
            voie = len(libre_des) - 1
        libre_des[voie] = x + largeur
        voies.append(voie)
    return voies


def frise(video: Path, plans: list[dict], mots: list[dict], sons: list[Son], out: Path) -> Path:
    """Écrit la frise de `video` dans `out`. `mots` : entrées de words.json ; `sons` : (t s, nom)."""
    if not video.exists():
        raise FileNotFoundError(f"vidéo absente : {video}")
    duree = _duree(video)
    mots_t = [(m["startMs"] / MS_PAR_S, m["text"].strip()) for m in mots if m["text"].strip()]
    coupes = marques_coupes(plans)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        shutil.copy(planche.FONTS / planche.FONT, tmp_dir / planche.FONT)  # police en chemin relatif
        rows = []
        for i, (debut, fin) in enumerate(segments(duree)):
            row = tmp_dir / f"ligne-{i:02d}.png"
            _ligne(video, debut, fin - debut, _dans(mots_t, debut, fin), _dans(sons, debut, fin),
                   [t - debut for t in coupes if debut <= t < fin], tmp_dir, row)
            rows.append(row)
        if len(rows) == 1:
            shutil.move(rows[0], out)  # entre disques (temp C:, projet D:) replace échoue
        else:
            planche._stack(rows, out)
    return out


def _dans(items: list[tuple[float, str]], debut: float, fin: float) -> list[tuple[float, str]]:
    """Éléments dont l'instant tombe dans [debut, fin[, ramenés au début de la ligne."""
    return [(t - debut, texte) for t, texte in items if debut <= t < fin]


def _duree(video: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, encoding="utf-8", errors="replace", check=True, timeout=DELAI_FFMPEG_S,
    )
    return float(probe.stdout.strip())


def _x(t: float) -> int:
    """Position en px d'un instant relatif au début de la ligne."""
    return round(t / LIGNE_S * LARGEUR)


def _ligne(video: Path, debut: float, duree: float, mots: list[tuple[float, str]],
           sons: list[tuple[float, str]], coupes: list[float], tmp_dir: Path, out: Path) -> None:
    """Une ligne : bande d'images et onde, puis mots et sons en voies, coupes en traits."""
    onde = tmp_dir / f"onde-{out.stem}.png"
    _onde(video, debut, duree, onde)
    mots_x = cales([(_x(t), texte) for t, texte in mots])
    sons_x = cales([(_x(t), nom_court(nom)) for t, nom in sons])
    voies_mots = repartir_voies(mots_x)
    voies_sons = repartir_voies(sons_x)
    y_mots = HAUTEUR_IMAGE + HAUTEUR_ONDE
    y_sons = y_mots + (max(voies_mots, default=0) + 1) * HAUTEUR_VOIE
    hauteur = y_sons + (max(voies_sons, default=0) + 1) * HAUTEUR_VOIE + MARGE_BAS
    etiquettes: list[Etiquette] = [
        (x, texte, y_mots + v * HAUTEUR_VOIE + 4, INK) for (x, texte), v in zip(mots_x, voies_mots)
    ] + [
        (x, nom, y_sons + v * HAUTEUR_VOIE + 4, ACCENT) for (x, nom), v in zip(sons_x, voies_sons)
    ]
    _rend_ligne(video, debut, duree, onde, etiquettes, traits(coupes, sons, y_mots), hauteur, tmp_dir, out)


def largeur_onde(duree: float) -> int:
    """Largeur de l'onde d'une ligne, proportionnelle à sa durée à l'échelle de LIGNE_S (la dernière est courte)."""
    return min(LARGEUR, max(1, round(duree / LIGNE_S * LARGEUR)))


def _onde(video: Path, debut: float, duree: float, out: Path) -> None:
    """Forme d'onde du mix, complétée à droite jusqu'à LARGEUR ; sans piste son, ligne plate."""
    source = ["-i", str(video)] if _a_du_son(video) else ["-f", "lavfi", "-i", f"anullsrc=d={duree:.3f}"]
    entree = ["-ss", f"{debut:.3f}", "-t", f"{duree:.3f}"] if source[0] == "-i" else []
    graphe = (f"[0:a]showwavespic=s={largeur_onde(duree)}x{HAUTEUR_ONDE}:colors={PAPER},"
              f"pad={LARGEUR}:{HAUTEUR_ONDE}:0:0:color={FOND_ONDE}[w]")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *entree, *source, "-filter_complex", graphe,
         "-map", "[w]", "-frames:v", "1", str(out)],
        check=True, timeout=DELAI_FFMPEG_S,
    )


def _a_du_son(video: Path) -> bool:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0",
         str(video)],
        capture_output=True, encoding="utf-8", errors="replace", check=True, timeout=DELAI_FFMPEG_S,
    )
    return bool(probe.stdout.strip())


def _chaine(etiquettes: list[Etiquette], traits: list[Trait], debut: float, tmp_dir: Path) -> str:
    """Suite de filtres drawbox / drawtext ; chaque texte passe par un fichier (aucun échappement)."""
    parts = [f"drawbox=x={x}:y={y}:w={LARGEUR_TRAIT}:h={h}:color={c}:t=fill" for x, y, h, c in traits]
    parts.append(_texte(4, 4, f"{debut:04.1f} s", INK, tmp_dir, 0, fond=True))
    parts += [_texte(x + 3, y, texte, couleur, tmp_dir, n) for n, (x, texte, y, couleur) in enumerate(etiquettes, 1)]
    return ",".join(parts)


def _texte(x: int, y: int, texte: str, couleur: str, tmp_dir: Path, n: int, fond: bool = False) -> str:
    fichier = tmp_dir / f"texte-{n:03d}.txt"
    fichier.write_text(texte, encoding="utf-8")
    boite = f":box=1:boxcolor={PAPER}:boxborderw=3" if fond else ""
    return (f"drawtext=fontfile={planche.FONT}:textfile={fichier.name}:fontcolor={couleur}"
            f":fontsize={TAILLE_TEXTE}:x={x}:y={y}{boite}:expansion=none")


def _rend_ligne(video: Path, debut: float, duree: float, onde: Path, etiquettes: list[Etiquette],
                traits: list[Trait], hauteur: int, tmp_dir: Path, out: Path) -> None:
    graphe = (
        f"[0:v]fps={1 / PAS_IMAGE_S},scale={LARGEUR // IMAGES_PAR_LIGNE}:{HAUTEUR_IMAGE},setsar=1,"
        f"tile={IMAGES_PAR_LIGNE}x1:color={PAPER}[bande];"
        f"[1:v]format=rgb24[onde];"
        f"[bande][onde]vstack,pad={LARGEUR}:{hauteur}:0:0:color={PAPER},"
        f"{_chaine(etiquettes, traits, debut, tmp_dir)}[out]"
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{debut:.3f}", "-t", f"{duree:.3f}", "-i", str(video),
         "-i", str(onde), "-filter_complex", graphe, "-map", "[out]", "-frames:v", "1", str(out)],
        check=True, cwd=tmp_dir, timeout=DELAI_FFMPEG_S,  # police et textes en chemins relatifs
    )
