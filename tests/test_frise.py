import errno
import pathlib
import shutil
import subprocess

import frise
import numpy as np
import pytest

PLANS = [
    {"de": 0.0, "a": 2.0, "mode": "A"},
    {"de": 2.0, "a": 5.0, "mode": "plein"},
    {"de": 5.0, "a": 13.0, "mode": "A"},
]


def test_lignes_couvrent_toute_la_duree():
    assert frise.segments(13.0) == [(0.0, 6.0), (6.0, 12.0), (12.0, 13.0)]


def test_reste_plus_court_qu_une_image_sans_ligne():
    # demo-vs-vraie-vie (18,176 s) : une ligne de 0,176 s n'a aucune image et faisait planter la frise
    assert frise.segments(18.176) == [(0.0, 6.0), (6.0, 12.0), (12.0, 18.0)]
    assert frise.segments(18.5) == [(0.0, 6.0), (6.0, 12.0), (12.0, 18.0), (18.0, 18.5)]


def test_marques_coupes_sans_le_premier_plan():
    assert frise.marques_coupes(PLANS) == [2.0, 5.0]


def test_voies_separent_les_etiquettes_qui_se_chevauchent():
    """« Claude » (6 caractères) occupe plus de 50 px : « peut » placé à 50 px passe sur une 2e voie."""
    assert frise.repartir_voies([(0, "Claude"), (50, "peut")]) == [0, 1]


def test_voie_reutilisee_quand_la_place_est_libre():
    assert frise.repartir_voies([(0, "tick"), (200, "tick")]) == [0, 0]


def test_repartir_voies_rend_une_voie_par_etiquette_dans_l_ordre():
    assert frise.repartir_voies([(0, "a"), (1, "b"), (2, "c")]) == [0, 1, 2]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_frise_dessine_lignes_de_6_secondes(tmp_path):
    video = tmp_path / "final.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1080x1920:rate=30:duration=13",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=13", "-shortest",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)],
        check=True,
    )
    mots = [{"text": " Claude", "startMs": 500, "endMs": 900}, {"text": " c'est:x", "startMs": 950, "endMs": 1300}]
    sons = [[0.4, "tick"], [0.45, "dossier/tampon'x"], [12.5, "fin"]]
    out = frise.frise(video, PLANS, mots, sons, tmp_path / "frise.png")
    assert out.exists() and out.stat().st_size > 0
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    assert int(probe.stdout.strip()) == frise.LARGEUR


def test_frise_sans_video_leve_une_erreur_claire(tmp_path):
    with pytest.raises(FileNotFoundError):
        frise.frise(tmp_path / "absent.mp4", PLANS, [], [], tmp_path / "f.png")


def test_etiquette_au_bord_droit_reste_dans_la_ligne():
    """Un mot dit à la fin de la ligne se cale à gauche au lieu de sortir du cadre."""
    [(x, texte)] = frise.cales([(1075, "rapport")])
    assert x + len(texte) * frise.LARG_CARACTERE <= frise.LARGEUR
    assert texte == "rapport"


def test_cales_garde_l_ordre_par_position():
    assert frise.cales([(900, "b"), (10, "a")]) == [(10, "a"), (900, "b")]


def test_largeur_onde_suit_la_duree_de_la_ligne():
    """La dernière ligne (3 s) ne s'étire pas sur toute la largeur : son onde fait la moitié."""
    assert frise.largeur_onde(3.0) == frise.LARGEUR // 2
    assert frise.largeur_onde(frise.LIGNE_S) == frise.LARGEUR


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_onde_de_derniere_ligne_courte_reste_a_gauche(tmp_path):
    """Un son fort sur 3 s : la moitié droite de l'onde reste vide (pas d'étirement sur 6 s)."""
    video = tmp_path / "court.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-c:a", "aac", str(video)],
        check=True,
    )
    onde = tmp_path / "onde.png"
    frise._onde(video, 0.0, 3.0, onde)
    brut = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(onde), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        capture_output=True, check=True,
    ).stdout
    pixels = np.frombuffer(brut, np.uint8).reshape(frise.HAUTEUR_ONDE, frise.LARGEUR)
    gauche, droite = pixels[:, : frise.LARGEUR // 2].mean(), pixels[:, frise.LARGEUR // 2 + 10:].mean()
    assert gauche > 2 * droite + 1


def test_frise_deplace_la_ligne_unique_meme_si_renommage_refuse(tmp_path, monkeypatch):
    """Temp sur C:, projet sur D: : Path.replace échoue entre disques, shutil.move doit prendre le relais."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg absent")
    video = tmp_path / "court.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=2",
         "-f", "lavfi", "-i", "sine=duration=2", "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video)],
        check=True,
    )

    def refuse(self, cible):
        raise OSError(errno.EXDEV, "périphérique différent")

    monkeypatch.setattr(pathlib.Path, "replace", refuse)
    out = frise.frise(video, PLANS, [], [], tmp_path / "frise.png")
    assert out.exists() and out.stat().st_size > 0


def test_texte_desactive_l_expansion_des_percents(tmp_path):
    """Un texte dit ou un nom de son contenant « %{...} » reste affiché tel quel."""
    filtre = frise._texte(0, 0, "100%{t}", "0x000000", tmp_path, 1)
    assert ":expansion=none" in filtre


def test_appels_ffmpeg_ont_un_delai_maximum(tmp_path, monkeypatch):
    appels = []

    def faux(args, **kwargs):
        appels.append(kwargs)
        return subprocess.CompletedProcess(args, 0, stdout="3.0\n" if "format=duration" in args else "1\n")

    monkeypatch.setattr(frise.subprocess, "run", faux)
    frise._duree(tmp_path / "v.mp4")
    frise._a_du_son(tmp_path / "v.mp4")
    frise._onde(tmp_path / "v.mp4", 0.0, 3.0, tmp_path / "o.png")
    assert len(appels) == 4
    assert all(a.get("timeout") == frise.DELAI_FFMPEG_S for a in appels)


def test_nom_court_garde_le_dernier_segment_tronque():
    long = "banque-sons/pack-a/CLIC_bouton-metal-loquet-proche-sourd-tres-long-02"
    assert frise.nom_court("carte") == "carte"
    assert frise.nom_court("kenney_interface-sounds/Audio/switch_002") == "switch_002"
    assert len(frise.nom_court(long)) == frise.NOM_SON_MAX
    assert frise.nom_court(long).startswith("CLIC_")


def test_trait_du_son_reste_a_son_instant_meme_si_l_etiquette_est_recalee():
    """une étiquette longue recalée à gauche emportait son trait, le son semblait à 12 s au lieu de 16,9 s."""
    traits = frise.traits([1.0], [(5.9, "x" * 80)], y_mots=250)
    assert (frise._x(1.0), 0, 250, frise.INK) in traits
    assert (frise._x(5.9), 0, 250, frise.ACCENT) in traits
