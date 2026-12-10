import json
import shutil
import subprocess

import aveugle
import pytest

PLANS = [
    {"de": 0, "a": 0.9, "mode": "A"},
    {"de": 0.9, "a": 7.9, "mode": "A", "scene": "scenes/W1.mp4", "t0": 0.9},
    {"de": 7.9, "a": 11.5, "mode": "plein", "scene": "scenes/T1.mp4", "t0": 7.9},
    {"de": 11.5, "a": 13.0, "mode": "visage", "zoom": 1.08},
]


def test_seuls_les_plans_avec_scene_sont_testes():
    assert [p["de"] for p in aveugle.plans_a_tester(PLANS)] == [0.9, 7.9]


def test_instants_dans_le_plan_et_loin_de_la_coupe():
    t1, t2 = aveugle.instants(7.9, 11.5)
    assert 7.9 < t1 < t2 <= 11.5 - aveugle.MARGE_COUPE_S
    court_1, court_2 = aveugle.instants(10.0, 10.5)
    assert 10.0 < court_1 < court_2 <= 10.5 - aveugle.MARGE_COUPE_S


def test_plan_long_a_une_image_toutes_les_quelques_secondes():
    temps = aveugle.instants(0.9, 7.9)
    assert len(temps) == 3
    assert list(temps) == sorted(temps) and temps[-1] == pytest.approx(7.9 - aveugle.MARGE_COUPE_S)


def test_zone_scene_exclut_visage_et_sous_titres():
    assert aveugle.zone_scene("A") == (1080, 930, 0, 0)
    assert aveugle.zone_scene("plein") == (1080, 1340, 0, 0)


def test_phrase_du_plan_garde_les_phrases_qui_le_chevauchent():
    ph = [(0.05, 1.9, "un"), (2.0, 5.0, "deux"), (7.8, 11.0, "trois")]
    assert aveugle.phrase_du_plan(ph, 0.9, 7.9) == "un deux"  # « trois » ne déborde que de 0,1 s


def test_dossier_de_sortie_refuse_dans_le_reel(tmp_path):
    reel = tmp_path / "reels" / "2026-10-22-sujet"
    reel.mkdir(parents=True)
    with pytest.raises(ValueError, match="hors du dossier du reel"):
        aveugle.verifier_sortie(reel, reel / "work" / "aveugle")
    (tmp_path / "plein").mkdir()
    (tmp_path / "plein" / "x.png").write_bytes(b"")
    with pytest.raises(ValueError, match="vide"):
        aveugle.verifier_sortie(reel, tmp_path / "plein")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_preparer_ecrit_images_neutres_et_cle(tmp_path):
    reel = tmp_path / "reels" / "2026-10-22-sujet"
    (reel / "work").mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=1080x1920:rate=30:duration=13",
                    str(reel / "final.mp4")], check=True)
    (reel / "montage.json").write_text(json.dumps({"plans": PLANS}), encoding="utf-8")
    mots = [{"text": "Bonjour.", "startMs": 1000, "endMs": 1500}, {"text": "Suite.", "startMs": 9000, "endMs": 9500}]
    (reel / "work" / "words.json").write_text(json.dumps(mots), encoding="utf-8")
    sortie = tmp_path / "aveugle"
    images = aveugle.preparer(reel, sortie)
    assert [p.name for p in images] == ["p1a.png", "p1b.png", "p1c.png", "p2a.png", "p2b.png"]
    cle = json.loads((reel / "work" / "aveugle-cle.json").read_text(encoding="utf-8"))
    assert [c["plan"] for c in cle] == [1, 2]
    assert cle[0]["phrase"] == "Bonjour." and cle[1]["phrase"] == "Suite."
    largeur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width", "-of", "csv=p=0",
                              str(images[0])], capture_output=True, encoding="utf-8", check=True).stdout.strip()
    assert int(largeur) == aveugle.LARGEUR_TELEPHONE


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_storyboard_images_fixes_reduites_et_renommees(tmp_path):
    """le test à l'aveugle doit passer AVANT l'animation, sur les images clés fixes du storyboard."""
    source = tmp_path / "sb"
    source.mkdir()
    for nom in ("k1a", "k1b", "k2a"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:size=1080x960",
                        "-frames:v", "1", str(source / f"{nom}.png")], check=True)
    images = aveugle.preparer_storyboard(source, tmp_path / "neutre")
    assert [p.name for p in images] == ["p1a.png", "p1b.png", "p2a.png"]
    largeur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width", "-of", "csv=p=0",
                              str(images[0])], capture_output=True, encoding="utf-8", check=True).stdout.strip()
    assert int(largeur) == aveugle.LARGEUR_TELEPHONE


def test_storyboard_refuse_un_nom_hors_convention(tmp_path):
    (tmp_path / "sb").mkdir()
    (tmp_path / "sb" / "reel-exemple-plan1.png").write_bytes(b"")
    with pytest.raises(ValueError, match="k<plan><lettre>"):
        aveugle.preparer_storyboard(tmp_path / "sb", tmp_path / "neutre")


def test_main_refuse_un_reel_sans_final(tmp_path, capsys):
    reel = tmp_path / "reels" / "2026-10-22-sujet"
    reel.mkdir(parents=True)
    assert aveugle.main([str(reel), "--out", str(tmp_path / "neutre")]) == 1
    assert "final.mp4 absent" in capsys.readouterr().err


def test_main_exige_un_reel_ou_un_storyboard(tmp_path):
    with pytest.raises(SystemExit):
        aveugle.main(["--out", str(tmp_path / "neutre")])


def test_main_storyboard_mal_nomme_rend_une_erreur(tmp_path, capsys):
    (tmp_path / "sb").mkdir()
    (tmp_path / "sb" / "sujet.png").write_bytes(b"")
    assert aveugle.main(["--storyboard", str(tmp_path / "sb"), "--out", str(tmp_path / "neutre")]) == 1
    assert "k<plan><lettre>" in capsys.readouterr().err


def test_main_reel_sans_montage_rend_une_erreur(tmp_path, capsys):
    reel = tmp_path / "reels" / "2026-10-22-sujet"
    (reel / "work").mkdir(parents=True)
    (reel / "final.mp4").write_bytes(b"")
    (reel / "montage.json").write_text("{}", encoding="utf-8")
    assert aveugle.main([str(reel), "--out", str(tmp_path / "neutre")]) == 1
    assert "plans" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_main_storyboard_ecrit_les_images(tmp_path, capsys):
    source = tmp_path / "sb"
    source.mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=white:size=1080x960",
                    "-frames:v", "1", str(source / "k1a.png")], check=True)
    assert aveugle.main(["--storyboard", str(source), "--out", str(tmp_path / "neutre")]) == 0
    assert "1 images" in capsys.readouterr().out
