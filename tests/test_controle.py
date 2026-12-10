import json
import subprocess
from pathlib import Path

import controle
import numpy as np
import pytest

PLANS = [
    {"de": 0.0, "a": 1.0, "mode": "A", "scene": "s/a.mp4", "t0": 0.0, "frames": 31},
    {"de": 1.0, "a": 2.0, "mode": "plein", "scene": "s/b.mp4", "t0": 1.0, "frames": 31},
    {"de": 2.0, "a": 3.0, "mode": "visage"},
    {"de": 3.0, "a": 4.0, "mode": "plein", "scene": "s/c.mp4", "t0": 3.0, "frames": 31},
]


def test_cut_times_lists_every_plan_change():
    assert controle.cut_times(PLANS) == [1.0, 2.0, 3.0]


@pytest.fixture(autouse=True)
def yeux_ouverts(monkeypatch):
    """Les vidéos de test n'ont pas de visage : la mesure des yeux est simulée (yeux ouverts)."""
    monkeypatch.setattr(controle, "mesure_yeux", lambda video, t: [0.0] * 6)


@pytest.fixture(autouse=True)
def son_et_cadrage_bons(monkeypatch):
    """Les vidéos de test sont muettes et sans visage : volume et cadrage sont mesurés dans leurs propres tests."""
    monkeypatch.setattr(controle, "mesure_loudnorm", lambda path: {"input_i": "-10.0"})
    monkeypatch.setattr(controle.cadrage, "controle_cadrage", lambda video, plans, fin=None: [])


def test_entrees_visage_toutes_les_coupes_vers_le_visage():
    """seuls les retours depuis un plan plein étaient regardés ; visage -> A et A -> visage comptent aussi."""
    plans = PLANS + [{"de": 4.0, "a": 5.0, "mode": "A"}, {"de": 5.0, "a": 6.0, "mode": "visage"}]
    assert controle.entrees_visage(plans) == [2.0, 4.0, 5.0]


def test_yeux_aux_coupes_signale_un_clignement_dans_les_0_2_s(monkeypatch):
    scores = {2.0: [0.1, 0.1, 0.8, 0.9, 0.2, 0.1], 4.0: [0.1] * 6}
    monkeypatch.setattr(controle, "mesure_yeux", lambda video, t: scores[t])
    out = controle.yeux_aux_coupes("v.mp4", [2.0, 4.0])
    assert len(out) == 1 and out[0].startswith("coupe 2.0 s : yeux fermés") and "2 image(s)" in out[0]


def test_main_echoue_sur_des_yeux_fermes_apres_une_coupe(tmp_path, capsys, monkeypatch):
    folder = _reel(tmp_path, True)
    monkeypatch.setattr(controle, "mesure_yeux", lambda video, t: [0.9] * 6)
    assert controle.main([str(folder)]) == 1
    assert "coupe 1.0 s : yeux fermés" in capsys.readouterr().out


def test_still_before_counts_frozen_images_before_cut():
    diffs = np.full(30, 2.0)
    diffs[20:25] = 0.0
    assert controle.still_before(diffs, cut_frame=25, start_frame=0) == 5
    assert controle.still_before(diffs, cut_frame=20, start_frame=0) == 0


def test_freezes_flags_held_scene_and_skips_face_and_last_plan():
    """Le gel du la scène finissait avant la coupe, la dernière image restait affichée."""
    top, scene = np.full(130, 2.0), np.full(130, 2.0)
    scene[50:60] = 0.0  # fin du plan plein 1-2 s
    scene[110:120] = 0.0  # dernier plan : sous le carton, ignoré
    out = controle.freezes(PLANS, top, scene)
    assert len(out) == 1 and "coupe 2.0" in out[0] and "10 images" in out[0]


def test_freezes_tolerates_two_images():
    top, scene = np.full(130, 2.0), np.full(130, 2.0)
    top[28:30] = 0.0
    assert controle.freezes(PLANS, top, scene) == []


def test_end_card_covered():
    """Le carton de M7 naissait sur du noir : le dernier plan s'arrêtait avant la fin du carton."""
    assert controle.end_card_covered(PLANS, fin_voix=4.0 - controle.CARTON) == []
    assert controle.end_card_covered(PLANS, fin_voix=3.5) != []


def test_zones_overlay_draws_side_margins_and_corners():
    f = controle.zones_overlay()
    assert f"w={controle.MARGE_X}:h=ih" in f
    assert f"w={controle.COIN_W}:h={controle.COIN_H}" in f


def _video(path, moving):
    """2 s en 1080x1920 : un bruit qui change à chaque image (vivant) ou un aplat gris (figé)."""
    vf = ["-vf", "noise=alls=60:allf=t"] if moving else []
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:size=1080x1920:rate=30:duration=2", *vf,
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


def _reel(tmp_path, moving):
    folder = tmp_path / "2026-10-20-test"
    (folder / "work").mkdir(parents=True)
    _video(folder / "final.mp4", moving)
    _video(folder / "work" / "cut_eyes.mp4", True)
    plans = [
        {"de": 0.0, "a": 1.0, "mode": "plein", "scene": "s/a.mp4", "t0": 0.0, "frames": 31},
        {"de": 1.0, "a": 2.0, "mode": "visage"},
    ]
    props = {"plans": plans, "finVoix": 2.0 - controle.CARTON, "premiereImage": 0}
    (folder / "work" / "props.json").write_text(json.dumps(props), encoding="utf-8")
    # la mire de test remplit le cadre : les marges ont leur propre test
    (folder / "montage.json").write_text(json.dumps({"margesIgnore": [[0.0, 2.0, "mire de test"]]}), encoding="utf-8")
    return folder


def test_main_fails_on_scene_outside_margins(tmp_path, capsys):
    folder = _reel(tmp_path, True)
    (folder / "montage.json").unlink()
    props_path = folder / "work" / "props.json"
    props = json.loads(props_path.read_text(encoding="utf-8"))
    props_path.write_text(json.dumps({**props, "finVoix": 1.5}), encoding="utf-8")  # scène mesurée jusqu'à finVoix
    assert controle.main([str(folder)]) == 1
    assert "hors marges" in capsys.readouterr().out


def test_main_writes_sheets_and_passes_on_moving_picture(tmp_path, capsys):
    folder = _reel(tmp_path, True)
    assert controle.main([str(folder)]) == 0
    audit = folder / "work" / "controle" / "audit"
    for name in ("marges.png", "coupes.png", "yeux.png"):
        assert (audit / name).stat().st_size > 0
    assert "mesures OK" in capsys.readouterr().out


def test_main_fails_on_frozen_picture(tmp_path, capsys):
    folder = _reel(tmp_path, False)
    assert controle.main([str(folder)]) == 1
    assert "image immobile" in capsys.readouterr().out


def test_main_fails_when_reel_not_assembled(tmp_path):
    (tmp_path / "vide").mkdir()
    assert controle.main([str(tmp_path / "vide")]) == 1


@pytest.mark.parametrize("missing", ["props", "final"])
def test_main_names_missing_files(tmp_path, capsys, missing):
    folder = _reel(tmp_path, True)
    (folder / ("work/props.json" if missing == "props" else "final.mp4")).unlink()
    assert controle.main([str(folder)]) == 1
    assert "pas assemblé" in capsys.readouterr().err


def test_main_frise_en_echec_ne_fait_pas_perdre_les_mesures(tmp_path, capsys, monkeypatch):
    folder = _reel(tmp_path, True)

    def casse(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(controle, "frise", casse)
    assert controle.main([str(folder)]) == 0
    captured = capsys.readouterr()
    assert "mesures OK" in captured.out and "frise" in captured.err


def test_main_son_mal_forme_donne_message_clair(tmp_path, capsys):
    folder = _reel(tmp_path, True)
    (folder / "montage.json").write_text(json.dumps({"sons": [["seul"]]}), encoding="utf-8")
    assert controle.main([str(folder)]) == 1
    assert "son mal formé" in capsys.readouterr().err


def test_volume_trop_faible_signale_un_final_sous_la_cible(monkeypatch):
    """finals à -12/-16 LUFS, trop faibles en défilant."""
    monkeypatch.setattr(controle, "mesure_loudnorm", lambda path: {"input_i": "-12.6"})
    assert "-12.6 LUFS" in controle.volume_trop_faible(Path("final.mp4"))[0]
    monkeypatch.setattr(controle, "mesure_loudnorm", lambda path: {"input_i": "-10.2"})
    assert controle.volume_trop_faible(Path("final.mp4")) == []


def test_volume_trop_faible_signale_un_final_muet_sans_planter(monkeypatch):
    def muet(path):
        raise ValueError("son muet")
    monkeypatch.setattr(controle, "mesure_loudnorm", muet)
    assert "non mesurable" in controle.volume_trop_faible(Path("final.mp4"))[0]


def test_main_continue_apres_une_exception_d_un_reel(tmp_path, capsys, monkeypatch):
    """Une erreur ffmpeg ou disque sur un reel ne coupe pas la série : message, code 1, reel suivant."""
    a = _reel(tmp_path / "x", True)
    b = _reel(tmp_path / "y", True)
    vrai = controle.check_reel

    def faux(folder):
        if folder.parent.name == "x":
            raise subprocess.CalledProcessError(1, "ffmpeg")
        return vrai(folder)

    monkeypatch.setattr(controle, "check_reel", faux)
    assert controle.main([str(a), str(b)]) == 1
    sortie = capsys.readouterr()
    assert "mesures OK" in sortie.out and ": " in sortie.err


def test_frame_diffs_par_blocs_donne_le_meme_resultat(tmp_path, monkeypatch):
    """Le calcul par blocs (image précédente gardée entre deux blocs) ne change aucune valeur."""
    video = tmp_path / "v.mp4"
    _video(video, True)
    entier_top, entier_scene = controle.frame_diffs(video)
    monkeypatch.setattr(controle, "BLOC_IMAGES", 7)
    top, scene = controle.frame_diffs(video)
    brut = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                           f"scale={controle.SMALL_W}:{controle.SMALL_H},format=gray", "-f", "rawvideo", "-"],
                          capture_output=True, check=True).stdout
    images = np.frombuffer(brut, np.uint8).reshape(-1, controle.SMALL_H, controle.SMALL_W).astype(np.int16)
    ref = np.zeros(len(images))
    ref[1:] = np.abs(np.diff(images[:, :controle.SMALL_H // 2], axis=0)).mean(axis=(1, 2))
    assert len(top) == 60 and top[0] == 0 and top[1:].min() > 0
    assert np.allclose(top, ref)
    assert np.array_equal(top, entier_top) and np.array_equal(scene, entier_scene)


def test_ffmpeg_d_analyse_a_un_delai(monkeypatch):
    vus = []

    def faux_run(cmd, **kw):
        vus.append(kw)
        if "rawvideo" in cmd:
            Path(cmd[-1]).write_bytes(b"")

    monkeypatch.setattr(controle.subprocess, "run", faux_run)
    controle._ffmpeg(["-version"])
    controle.frame_diffs(Path("x.mp4"))
    assert [kw["timeout"] for kw in vus] == [controle.DELAI_PLANCHES, controle.DELAI_ANALYSE]


def test_main_affiche_la_traceback_d_un_bug_hors_sous_processus(tmp_path, capsys, monkeypatch):
    folder = _reel(tmp_path, True)
    monkeypatch.setattr(controle, "check_reel", lambda f: (_ for _ in ()).throw(ValueError("boum")))
    assert controle.main([str(folder)]) == 1
    assert "Traceback" in capsys.readouterr().err
