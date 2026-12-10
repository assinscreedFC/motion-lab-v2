import json
import shutil
import subprocess
from pathlib import Path

import composition
import controle
import pytest

PLANS = [
    {"de": 0.0, "a": 1.0, "mode": "A"},
    {"de": 1.0, "a": 2.0, "mode": "plein", "scene": "s/b.mp4", "t0": 1.0},
    {"de": 2.0, "a": 3.0, "mode": "A", "scene": "s/c.mp4", "t0": 2.0},
]

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="ffmpeg requis")


def _dims(path: Path) -> tuple[int, int]:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0",
                          str(path)], capture_output=True, encoding="utf-8", check=True).stdout.strip()
    w, h = out.split(",")
    return int(w), int(h)


def _film(path: Path) -> Path:
    """3 s de 1080x1920 (motif de test) : assez pour les trois plans."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=1080x1920:rate=30:duration=3",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_zone_crop_keeps_scene_zone_per_mode():
    assert composition.zone_crop("A") == "crop=1080:930:0:0"
    assert composition.zone_crop("plein") == "crop=1080:1340:0:0"


def test_zone_crop_refuses_unknown_mode():
    with pytest.raises(ValueError, match="mode de plan inconnu"):
        composition.zone_crop("visage")


def test_nombre_images_is_rate_times_duration_and_never_zero():
    assert composition.nombre_images(1.0, 6) == 6
    assert composition.nombre_images(3.87, 6) == 23
    assert composition.nombre_images(0.01, 6) == 1


def test_planches_writes_one_sheet_per_scene_plan(tmp_path):
    """Un PNG par plan à scène ; le plan visage seul n'en a pas. Largeur = cadre, hauteur = vignettes + bandes."""
    film = _film(tmp_path / "final.mp4")
    out = tmp_path / "composition"
    written = composition.planches(film, PLANS, out)
    assert [p.name for p in written] == ["plan-2.png", "plan-3.png"]
    width, _ = _dims(written[0])
    assert width == 1080


def test_planche_plan_adds_cut_band_except_on_last_plan(tmp_path):
    """La bande de coupe (10 images/s) s'ajoute après le plan suivi d'une coupe, pas après le dernier."""
    film = _film(tmp_path / "final.mp4")
    avec = tmp_path / "avec.png"
    sans = tmp_path / "sans.png"
    composition.planche_plan(film, PLANS, 2, tmp_path, avec)
    composition.planche_plan(film, PLANS, 3, tmp_path, sans)
    # la bande ajoute son en-tête et deux lignes de vignettes (une ligne fait au moins 150 px)
    assert _dims(avec)[1] - _dims(sans)[1] > composition.ENTETE_H + 2 * 150


def test_main_keeps_measures_when_composition_fails(tmp_path, capsys, monkeypatch):
    """Une erreur des planches de composition ne fait pas perdre les mesures (comme la frise)."""
    folder = tmp_path / "reel"
    (folder / "work").mkdir(parents=True)
    _film(folder / "final.mp4")
    _film(folder / "work" / "cut_eyes.mp4")
    plans = [dict(p, frames=31) if p.get("scene") else p for p in PLANS]
    props = {"plans": plans, "finVoix": 2.0, "premiereImage": 0}
    (folder / "work" / "props.json").write_text(json.dumps(props), encoding="utf-8")

    def boom(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    # film muet et sans visage : volume, cadrage et yeux ont leurs propres tests (test_controle, test_cadrage)
    monkeypatch.setattr(controle, "mesure_loudnorm", lambda path: {"input_i": "-10.0"})
    monkeypatch.setattr(controle.cadrage, "controle_cadrage", lambda video, plans, fin=None: [])
    monkeypatch.setattr(controle, "yeux_aux_coupes", lambda video, instants: [])

    monkeypatch.setattr(controle, "planches_composition", boom)
    failures, sheets = controle.check_reel(folder)
    assert "planches de composition non générées" in capsys.readouterr().err
    assert not any("composition" in str(s) for s in sheets)
    assert isinstance(failures, list)
