import json
from pathlib import Path

import pytest
import scene_remotion as sr


def test_lire_scene_separe_nom_et_format():
    assert sr.lire_scene("H02:tall") == ("H02", "tall")


@pytest.mark.parametrize("texte", ["H02", "H02:carre", ":tall", "../x:tall"])
def test_lire_scene_refuse_le_mal_forme(texte):
    with pytest.raises(ValueError):
        sr.lire_scene(texte)


def test_dossier_reel_refuse_un_reel_absent(monkeypatch, tmp_path):
    monkeypatch.setattr(sr, "RACINE", tmp_path)
    with pytest.raises(ValueError):
        sr.dossier_reel("P99")


def test_dossier_reel_rend_le_dossier_du_code(monkeypatch, tmp_path):
    (tmp_path / "reels" / "P9").mkdir(parents=True)
    monkeypatch.setattr(sr, "RACINE", tmp_path)
    assert sr.dossier_reel("P9") == tmp_path / "reels" / "P9"


def test_composition_suit_le_nommage_du_registre():
    assert sr.composition("P9", "tall") == "P9-Scene-Tall"
    assert sr.composition("P9", "wide") == "P9-Scene-Wide"


def test_commande_rendu_limite_la_concurrence_et_passe_la_scene():
    cmd = sr.commande_rendu("npx", "P9", "H02", "tall", Path("o.mp4"))
    assert "--concurrency=4" in cmd and "P9-Scene-Tall" in cmd
    props = next(c for c in cmd if c.startswith("--props="))
    assert json.loads(props.removeprefix("--props=")) == {"scene": "H02"}


def test_commande_images_pas_converti_en_images():
    cmd = sr.commande_images("npx", "P9", "H02", "wide", Path("d"), 0.5)
    assert "--every-nth-frame=15" in cmd and "--sequence" in cmd


def test_commande_image_convertit_le_temps_en_image():
    cmd = sr.commande_image("npx", "P9", "H02", "tall", 3.4, Path("k.png"))
    assert "--frame=102" in cmd and "still" in cmd and "P9-Scene-Tall" in cmd


def test_image_sans_sortie_refusee(capsys):
    assert sr.main(["image", "P9", "H02:tall", "--t", "1"]) == 1
    assert "--sortie" in capsys.readouterr().err


def test_filtre_zones_ajoute_le_bas_seulement_en_plein():
    assert "y=380" not in sr.filtre_zones("wide")
    assert "y=380" in sr.filtre_zones("tall")  # 1520 px à l'échelle de la vignette


def test_les_rendus_remotion_ont_un_delai(monkeypatch, tmp_path):
    """Un Remotion bloqué ne tient pas le verrou indéfiniment."""
    from contextlib import nullcontext

    vus = []
    monkeypatch.setattr(sr, "lancer_rendu", lambda cmd, cwd, delai: vus.append(delai))
    monkeypatch.setattr(sr, "_npx", lambda: "npx")
    monkeypatch.setattr(sr, "verrou", lambda attente_max=None: nullcontext())
    monkeypatch.setattr(sr, "dossier_reel", lambda code: tmp_path)
    sr.rendre("P9", ["H02:wide"])
    sr.image("P9", "H02:wide", 1.0, tmp_path / "i.png")
    monkeypatch.setattr(sr, "_assembler_planche", lambda *a: None)
    sr.planche("P9", ["H02:wide"], 0.5)
    assert vus == [sr.DELAI_RENDU] * 3


def test_assembler_planche_ffmpeg_a_un_delai(monkeypatch, tmp_path):
    vus = []
    (tmp_path / "a.jpeg").write_bytes(b"x")
    monkeypatch.setattr(sr.subprocess, "run", lambda cmd, **kw: vus.append(kw.get("timeout")))
    sr._assembler_planche(tmp_path, "wide", 0.5, tmp_path / "p.png")
    assert vus == [sr.DELAI_ANALYSE]
