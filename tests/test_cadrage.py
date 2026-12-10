"""Cadrage du visage dans les plans A (tools/cadrage.py)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import assemble  # noqa: E402
import cadrage  # noqa: E402


def test_decalage_pose_les_yeux_a_la_cible():
    """Rush type : yeux à 776 px, l'ancien décalage fixe de 200 les posait à y 1536, sous la ligne 1520."""
    decalage = cadrage.decalage_visage(776.0)
    assert cadrage.yeux_a_l_ecran(776.0, decalage) == pytest.approx(cadrage.YEUX_CIBLE_A, abs=1)
    assert cadrage.yeux_a_l_ecran(776.0, cadrage.DECALAGE_DEFAUT) > 1520


def test_decalage_borne_pour_couvrir_la_moitie_basse():
    assert cadrage.decalage_visage(100.0) == 0
    assert cadrage.decalage_visage(1900.0) == cadrage.H - cadrage.ZONE


def test_instants_mesure_hors_des_bords_du_plan():
    instants = cadrage.instants_mesure(10.0, 15.0)
    assert len(instants) == cadrage.ECHANTILLONS
    assert instants[0] == pytest.approx(10.0 + cadrage.BORD_PLAN)
    assert instants[-1] == pytest.approx(15.0 - cadrage.BORD_PLAN)


def test_instants_mesure_plan_tres_court():
    assert cadrage.instants_mesure(2.0, 2.3) == [2.15]


def test_decalages_plans_ne_mesure_que_les_plans_a(monkeypatch):
    mesures = []

    def faux(video, de, a):
        mesures.append(de)
        return None if de == 5 else 800.0

    monkeypatch.setattr(cadrage, "hauteur_yeux", faux)
    plans = [{"de": 0, "a": 2, "mode": "A"}, {"de": 2, "a": 5, "mode": "visage"}, {"de": 5, "a": 8, "mode": "A"}]
    decalages, alertes = cadrage.decalages_plans(Path("x.mp4"), plans)
    assert mesures == [0, 5]
    assert decalages == {0: cadrage.decalage_visage(800.0), 2: cadrage.DECALAGE_DEFAUT}
    assert len(alertes) == 1 and "plan 3" in alertes[0]


def test_controle_cadrage_signale_les_yeux_trop_bas_et_le_visage_perdu(monkeypatch):
    monkeypatch.setattr(cadrage, "hauteur_yeux", lambda video, de, a: None if de == 9 else 780.0)
    bon = cadrage.decalage_visage(780.0)
    plans = [{"de": 0, "a": 3, "mode": "A", "decalageVisage": bon},
             {"de": 3, "a": 6, "mode": "A"},
             {"de": 6, "a": 9, "mode": "plein"},
             {"de": 9, "a": 12, "mode": "A", "decalageVisage": bon}]
    echecs = cadrage.controle_cadrage(Path("x.mp4"), plans)
    assert len(echecs) == 2
    assert "plan A 2" in echecs[0] and "trop bas" in echecs[0]
    assert "plan A 4" in echecs[1] and "introuvable" in echecs[1]


def test_controle_cadrage_borne_le_dernier_plan_a_la_fin_de_la_voix(monkeypatch):
    bornes = []
    monkeypatch.setattr(cadrage, "hauteur_yeux", lambda video, de, a: bornes.append((de, a)) or 780.0)
    plans = [{"de": 30, "a": 41.8, "mode": "A", "decalageVisage": cadrage.decalage_visage(780.0)}]
    assert cadrage.controle_cadrage(Path("x.mp4"), plans, fin=40.0) == []
    assert bornes == [(30, 40.0)]


def test_controle_cadrage_dit_quand_le_visage_ne_peut_pas_etre_recadre(monkeypatch):
    monkeypatch.setattr(cadrage, "hauteur_yeux", lambda video, de, a: 150.0)
    plans = [{"de": 0, "a": 3, "mode": "A", "decalageVisage": 0}]
    assert "trop près du bord" in cadrage.controle_cadrage(Path("x.mp4"), plans)[0]


def test_build_props_ecrit_le_decalage_des_plans_a():
    m = {"ouverture": {"mots": ["Lait"], "sortie": 0.9},
         "plans": [{"de": 0, "a": 0.9, "mode": "A", "scene": "scenes/s01-wide.mp4"},
                   {"de": 0.9, "a": 2.0, "mode": "visage"}]}
    props = assemble.build_props(m, "x", [], 10, {"scenes/s01-wide.mp4": 1}, decalages={0: 480})
    assert props["plans"][0]["decalageVisage"] == 480
    assert "decalageVisage" not in props["plans"][1]
    assert "decalageVisage" not in m["plans"][0]  # la fiche n'est pas modifiée


def test_hauteur_yeux_cree_un_seul_detecteur_et_ffmpeg_a_un_delai(tmp_path, monkeypatch):
    from mediapipe.tasks.python import vision

    creations, delais = [], []

    class Faux:
        def detect(self, image):
            return type("R", (), {"face_landmarks": []})()

    monkeypatch.setattr(vision.FaceLandmarker, "create_from_options",
                        classmethod(lambda cls, options: creations.append(options) or Faux()))
    octets = cadrage.LARGEUR_MESURE * cadrage.HAUTEUR_MESURE * 3
    monkeypatch.setattr(cadrage.subprocess, "run",
                        lambda cmd, **kw: delais.append(kw.get("timeout"))
                        or type("R", (), {"stdout": bytes(octets)})())
    cadrage._detecteur.cache_clear()
    assert cadrage.hauteur_yeux(tmp_path / "v.mp4", 0.0, 2.0) is None
    cadrage.hauteur_yeux(tmp_path / "v.mp4", 2.0, 4.0)
    cadrage._detecteur.cache_clear()
    assert len(creations) == 1
    assert set(delais) == {cadrage.DELAI_ANALYSE}


def test_liberer_ferme_le_detecteur_cree(monkeypatch):
    from mediapipe.tasks.python import vision

    fermetures = []

    class Faux:
        def close(self):
            fermetures.append(1)

    monkeypatch.setattr(vision.FaceLandmarker, "create_from_options", classmethod(lambda cls, options: Faux()))
    cadrage._detecteur.cache_clear()
    cadrage._detecteur()
    cadrage._liberer()
    assert fermetures == [1] and cadrage._detecteur.cache_info().currsize == 0
