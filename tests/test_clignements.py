import json

import clignements as c
import pytest

N_MIN = round(c.DELAI_MIN * c.FPS)


def test_choisir_avance_rien_a_faire_quand_les_yeux_sont_ouverts():
    fermes = [False] * 40
    assert c.choisir_avance(fermes, [True] * 40, 20, 1.0) == (False, 0.0, "yeux ouverts")


def test_choisir_avance_recule_juste_assez_pour_0_2_s_d_yeux_ouverts():
    fermes = [False] * 40
    fermes[21:25] = [True] * 4  # clignement 1 image après le début de la prise
    defaut, avance, raison = c.choisir_avance(fermes, [True] * 40, 20, 1.0)
    assert defaut and raison == "avance"
    assert round(avance * c.FPS) == N_MIN - 1  # les N_MIN images depuis le nouveau début sont ouvertes


def test_choisir_avance_refuse_un_rush_qui_parle():
    fermes = [False] * 40
    fermes[20:24] = [True] * 4
    muets = [True] * 40
    muets[18] = False
    assert c.choisir_avance(fermes, muets, 20, 1.0) == (True, 0.0, "pas de rush muet aux yeux ouverts avant la prise")


def test_choisir_avance_limitee_par_le_silence_de_la_plage_precedente():
    fermes = [False] * 40
    fermes[20:24] = [True] * 4
    defaut, avance, raison = c.choisir_avance(fermes, [True] * 40, 20, 0.0)
    assert (defaut, avance) == (True, 0.0)
    assert "plage précédente" in raison


def test_choisir_avance_saute_un_clignement_dans_le_rush_ajoute():
    fermes = [False] * 60
    fermes[30:33] = [True] * 3   # clignement au début de la prise
    fermes[22:26] = [True] * 3 + [True]  # autre clignement juste avant
    defaut, avance, _ = c.choisir_avance(fermes, [True] * 60, 30, 1.0)
    i = 30 - round(avance * c.FPS)
    assert defaut and not any(fermes[i:i + N_MIN])


def test_appliquer_avance_la_prise_et_raccourcit_la_plage_precedente(tmp_path):
    reel = tmp_path / "r"
    (reel / "work").mkdir(parents=True)
    cuts = {"source": "x.mp4", "keep": [{"start": 10.0, "end": 12.0}, {"start": 20.0, "end": 23.0}]}
    (reel / "work" / "cuts.json").write_text(json.dumps(cuts), encoding="utf-8")
    choix = [c.Choix(c.Saut(1, 2.0, 20.0, 12.0), True, 0.3, "avance")]
    assert c.appliquer(reel, choix) == 1
    keep = json.loads((reel / "work" / "cuts.json").read_text(encoding="utf-8"))["keep"]
    assert keep == [{"start": 10.0, "end": 11.7}, {"start": 19.7, "end": 23.0}]
    assert (reel / "work" / "cuts.avant-clignements.json").exists()


def test_silence_disponible_garde_une_marge_apres_le_dernier_mot(tmp_path):
    reel = tmp_path / "r"
    (reel / "work").mkdir(parents=True)
    words = [{"text": "a", "startMs": 0, "endMs": 1400}, {"text": "b", "startMs": 2100, "endMs": 2500}]
    (reel / "work" / "words.json").write_text(json.dumps(words), encoding="utf-8")
    assert abs(c.silence_disponible(reel, c.Saut(1, 2.0, 20.0, 12.0)) - (2.0 - 1.4 - c.MARGE_APRES_MOT)) < 1e-9


def test_silence_disponible_au_derush_mesure_le_son_du_rush(tmp_path, monkeypatch):
    """Au dérush, pas encore de words.json : le silence se mesure à la fin de la plage précédente dans le rush."""
    reel = tmp_path / "r"
    (reel / "work").mkdir(parents=True)
    vus = []
    monkeypatch.setattr(c, "source", lambda r: tmp_path / "rush.mp4")
    monkeypatch.setattr(c, "silence_fin_rush", lambda video, fin: vus.append(fin) or 0.4)
    assert c.silence_disponible(reel, c.Saut(1, 2.0, 20.0, 12.0)) == 0.4
    assert vus == [12.0]


def test_silence_final_compte_les_images_muettes_de_la_fin_moins_la_marge():
    muets = [False] * 5 + [True] * 15
    assert abs(c.silence_final(muets) - (15 / c.FPS - c.MARGE_APRES_MOT)) < 1e-9
    assert c.silence_final([True, False]) == 0.0


def test_sauts_a_verifier_prend_tous_les_sauts_sans_montage(tmp_path):
    reel = tmp_path / "r"
    (reel / "work").mkdir(parents=True)
    keep = [{"start": 0.0, "end": 2.0}, {"start": 5.0, "end": 6.0}, {"start": 9.0, "end": 10.0}]
    (reel / "work" / "cuts.json").write_text(json.dumps({"source": "x.mp4", "keep": keep}), encoding="utf-8")
    assert c.sauts_a_verifier(reel) == [c.Saut(1, 2.0, 5.0, 2.0), c.Saut(2, 3.0, 9.0, 6.0)]
    plans = [{"de": 0.0, "a": 2.5, "mode": "visage"}, {"de": 2.5, "a": 4.0, "mode": "plein"}]
    (reel / "montage.json").write_text(json.dumps({"plans": plans}), encoding="utf-8")
    assert c.sauts_a_verifier(reel) == [c.Saut(1, 2.0, 5.0, 2.0)]  # le saut à 3 s est sous une scène plein écran


def test_ferme_dans_delai():
    n = round(c.DELAI_MIN * c.FPS)
    assert c.ferme_dans_delai([0.1] * 10) is None
    assert c.ferme_dans_delai([0.1, 0.1, 0.9] + [0.1] * 7) == 2
    assert c.ferme_dans_delai([0.1] * n + [0.9]) is None  # clignement après 0,2 s : passe


def test_rapport_liste_les_sauts_non_corriges(tmp_path):
    reel = tmp_path / "r"
    (reel / "work").mkdir(parents=True)
    choix = [c.Choix(c.Saut(1, 2.0, 5.0, 2.0), True, 0.0, "pas de rush muet aux yeux ouverts avant la prise"),
             c.Choix(c.Saut(2, 3.0, 9.0, 6.0), True, 0.2, "avance"),
             c.Choix(c.Saut(3, 4.0, 12.0, 10.0), False, 0.0, "yeux ouverts")]
    lignes = c.ecrire_rapport(reel, choix).read_text(encoding="utf-8").splitlines()
    assert lignes[1:] == ["2.00 pas de rush muet aux yeux ouverts avant la prise"]


def test_recul_avant_joint_borne_l_avance_au_debut_du_clip(tmp_path):
    rush = tmp_path / "rush" / "rush.mp4"
    rush.parent.mkdir()
    (rush.parent / "clips.json").write_text('[{"clip": "a", "debut": 0, "duree": 10}, '
                                            '{"clip": "b", "debut": 10, "duree": 5}]', encoding="utf-8")
    assert c.recul_avant_joint(rush, 10.25) == 0.25  # la prise ne recule pas dans le clip précédent
    assert c.recul_avant_joint(rush, 10.0) == 0.0
    assert c.recul_avant_joint(rush, 5.0) == 5.0
    assert c.recul_avant_joint(tmp_path / "seul.mp4", 3.0) == 3.0  # rush d'une seule vidéo : pas de borne


def test_ferme_dans_delai_refuse_une_mesure_vide():
    """ffmpeg qui ne rend aucune image ne doit pas passer pour « yeux ouverts »."""
    with pytest.raises(ValueError, match="aucune image"):
        c.ferme_dans_delai([])


def test_ferme_dans_delai_mesure_ce_qui_est_la_meme_sous_6_images():
    assert c.ferme_dans_delai([0.1] * (N_MIN - 1)) is None  # 5 images (alignement ffmpeg) : pas d'erreur
    assert c.ferme_dans_delai([0.1, 0.9]) == 1


def test_choisir_avance_refuse_une_mesure_sans_image_apres_la_prise():
    with pytest.raises(ValueError, match="images mesurées"):
        c.choisir_avance([False] * 20, [True] * 20, 20, 1.0)
    assert c.choisir_avance([False] * 22, [True] * 22, 20, 1.0)[0] is False  # 2 images après la prise : mesurées


def test_analyser_i_debut_tient_compte_du_bornage_de_t0(tmp_path, monkeypatch):
    """Prise à 0,5 s du rush : la mesure commence à 0 (pas à -0,3), la prise est à l'image 15, pas 24."""
    vus = []
    monkeypatch.setattr(c, "source", lambda r: tmp_path / "rush.mp4")
    monkeypatch.setattr(c, "sauts_a_verifier", lambda r: [c.Saut(1, 2.0, 0.5, 0.2)])
    monkeypatch.setattr(c, "scores_yeux", lambda video, t0, duree: [0.0] * 36)
    monkeypatch.setattr(c, "muets_rush", lambda video, t0, n: [True] * n)
    monkeypatch.setattr(c, "silence_disponible", lambda r, s: 1.0)
    monkeypatch.setattr(c, "recul_avant_joint", lambda rush, debut: 1.0)
    monkeypatch.setattr(c, "choisir_avance", lambda fermes, muets, i, dispo: vus.append(i) or (False, 0.0, "x"))
    c.analyser(tmp_path)
    assert vus == [15]


def test_scores_yeux_cree_un_seul_detecteur_par_processus(tmp_path, monkeypatch):
    from mediapipe.tasks.python import vision

    creations = []

    class Faux:
        def detect(self, image):
            raise AssertionError("aucune image à mesurer")

    monkeypatch.setattr(vision.FaceLandmarker, "create_from_options",
                        classmethod(lambda cls, options: creations.append(options) or Faux()))
    monkeypatch.setattr(c.subprocess, "run", lambda cmd, **kw: type("R", (), {"stdout": b""})())
    c._detecteur.cache_clear()
    c.scores_yeux(tmp_path / "v.mp4", 0.0, 0.2)
    c.scores_yeux(tmp_path / "v.mp4", 1.0, 0.2)
    c._detecteur.cache_clear()
    assert len(creations) == 1


def test_les_appels_ffmpeg_d_analyse_ont_un_delai(tmp_path, monkeypatch):
    vus = []
    monkeypatch.setattr(c.subprocess, "run",
                        lambda cmd, **kw: vus.append(kw.get("timeout")) or type("R", (), {"stdout": b""})())
    monkeypatch.setattr(c, "_detecteur", lambda: type("D", (), {})())
    c.scores_yeux(tmp_path / "v.mp4", 0.0, 0.2)
    c.muets_rush(tmp_path / "v.mp4", 0.0, 0)
    assert vus == [c.DELAI_ANALYSE] * 2


def test_liberer_ferme_le_detecteur_cree(tmp_path, monkeypatch):
    from mediapipe.tasks.python import vision

    fermetures = []

    class Faux:
        def close(self):
            fermetures.append(1)

    monkeypatch.setattr(vision.FaceLandmarker, "create_from_options", classmethod(lambda cls, options: Faux()))
    c._detecteur.cache_clear()
    c._liberer()  # rien créé : rien à fermer
    assert fermetures == []
    c._detecteur()
    c._liberer()
    assert fermetures == [1] and c._detecteur.cache_info().currsize == 0
