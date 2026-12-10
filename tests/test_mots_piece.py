import json

import mots_piece
import pytest


def mot(text: str, debut_ms: int, fin_ms: int) -> dict:
    return {"text": text, "startMs": debut_ms, "endMs": fin_ms}


# --- syllabes -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("texte, attendu", [
    ("chat", 1), ("robot", 2), ("promettaient", 3), ("tâche", 1), ("phrase", 1), ("une", 1),
    ("idée", 2), ("C'est", 1), ("trading,", 2), ("eau", 1), ("oui", 1),
])
def test_compte_les_syllabes_francaises(texte, attendu):
    assert len(mots_piece.syllabes(texte)) == attendu


def test_un_nombre_compte_une_syllabe_par_chiffre():
    assert len(mots_piece.syllabes("400")) == 3


def test_ponctuation_seule_na_pas_de_syllabe():
    assert mots_piece.syllabes("%.") == []


@pytest.mark.parametrize("texte, ouverture, rond", [
    ("pas", 1.0, False), ("pot", 0.8, True), ("tout", 0.4, True), ("lit", 0.4, False), ("fée", 0.6, False),
])
def test_ouverture_et_rondeur_selon_la_voyelle(texte, ouverture, rond):
    assert mots_piece.syllabes(texte) == [(ouverture, rond)]


# --- mots d'un plan ---------------------------------------------------------------------------------------------

def test_garde_les_mots_du_plan_et_partage_le_mot_entre_ses_syllabes():
    words = [mot(" avant", 0, 500), mot(" robot", 1000, 1400), mot(" après", 3000, 3400)]
    assert mots_piece.mots_du_plan(words, de=0.9, a=2.0) == [
        {"w": "robot", "t0": 1.0, "t1": 1.4, "syl": [[1.0, 1.2, 0.8, 1], [1.2, 1.4, 0.8, 1]]},
    ]


def test_un_mot_a_cheval_sur_le_debut_du_plan_est_garde():
    words = [mot(" chat", 800, 1100)]
    assert [m["w"] for m in mots_piece.mots_du_plan(words, de=1.0, a=2.0)] == ["chat"]


def test_un_mot_sans_syllabe_est_ignore():
    words = [mot(" %.", 1000, 1200)]
    assert mots_piece.mots_du_plan(words, de=0.0, a=2.0) == []


def test_refuse_un_plan_vide_ou_a_l_envers():
    with pytest.raises(ValueError, match="plan"):
        mots_piece.mots_du_plan([], de=2.0, a=1.0)


# --- écriture du fichier de la pièce ----------------------------------------------------------------------------

def test_ecrit_mots_js_dans_la_piece(tmp_path):
    reel, piece = tmp_path / "reel", tmp_path / "piece"
    (reel / "work").mkdir(parents=True)
    piece.mkdir()
    (reel / "work" / "words.json").write_text(json.dumps([mot(" chat", 1000, 1300)]), encoding="utf-8")
    chemin = mots_piece.ecrire(reel, piece, de=0.5, a=2.0)
    texte = chemin.read_text(encoding="utf-8")
    assert chemin == piece / "src" / "mots.js"
    assert "const MOTS = " in texte
    donnees = json.loads(texte.split("const MOTS = ", 1)[1].rstrip().rstrip(";"))
    assert donnees == [{"w": "chat", "t0": 1.0, "t1": 1.3, "syl": [[1.0, 1.3, 1.0, 0]]}]


def test_ecrire_refuse_un_reel_sans_words_json(tmp_path):
    (tmp_path / "piece").mkdir()
    with pytest.raises(FileNotFoundError, match="words.json"):
        mots_piece.ecrire(tmp_path / "reel", tmp_path / "piece", de=0.0, a=1.0)


def test_main_ecrit_et_annonce(tmp_path, capsys):
    reel, piece = tmp_path / "reel", tmp_path / "piece"
    (reel / "work").mkdir(parents=True)
    piece.mkdir()
    (reel / "work" / "words.json").write_text(json.dumps([mot(" robot", 1000, 1400)]), encoding="utf-8")
    assert mots_piece.main([str(reel), str(piece), "--de", "0.5", "--a", "2"]) == 0
    assert "1 mot(s)" in capsys.readouterr().out
