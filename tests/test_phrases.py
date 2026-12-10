import json

import phrases


def mot(text: str, debut_ms: int, fin_ms: int) -> dict:
    return {"text": text, "startMs": debut_ms, "endMs": fin_ms}


def test_coupe_sur_silence_de_pause_seuil():
    words = [mot(" Bonjour", 0, 400), mot(" tout", 1000, 1300)]  # silence de 0,6 s
    assert phrases.phrases(words) == [(0.0, 0.4, "Bonjour"), (1.0, 1.3, "tout")]


def test_pas_de_coupe_sous_le_seuil_de_pause():
    words = [mot(" Bonjour", 0, 400), mot(" tout", 700, 900)]  # silence de 0,3 s
    assert phrases.phrases(words) == [(0.0, 0.9, "Bonjour tout")]


def test_coupe_sur_ponctuation_forte_sans_silence():
    words = [mot(" Fin.", 0, 300), mot(" Suite", 320, 600), mot(" ici?", 620, 900)]
    assert [p[2] for p in phrases.phrases(words)] == ["Fin.", "Suite ici?"]


def test_virgule_ne_coupe_pas():
    words = [mot(" Alors,", 0, 300), mot(" voilà", 320, 600)]
    assert phrases.phrases(words) == [(0.0, 0.6, "Alors, voilà")]


def test_mots_qui_se_chevauchent_restent_dans_la_meme_phrase():
    words = [mot(" Claude", 50, 380), mot(" peut", 370, 540)]  # alignement : fin > début suivant
    assert phrases.phrases(words) == [(0.05, 0.54, "Claude peut")]


def test_mots_vides_ignores():
    words = [mot(" ", 0, 100), mot(" Oui", 120, 300)]
    assert phrases.phrases(words) == [(0.12, 0.3, "Oui")]


def test_formate_ligne_du_transcript():
    assert phrases.formate((2.52, 5.36, "Le réflexe, c'est")) == "[002.52-005.36] Le réflexe, c'est"


def test_write_phrases_reads_words_and_writes_md(tmp_path):
    (tmp_path / "work").mkdir()
    words = [mot(" Tu", 80, 190), mot(" paies.", 190, 500)]
    (tmp_path / "work" / "words.json").write_text(json.dumps(words), encoding="utf-8")
    out = phrases.write_phrases(tmp_path)
    assert out == tmp_path / "work" / "phrases.md"
    assert out.read_text(encoding="utf-8") == "[000.08-000.50] Tu paies.\n"


def test_main_without_words_fails(tmp_path, capsys):
    assert phrases.main([str(tmp_path)]) == 1
    assert "words.json" in capsys.readouterr().err
