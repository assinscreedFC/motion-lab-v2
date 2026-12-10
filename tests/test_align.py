import json

import align
import pytest

LABELS = ("-", "|", "e", "s", "n", "i", "t", "r", "a", "o", "u", "l", "d", "c", "p", "m", "é", "v", "q", "f",
          "g", "b", "h", "x", "à", "j", "è", "y", "ê", "z", "ô", "k", "ç", "œ", "û", "ù", "î", "â", "w", "ï", "ë",
          "ü", "æ")


def test_display_words_keep_leading_space_and_punctuation():
    assert align.display_words("Savais-tu que l'IA ?") == [" Savais-tu", " que", " l'IA", " ?"]


def test_spoken_form_splits_elisions_and_hyphens():
    assert align.spoken_form(" l'IA", LABELS) == ["l", "ia"]
    assert align.spoken_form(" Savais-tu", LABELS) == ["savais", "tu"]


def test_spoken_form_spells_numbers_in_french():
    assert align.spoken_form(" 2024", LABELS) == ["deux", "mille", "vingt", "quatre"]


def test_spoken_form_of_pure_punctuation_is_empty():
    assert align.spoken_form(" ?", LABELS) == []


def test_build_targets_marks_owner_of_each_char():
    ids, owner = align.build_targets([" l'IA", " ?", " va"], LABELS)
    sep = LABELS.index("|")
    assert ids == [LABELS.index(c) for c in "l"] + [sep] + [LABELS.index(c) for c in "ia"] + [sep] + \
        [LABELS.index(c) for c in "va"]
    assert owner == [0, -1, 0, 0, -1, 2, 2]


def test_word_times_from_char_frames_and_punctuation_glued_to_previous():
    owner = [0, -1, 1, 1]
    frames = [(0, 2), (2, 3), (3, 5), (5, 8)]  # (début, fin) en trames, une par cible
    times = align.word_times(frames, owner, 3, frame_sec=0.02)
    assert times[0] == (pytest.approx(0.0), pytest.approx(0.04))
    assert times[1] == (pytest.approx(0.06), pytest.approx(0.16))
    assert times[2] == times[1]  # la ponctuation seule suit le mot d'avant


def test_word_times_leading_punctuation_takes_next_word():
    times = align.word_times([(4, 6)], [1], 2, frame_sec=0.02)
    assert times[0] == times[1] == (pytest.approx(0.08), pytest.approx(0.12))


def test_close_gaps_extends_word_to_next_start_when_gap_is_small():
    times = [(0.0, 0.3), (0.35, 0.6), (1.5, 1.8)]
    assert align.close_gaps(times) == [(0.0, 0.35), (0.35, 0.6), (1.5, 1.8)]


def test_to_json_rows():
    rows = align.to_rows([" Le", " lait"], [(0.1234, 0.5), (0.5, 0.9)])
    assert rows == [{"text": " Le", "startMs": 123, "endMs": 500}, {"text": " lait", "startMs": 500, "endMs": 900}]


def test_transcript_from_cuts(tmp_path):
    cuts = {"keep": [{"start": 0, "end": 1, "text": "Le lait."}, {"start": 2, "end": 3, "text": "Et toi ?"}]}
    path = tmp_path / "cuts.json"
    path.write_text(json.dumps(cuts), encoding="utf-8")
    assert align.transcript_from_cuts(path) == "Le lait. Et toi ?"


def test_snap_to_onsets_moves_start_out_of_silence():
    db = [-70.0] * 30 + [-20.0] * 20  # voix à partir de 0,30 s
    times = align.snap_to_onsets([(0.10, 0.45), (0.35, 0.45)], db, threshold=-55.0)
    assert times[0] == (pytest.approx(0.30), 0.45)
    assert times[1] == (0.35, 0.45)


def test_snap_to_onsets_keeps_start_when_no_voice_in_word():
    assert align.snap_to_onsets([(0.0, 0.2)], [-70.0] * 50, threshold=-55.0) == [(0.0, 0.2)]


def test_lead_shifts_starts_without_going_negative():
    assert align.lead([(0.02, 0.3), (1.0, 1.2)]) == [(0.0, 0.3), (pytest.approx(1.0 - align.LEAD), 1.2)]


def test_frame_db_levels():
    import numpy as np

    audio = np.concatenate([np.zeros(1600, np.float32), np.full(1600, 0.5, np.float32)])
    db = align.frame_db(audio)
    assert len(db) == 20
    assert db[0] < -150 and db[-1] == pytest.approx(-6.02, abs=0.1)


def test_spoken_form_spells_decimal_numbers():
    assert align.spoken_form(" 3,5", LABELS) == ["trois", "virgule", "cinq"]


def test_main_writes_rows(tmp_path, monkeypatch):
    cuts = tmp_path / "cuts.json"
    cuts.write_text(json.dumps({"keep": [{"start": 0, "end": 1, "text": "Le lait."}]}), encoding="utf-8")
    seen = {}

    def fake_align(audio, text):
        seen["text"] = text
        return [{"text": " Le", "startMs": 0, "endMs": 100}]

    monkeypatch.setattr(align, "align", fake_align)
    out = tmp_path / "words.json"
    assert align.main([str(tmp_path / "cut.mp4"), str(cuts), str(out)]) == 0
    assert seen["text"] == "Le lait."
    assert json.loads(out.read_text(encoding="utf-8"))[0]["text"] == " Le"


def test_main_errors(tmp_path):
    assert align.main([]) == 2
    cuts = tmp_path / "cuts.json"
    cuts.write_text(json.dumps({"keep": []}), encoding="utf-8")
    assert align.main([str(tmp_path / "c.mp4"), str(cuts), str(tmp_path / "w.json")]) == 1


@pytest.mark.skipif(__import__("importlib").util.find_spec("torchaudio") is None, reason="torchaudio absent (.venv)")
def test_align_on_synthetic_audio_returns_one_row_per_word(tmp_path):
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg absent")
    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=2:a=0.1", str(wav)], check=True)
    rows = align.align(wav, "Le lait ?")
    assert [r["text"] for r in rows] == [" Le", " lait", " ?"]
    assert all(r["endMs"] >= r["startMs"] for r in rows)
