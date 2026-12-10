import json
import shutil
import subprocess
from pathlib import Path

import derush
import numpy as np
import pytest
from derush import Chunk, Word

SR = 16000
SIGNATURE = {"taille": 10, "mtime_ns": 20}


def burst_audio(spans: list[tuple[float, float]], total: float) -> np.ndarray:
    """Bruit de fond faible + rafales fortes (la « voix ») aux instants donnés."""
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.001, int(total * SR)).astype(np.float32)
    t = np.arange(len(audio)) / SR
    for s, e in spans:
        m = (t >= s) & (t < e)
        audio[m] += 0.3 * np.sin(2 * np.pi * 220 * t[m]).astype(np.float32)
    return audio


def chunk(start: float, end: float, text: str) -> Chunk:
    """Chunk dont les mots sont répartis régulièrement sur sa durée."""
    tokens = text.split()
    step = (end - start) / len(tokens)
    words = [Word(start + i * step, start + (i + 1) * step - 0.02, f" {w}") for i, w in enumerate(tokens)]
    return Chunk(start, end, words)


# --- détection de la parole -------------------------------------------------

def test_detect_speech_finds_bursts_separated_by_pauses():
    audio = burst_audio([(1.0, 2.0), (3.0, 4.5)], 6.0)
    spans = derush.detect_speech(audio, SR)
    assert len(spans) == 2
    assert spans[0][0] == pytest.approx(1.0, abs=0.05)
    assert spans[0][1] == pytest.approx(2.0, abs=0.05)
    assert spans[1][0] == pytest.approx(3.0, abs=0.05)
    assert spans[1][1] == pytest.approx(4.5, abs=0.05)


def test_detect_speech_merges_short_gaps_inside_a_sentence():
    audio = burst_audio([(1.0, 2.0), (2.2, 3.0)], 4.0)
    assert len(derush.detect_speech(audio, SR)) == 1


def test_detect_speech_drops_clicks():
    audio = burst_audio([(1.0, 1.05), (2.0, 3.0)], 4.0)
    spans = derush.detect_speech(audio, SR)
    assert len(spans) == 1
    assert spans[0][0] == pytest.approx(2.0, abs=0.05)


def test_detect_speech_on_silence_returns_nothing():
    assert derush.detect_speech(np.zeros(SR * 2, np.float32), SR) == []


def test_pieces_splits_at_small_pauses_and_merges_short_bits():
    subs = [(15.2, 15.3), (15.7, 16.1), (16.5, 19.8)]
    assert derush.pieces((15.18, 19.8), subs) == [(15.18, 16.1), (16.5, 19.8)]


def test_pieces_without_inner_pause_returns_whole_span():
    assert derush.pieces((1.0, 3.0), [(1.0, 3.0)]) == [(1.0, 3.0)]
    assert derush.pieces((1.0, 3.0), []) == [(1.0, 3.0)]


def test_pieces_glues_short_last_bit_to_previous():
    assert derush.pieces((0.0, 3.0), [(0.0, 2.5), (2.7, 3.0)]) == [(0.0, 3.0)]


def test_span_texts_uses_word_midpoints():
    c = Chunk(1.0, 2.0, [Word(0.9, 1.3, " Savais"), Word(1.3, 1.4, "-tu"), Word(1.5, 1.9, " euh")])
    assert derush.span_texts([(0.95, 2.1)], [c]) == ["Savais-tu"]


def test_clean_words_drops_hallucinated_segments_and_outside_words():
    segments = [
        (" Et toi ?", [Word(1.0, 1.3, " Et"), Word(1.3, 1.6, " toi ?")]),
        (" Sous-titrage ST' 501", [Word(1.7, 2.0, " Sous-titrage")]),
        (" merci", [Word(2.5, 2.9, " merci")]),
    ]
    assert [w.text for w in derush.clean_words(segments, 1.0, 2.0)] == [" Et", " toi ?"]


def test_chunks_cache_roundtrip_and_source_check(tmp_path):
    chunks = [Chunk(1.0, 2.0, [Word(1.0, 1.5, " lait")])]
    derush.save_chunks(tmp_path / "c.json", chunks, "a.mp4", SIGNATURE)
    assert derush.load_chunks(tmp_path / "c.json", "a.mp4", SIGNATURE) == chunks
    assert derush.load_chunks(tmp_path / "c.json", "b.mp4", SIGNATURE) is None
    assert derush.load_chunks(tmp_path / "absent.json", "a.mp4", SIGNATURE) is None


def test_chunks_cache_perime_si_le_rush_change_sur_place(tmp_path):
    """Même chemin mais fichier remplacé (taille ou date différente) : la transcription n'est plus la bonne."""
    chunks = [Chunk(1.0, 2.0, [Word(1.0, 1.5, " lait")])]
    derush.save_chunks(tmp_path / "c.json", chunks, "a.mp4", SIGNATURE)
    assert derush.load_chunks(tmp_path / "c.json", "a.mp4", {**SIGNATURE, "taille": 99}) is None
    assert derush.load_chunks(tmp_path / "c.json", "a.mp4", {**SIGNATURE, "mtime_ns": 1}) is None


def test_chunks_cache_sans_signature_est_perime(tmp_path):
    derush.save_chunks(tmp_path / "c.json", [chunk(0.0, 1.0, "bonjour")], "a.mp4", SIGNATURE)
    data = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    del data["signature"]
    (tmp_path / "c.json").write_text(json.dumps(data), encoding="utf-8")
    assert derush.load_chunks(tmp_path / "c.json", "a.mp4", SIGNATURE) is None


def test_signature_rush_lit_taille_et_date(tmp_path):
    rush = tmp_path / "r.mp4"
    rush.write_bytes(b"abc")
    assert derush.signature_rush(rush) == {"taille": 3, "mtime_ns": rush.stat().st_mtime_ns}


# --- texte -----------------------------------------------------------------

def test_normalize_splits_elisions_and_strips_punctuation():
    assert derush.normalize("Savais-tu que l'IA, c'est ça ?") == ["savais", "tu", "que", "l", "ia", "c", "est", "ca"]


def test_split_sentences():
    script = "Première phrase. Deuxième phrase ?\nTroisième !"
    assert derush.split_sentences(script) == ["Première phrase.", "Deuxième phrase ?", "Troisième !"]


def test_split_sentences_ignores_markdown_noise():
    assert derush.split_sentences("  \n\nUne phrase.  \n") == ["Une phrase."]


def test_similarity_bounds():
    assert derush.similarity(["a", "b"], ["a", "b"]) == 1.0
    assert derush.similarity(["a", "b"], ["c", "d"]) == 0.0
    assert derush.similarity([], ["a"]) == 0.0


# --- choix des prises ------------------------------------------------------

SCRIPT = ["Le lait est plus contrôlé que l'IA.", "Mon avis compte aussi.", "Et toi, tu en penses quoi ?"]


def test_select_takes_keeps_last_good_take_of_each_sentence():
    chunks = [
        chunk(0.0, 2.0, "le lait est plus"),                    # prise interrompue
        chunk(3.0, 5.0, "le lait est plus contrôlé que l'IA"),  # bonne prise
        chunk(6.0, 7.5, "mon avis compte aussi"),
        chunk(8.5, 10.0, "mon avis compte aussi"),              # prise refaite : la dernière gagne
        chunk(11.0, 12.5, "et toi tu en penses quoi"),
    ]
    kept, rejected = derush.select_takes(chunks, SCRIPT)
    assert [k.chunks[0].start for k in kept] == [3.0, 8.5, 11.0]
    assert {r.chunk.start for r in rejected} == {0.0, 6.0}


def test_select_takes_prefers_full_take_over_later_truncated_one():
    chunks = [
        chunk(0.0, 3.0, "le lait est plus contrôlé que l'IA"),
        chunk(4.0, 5.5, "le lait est plus contrôlé"),
    ]
    kept, rejected = derush.select_takes(chunks, SCRIPT[:1])
    assert kept[0].chunks[0].start == 0.0
    assert rejected[0].reason == "prise refaite"


def test_select_takes_falls_back_when_next_sentence_was_shot_first():
    chunks = [
        chunk(0.0, 1.5, "mon avis compte aussi"),
        chunk(2.0, 4.0, "le lait est plus contrôlé que l'IA"),
    ]
    kept, _ = derush.select_takes(chunks, SCRIPT[:2])
    assert kept[0].sentences == [0]


def test_main_without_render_reuses_cache(tmp_path, monkeypatch):
    src = tmp_path / "rush.mp4"
    src.write_bytes(b"")
    (tmp_path / "p.txt").write_text("Le lait est plus contrôlé que l'IA.", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    derush.save_chunks(out / "chunks.json", [chunk(1.0, 3.0, "le lait est plus contrôlé que l'IA")],
                       src.resolve().as_posix(), derush.signature_rush(src))
    monkeypatch.setattr(derush, "load_audio", lambda p: pytest.fail("Whisper relancé malgré le cache"))
    assert derush.main([str(src), str(tmp_path / "p.txt"), str(out), "--no-render", "--reuse"]) == 0
    assert json.loads((out / "cuts.json").read_text(encoding="utf-8"))["keep"][0]["start"] == pytest.approx(0.92)
    assert "GARDÉ" in (out / "derush.txt").read_text(encoding="utf-8")


def test_main_rejects_empty_teleprompter(tmp_path):
    (tmp_path / "p.txt").write_text("  \n", encoding="utf-8")
    assert derush.main([str(tmp_path / "r.mp4"), str(tmp_path / "p.txt"), str(tmp_path / "o")]) == 1


def test_select_takes_rejects_off_script_chatter():
    chunks = [
        chunk(0.0, 1.0, "attends je recommence"),
        chunk(2.0, 4.0, "le lait est plus contrôlé que l'IA"),
    ]
    kept, rejected = derush.select_takes(chunks, SCRIPT[:1])
    assert len(kept) == 1
    assert rejected[0].reason == "hors script"


def test_select_takes_merges_sentence_split_by_a_pause():
    chunks = [
        chunk(0.0, 1.0, "le lait est plus"),
        chunk(1.6, 2.6, "contrôlé que l'IA"),
    ]
    kept, rejected = derush.select_takes(chunks, SCRIPT[:1])
    assert len(kept) == 1
    assert [c.start for c in kept[0].chunks] == [0.0, 1.6]
    assert rejected == []


def test_select_takes_long_sentence_in_two_chunks_after_a_short_one():
    script = ["Le lait est plus contrôlé.", "Le président a demandé des règles et une déclaration des incidents."]
    chunks = [
        chunk(0.0, 2.0, "le lait est plus contrôlé"),
        chunk(2.6, 6.0, "le président a demandé des règles"),
        chunk(8.4, 11.0, "et une déclaration des incidents"),
    ]
    kept, rejected = derush.select_takes(chunks, script)
    assert [[c.start for c in k.chunks] for k in kept] == [[0.0], [2.6, 8.4]]
    assert rejected == []


def test_select_takes_handles_two_sentences_without_pause():
    chunks = [chunk(0.0, 4.0, "le lait est plus contrôlé que l'IA mon avis compte aussi")]
    kept, _ = derush.select_takes(chunks, SCRIPT[:2])
    assert len(kept) == 1
    assert kept[0].sentences == [0, 1]


def test_select_takes_keeps_order_when_an_old_sentence_is_repeated_late():
    chunks = [
        chunk(0.0, 2.0, "le lait est plus contrôlé que l'IA"),
        chunk(3.0, 4.5, "mon avis compte aussi"),
        chunk(5.0, 7.0, "le lait est plus contrôlé que l'IA"),  # répétée après la phrase suivante
    ]
    kept, _ = derush.select_takes(chunks, SCRIPT[:2])
    assert [k.chunks[0].start for k in kept] == [0.0, 3.0]


def test_select_takes_reports_missing_sentence():
    chunks = [chunk(0.0, 2.0, "le lait est plus contrôlé que l'IA")]
    kept, _ = derush.select_takes(chunks, SCRIPT[:2])
    assert len(kept) == 1
    assert derush.missing_sentences(kept, SCRIPT[:2]) == [1]


# --- découpe fine ----------------------------------------------------------

def test_trim_removes_edge_fillers():
    c = Chunk(0.0, 3.0, [Word(0.0, 0.4, "euh"), Word(0.6, 1.0, "le"), Word(1.1, 2.0, "lait"), Word(2.2, 2.9, "euh")])
    spans = derush.trim([c])
    assert spans == [(pytest.approx(0.6 - derush.PAD_IN), pytest.approx(2.0 + derush.PAD_OUT))]


def test_trim_cuts_internal_filler():
    c = Chunk(0.0, 3.0, [Word(0.0, 0.5, "le"), Word(0.8, 1.3, "euh"), Word(1.6, 2.5, "lait")])
    spans = derush.trim([c])
    assert len(spans) == 2
    assert spans[0][1] <= 0.8 + 1e-9
    assert spans[1][0] >= 1.3 - 1e-9


def test_trim_keeps_short_internal_filler():
    c = Chunk(0.0, 2.0, [Word(0.0, 0.5, "le"), Word(0.55, 0.6, "euh"), Word(0.65, 1.5, "lait")])
    assert len(derush.trim([c])) == 1


def test_trim_uses_chunk_bounds_without_fillers():
    c = Chunk(1.0, 2.0, [Word(1.05, 1.9, "lait")])
    assert derush.trim([c]) == [(pytest.approx(1.0 - derush.PAD_IN), pytest.approx(2.0 + derush.PAD_OUT))]


def test_trim_drops_empty_span_between_two_fillers():
    c = Chunk(0.0, 4.0, [
        Word(0.0, 0.5, "le"), Word(0.6, 1.0, "euh"), Word(1.3, 1.7, "euh"), Word(2.0, 3.0, "lait"),
    ])
    spans = derush.trim([c])
    assert all(e - s >= derush.MIN_SPAN for s, e in spans)
    assert spans[0][0] == pytest.approx(0.0)
    assert spans[-1][1] == pytest.approx(4.0 + derush.PAD_OUT)


def test_trim_merges_overlapping_spans_and_clamps_at_zero():
    a = Chunk(0.02, 1.0, [Word(0.02, 1.0, "le")])
    b = Chunk(1.1, 2.0, [Word(1.1, 2.0, "lait")])
    assert derush.trim([a, b]) == [(0.0, pytest.approx(2.0 + derush.PAD_OUT))]


# --- faux départs ----------------------------------------------------------

def test_drop_restarts_keeps_the_second_start():
    c = chunk(0.0, 4.0, "car si demain il est car si demain il fait n'importe quoi")
    chunks, removed = derush.drop_restarts([c])
    kept_words = [w.text.strip() for ch in chunks for w in ch.words]
    assert kept_words == "car si demain il fait n'importe quoi".split()
    assert [[w.text.strip() for w in g] for g in removed] == ["car si demain il est".split()]
    assert chunks[0].start == c.words[5].start


def test_drop_restarts_across_chunks():
    a = chunk(0.0, 3.0, "en cas de problème car si demain il est")
    b = chunk(3.6, 6.0, "car si demain il fait n'importe quoi")
    chunks, removed = derush.drop_restarts([a, b])
    assert [[w.text.strip() for w in g] for g in removed] == ["car si demain il est".split()]
    assert chunks[0].start == 0.0
    assert chunks[0].end == a.words[3].end
    assert chunks[1] == b


def test_drop_restarts_ignores_repetition_across_a_sentence_end():
    a = chunk(0.0, 2.0, "à ces mêmes IA. si ton")
    b = chunk(3.0, 5.0, "IA. si ton agent répond")
    _, removed = derush.drop_restarts([a, b])
    assert removed == []


def test_drop_restarts_keeps_repetition_written_in_the_script():
    c = chunk(0.0, 4.0, "si tu veux un devis si tu veux une facture")
    _, removed = derush.drop_restarts([c], "Si tu veux un devis, si tu veux une facture.")
    assert removed == []


def test_drop_restarts_ignores_overlapping_repeats():
    _, removed = derush.drop_restarts([chunk(0.0, 2.0, "très très très très")])
    assert removed == []


def test_drop_restarts_ignores_far_repetitions():
    words = "chaque agent IA " + " ".join(f"mot{i}" for i in range(12)) + " chaque agent IA"
    c = chunk(0.0, 10.0, words)
    chunks, removed = derush.drop_restarts([c])
    assert removed == []
    assert chunks == [c]


# --- sortie ----------------------------------------------------------------

def test_write_cuts_matches_existing_format(tmp_path):
    out = tmp_path / "cuts.json"
    derush.write_cuts(out, "rush/source.mp4", [(1.0, 2.0)], ["Le lait."])
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["source"] == "rush/source.mp4"
    assert data["fps"] == derush.FPS
    assert data["keep"] == [{"start": 1.0, "end": 2.0, "text": "Le lait."}]


def test_report_lists_kept_rejected_and_missing():
    kept = [derush.Take([chunk(3.0, 5.0, "le lait est plus contrôlé que l'IA")], [0], 0.95)]
    rejected = [derush.Rejected(chunk(0.0, 2.0, "le lait est plus"), "prise refaite", 0.7)]
    restart = [[Word(2.5, 2.7, " le"), Word(2.7, 2.9, " lait")]]
    text = derush.report(kept, rejected, [1], SCRIPT[:2], restart)
    assert "GARDÉ" in text and "prise refaite" in text and "MANQUE" in text and "Mon avis" in text
    assert "faux départ : le lait" in text


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_render_concatenates_spans(tmp_path):
    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=216x384:rate=30:duration=4",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-shortest", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
        check=True,
    )
    out = tmp_path / "cut.mp4"
    derush.render(src, [(0.5, 1.5), (2.0, 3.0)], out, size=(216, 384))
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    assert float(probe.stdout) == pytest.approx(2.0, abs=0.1)
    assert derush.load_audio(out).shape[0] == pytest.approx(2.0 * SR, rel=0.05)


def _channel_peaks(path: Path) -> list[float]:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a",
         "-af", "astats=metadata=0:measure_overall=none:measure_perchannel=Peak_level", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    return [float(line.rsplit(":", 1)[1]) for line in out.stderr.splitlines() if "Peak level dB" in line]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_render_keeps_left_channel_only(tmp_path):
    """Micro DJI en Mono + piste de sécurité : gauche = voix, droite = copie à -6 dB, jamais mélangée."""
    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=216x384:rate=30:duration=3",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
         "-filter_complex", "[1][2]amerge=inputs=2[a]", "-map", "0:v", "-map", "[a]", "-shortest",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
        check=True,
    )
    out = tmp_path / "cut.mp4"
    derush.render(src, [(0.5, 2.5)], out, size=(216, 384))
    left, right = _channel_peaks(out)
    assert left == pytest.approx(right, abs=0.5)


# --- balises de jeu du prompteur ([pause], [monte]…) ---------------------------

SCRIPT_BALISE = (
    "Le colis arrive [appuie] demain matin ? [monte]\n"
    "[pause]\n"
    "On peut suivre sa route. [descend] [pause]\n"
    "Par contre [lent] c'est une estimation.\n"
    "[pause] Et l'heure peut encore changer."
)


def test_sans_balises_retire_les_balises_et_garde_les_lignes():
    texte = derush.sans_balises(SCRIPT_BALISE)
    assert "[" not in texte
    assert derush.split_sentences(texte) == [
        "Le colis arrive demain matin ?",
        "On peut suivre sa route.",
        "Par contre c'est une estimation.",
        "Et l'heure peut encore changer.",
    ]


def test_sans_balises_ne_touche_pas_un_crochet_inconnu():
    assert derush.sans_balises("Remplis [À REMPLIR : prix].") == "Remplis [À REMPLIR : prix]."


def test_pauses_voulues_ligne_seule_fin_et_debut_de_phrase():
    # [pause] seul après la phrase 0, en fin de la phrase 1, en tête de la phrase 3 (donc après la 2)
    assert derush.pauses_voulues(SCRIPT_BALISE) == {0, 1, 2}


def test_pauses_voulues_sans_balise():
    assert derush.pauses_voulues("Une phrase.\nUne autre.") == set()


def test_allonger_pauses_garde_du_silence_sans_mordre_sur_le_son_suivant():
    a, b, c = chunk(1.0, 2.0, "un deux"), chunk(5.0, 6.0, "trois quatre"), chunk(6.3, 7.0, "cinq")
    takes = [derush.Take([a], [0], 1.0), derush.Take([b], [1], 1.0), derush.Take([c], [2], 1.0)]
    out, perdues = derush.allonger_pauses(takes, [a, b, c], {0, 1})
    assert perdues == []
    assert out[0].end == pytest.approx(2.0 + derush.PAUSE_GARDEE_EN_PLUS)  # long silence derrière : pause pleine
    assert out[1].end + derush.PAD_OUT < c.start  # son suivant à 0,3 s : on s'arrête avant
    assert out[2] == c  # pas de [pause] après la dernière phrase


def test_pauses_voulues_balise_avant_la_ponctuation():
    script = "Phrase [pause]. Suite."
    assert derush.split_sentences(derush.sans_balises(script)) == ["Phrase .", "Suite."]
    assert derush.pauses_voulues(script) == {0}


def test_allonger_pauses_ne_mord_pas_sur_un_faux_depart_retire():
    a = chunk(1.0, 2.0, "un deux")
    faux_depart = chunk(2.25, 2.6, "trois")  # retiré par drop_restarts, mais son son est dans le rush
    b = chunk(4.0, 5.0, "trois quatre")
    takes = [derush.Take([a], [0], 1.0), derush.Take([b], [1], 1.0)]
    out, _ = derush.allonger_pauses(takes, [a, faux_depart, b], {0})
    assert out[0].end + derush.PAD_OUT < faux_depart.start


def test_allonger_pauses_signale_une_prise_qui_finit_sur_un_euh():
    a = derush.Chunk(1.0, 2.0, [derush.Word(1.0, 1.4, " fin"), derush.Word(1.5, 1.9, " euh")])
    out, perdues = derush.allonger_pauses([derush.Take([a], [0], 1.0)], [a], {0})
    assert out == [a] and perdues == [0]


# --- tournage par blocs ------------------------------------------

BLOCS = "Un deux trois. Quatre cinq six.\nSept huit neuf.\n\nDix onze douze."


def test_taille_max_bloc_compte_les_phrases_entre_lignes_vides():
    assert derush.taille_max_bloc(BLOCS) == 3
    assert derush.taille_max_bloc("Une phrase.\nUne autre.") == derush.MAX_SENTENCES_PER_TAKE  # pas de bloc


def test_select_takes_garde_un_bloc_dit_sans_pause():
    phrases = ["Le lait est plus contrôlé que l'IA.", "Mon avis compte aussi.", "Et toi, tu en penses quoi ?",
               "Je te le dis.", "Voilà tout."]
    bloc = chunk(0.0, 9.0, "le lait est plus contrôlé que l'IA mon avis compte aussi et toi tu en penses quoi "
                           "je te le dis voilà tout")
    sans_blocs, _ = derush.select_takes([bloc], phrases)
    assert derush.missing_sentences(sans_blocs, phrases)  # limite de 2 phrases par prise : le bloc est perdu
    kept, _ = derush.select_takes([bloc], phrases, max_sentences=5)
    assert derush.missing_sentences(kept, phrases) == []


def test_pauses_naturelles_garde_le_silence_entre_deux_morceaux_qui_se_suivent():
    a, b = chunk(1.0, 2.0, "un deux"), chunk(2.6, 3.5, "trois quatre")
    takes = [derush.Take([a], [0], 1.0), derush.Take([b], [1], 1.0)]
    out = derush.pauses_naturelles(takes, [a, b], [])
    assert derush.trim([c for t in out for c in t.chunks]) == [(1.0 - derush.PAD_IN, 3.5 + derush.PAD_OUT)]


def test_pauses_naturelles_raccourcit_une_longue_hesitation():
    a, b = chunk(1.0, 2.0, "un deux"), chunk(5.0, 6.0, "trois quatre")
    out = derush.pauses_naturelles([derush.Take([a, b], [0], 1.0)], [a, b], [])
    spans = derush.trim(out[0].chunks)
    assert len(spans) == 2  # le reste du silence est coupé au montage
    assert spans[0][1] - spans[0][0] == pytest.approx(1.0 + derush.PAUSE_NATURELLE_MAX)  # silence gardé : le maximum


def test_pauses_naturelles_ne_remplit_pas_un_trou_laisse_par_une_prise_coupee():
    a, refaite, b = chunk(1.0, 2.0, "un deux"), chunk(2.4, 2.8, "trois"), chunk(3.2, 4.0, "trois quatre")
    out = derush.pauses_naturelles([derush.Take([a], [0], 1.0), derush.Take([b], [1], 1.0)], [a, refaite, b], [])
    assert out[0].chunks[0] == a


def test_pauses_naturelles_ne_traverse_pas_une_jointure_de_clips():
    a, b = chunk(1.0, 2.0, "un deux"), chunk(2.6, 3.5, "trois quatre")
    out = derush.pauses_naturelles([derush.Take([a], [0], 1.0), derush.Take([b], [1], 1.0)], [a, b], [2.3])
    assert out[0].chunks[0] == a


def test_couper_aux_joints_separe_les_plages_et_jette_les_bribes():
    assert derush.couper_aux_joints([(0.0, 5.0)], [2.0]) == [(0.0, 2.0), (2.0, 5.0)]
    assert derush.couper_aux_joints([(0.0, 2.1)], [2.0]) == [(0.0, 2.0)]  # 0,1 s du clip suivant : jetée
    assert derush.couper_aux_joints([(0.0, 5.0)], []) == [(0.0, 5.0)]


def test_lire_joints_depuis_clips_json(tmp_path):
    (tmp_path / "clips.json").write_text('[{"clip": "a", "debut": 0, "duree": 3.5}, '
                                         '{"clip": "b", "debut": 3.5, "duree": 2}]', encoding="utf-8")
    assert derush.lire_joints(tmp_path / "rush.mp4") == [3.5]
    assert derush.lire_joints(tmp_path / "autre" / "rush.mp4") == []


def test_allonger_pauses_s_arrete_avant_la_jointure_de_clips():
    a = chunk(1.0, 2.0, "un deux")
    out, _ = derush.allonger_pauses([derush.Take([a], [0], 1.0)], [a], {0}, [2.3])
    assert 2.0 < out[0].end and out[0].end + derush.PAD_OUT == pytest.approx(2.3)  # pause raccourcie au clip


def test_drop_restarts_ne_saute_pas_une_phrase_finie():
    """« …erreur catastrophique. Lemkin a fini par dire » n'est pas une reprise de « a fini par »."""
    a = chunk(0.0, 4.0, "elle a fini par reconnaître une erreur catastrophique. Lemkin a fini par dire")
    _, removed = derush.drop_restarts([a])
    assert removed == []


def test_drop_restarts_garde_la_reprise_apres_des_points_de_suspension():
    a = chunk(0.0, 4.0, "quand il lui a demandé... quand il lui a demandé ce qui s'est passé")
    _, removed = derush.drop_restarts([a])
    assert len(removed) == 1


def test_couper_aux_fins_de_phrase_separe_un_bloc_en_phrases():
    bloc = derush.Chunk(0.0, 4.0, [derush.Word(0.0, 0.5, " Un"), derush.Word(0.6, 1.0, " deux."),
                                   derush.Word(1.3, 1.8, " Trois"), derush.Word(1.9, 2.4, " quatre."),
                                   derush.Word(2.45, 3.0, " Cinq"), derush.Word(3.1, 4.0, " six.")])
    out = derush.couper_aux_fins_de_phrase([bloc])
    assert [c.text for c in out] == ["Un deux.", "Trois quatre. Cinq six."]  # 0,05 s avant « Cinq » : pas de coupe
    assert (out[0].start, out[0].end, out[1].start, out[1].end) == (0.0, 1.0, 1.3, 4.0)


def test_select_takes_reprend_une_phrase_refaite_apres_un_bloc():
    phrases = ["Le lait est plus contrôlé que l'IA.", "Mon avis compte aussi."]
    bloc = derush.couper_aux_fins_de_phrase([derush.Chunk(0.0, 4.0, [
        derush.Word(0.0, 1.5, " le lait est plus contrôlé que l'IA."), derush.Word(1.8, 2.5, " mon avis compte"),
        derush.Word(2.5, 3.0, " pas.")])])
    refaite = chunk(6.0, 7.5, "mon avis compte aussi")
    kept, _ = derush.select_takes(bloc + [refaite], phrases, max_sentences=2)
    assert [t.chunks[0].start for t in kept] == [0.0, 6.0]


def test_retirer_merci_invente_coupe_la_fin_du_morceau():
    c = derush.Chunk(0.0, 3.0, [derush.Word(0.0, 1.0, " Fin."), derush.Word(2.0, 2.6, " Merci.")])
    out = derush.retirer_mots_inventes([c])
    assert [w.text for w in out[0].words] == [" Fin."] and out[0].end == 1.0
    seul = derush.Chunk(5.0, 6.0, [derush.Word(5.1, 5.6, " Merci.")])
    assert derush.retirer_mots_inventes([seul]) == []  # morceau inventé : disparaît
    debut = derush.Chunk(7.0, 9.0, [derush.Word(7.0, 7.4, " Amen."), derush.Word(8.0, 8.5, " Oui.")])
    assert derush.retirer_mots_inventes([debut])[0].start == 8.0
    assert derush.retirer_mots_inventes([seul], "Merci de ton aide.") == [seul]  # dans le prompteur : gardé


def test_retoucher_retire_une_plage_du_rush():
    spans = [(0.0, 5.0), (6.0, 9.0)]
    assert derush.retoucher(spans, {"retirer": [[2.0, 3.0], [8.5, 9.5]]}) == [(0.0, 2.0), (3.0, 5.0), (6.0, 8.5)]


def test_retoucher_remplace_une_prise_ratee_par_une_plus_ancienne_a_sa_place():
    spans = [(10.0, 12.0), (20.0, 25.0), (30.0, 32.0)]
    out = derush.retoucher(spans, {"remplacer": [{"de": [20.0, 25.0], "par": [5.0, 8.0]}]})
    assert out == [(10.0, 12.0), (5.0, 8.0), (30.0, 32.0)]


def test_retoucher_remplace_par_plusieurs_plages_sans_la_longue_pause():
    spans = [(10.0, 12.0), (20.0, 25.0), (30.0, 32.0)]
    out = derush.retoucher(spans, {"remplacer": [{"de": [20.0, 25.0], "par": [[5.0, 6.5], [7.2, 8.0]]}]})
    assert out == [(10.0, 12.0), (5.0, 6.5), (7.2, 8.0), (30.0, 32.0)]


def test_retoucher_sans_retouche_ne_change_rien():
    assert derush.retoucher([(0.0, 1.0)], {}) == [(0.0, 1.0)]


def test_lire_retouches(tmp_path):
    work = tmp_path / "work"
    assert derush.lire_retouches(work) == {}
    (tmp_path / "retouches.json").write_text('{"retirer": [[1, 2]]}', encoding="utf-8")
    assert derush.lire_retouches(work) == {"retirer": [[1, 2]]}


def test_textes_du_prompteur_corrige_les_mots_mal_entendus():
    script = "Trois gestes pour que ta limite sur Claude se vide moins vite.\n\nLe premier, c'est ChatGPT."
    textes = ["Trois gestes pour que ta limite sur cloud", "se vide moins vite.", "Le premier, c'est Tchadjepi."]
    assert derush.textes_du_prompteur(textes, script) == [
        "Trois gestes pour que ta limite sur Claude", "se vide moins vite.", "Le premier, c'est ChatGPT."]


def test_textes_du_prompteur_garde_un_mot_dit_hors_prompteur():
    assert derush.textes_du_prompteur(["Prends un calcul calcul simple."], "Prends un calcul simple.") == [
        "Prends un calcul calcul simple."]


def test_span_texts_ignore_les_mots_de_duree_nulle():
    c = derush.Chunk(0.0, 2.0, [derush.Word(0.0, 0.5, " sujet."), derush.Word(0.5, 0.5, " C")])
    assert derush.span_texts([(0.0, 1.0)], [c], sans_debris=True) == ["sujet."]
    assert derush.span_texts([(0.0, 1.0)], [c]) == ["sujet. C"]  # anciens prompteurs : inchangé


def test_sans_plage_muette_aux_joints():
    spans, textes = [(0.0, 2.0), (2.0, 2.9), (3.0, 4.0), (5.0, 5.15)], ["un", "", "", ""]
    assert derush.sans_plage_muette_aux_joints(spans, textes, [2.0]) == ([(0.0, 2.0), (3.0, 4.0)], ["un", ""])


def test_render_accepte_des_plages_hors_ordre(tmp_path):
    """retouches.json « remplacer » : une plage plus ancienne du rush placée plus loin dans le montage."""
    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=216x384:rate=60:duration=4",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-shortest", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
        check=True,
    )
    out = tmp_path / "cut.mp4"
    derush.render(src, [(2.0, 3.0), (0.2, 0.7), (3.1, 3.6)], out, size=(216, 384))
    frames = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames",
         "-of", "csv=p=0", str(out)], capture_output=True, text=True, check=True).stdout
    assert int(frames) == 60  # 2 s à 30 i/s
    assert derush.load_audio(out).shape[0] == pytest.approx(2.0 * SR, rel=0.02)
    assert not list(tmp_path.glob("rendu-*"))  # morceaux temporaires effacés


def test_main_signale_un_retouches_json_invalide(tmp_path, capsys):
    out = tmp_path / "work"
    out.mkdir()
    (tmp_path / "retouches.json").write_text('{"remplacer": [{"de": [50, 60], "par": [1, 2]}]}', encoding="utf-8")
    prompteur = tmp_path / "p.txt"
    prompteur.write_text("Le lait est plus contrôlé que l'IA.", encoding="utf-8")
    (tmp_path / "rush.mp4").write_bytes(b"")
    derush.save_chunks(out / "chunks.json", [chunk(0.0, 2.0, "le lait est plus contrôlé que l'IA")],
                       (tmp_path / "rush.mp4").resolve().as_posix(), derush.signature_rush(tmp_path / "rush.mp4"))
    assert derush.main([str(tmp_path / "rush.mp4"), str(prompteur), str(out), "--reuse", "--no-render"]) == 1
    assert "retouches.json invalide" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_load_audio_suit_les_horodatages_d_un_rush_assemble(tmp_path):
    """Rush de clips collés (concat -c copy) : sans respecter les horodatages, le son décodé d'un bloc prend
    ~60 ms d'avance à chaque jointure (amorce AAC de chaque clip gardée)."""
    debuts, t = [], 0.0
    for k in range(3):
        clip = tmp_path / f"c{k}.mp4"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30:duration=3.3",
             "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono:d=3.3", "-filter_complex",
             "[1:a]volume=0[s];sine=f=1000:r=44100:d=0.1,adelay=1500:all=1,apad=whole_dur=3.3[b];"
             "[s][b]amix=inputs=2:normalize=0[a]",
             "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)],
            check=True)
        debuts.append(t)
        t += float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                   str(clip)], capture_output=True, text=True, check=True).stdout)
    liste = tmp_path / "liste.txt"
    liste.write_text("".join(f"file '{tmp_path / f'c{k}.mp4'}'\n" for k in range(3)), encoding="utf-8")
    rush = tmp_path / "rush.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(liste), "-c", "copy",
                    str(rush)], check=True)

    audio = derush.load_audio(rush)

    bips = [debut + 1.0 + int(np.argmax(np.abs(audio[int((debut + 1.0) * SR):int((debut + 2.2) * SR)]) > 0.1)) / SR
            for debut in debuts]
    amorce = bips[0] - 1.5  # amorce AAC du 1er clip : la vidéo du rush démarre aussi après elle
    assert 0.0 <= amorce < 0.05
    assert [b - d for b, d in zip(bips, debuts)] == pytest.approx([1.5 + amorce] * 3, abs=0.005)


def test_load_chunks_retranscrit_un_cache_d_avant_le_son_resynchronise(tmp_path):
    chunks = [chunk(0.0, 1.0, "bonjour")]
    derush.save_chunks(tmp_path / "c.json", chunks, "a.mp4", SIGNATURE)
    data = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    del data["audio"]
    (tmp_path / "c.json").write_text(json.dumps(data), encoding="utf-8")
    assert derush.load_chunks(tmp_path / "c.json", "a.mp4", SIGNATURE) is None


@pytest.mark.parametrize("par", [[], [5.0, 4.0], [1.0, 2.0, 3.0], [[1.0, 2.0], [3.0]]])
def test_retoucher_refuse_un_par_invalide(par):
    with pytest.raises(ValueError, match="par"):
        derush.retoucher([(0.0, 5.0)], {"remplacer": [{"de": [1.0, 2.0], "par": par}]})


def test_retoucher_de_sur_plusieurs_plages_gardees_et_morceaux_de_bord():
    spans = [(10.0, 14.0), (15.0, 20.0)]
    out = derush.retoucher(spans, {"remplacer": [{"de": [12.0, 18.0], "par": [[1.0, 2.0], [3.0, 4.0]]}]})
    assert out == [(10.0, 12.0), (1.0, 2.0), (3.0, 4.0), (18.0, 20.0)]


def test_caler_sur_le_son_finit_le_mot_coupe_par_whisper():
    audio = burst_audio([(1.0, 2.3)], 4.0)
    (s, e), = derush.caler_sur_le_son([(0.9, 2.0)], audio, [])
    assert s == 0.9
    assert e == pytest.approx(2.3 + derush.PAD_IN, abs=0.03)


def test_caler_sur_le_son_ne_bouge_pas_une_borne_dans_le_calme():
    audio = burst_audio([(1.0, 2.0)], 4.0)
    assert derush.caler_sur_le_son([(0.9, 2.15)], audio, []) == [(0.9, 2.15)]


def test_caler_sur_le_son_recule_un_debut_coupe():
    audio = burst_audio([(1.0, 2.0)], 4.0)
    (s, e), = derush.caler_sur_le_son([(1.2, 2.15)], audio, [])
    assert s == pytest.approx(1.0 - derush.PAD_IN, abs=0.03)
    assert e == 2.15


def test_caler_sur_le_son_s_arrete_a_la_jointure_et_a_la_plage_suivante():
    audio = burst_audio([(1.0, 2.3)], 4.0)
    assert derush.caler_sur_le_son([(0.9, 2.0)], audio, [2.1]) == [(0.9, 2.1)]
    assert derush.caler_sur_le_son([(0.9, 2.0), (2.0, 2.4)], audio, []) == [(0.9, 2.0), (2.0, 2.4)]


def test_caler_sur_le_son_sans_calme_proche_garde_la_borne():
    audio = burst_audio([(1.0, 3.5)], 4.0)
    assert derush.caler_sur_le_son([(0.9, 2.0)], audio, []) == [(0.9, 2.0)]


def test_caler_sur_le_son_sans_chevauchement_entre_deux_plages_voisines():
    audio = burst_audio([(1.0, 3.0)], 4.0)
    a, b = derush.caler_sur_le_son([(0.9, 1.9), (2.1, 3.1)], audio, [])
    assert a[1] <= b[0]


def test_caler_sur_le_son_ne_mord_pas_sur_le_mot_qui_reprend_juste_apres():
    audio = burst_audio([(1.0, 2.3), (2.4, 2.8)], 4.0)
    (s, e), = derush.caler_sur_le_son([(0.9, 2.2)], audio, [])
    assert 2.3 <= e <= 2.4


def test_retoucher_jette_le_bout_de_prise_qui_depasse_du_remplacement():
    out = derush.retoucher([(5.0, 12.9)], {"remplacer": [{"de": [10.2, 12.76], "par": [33.0, 36.0]}]})
    assert out == [(5.0, 10.2), (33.0, 36.0)]


def test_caler_sur_le_son_rend_la_fin_du_mot_qu_un_retirer_mordait():
    """Voulu : un « retirer » posé sur les temps de Whisper commençait dans le mot (« plaisir ») ; la fin
    va jusqu'au calme, au plus CALAGE_MAX, même si ce calme est dans la plage retirée."""
    audio = burst_audio([(1.0, 2.3)], 4.0)
    out = derush.caler_sur_le_son([(0.9, 2.0), (2.6, 3.5)], audio, [])
    assert out[0][1] == pytest.approx(2.3 + derush.PAD_IN, abs=0.03)
    assert out[1] == (2.6, 3.5)


@pytest.mark.parametrize("de", [[2.0, 1.0], ["a", "b"], [True, 2.0]])
def test_retoucher_refuse_un_de_invalide(de):
    with pytest.raises(ValueError, match="de"):
        derush.retoucher([(0.0, 5.0)], {"remplacer": [{"de": de, "par": [6.0, 7.0]}]})


def test_filtre_couleur_sdr_ne_change_rien():
    assert derush.filtre_couleur("bt709") == ""
    assert derush.filtre_couleur("") == ""


def test_filtre_couleur_hlg_et_pq_passent_en_sdr_bt709_avec_hable():
    """rushs en HLG (BT.2020) ; réétiquetés en BT.709, la peau sortait pâle et désaturée."""
    for transfert, tin in (("arib-std-b67", "tin=arib-std-b67"), ("smpte2084", "tin=smpte2084")):
        f = derush.filtre_couleur(transfert)
        assert f.startswith(",") and tin in f
        assert "tonemap=hable:desat=0" in f
        assert f.endswith("zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_transfert_couleur_lit_l_etiquette_de_la_video(tmp_path):
    src = tmp_path / "hlg.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:duration=0.2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-bsf:v", "h264_metadata=transfer_characteristics=18:colour_primaries=9:matrix_coefficients=9",
                    str(src)], check=True)
    assert derush.transfert_couleur(src) == "arib-std-b67"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_render_d_un_rush_hlg_sort_etiquete_bt709(tmp_path):
    """converti en SDR mais encore étiqueté HLG, cut.mp4 était refusé par Maxine (« H.264 8-bit only »)."""
    src = tmp_path / "hlg.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=216x384:rate=30:duration=2",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest", "-c:v", "libx264",
         "-pix_fmt", "yuv420p",
         "-bsf:v", "h264_metadata=transfer_characteristics=18:colour_primaries=9:matrix_coefficients=9",
         "-c:a", "aac", str(src)],
        check=True,
    )
    out = tmp_path / "cut.mp4"
    derush.render(src, [(0.2, 1.5)], out, size=(216, 384))
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=color_transfer,color_primaries,color_space", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    assert probe.stdout.strip().split(",") == ["bt709", "bt709", "bt709"]


def test_filtre_couleur_passe_en_lineaire_avant_tonemap_puis_en_bt709():
    f = derush.filtre_couleur("arib-std-b67")
    assert f.index("t=linear") < f.index("tonemap") < f.index("t=bt709")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_render_d_un_rush_hlg_change_vraiment_les_couleurs(tmp_path, monkeypatch):
    """Les étiquettes seules passeraient le test d'étiquettes : il faut que l'image elle-même soit convertie."""
    src = tmp_path / "hlg.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=216x384:rate=30:duration=1",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-bsf:v", "h264_metadata=transfer_characteristics=18:colour_primaries=9:matrix_coefficients=9",
         "-c:a", "aac", str(src)],
        check=True,
    )

    def premiere_image(video: Path) -> np.ndarray:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-f", "rawvideo",
                              "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.uint8).astype(float)

    converti, tel_quel = tmp_path / "converti.mp4", tmp_path / "tel_quel.mp4"
    derush.render(src, [(0.1, 0.8)], converti, size=(216, 384))
    monkeypatch.setattr(derush, "filtre_couleur", lambda _t: "")
    derush.render(src, [(0.1, 0.8)], tel_quel, size=(216, 384))
    assert np.abs(premiere_image(converti) - premiere_image(tel_quel)).mean() > 2


def test_transfert_couleur_d_un_fichier_illisible_dit_lequel(tmp_path):
    faux = tmp_path / "pas-une-video.mp4"
    faux.write_text("rien", encoding="utf-8")
    with pytest.raises(RuntimeError, match="pas-une-video"):
        derush.transfert_couleur(faux)


def test_transfert_couleur_ignore_la_virgule_que_ffprobe_ajoute_sur_un_rush_dji(monkeypatch):
    """sur les rushs DJI (HEVC 10 bits), ffprobe en csv rend « arib-std-b67, » : rien n'était converti."""
    monkeypatch.setattr(derush.subprocess, "run",
                        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="arib-std-b67,\n", stderr=""))
    assert derush.transfert_couleur(Path("rush.mp4")) == "arib-std-b67"
