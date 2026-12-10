import wave

import numpy as np
import pytest
import respirations as r

SR = 1000


def test_lire_mots_extrait_les_bornes_en_secondes(tmp_path):
    ts = tmp_path / "words.ts"
    ts.write_text('export const words = [{"startMs": 500, "endMs": 1250}, {"startMs": 2000, "endMs": 2100}];',
                  encoding="utf-8")
    assert r.lire_mots(str(ts)) == [(0.5, 1.25), (2.0, 2.1)]


def test_gain_baisse_un_blanc_long_et_garde_les_mots():
    g, blancs = r.gain(3 * SR, SR, [(0.0, 0.5), (2.5, 3.0)])
    assert len(blancs) == 1 and blancs[0][0] == pytest.approx(0.54, abs=0.01)
    assert g[250] == pytest.approx(1.0) and g[1500] == pytest.approx(10 ** (r.BAISSE_DB / 20), rel=1e-3)


def test_gain_ignore_un_blanc_plus_court_que_le_minimum():
    g, blancs = r.gain(SR, SR, [(0.0, 0.4), (0.55, 1.0)])  # trou de 0,15 s moins 2 marges de 0,04 = 0,07 s
    assert blancs == [] and g.min() > 0.99  # bords compris : le lissage ne baisse pas le début ni la fin


def test_gain_sans_mot_baisse_tout():
    g, blancs = r.gain(SR, SR, [])
    assert blancs == [(0.0, 1.0)]


def _ecrire(path, donnees, sw=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(sw)
        w.setframerate(SR)
        w.writeframes(donnees)


def test_main_ecrit_un_wav_de_meme_duree_et_liste_les_blancs(tmp_path, monkeypatch, capsys):
    voix, ts, sortie = tmp_path / "v.wav", tmp_path / "w.ts", tmp_path / "o.wav"
    _ecrire(voix, (np.full(3 * SR, 10000, np.int16)).tobytes())
    ts.write_text('x = [{"startMs": 0, "endMs": 500}];', encoding="utf-8")
    monkeypatch.setattr(r.sys, "argv", ["r", str(voix), str(ts), str(sortie), "--extra", "2.5-3.0"])
    r.main()
    with wave.open(str(sortie)) as w:
        assert w.getnframes() == 3 * SR
        out = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    assert out[250] == 10000 and abs(int(out[1200])) < 1000
    assert "baissé" in capsys.readouterr().out


def test_main_refuse_un_wav_24_bits(tmp_path, monkeypatch):
    voix, ts = tmp_path / "v.wav", tmp_path / "w.ts"
    _ecrire(voix, bytes(3 * 100), sw=3)
    ts.write_text("x = [];", encoding="utf-8")
    monkeypatch.setattr(r.sys, "argv", ["r", str(voix), str(ts), str(tmp_path / "o.wav")])
    with pytest.raises(SystemExit, match="16 bits"):
        r.main()


def test_gain_blanc_en_fin_de_voix_va_jusqu_au_bout():
    g, blancs = r.gain(2 * SR, SR, [(0.0, 0.5)])
    assert blancs == [(0.54, 2.0)] and g[-1] == pytest.approx(10 ** (r.BAISSE_DB / 20), rel=1e-3)
