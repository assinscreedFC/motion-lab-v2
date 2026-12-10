import hashlib
import io

import pytest
import telecharger_modeles as tm

CONTENU = b"modele-factice"
EMPREINTE = hashlib.sha256(CONTENU).hexdigest()


def _faux_urlopen(contenu):
    return lambda url, timeout=None: io.BytesIO(contenu)


def test_telecharge_et_verifie_l_empreinte(monkeypatch, tmp_path):
    monkeypatch.setattr(tm.urllib.request, "urlopen", _faux_urlopen(CONTENU))
    cible = tm.telecharger("https://exemple.test/m", tmp_path / "d" / "m.task", EMPREINTE)
    assert cible.read_bytes() == CONTENU


def test_refuse_et_supprime_un_fichier_a_l_empreinte_inattendue(monkeypatch, tmp_path):
    monkeypatch.setattr(tm.urllib.request, "urlopen", _faux_urlopen(b"autre"))
    cible = tmp_path / "m.task"
    with pytest.raises(ValueError):
        tm.telecharger("https://exemple.test/m", cible, EMPREINTE)
    assert not cible.exists()


def test_garde_un_fichier_deja_valide(monkeypatch, tmp_path):
    cible = tmp_path / "m.task"
    cible.write_bytes(CONTENU)

    def interdit(*a, **kw):
        raise AssertionError("pas de téléchargement attendu")

    monkeypatch.setattr(tm.urllib.request, "urlopen", interdit)
    assert tm.telecharger("https://exemple.test/m", cible, EMPREINTE) == cible


def test_main_signale_un_echec_reseau(monkeypatch, capsys, tmp_path):
    def echec(*a, **kw):
        raise OSError("réseau coupé")

    monkeypatch.setattr(tm.urllib.request, "urlopen", echec)
    monkeypatch.setattr(tm, "DOSSIER", tmp_path)
    assert tm.main() == 1
    assert "échec" in capsys.readouterr().err
