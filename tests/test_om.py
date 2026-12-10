import json
import sys
import types

import om
import pytest


def _faux_module(monkeypatch, resultat):
    mod = types.ModuleType("faux_om_module")
    mod.Outil = type("Outil", (), {"execute": lambda self, inputs: resultat(inputs)})
    monkeypatch.setitem(sys.modules, "faux_om_module", mod)
    monkeypatch.setitem(om.TOOLS, "faux", ("faux_om_module", "Outil"))
    monkeypatch.setattr(sys, "path", list(sys.path))


def test_run_refuse_un_outil_hors_liste(tmp_path):
    with pytest.raises(SystemExit, match="Outil inconnu"):
        om.run("rendu", {}, tmp_path / "o.json")


def test_run_ecrit_le_resultat_modele(tmp_path, monkeypatch, capsys):
    class Res:
        def model_dump(self):
            return {"success": True, "n": 3}

    _faux_module(monkeypatch, lambda inputs: Res())
    out = tmp_path / "o.json"
    om.run("faux", {"a": 1}, out)
    assert json.loads(out.read_text(encoding="utf-8")) == {"success": True, "n": 3}
    assert "faux OK" in capsys.readouterr().out


def test_run_signale_un_echec_et_accepte_un_objet_simple(tmp_path, monkeypatch, capsys):
    _faux_module(monkeypatch, lambda inputs: types.SimpleNamespace(success=False, error="pas de visage"))
    om.run("faux", {}, tmp_path / "o.json")
    assert "ÉCHEC : pas de visage" in capsys.readouterr().out
