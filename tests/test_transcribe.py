import json
import sys
import types
from pathlib import Path

import transcribe as t


def test_add_cuda_dlls_ajoute_les_dossiers_bin_nvidia(tmp_path, monkeypatch):
    bin_dir = tmp_path / "nvidia" / "cublas" / "bin"
    bin_dir.mkdir(parents=True)
    ajoutes = []
    monkeypatch.setattr("site.getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(t.os, "add_dll_directory", lambda p: ajoutes.append(p), raising=False)
    monkeypatch.setenv("PATH", "base")
    t.add_cuda_dlls()
    assert ajoutes == [str(bin_dir)]
    assert t.os.environ["PATH"].startswith(str(bin_dir))


def test_main_ecrit_json_et_texte_horodate(tmp_path, monkeypatch, capsys):
    mot = types.SimpleNamespace(start=0.1234, end=0.5, word=" Salut", probability=0.98765)
    seg = types.SimpleNamespace(start=0.1, end=0.6, text="  Salut  ", words=[mot])
    appels = {}

    class FauxModele:
        def __init__(self, nom, device, compute_type):
            appels["init"] = (nom, device, compute_type)

        def transcribe(self, audio, **kw):
            appels["kw"] = kw
            return [seg], None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FauxModele))
    monkeypatch.setattr(t, "add_cuda_dlls", lambda: None)
    sortie = tmp_path / "t.json"
    t.main("a.wav", str(sortie))
    data = json.loads(Path(sortie).read_text(encoding="utf-8"))
    assert data == [{"start": 0.1, "end": 0.6, "text": "Salut",
                     "words": [{"start": 0.123, "end": 0.5, "word": " Salut", "p": 0.988}]}]
    assert appels["init"] == (t.MODEL, "cuda", "float16") and appels["kw"]["language"] == "fr"
    assert "Salut" in capsys.readouterr().out


def test_add_cuda_dlls_ne_fait_rien_sans_add_dll_directory(monkeypatch):
    monkeypatch.delattr(t.os, "add_dll_directory", raising=False)
    t.add_cuda_dlls()


def test_appareil_et_precision_reglables_par_variable(monkeypatch):
    import importlib

    monkeypatch.setenv("MOTION_LAB_WHISPER_DEVICE", "cpu")
    monkeypatch.setenv("MOTION_LAB_WHISPER_COMPUTE", "int8")
    try:
        module = importlib.reload(t)
        assert (module.DEVICE, module.COMPUTE) == ("cpu", "int8")
    finally:
        monkeypatch.delenv("MOTION_LAB_WHISPER_DEVICE")
        monkeypatch.delenv("MOTION_LAB_WHISPER_COMPUTE")
        importlib.reload(t)
